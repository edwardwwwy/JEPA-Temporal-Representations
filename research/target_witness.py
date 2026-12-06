"""Construct position sensors inside the actual two-panel SiLU encoder and score their history."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from capacity.oscillator_pixels import LIMIT, SIZE
from .target_evaluation import CAL_SEED, TEST_SEED, self_errors
from .target_geometry import position_mix
from .two_evaluation import episode_errors
from .two_modes import panels, states
from .two_training import TwoPanelJEPA, encode


def construct(weights):
    """Return a model whose encoder computes W times the four pixel moments.

    Each panel has unit mass and is rendered by interpolation onto a uniform grid.
    A first spatial moment is therefore its centroid and recovers the clipped state.
    Only the image encoder is specified here; temporal heads are refitted by OLS.
    """
    w = np.asarray(weights, dtype=float)
    if w.ndim != 2 or w.shape[1] != 4 or w.shape[0] not in (1, 2) or not np.isfinite(w).all():
        raise ValueError("Expected a finite one- or two-row state projection with four columns.")
    d = len(w)
    with torch.random.fork_rng(devices=[]):
        model = TwoPanelJEPA(d)
    scale = np.linspace(-LIMIT, LIMIT, SIZE)
    xx, vv = np.meshgrid(scale, scale)
    moments = np.zeros((4, SIZE, 2*SIZE))
    moments[:2, :, :SIZE] = [xx, vv]
    moments[2:, :, SIZE:] = [xx, vv]
    # TwoPanelJEPA multiplies brightness by 16 before the first dense layer.
    filters = torch.from_numpy(w @ moments.reshape(4, -1) / 16).float()
    with torch.no_grad():
        for param in model.parameters():
            param.zero_()
        for j, kernel in enumerate(filters):
            model.encoder[1].weight[2*j].copy_(kernel)
            model.encoder[1].weight[2*j+1].copy_(-kernel)
            # SiLU(u) - SiLU(-u) = u for every real u.
            model.encoder[3].weight[j, 2*j] = 1.
            model.encoder[3].weight[j, 2*j+1] = -1.
    return model.eval()


def centroids(images):
    """Compute each panel's normalized brightness centroid, independently of the network."""
    scale = np.linspace(-LIMIT, LIMIT, SIZE)
    coords = []
    for panel in np.split(images, 2, axis=-1):
        columns = panel.sum(axis=-2, dtype=np.float64)
        rows = panel.sum(axis=-1, dtype=np.float64)
        mass = rows.sum(axis=-1)
        coords.extend([columns @ scale / mass, rows @ scale / mass])
    return np.stack(coords, axis=-1)


def evaluate():
    torch.set_num_threads(min(4, torch.get_num_threads()))
    cal_state, test_state = states(256, CAL_SEED, 120), states(512, TEST_SEED, 120)
    cal_data, test_data = panels(cal_state), panels(test_state)
    truth = centroids(test_data)
    cal_clipped = int(np.any(np.abs(cal_state) > LIMIT, axis=(-1,-2)).sum())
    test_clipped = int(np.any(np.abs(test_state) > LIMIT, axis=(-1,-2)).sum())
    candidates = {"left_position": position_mix(1.), "position_sum": position_mix(.5),
                  "left_state": np.eye(4)[:2], "both_positions": np.eye(4)[[0,2]]}
    rows = []
    for name, w in candidates.items():
        model = construct(w)
        cal = encode(model, cal_data).astype(float)
        test = encode(model, test_data).astype(float)
        max_error = float(np.max(np.abs(test - truth @ w.T)))
        for h in (1, 4):
            own = self_errors(cal, test, h).mean()
            physical = episode_errors(cal, cal_state, test, test_state, h).mean()
            rows.append(dict(sensor=name, dimension=len(w), history=h,
                             self_mse=float(own), state_mse=float(physical),
                             max_centroid_error=max_error, cal_clipped_frames=cal_clipped,
                             test_clipped_frames=test_clipped))
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "results")
    args = cli.parse_args()
    results = evaluate()
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "target_witness.csv"
    with TemporaryDirectory(dir=args.output) as tmp:
        staged = Path(tmp) / path.name
        with staged.open("w", encoding="utf8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)
        staged.replace(path)
    print(path)
