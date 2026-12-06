"""Test whether third angular harmonics explain frozen scalar pixel encodings."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .oscillator_pixels import physics, render, states
from .pixel_jepa import HISTORIES, SEEDS, configure_torch, encode, load_model


RESULTS = Path(__file__).resolve().parent / "results"


def predictors(state):
    x, v, energy = physics(state).reshape(-1, 3).T
    # Real and imaginary parts of (x + i v)**3 allow an arbitrary orientation.
    u = x**3 - 3*x*v**2
    w = 3*x**2*v - v**3
    return np.column_stack((np.ones_like(x), x, v, energy, u, w))


def evaluate(models=RESULTS / "pixel_models.npz"):
    configure_torch()
    cal_state = states(256, 47214)
    test_state = states(512, 47215)
    cal_features, test_features = predictors(cal_state), predictors(test_state)
    cal_pixels, test_pixels = render(cal_state), render(test_state)
    rows = []
    with np.load(models, allow_pickle=False) as archive:
        for seed in SEEDS:
            for history in HISTORIES:
                encoder = load_model(archive, dimension=1, history=history, seed=seed)
                cal_z = encode(encoder, cal_pixels)[..., 0].astype(np.float64)
                test_z = encode(encoder, test_pixels)[..., 0].astype(np.float64)
                target = test_z.ravel()
                variance = np.sum((target - target.mean())**2)
                if variance == 0:
                    raise ValueError("Test encoding is constant; its R² is undefined.")
                scores = []
                for cols in (4, 6):
                    weights = np.linalg.lstsq(cal_features[:, :cols], cal_z.ravel(), rcond=None)[0]
                    residual = target - test_features[:, :cols] @ weights
                    scores.append(1 - (residual @ residual) / variance)
                # Slice within episodes first, so that no adjacency joins two trajectories.
                lag1 = np.corrcoef(test_z[:, :-1].ravel(), test_z[:, 1:].ravel())[0, 1]
                base, extended = scores
                rows.append(dict(seed=seed, history=history, r2_base=float(base),
                                 r2_extended=float(extended), delta_r2=float(extended-base),
                                 lag1_corr=float(lag1)))
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--models", type=Path, default=RESULTS / "pixel_models.npz")
    cli.add_argument("--output", type=Path, default=RESULTS)
    args = cli.parse_args()
    results = evaluate(args.models)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / "pixel_symmetry.csv"
    with TemporaryDirectory(dir=args.output) as tmp:
        staged = Path(tmp) / path.name
        with staged.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=results[0])
            writer.writeheader()
            writer.writerows(results)
        staged.replace(path)
    print(path)
