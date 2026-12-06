"""Score frozen encoders under the same future-state and single-frame readouts."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import target_training, two_training
from .two_evaluation import episode_errors, history_windows, single_frame
from .two_modes import panels, states


RESULTS = Path(__file__).resolve().parent / "results"
CAL_SEED, TEST_SEED = 73621, 73622


def self_errors(cal, test, history):
    """Per-episode MSE for the model's own future, in units of calibration variance."""
    dimension = cal.shape[-1]
    scale = cal.reshape(-1, dimension).std(axis=0)
    if np.any(scale == 0):
        # A constant coordinate has undefined standardized MSE; keep the run visible.
        return np.full(len(test), np.nan)
    x = history_windows(cal, history).reshape(-1, history * dimension)
    y = cal[:, 4:].reshape(-1, dimension)
    xm, ym = x.mean(axis=0), y.mean(axis=0)
    weights = np.linalg.lstsq(x-xm, y-ym, rcond=None)[0]
    prediction = (history_windows(test, history)-xm) @ weights + ym
    return np.mean(((test[:, 4:] - prediction) / scale)**2, axis=(1, 2))


def condition_name(p):
    return "self" if p is None else f"p{p:.1f}"


def comparisons(rows):
    indexed = {(r["dimension"], r["history"], r["seed"], r["objective"]): r for r in rows}
    pairs, capacity = [], []
    for d in two_training.DIMENSIONS:
        for h in two_training.HISTORIES:
            for seed in two_training.SEEDS:
                ref, low, balanced, high = [indexed[d, h, seed, c] for c in
                                            ("self", "p0.1", "p0.5", "p0.9")]
                left = high["left_plane_r2"] - low["left_plane_r2"]
                right = high["right_plane_r2"] - low["right_plane_r2"]
                pairs.append(dict(dimension=d, history=h, seed=seed,
                                  delta_left_q=left, delta_right_q=right,
                                  delta_selectivity=left-right,
                                  balanced_minus_baseline_mse=balanced["mse"]-ref["mse"],
                                  balanced_minus_baseline_self_mse=balanced["self_mse"]-ref["self_mse"]))
    for p in (None, .1, .5, .9):
        name = condition_name(p)
        for seed in two_training.SEEDS:
            narrow = indexed[1, 4, seed, name]["mse"]
            wide = indexed[2, 1, seed, name]["mse"]
            capacity.append(dict(objective=name, left_weight=p, seed=seed,
                                 narrow_four=narrow, wide_one=wide, difference=narrow-wide))
    return pairs, capacity


def evaluate(models_path=RESULTS / "target_models.npz", baseline_path=RESULTS / "two_models.npz"):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    cal_state = states(256, CAL_SEED, 120)
    test_state = states(512, TEST_SEED, 120)
    cal_images, test_images = panels(cal_state), panels(test_state)
    rows, episodes = [], []
    with np.load(baseline_path, allow_pickle=False) as baseline, np.load(models_path, allow_pickle=False) as models:
        for d in two_training.DIMENSIONS:
            for h in two_training.HISTORIES:
                for seed in two_training.SEEDS:
                    for p in (None, .1, .5, .9):
                        if p is None:
                            model = two_training.load(baseline, d, h, seed, 120)
                        else:
                            model = target_training.load(models, d, h, seed, p)
                        cal = two_training.encode(model, cal_images).astype(np.float64)
                        test = two_training.encode(model, test_images).astype(np.float64)
                        physical = episode_errors(cal, cal_state, test, test_state, h)
                        own = self_errors(cal, test, h)
                        coordinate = physical.mean(axis=0)
                        probes = single_frame(cal, cal_state, test, test_state)
                        rows.append(dict(dimension=d, history=h, seed=seed,
                                         objective=condition_name(p), left_weight=p,
                                         mse=float(coordinate.mean()),
                                         left_mse=float(coordinate[:2].mean()),
                                         right_mse=float(coordinate[2:].mean()),
                                         x1_mse=coordinate[0], v1_mse=coordinate[1],
                                         x2_mse=coordinate[2], v2_mse=coordinate[3],
                                         self_mse=float(own.mean()), **probes))
                        episodes.append(np.column_stack((physical[:, :2].mean(axis=1),
                                                         physical[:, 2:].mean(axis=1), own)))
    pairs, capacity = comparisons(rows)
    return dict(rows=rows, pairs=pairs, capacity=capacity, episodes=np.stack(episodes))


def save(scores, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        scratch = Path(tmp)
        for name in ("rows", "pairs", "capacity"):
            records = scores[name]
            with (scratch / f"target_{name}.csv").open("w", encoding="utf-8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
        rows = scores["rows"]
        np.savez_compressed(scratch / "target_episodes.npz", errors=scores["episodes"],
                            columns=["left_mse", "right_mse", "self_mse"],
                            dimension=[r["dimension"] for r in rows], history=[r["history"] for r in rows],
                            seed=[r["seed"] for r in rows], objective=[r["objective"] for r in rows],
                            episode=np.arange(512), calibration_seed=CAL_SEED, test_seed=TEST_SEED)
        for file in scratch.iterdir():
            file.replace(output / file.name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--models", type=Path, default=RESULTS / "target_models.npz")
    cli.add_argument("--baseline", type=Path, default=RESULTS / "two_models.npz")
    cli.add_argument("--output", type=Path, default=RESULTS)
    args = cli.parse_args()
    scores = evaluate(args.models, args.baseline)
    save(scores, args.output)
    print(f"Scored {len(scores['rows'])} frozen encoders on {scores['episodes'].shape[1]} trajectories.")
