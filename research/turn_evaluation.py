"""Cross one- and four-frame encoders on the same images and stochastic futures."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from . import turn_dynamics, turn_training, two_training
from .two_evaluation import history_windows, single_frame
from .two_modes import panels


RESULTS = Path(__file__).resolve().parent / "results"
CAL_SEED, TEST_SEED, TWIN_NOISE_SEED, TWIN_SIGN_SEED = 82711, 82712, 82713, 82714
EPISODE_COLUMNS = ("mse", "innovation", "excess")


def twin_states(test_state, regime):
    """A fresh transition from the actual predecessor of each test target t=4..31."""
    predecessor = test_state[:, 3:-1]
    noise = np.random.default_rng(TWIN_NOISE_SEED).standard_normal(predecessor.shape)
    if regime == "fixed":
        signs = np.ones(predecessor.shape[:-1])
    elif regime == "random":
        signs = np.random.default_rng(TWIN_SIGN_SEED).choice((-1, 1), size=predecessor.shape[:-1])
    else:
        raise ValueError("Expected fixed or random turns.")
    return turn_dynamics.step(predecessor, noise, signs)


def linear_prediction(x_cal, y_cal, x_test):
    """Fit an affine head on calibration frames/windows only and apply it on test."""
    x = x_cal.reshape(-1, x_cal.shape[-1])
    y = y_cal.reshape(-1, y_cal.shape[-1])
    x_mean, y_mean = x.mean(axis=0), y.mean(axis=0)
    weights = np.linalg.lstsq(x-x_mean, y-y_mean, rcond=None)[0]
    return (x_test-x_mean) @ weights + y_mean


def same_frame_r2(source, target):
    """Mean test-coordinate R² for the same image; the fitted map may rotate/scale codes."""
    x_cal, x_test, _ = source
    y_cal, y_test, _ = target
    estimated = linear_prediction(x_cal, y_cal, x_test)
    variance = y_test.var(axis=(0, 1))
    if np.any(variance == 0):
        return np.nan
    return float(1 - np.mean(((estimated-y_test)**2).mean(axis=(0, 1)) / variance))


def paired_future_errors(source, target, read_h):
    """Episode means: prediction error, full-state innovation and excess over it.

    The two futures are independent given the full predecessor state. The mean
    of their half squared distance estimates the expected conditional variance.
    Individual-episode estimates of the residual above this floor may be negative.
    """
    x_cal, x_test, _ = source
    y_cal, y_test, y_twin = target
    observed = y_test[:, 4:]
    prediction = linear_prediction(history_windows(x_cal, read_h), y_cal[:, 4:],
                                   history_windows(x_test, read_h))
    variance = y_cal.var(axis=(0, 1))
    if np.any(variance == 0):
        return np.full((len(x_test), 3), np.nan)
    original_error = prediction - observed
    twin_error = prediction - y_twin
    mse = (.5 * (original_error**2 + twin_error**2) / variance).mean(axis=(1, 2))
    innovation = (.5 * (observed-y_twin)**2 / variance).mean(axis=(1, 2))
    # Two independent residuals estimate the squared distance to the conditional mean.
    excess = (original_error * twin_error / variance).mean(axis=(1, 2))
    np.testing.assert_allclose(mse, innovation + excess, atol=1e-11, rtol=1e-11)
    return np.column_stack((mse, innovation, excess))


def compare(rows, old, new):
    indexed = {(r["source_h"], r["target_h"], r["read_h"]): r for r in rows}
    a, b, c, d = [indexed[key] for key in ((1, 1, 1), (1, 1, 4), (4, 1, 4), (4, 4, 4))]
    window, source, target = a["mse"]-b["mse"], b["mse"]-c["mse"], c["mse"]-d["mse"]
    total = a["mse"]-d["mse"]
    floor, excess = a["innovation"]-d["innovation"], a["excess"]-d["excess"]
    np.testing.assert_allclose(total, [window+source+target, floor+excess], atol=1e-11)
    old_to_new, new_to_old = same_frame_r2(old, new), same_frame_r2(new, old)
    return dict(A=a["mse"], B=b["mse"], C=c["mse"], D=d["mse"], window_gain=window,
                source_gain=source, target_gain=target, total_gain=total,
                new_window_gain=indexed[4, 4, 1]["mse"] - d["mse"],
                innovation_gain=floor, excess_gain=excess, old_to_new_r2=old_to_new,
                new_to_old_r2=new_to_old, alignment_r2=.5*(old_to_new+new_to_old))


def evaluate(random_path=RESULTS / "turn_models.npz", fixed_path=RESULTS / "two_models.npz"):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    risks, comparisons, probes, episodes = [], [], [], []
    for regime, path in (("fixed", fixed_path), ("random", random_path)):
        cal_state = turn_dynamics.states(256, CAL_SEED, regime)
        test_state = turn_dynamics.states(512, TEST_SEED, regime)
        images = (panels(cal_state), panels(test_state), panels(twin_states(test_state, regime)))
        with np.load(path, allow_pickle=False) as archive:
            for dimension in two_training.DIMENSIONS:
                for seed in two_training.SEEDS:
                    run = dict(regime=regime, dimension=dimension, seed=seed)
                    codes = {}
                    for h in two_training.HISTORIES:
                        if regime == "fixed":
                            model = two_training.load(archive, dimension, h, seed, 120)
                        else:
                            model = turn_training.load(archive, dimension, h, seed)
                        codes[h] = tuple(two_training.encode(model, pixels).astype(np.float64)
                                         for pixels in images)
                        cal, test, _ = codes[h]
                        probes.append(dict(**run, history=h, **single_frame(cal, cal_state, test, test_state)))
                    paired = []
                    for i, source in codes.items():
                        for j, target in codes.items():
                            for k in two_training.HISTORIES:
                                by_episode = paired_future_errors(source, target, k)
                                result = dict(zip(EPISODE_COLUMNS, by_episode.mean(axis=0), strict=True))
                                paired.append(dict(**run, source_h=i, target_h=j, read_h=k, **result))
                                episodes.append(by_episode)
                    comparisons.append(dict(**run, **compare(paired, codes[1], codes[4])))
                    risks.extend(paired)
    return dict(risks=risks, comparisons=comparisons, probes=probes, episodes=np.stack(episodes))


def save(scores, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        scratch = Path(tmp)
        for table in ("risks", "comparisons", "probes"):
            rows = scores[table]
            with (scratch/f"turn_{table}.csv").open("w", encoding="utf8", newline="") as stream:
                writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        rows = scores["risks"]
        ids = ("regime", "dimension", "seed", "source_h", "target_h", "read_h")
        np.savez_compressed(scratch/"turn_episodes.npz", errors=scores["episodes"], columns=EPISODE_COLUMNS,
                            **{key: [r[key] for r in rows] for key in ids}, episode=np.arange(512),
                            calibration_seed=CAL_SEED, test_seed=TEST_SEED,
                            twin_noise_seed=TWIN_NOISE_SEED, twin_sign_seed=TWIN_SIGN_SEED)
        for f in scratch.iterdir():
            f.replace(output/f.name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--random", type=Path, default=RESULTS/"turn_models.npz")
    cli.add_argument("--fixed", type=Path, default=RESULTS/"two_models.npz")
    cli.add_argument("--output", type=Path, default=RESULTS)
    args = cli.parse_args()
    scores = evaluate(args.random, args.fixed)
    save(scores, args.output)
    print(f"{len(scores['risks'])} source/target/history conditions, "
          f"{len(scores['comparisons'])} paired encoders, {scores['episodes'].shape[1]} test trajectories.")
