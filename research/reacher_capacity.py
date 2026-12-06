"""Post-hoc PCA and matched-history readouts on official frozen Reacher LeWM embeddings."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


HERE = Path(__file__).resolve().parent
DATA = HERE / "data/reacher_transfer.npz"
DIMENSIONS = (16, 48, 192)
HISTORIES = (1, 3)
PENALTIES = (.0001, .001, .01, .1, 1.)
CONDITIONS = [(0, 0)] + [(d, h) for d in DIMENSIONS for h in HISTORIES]


def split_masks(episode_id):
    """Entire trajectories, in published archive order, for fitting, selection and scoring."""
    np.testing.assert_array_equal(episode_id, np.arange(41, 169))
    ids = np.asarray(episode_id)
    return ids <= 104, (ids >= 105) & (ids <= 136), ids >= 137


def pca(z_train):
    """Return the training mean, orthonormal axes in columns, and variance fractions."""
    frames = np.asarray(z_train, dtype=np.float64).reshape(-1, z_train.shape[-1])
    mean = frames.mean(axis=0)
    centered = frames - mean
    eigenvalues, axes = np.linalg.eigh(centered.T @ centered / len(frames))
    eigenvalues = np.maximum(eigenvalues[::-1], 0)
    if eigenvalues.sum() == 0:
        raise ValueError("Constant training embedding.")
    return mean, axes[:, ::-1], eigenvalues / eigenvalues.sum()


def window_features(projected, actions, dimension, history, current=False):
    """For current frame t=2..39, pack visual and action slots oldest first.

    Action block j contains the five commands leading from frame j to j+1.
    Predicting current velocity permits only the past two blocks. All readouts
    for a given target receive the same actions, even when there is no image.
    """
    frames = projected.shape[1]
    t = np.arange(2, frames - 1)
    n_blocks = 2 if current else 3
    action_parts = [actions[:, t-2+i].reshape(len(actions), len(t), -1) for i in range(n_blocks)]
    past = [projected[:, t-lag, :dimension] for lag in range(history-1, -1, -1)]
    return np.concatenate(past + action_parts, axis=-1)


def ridge_predictions(x, y, scale, masks):
    """Select the ridge penalty on validation episodes, predict the untouched test episodes.

    Ridge minimizes mean square loss plus lambda times the squared slopes on
    standardized input columns; the intercept is free. One eigendecomposition
    evaluates all five penalties by solving the same ridge normal equations.
    """
    train, valid, test = masks
    x_train = x[train].reshape(-1, x.shape[-1])
    y_train = y[train].reshape(-1, y.shape[-1])
    x_mean, y_mean = x_train.mean(axis=0), y_train.mean(axis=0)
    x_sd = x_train.std(axis=0)
    x_sd[x_sd == 0] = 1.
    fit_x = (x_train-x_mean) / x_sd
    eigenvalues, basis = np.linalg.eigh(fit_x.T @ fit_x / len(fit_x))
    eigenvalues = np.maximum(eigenvalues, 0)
    cross = basis.T @ (fit_x.T @ (y_train-y_mean) / len(fit_x))
    val_x = ((x[valid]-x_mean) / x_sd) @ basis
    scores = []
    for penalty in PENALTIES:
        coeff = cross / (eigenvalues[:, None] + penalty)
        val_prediction = val_x @ coeff + y_mean
        scores.append(float((((val_prediction-y[valid]) / scale)**2).mean()))
    # A tie in held-out validation MSE goes to the larger penalty.
    best = min(range(len(PENALTIES)), key=lambda i: (scores[i], -PENALTIES[i]))
    weights = basis @ (cross / (eigenvalues[:, None] + PENALTIES[best]))
    prediction = ((x[test]-x_mean) / x_sd) @ weights + y_mean
    return prediction, PENALTIES[best], scores


def episode_metrics(raw_mse, scale):
    """Equal coordinate weights for the physical target, raw LeWM units for next z."""
    norm = raw_mse / scale**2
    fields = dict(mse=norm.mean(axis=-1))
    if len(scale) == 2:
        for j, name in enumerate(("shoulder", "wrist")):
            fields[f"{name}_nmse"] = norm[:, j]
            fields[f"{name}_mse_rad2_s2"] = raw_mse[:, j]
    return fields


def paired_contrasts(episodes, test_ids):
    """Pair complete test trajectories and share their bootstrap indices across contrasts."""
    lookup = {(r["target"], r["dimension"], r["history"], r["episode_id"]): r["mse"] for r in episodes}
    resample = np.random.default_rng(91246).integers(len(test_ids), size=(5000, len(test_ids)))
    comparisons = {
        "A-C": ((16, 1), (48, 1)),
        "A-B": ((16, 1), (16, 3)),
        "B-C": ((16, 3), (48, 1)),
        "C-D": ((48, 1), (48, 3)),
        "B-full1": ((16, 3), (192, 1)),
        "full1-full3": ((192, 1), (192, 3)),
    }
    rows = []
    for target in ("next_z", "next_velocity", "current_velocity"):
        for name, (before, after) in comparisons.items():
            diffs = np.array([lookup[target, *before, ep] - lookup[target, *after, ep] for ep in test_ids])
            lo, hi = np.quantile(diffs[resample].mean(axis=1), [.025, .975])
            rows.append(dict(target=target, contrast=name, difference=float(diffs.mean()),
                             lower=float(lo), upper=float(hi), positive_episodes=int((diffs > 0).sum()),
                             total_episodes=len(test_ids)))
    return rows


def evaluate(path=DATA):
    """Return the model scores, per-trajectory MSE, validation grid, PCA fractions and contrasts."""
    with np.load(path, allow_pickle=False) as data:
        ids = data["episode_id"]
        masks = split_masks(ids)
        np.testing.assert_array_equal(data["frame_step"], np.arange(0, 201, 5))
        z, actions, velocity = (data[name].astype(np.float64) for name in ("z", "action", "qvel"))
    if z.shape != (128, 41, 192) or actions.shape != (128, 40, 5, 2) or velocity.shape != (128, 41, 2):
        raise ValueError("Unexpected Reacher archive shapes.")
    if not all(np.isfinite(a).all() for a in (z, actions, velocity)):
        raise ValueError("Nonfinite Reacher observations.")

    fit, _, test = masks
    mean, axes, fraction = pca(z[fit])
    projected = (z-mean) @ axes
    pca_rows = [dict(axis=i+1, variance_fraction=float(f), cumulative=float(c))
                for i, (f, c) in enumerate(zip(fraction, fraction.cumsum(), strict=True))]
    summary, episodes, validation = [], [], []
    for target, y in (("next_z", z[:, 3:]), ("next_velocity", velocity[:, 3:]),
                      ("current_velocity", velocity[:, 2:-1])):
        scale = np.ones(z.shape[-1]) if target == "next_z" else y[fit].std(axis=(0, 1))
        if np.any(scale == 0):
            raise ValueError("Target normalization requires nonconstant velocity.")
        for dimension, history in CONDITIONS:
            x = window_features(projected, actions, dimension, history, current=(target=="current_velocity"))
            prediction, penalty, val_scores = ridge_predictions(x, y, scale, masks)
            errors = episode_metrics(((prediction-y[test])**2).mean(axis=1), scale)
            fields = dict(target=target, dimension=dimension, history=history)
            summary.append(dict(**fields, visual_coordinates=dimension*history, n_inputs=x.shape[-1],
                                penalty=penalty, validation_mse=min(val_scores),
                                **{key: float(values.mean()) for key, values in errors.items()}))
            for alpha, score in zip(PENALTIES, val_scores, strict=True):
                validation.append(dict(**fields, penalty=alpha, validation_mse=score))
            for i, episode in enumerate(ids[test]):
                episodes.append(dict(**fields, episode_id=int(episode),
                                     **{key: float(values[i]) for key, values in errors.items()}))
    return dict(summary=summary, episodes=episodes, contrasts=paired_contrasts(episodes, ids[test]),
                pca=pca_rows, validation=validation)


def save(scores, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as scratch:
        for name, rows in scores.items():
            dest = Path(scratch) / f"reacher_capacity_{name}.csv"
            columns = list(dict.fromkeys(key for row in rows for key in row))
            with dest.open("w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=columns)
                writer.writeheader()
                writer.writerows(rows)
        for file in Path(scratch).iterdir():
            file.replace(output/file.name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=DATA)
    cli.add_argument("--output", type=Path, default=HERE/"results")
    args = cli.parse_args()
    scores = evaluate(args.data)
    save(scores, args.output)
    for row in scores["contrasts"]:
        print(row["target"], row["contrast"], f"{row['difference']:.5f} [{row['lower']:.5f}, {row['upper']:.5f}]")
