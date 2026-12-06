"""Read instantaneous wrist velocity from frozen Reacher image embeddings.

From the repository root: python -m dynamics.direction
"""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


HERE = Path(__file__).resolve().parent


def fit_ridge(x, y, penalty=0.1):
    """Return a linear readout trained on x, y (one or several outputs)."""
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    if (x.ndim != 2 or y.ndim not in (1, 2) or len(x) != len(y) or not len(x)
            or not np.isfinite(penalty) or penalty <= 0):
        raise ValueError("Expected paired training rows and a positive ridge penalty.")
    x_mean, y_mean = x.mean(axis=0), y.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale == 0] = 1.0
    standardized = (x - x_mean) / scale
    # Minimize mean squared residual + penalty * squared coefficient norm.
    gram = standardized.T @ standardized + len(x) * penalty * np.eye(x.shape[1])
    weights = np.linalg.solve(gram, standardized.T @ (y - y_mean))

    def predict(new_x):
        return ((np.asarray(new_x, dtype=np.float64) - x_mean) / scale) @ weights + y_mean

    return predict


def direction_features(z):
    """Current frame and two *past* increments, aligned to the 38 ablation windows."""
    current = z[:, 2:-1]
    previous = z[:, 1:-2]
    older = z[:, :-3]
    history = np.concatenate([current, current - previous, previous - older], axis=-1)
    return current, history


def readout_predictions(z, qvel, episode_ids):
    """Return held-out predictions for both probes, one row per held-out trajectory."""
    np.testing.assert_array_equal(episode_ids, np.arange(9, 41))
    if z.shape != (32, 41, 192) or qvel.shape != (32, 41, 2):
        raise ValueError("Expected 41 time-aligned observations for each of 32 trajectories.")
    if not np.isfinite(z).all() or not np.isfinite(qvel).all():
        raise ValueError("Missing observations or velocities in the paired data.")
    train = episode_ids <= 32
    wrist = qvel[:, 2:-1, 1]  # Instantaneous simulator velocity at the current image.
    predictions = {}
    for name, features in zip(("current", "history"), direction_features(z), strict=True):
        x = features[train].reshape(-1, features.shape[-1])
        probe = fit_ridge(x, wrist[train].ravel())
        predictions[name] = probe(features[~train])
    return predictions


def sign_counts(values):
    return {"positive": int((values > 0).sum()), "negative": int((values < 0).sum()),
            "zero": int((values == 0).sum())}


def score_direction(truth, predicted):
    """Score signs at nonzero labels; MAE uses every row, including zero velocities."""
    truth, predicted = np.asarray(truth), np.asarray(predicted)
    if truth.shape != predicted.shape:
        raise ValueError("Direction scores require paired predictions and labels.")
    positive, negative = truth > 0, truth < 0
    if not positive.any() or not negative.any():
        raise ValueError("Both direction classes are needed for balanced accuracy.")
    pos_recall = float(np.mean(predicted[positive] > 0))
    neg_recall = float(np.mean(predicted[negative] < 0))
    return {"positive_recall": pos_recall, "negative_recall": neg_recall,
            "balanced_accuracy": (pos_recall + neg_recall) / 2,
            "mae_rad_per_s": float(np.abs(truth - predicted).mean())}


def evaluate(output=HERE / "results"):
    with (np.load(HERE.parent / "baseline/data/prediction_inputs.npz", allow_pickle=False) as images,
          np.load(HERE / "data/joints.npz", allow_pickle=False) as joints):
        for key in ("episode_id", "frame_step"):
            np.testing.assert_array_equal(images[key], joints[key])
        z, qvel = images["z"], joints["qvel"]
        episode_ids, steps = joints["episode_id"], joints["frame_step"]
    np.testing.assert_array_equal(steps, np.arange(0, 201, 5))
    predictions = readout_predictions(z, qvel, episode_ids)
    test = episode_ids > 32
    wrist = qvel[:, 2:-1, 1]
    test_wrist = wrist[test]
    report = {
        "label": "instantaneous wrist qvel at the current frame (rad/s)",
        "train_episodes": episode_ids[~test].tolist(), "test_episodes": episode_ids[test].tolist(),
        "train_sign_counts": sign_counts(wrist[~test]), "test_sign_counts": sign_counts(test_wrist),
        "n_train": int(wrist[~test].size), "n_test": int(test_wrist.size),
        "n_test_scored_for_direction": int(np.count_nonzero(test_wrist)),
        "penalty": 0.1,
        "current": score_direction(test_wrist, predictions["current"]),
        "history": score_direction(test_wrist, predictions["history"]),
    }
    report["history_minus_current_balanced_accuracy"] = (
        report["history"]["balanced_accuracy"] - report["current"]["balanced_accuracy"]
    )
    report["by_episode"] = []
    for i, ep in enumerate(episode_ids[test]):
        report["by_episode"].append({
            "episode_id": int(ep), "sign_counts": sign_counts(test_wrist[i]),
            "current": score_direction(test_wrist[i], predictions["current"][i]),
            "history": score_direction(test_wrist[i], predictions["history"][i]),
        })
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        stage = Path(tmp)
        with (stage / "direction_windows.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["episode_id", "current_step", "wrist_qvel", "current", "history"])
            for i, ep in enumerate(episode_ids[test]):
                for j, step in enumerate(steps[2:-1]):
                    writer.writerow([int(ep), int(step), test_wrist[i, j],
                                     predictions["current"][i, j], predictions["history"][i, j]])
        (stage / "direction_summary.json").write_text(
            json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        for name in ("direction_windows.csv", "direction_summary.json"):
            (stage / name).replace(output / name)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.output), indent=2))
