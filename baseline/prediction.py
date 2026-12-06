"""Evaluate all prespecified Reacher windows with the fixed official predictor.

From the repository root: python -m baseline.prediction
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from baseline.prediction_inputs import EPISODES, FRAME_STEPS, HERE, INPUT_PATH
from stage1.lewm_inference import load_model, preprocess_actions


@torch.inference_mode()
def episode_errors(model, z, action):
    """Return 38 paired next-latent MSEs from one 41-frame trajectory."""
    if z.shape != (41, 192) or action.shape != (40, 5, 2):
        raise ValueError("Expected a complete subsampled Reacher episode.")
    if not np.isfinite(z).all() or not np.isfinite(action).all():
        raise ValueError("Nonfinite input in Reacher episode.")
    features = torch.from_numpy(z)
    actions = preprocess_actions(action)
    # Each batch entry is a window; each window sees three images and actions.
    context = torch.stack([features[t:t + 3] for t in range(38)])
    controls = torch.stack([actions[t:t + 3] for t in range(38)])
    prediction = model.predict(context, model.action_encoder(controls))[:, -1]
    target = features[3:]
    model_mse = (prediction - target).square().mean(dim=-1)
    copy_mse = (context[:, -1] - target).square().mean(dim=-1)
    return model_mse.numpy(), copy_mse.numpy()


def write_csv(path, records):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def evaluate(inputs=INPUT_PATH, output=HERE / "results"):
    model = load_model()
    windows, episodes = [], []
    with np.load(inputs, allow_pickle=False) as array:
        np.testing.assert_array_equal(array["episode_id"], EPISODES)
        np.testing.assert_array_equal(array["frame_step"], FRAME_STEPS)
        z, action = array["z"], array["action"]
    if z.shape != (32, 41, 192) or action.shape != (32, 40, 5, 2):
        raise ValueError("Unexpected baseline data dimensions.")
    for episode, frames, controls in zip(EPISODES.tolist(), z, action, strict=True):
        model_mse, copy_mse = episode_errors(model, frames, controls)
        for start, model_error, copy_error in zip(FRAME_STEPS[:-3], model_mse, copy_mse, strict=True):
            windows.append(dict(episode_id=episode, start_step=int(start), target_step=int(start) + 15,
                                model_mse=float(model_error), copy_mse=float(copy_error)))
        model_mean = float(model_mse.mean(dtype=np.float64))
        copy_mean = float(copy_mse.mean(dtype=np.float64))
        episodes.append(dict(episode_id=episode, n_windows=len(model_mse),
                             model_mse=model_mean, copy_mse=copy_mean, gain=copy_mean - model_mean,
                             n_model_wins=int((model_mse < copy_mse).sum())))
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "prediction_windows.csv", windows)
    write_csv(output / "prediction_episodes.csv", episodes)

    summary = {"n_episodes": len(episodes), "n_windows": len(windows)}
    for name in ("model_mse", "copy_mse", "gain"):
        values = np.array([row[name] for row in episodes])
        summary[name] = dict(mean=float(values.mean()))
        for field, value in zip(("min", "q25", "median", "q75", "max"),
                                np.quantile(values, [0, .25, .5, .75, 1]), strict=True):
            summary[name][field] = float(value)
    gains = np.array([row["gain"] for row in episodes])
    samples = np.random.default_rng(20261206).choice(gains, size=(10000, len(gains)), replace=True)
    summary["gain"]["paired_bootstrap_95"] = np.quantile(samples.mean(axis=1), [.025, .975]).tolist()
    summary["model_wins_episodes"] = int((gains > 0).sum())
    summary["model_wins_windows"] = sum(row["n_model_wins"] for row in episodes)
    summary["tied_windows"] = sum(row["model_mse"] == row["copy_mse"] for row in windows)
    (output / "prediction_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, default=INPUT_PATH)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.inputs, args.output), indent=2))
