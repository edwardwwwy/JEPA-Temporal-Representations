"""Compare genuine and repeated visual histories using the same frozen LeWM.

Run from the repository root: python -m history.ablation
"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from baseline.prediction import write_csv
from baseline.prediction_inputs import EPISODES, FRAME_STEPS, INPUT_PATH
from stage1.lewm_inference import load_model, preprocess_actions


HERE = Path(__file__).resolve().parent
BASELINE = HERE.parent / "baseline/results/prediction_windows.csv"


@torch.inference_mode()
def paired_predictions(model, z, action):
    """Predict the next embedding of every window with real and repeated histories."""
    if model.training:
        raise ValueError("A frozen model in eval mode is required.")
    if z.shape != (41, 192) or action.shape != (40, 5, 2):
        raise ValueError("Expected all 41 visual observations and 40 action blocks.")
    frames = torch.from_numpy(z)
    controls = preprocess_actions(action)
    # Index i selects one window. The last visual observation is i+2 in both arms.
    real = torch.stack([frames[i:i + 3] for i in range(38)])
    repeated = real[:, -1:].expand_as(real)
    action_windows = torch.stack([controls[i:i + 3] for i in range(38)])
    action_embeddings = model.action_encoder(action_windows)
    real_prediction = model.predict(real, action_embeddings)[:, -1]
    repeated_prediction = model.predict(repeated, action_embeddings)[:, -1]
    return real_prediction, repeated_prediction


def episode_errors(model, z, action):
    """Return 38 next-encoding MSEs per condition: real history, repeated current."""
    real_prediction, repeated_prediction = paired_predictions(model, z, action)
    target = torch.from_numpy(z[3:])
    real_mse = (real_prediction - target).square().mean(dim=-1)
    repeated_mse = (repeated_prediction - target).square().mean(dim=-1)
    return real_mse.numpy(), repeated_mse.numpy()


def directions(delta):
    return dict(real_better=int((delta > 0).sum()), repeated_better=int((delta < 0).sum()),
                tied=int((delta == 0).sum()))


def evaluate(inputs=INPUT_PATH, output=HERE / "results"):
    with np.load(inputs, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["episode_id"], EPISODES)
        np.testing.assert_array_equal(archive["frame_step"], FRAME_STEPS)
        z, action = archive["z"], archive["action"]
    reference = np.genfromtxt(BASELINE, delimiter=",", names=True)
    np.testing.assert_array_equal(reference["episode_id"], np.repeat(EPISODES, 38))
    np.testing.assert_array_equal(reference["start_step"], np.tile(FRAME_STEPS[:-3], 32))
    np.testing.assert_array_equal(reference["target_step"], np.tile(FRAME_STEPS[3:], 32))

    model = load_model().requires_grad_(False)
    windows, episodes = [], []
    for episode, frames, controls in zip(EPISODES, z, action, strict=True):
        real, repeated = episode_errors(model, frames, controls)
        if not (np.isfinite(real).all() and np.isfinite(repeated).all()):
            raise ValueError(f"Nonfinite MSE in trajectory {episode}.")
        real, repeated = real.astype(np.float64), repeated.astype(np.float64)
        delta = repeated - real
        for start, a, b, d in zip(FRAME_STEPS[:-3], real, repeated, delta, strict=True):
            windows.append(dict(episode_id=int(episode), start_step=int(start),
                                current_step=int(start + 10), target_step=int(start + 15),
                                real_mse=float(a), repeated_mse=float(b), delta=float(d)))
        episodes.append(dict(episode_id=int(episode), n_windows=len(real),
                             real_mse=float(real.mean()), repeated_mse=float(repeated.mean()),
                             delta=float(delta.mean()), **directions(delta)))

    real = np.array([r["real_mse"] for r in windows])
    np.testing.assert_allclose(real, reference["model_mse"], atol=2e-6, rtol=1e-5)
    window_delta = np.array([r["delta"] for r in windows])
    episode_delta = np.array([r["delta"] for r in episodes])
    rng = np.random.default_rng(20261206)
    draws = rng.choice(episode_delta, size=(10000, len(episodes)), replace=True)
    summary = dict(
        n_episodes=len(episodes), n_windows=len(windows),
        real_mse=float(np.mean([r["real_mse"] for r in episodes])),
        repeated_mse=float(np.mean([r["repeated_mse"] for r in episodes])),
        delta_mean=float(episode_delta.mean()),
        delta_paired_bootstrap_95=np.quantile(draws.mean(axis=1), [.025, .975]).tolist(),
        episode_delta_quantiles=dict(zip(("min", "q25", "median", "q75", "max"),
                                         np.quantile(episode_delta, [0, .25, .5, .75, 1]).tolist())),
        episode_counts=directions(episode_delta), window_counts=directions(window_delta),
        max_abs_real_baseline_difference=float(np.abs(real - reference["model_mse"]).max()))
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as staging:
        stage = Path(staging)
        write_csv(stage / "windows.csv", windows)
        write_csv(stage / "episodes.csv", episodes)
        (stage / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                              encoding="utf-8")
        for name in ("windows.csv", "episodes.csv", "summary.json"):
            (stage / name).replace(output / name)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    print(json.dumps(evaluate(output=args.output), indent=2))
