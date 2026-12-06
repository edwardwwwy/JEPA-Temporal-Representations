"""Read next wrist angles from the two frozen LeWM predictions.

Run at the repository root: python -m dynamics.forecast
"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from baseline.prediction import write_csv
from baseline.prediction_inputs import EPISODES, FRAME_STEPS, INPUT_PATH
from dynamics.direction import fit_ridge
from history.ablation import paired_predictions
from stage1.lewm_inference import load_model


HERE = Path(__file__).resolve().parent


def fit_wrist_readout(z_train, wrist_qpos_train):
    """Fit a single map from real frame embeddings to cos and sin of wrist angle."""
    if z_train.shape[:-1] != wrist_qpos_train.shape:
        raise ValueError("Each training frame must have a wrist angle in radians.")
    angle = wrist_qpos_train.ravel()
    targets = np.column_stack([np.cos(angle), np.sin(angle)])
    return fit_ridge(z_train.reshape(len(angle), -1), targets, penalty=0.1)


def decode_wrist(readout, z):
    """Read the wrist angle in radians, in [-pi, pi]."""
    xy = readout(z)
    if np.any(np.all(xy == 0, axis=-1)):
        raise ValueError("An exact zero vector has no angle.")
    return np.arctan2(xy[..., 1], xy[..., 0])


def angle_error_deg(prediction, truth):
    """Absolute shortest-arc distance between two angles supplied in radians."""
    delta = prediction - truth
    return np.abs(np.rad2deg(np.arctan2(np.sin(delta), np.cos(delta))))


def predict_pair(model, z, action):
    """Get the original history-ablation predictions as arrays for the wrist readout."""
    real, repeated = paired_predictions(model, z, action)
    return real.numpy(), repeated.numpy()


def evaluate(output=HERE / "results"):
    with np.load(INPUT_PATH, allow_pickle=False) as visual, np.load(
        HERE / "data/joints.npz", allow_pickle=False
    ) as joints:
        for data in (visual, joints):
            np.testing.assert_array_equal(data["episode_id"], EPISODES)
            np.testing.assert_array_equal(data["frame_step"], FRAME_STEPS)
        z, actions, wrist = visual["z"], visual["action"], joints["qpos"][..., 1]

    train = EPISODES <= 32
    readout = fit_wrist_readout(z[train], wrist[train])
    mean_angle = np.arctan2(np.sin(wrist[train]).mean(), np.cos(wrist[train]).mean())
    model = load_model().requires_grad_(False)
    reference = np.genfromtxt(HERE.parent / "history/results/windows.csv", names=True, delimiter=",")
    windows, episodes = [], []
    for i in np.flatnonzero(~train):
        ep = int(EPISODES[i])
        real_z, repeated_z = predict_pair(model, z[i], actions[i])
        true_z = z[i, 3:]
        recorded = reference[reference["episode_id"] == ep]
        np.testing.assert_array_equal(recorded["target_step"], FRAME_STEPS[3:])
        for pred, saved in [(real_z, "real_mse"), (repeated_z, "repeated_mse")]:
            np.testing.assert_allclose(np.square(pred - true_z).mean(axis=-1), recorded[saved],
                                       atol=2e-6, rtol=1e-5)

        current, target = wrist[i, 2:-1], wrist[i, 3:]
        real_angle = decode_wrist(readout, real_z)
        repeated_angle = decode_wrist(readout, repeated_z)
        observed_readout = decode_wrist(readout, z[i])
        target_readout = observed_readout[3:]
        errors = {
            "real_error_deg": angle_error_deg(real_angle, target),
            "repeated_error_deg": angle_error_deg(repeated_angle, target),
            "target_readout_error_deg": angle_error_deg(target_readout, target),
            "hold_current_error_deg": angle_error_deg(current, target),
            "constant_error_deg": angle_error_deg(mean_angle, target),
        }
        errors["delta_deg"] = errors["repeated_error_deg"] - errors["real_error_deg"]
        for j, target_step in enumerate(FRAME_STEPS[3:]):
            windows.append(dict(
                episode_id=ep, current_step=int(FRAME_STEPS[j + 2]), target_step=int(target_step),
                true_previous_deg=float(np.rad2deg(wrist[i, j + 1])),
                previous_readout_deg=float(np.rad2deg(observed_readout[j + 1])),
                current_readout_deg=float(np.rad2deg(observed_readout[j + 2])),
                true_current_deg=float(np.rad2deg(current[j])), true_angle_deg=float(np.rad2deg(target[j])),
                target_readout_deg=float(np.rad2deg(target_readout[j])),
                real_readout_deg=float(np.rad2deg(real_angle[j])),
                repeated_readout_deg=float(np.rad2deg(repeated_angle[j])),
                **{key: float(values[j]) for key, values in errors.items()},
            ))
        episodes.append(dict(episode_id=ep, n_windows=len(target),
                             **{key: float(values.mean()) for key, values in errors.items()}))

    mean_delta = np.array([row["delta_deg"] for row in episodes])
    resampled = np.random.default_rng(20261206).choice(mean_delta, size=(10000, len(episodes)))
    summary = dict(
        n_train_frames=int(train.sum() * len(FRAME_STEPS)),
        n_episodes=len(episodes), n_windows=len(windows),
        train_circular_mean_deg=float(np.rad2deg(mean_angle)),
        means={key: float(np.mean([row[key] for row in episodes])) for key in errors},
        delta_paired_bootstrap_95_deg=np.quantile(resampled.mean(axis=1), [.025, .975]).tolist(),
        episodes_real_lower=int((mean_delta > 0).sum()), episodes_repeated_lower=int((mean_delta < 0).sum()),
        episodes_tied=int((mean_delta == 0).sum()),
    )
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as scratch:
        stage = Path(scratch)
        write_csv(stage / "forecast_windows.csv", windows)
        write_csv(stage / "forecast_episodes.csv", episodes)
        (stage / "forecast_summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        for name in ("forecast_windows.csv", "forecast_episodes.csv", "forecast_summary.json"):
            (stage / name).replace(output / name)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.output), indent=2))
