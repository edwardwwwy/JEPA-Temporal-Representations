"""Score paired Reacher futures with the frozen three-frame visual predictor.

Run from the repository root: python -m research.reacher_motion_score
Branch 0 starts with the negative shoulder velocity offset; branch 1 the positive.
"""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from stage1.lewm_inference import load_model, preprocess_actions


HERE = Path(__file__).resolve().parent
DATA = HERE / "data/reacher_motion_pairs.npz"
BOOTSTRAP_SEED = 61207
N_RESAMPLES = 10000


@torch.inference_mode()
def predictions(model, z, controls, device):
    """The final context slot at t predicts the observed frame at t+5."""
    # The shared current frame and all three shared action blocks fix the repeat
    # prediction exactly. Compute it once per pair to avoid any roundoff gap.
    np.testing.assert_array_equal(z[:, 0, 2], z[:, 1, 2])
    encoded_actions = model.action_encoder(preprocess_actions(controls).to(device))
    history = torch.from_numpy(z[:, :, :3].copy()).to(device)
    repeat = history[:, 0, 2:3].expand(-1, 3, -1)
    repeat_prediction = model.predict(repeat, encoded_actions)[:, -1]
    true_predictions = [model.predict(branch, encoded_actions)[:, -1]
                        for branch in history.unbind(dim=1)]
    return torch.stack(true_predictions, dim=1).cpu().numpy(), repeat_prediction.cpu().numpy()


def score_windows(true_prediction, repeat_prediction, future):
    """Keep mean squared differences per latent coordinate for every pair."""
    truth, full, repeat = (np.asarray(x, dtype=np.float64)
                           for x in (future, true_prediction, repeat_prediction))
    target_gap = truth[:, 1] - truth[:, 0]
    predicted_gap = full[:, 1] - full[:, 0]
    gap_error = np.mean((predicted_gap - target_gap)**2, axis=1)
    target_power = np.mean(target_gap**2, axis=1)
    full_mse = np.mean((full - truth)**2, axis=(1, 2))
    repeat_mse = np.mean((repeat[:, None] - truth)**2, axis=(1, 2))
    midpoint = truth.mean(axis=1)
    full_midpoint = np.mean((full.mean(axis=1) - midpoint)**2, axis=1)
    repeat_midpoint = np.mean((repeat - midpoint)**2, axis=1)
    # Average branch MSE = midpoint error + one quarter of pair-gap error.
    np.testing.assert_allclose(full_mse, full_midpoint + gap_error / 4, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(repeat_mse, repeat_midpoint + target_power / 4, rtol=1e-12, atol=1e-15)
    return dict(target_gap_power=target_power, full_gap_error=gap_error,
                predicted_target_cross=np.mean(predicted_gap * target_gap, axis=1),
                full_branch_mse=full_mse, repeat_branch_mse=repeat_mse,
                full_midpoint_mse=full_midpoint, repeat_midpoint_mse=repeat_midpoint)


def episode_bootstrap(ids, windows):
    """Resample whole source episodes; recalculate ratios from summed energies."""
    episodes, group = np.unique(ids, return_inverse=True)
    if len(episodes) < 2:
        raise ValueError("At least two successful source episodes are required for an interval.")
    totals = {name: np.bincount(group, weights=windows[name]) for name in
              ("target_gap_power", "full_gap_error", "predicted_target_cross")}
    draws = np.random.default_rng(BOOTSTRAP_SEED).integers(len(episodes), size=(N_RESAMPLES, len(episodes)))
    def ratios(energy, error, cross):
        if np.any(energy <= 0):
            raise ValueError("Zero total target separation makes the relative score undefined.")
        return 1 - error / energy, cross / energy
    scores = ratios(*(value.sum() for value in totals.values()))
    distributions = ratios(*(value[draws].sum(axis=1) for value in totals.values()))
    return {name: dict(estimate=float(score), episode_bootstrap_95=np.quantile(samples, [.025, .975]).tolist())
            for name, score, samples in zip(("gap_gain", "signed_projection_slope"),
                                             scores, distributions, strict=True)}


def physical_gaps(qpos, qvel):
    """Signed (+ offset branch minus − offset branch) gaps; use the shortest signed angular difference."""
    angle = qpos[:, 1] - qpos[:, 0]
    angle = np.rad2deg(np.arctan2(np.sin(angle), np.cos(angle)))
    speed = qvel[:, 1] - qvel[:, 0]
    fields = {}
    for j, joint in enumerate(("shoulder", "wrist")):
        fields[f"early_{joint}_angle_gap_deg"] = angle[:, 0, j]
        fields[f"early_{joint}_velocity_gap_rad_s"] = speed[:, 0, j]
        fields[f"current_{joint}_velocity_gap_rad_s"] = speed[:, 2, j]
        fields[f"future_{joint}_velocity_gap_rad_s"] = speed[:, 3, j]
        fields[f"current_{joint}_angle_gap_deg"] = angle[:, 2, j]
        fields[f"future_{joint}_angle_gap_deg"] = angle[:, 3, j]
    return fields


def evaluate(data=DATA, device="cpu", weights=None):
    with np.load(data, allow_pickle=False) as source:
        ids, steps, z, controls, qpos, qvel = [source[k] for k in
            ("episode_id", "current_step", "z", "controls", "qpos", "qvel")]
        attempts = list(zip(source["attempt_episode_id"], source["attempt_current_step"], strict=True))
        success = source["attempt_success"].astype(bool)
    keys = list(zip(ids, steps, strict=True))
    if len(set(attempts)) != len(attempts) or len(set(keys)) != len(keys):
        raise ValueError("Each source episode and current step must identify a unique pair.")
    if set(keys) != {key for key, ok in zip(attempts, success, strict=True) if ok}:
        raise ValueError("Scored pairs must exactly cover the successful generation attempts.")
    n = len(ids)
    if z.shape != (n, 2, 4, 192) or controls.shape != (n, 3, 5, 2):
        raise ValueError("Expected two four-frame branches and three shared raw action blocks.")
    if qpos.shape != (n, 2, 4, 2) or qvel.shape != qpos.shape:
        raise ValueError("Expected complete two-joint states for each saved frame.")
    if not all(np.isfinite(x).all() for x in (z, controls, qpos, qvel)):
        raise ValueError("Nonfinite input or physical state.")
    model = load_model(weights).eval().requires_grad_(False).to(device)
    torch.set_float32_matmul_precision("highest")
    full, repeat = predictions(model, z, controls, device)
    if not np.isfinite(full).all() or not np.isfinite(repeat).all():
        raise ValueError("Nonfinite predictor output.")
    windows = score_windows(full, repeat, z[:, :, 3])
    gaps = physical_gaps(qpos, qvel)
    summary = dict(episodes_attempted=len({key[0] for key in attempts}),
                   episodes_scored=int(np.unique(ids).size), pairs_attempted=len(attempts),
                   pairs_scored=n, ignored_failed_attempts=int((~success).sum()),
                   latent_dimension=z.shape[-1], repeat_gap_gain=0.0,
                   bootstrap_seed=BOOTSTRAP_SEED, bootstrap_replicates=N_RESAMPLES,
                   **episode_bootstrap(ids, windows),
                   mean_target_gap_squared=float(windows["target_gap_power"].mean()),
                   shared_prediction_branch_mse_lower_bound=float(windows["target_gap_power"].mean() / 4),
                   mean_branch_mse={name: float(windows[f"{name}_branch_mse"].mean()) for name in ("full", "repeat")},
                   mean_midpoint_mse={name: float(windows[f"{name}_midpoint_mse"].mean()) for name in ("full", "repeat")},
                   physical_pair_gaps={key: dict(mean_signed=float(values.mean()),
                                                 mean_absolute=float(np.abs(values).mean())) for key, values in gaps.items()})
    rows = [dict(episode_id=int(ep), current_step=int(step),
                 **{key: float(column[i]) for key, column in (windows | gaps).items()})
            for i, (ep, step) in enumerate(keys)]
    return summary, rows


def save(summary, rows, output):
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        (stage / "reacher_motion_summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        with (stage / "reacher_motion_windows.csv").open("w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        for path in stage.iterdir():
            path.replace(output / path.name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=DATA)
    cli.add_argument("--weights", type=Path)
    cli.add_argument("--output", type=Path, default=HERE / "results")
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    args = cli.parse_args()
    summary, rows = evaluate(args.data, args.device, args.weights)
    save(summary, rows, args.output)
    print(json.dumps(summary, indent=2))
