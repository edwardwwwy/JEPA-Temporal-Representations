"""Score five future steps of the official Reacher checkpoint on matched paths.

Open-loop uses three initial observations, then recursively feeds back its own
last prediction. Observed-context uses the latest three observed encodings at
every step. Both see the same control sequence. Run from the repository root
with `python -m research.reacher_motion_rollout --output local_inputs/rollout`.
"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from research.reacher_motion_score import BOOTSTRAP_SEED, N_RESAMPLES
from stage1.lewm_inference import load_model, preprocess_actions, preprocess_rgb


HERE = Path(__file__).resolve().parent
DATA = HERE / "data/reacher_motion_paths.npz"


@torch.inference_mode()
def predict_paths(model, z, controls):
    """Return two [pair, branch, five future frames, latent coordinate] arrays."""
    pairs, branches, times, dim = z.shape
    if (branches, times, dim) != (2, 8, 192) or controls.shape != (pairs, 7, 5, 2):
        raise ValueError("Expected two eight-frame paths and seven shared action blocks.")
    np.testing.assert_array_equal(z[:, 0, 2], z[:, 1, 2])
    device = next(model.parameters()).device
    recorded = torch.from_numpy(z).to(device).reshape(pairs * branches, times, dim)
    motors = model.action_encoder(preprocess_actions(controls).to(device))
    motors = motors.repeat_interleave(branches, dim=0)
    rolling = recorded[:, :3]
    open_path, observed_path = [], []
    for k in range(times - 3):
        action_window = motors[:, k:k + 3]
        estimate = model.predict(rolling, action_window)[:, -1]
        # For target k+3, the observed window ends at k+2.
        one_step = model.predict(recorded[:, k:k + 3], action_window)[:, -1]
        open_path.append(estimate)
        observed_path.append(one_step)
        rolling = torch.cat([rolling[:, 1:], estimate[:, None]], dim=1)
    def to_paths(outputs):
        return torch.stack(outputs, dim=1).reshape(pairs, branches, times - 3, dim).cpu().numpy()
    return to_paths(open_path), to_paths(observed_path)


@torch.inference_mode()
def official_check(model, rgb, controls, open_path):
    """Run the pinned wheel's public LeWM.rollout on both branches of the first pair."""
    device = next(model.parameters()).device
    # One candidate per branch. Wheel 0.1.1 takes all seven action blocks in order.
    info = {"pixels": preprocess_rgb(rgb[:, :3]).unsqueeze(1).to(device)}
    actions = preprocess_actions(controls[None]).expand(2, -1, -1).unsqueeze(1).to(device)
    official = model.rollout(info, actions, history_size=3)["predicted_emb"][:, 0, 3:]
    official = official.cpu().numpy()
    np.testing.assert_allclose(open_path, official, rtol=1e-4, atol=3e-5)
    return float(np.max(np.abs(open_path - official)))


def summarize_paths(truth, open_path, observed_path, episode_ids):
    """Compare the + minus − latent displacements at each horizon, in all 192 dimensions."""
    if open_path.shape != truth.shape or observed_path.shape != truth.shape:
        raise ValueError("Targets and predictions must have identical shapes.")
    truth = np.asarray(truth, dtype=np.float64)
    delta = truth[:, 1] - truth[:, 0]
    target_power = np.mean(delta**2, axis=-1)    # pair × horizon
    ids, groups = np.unique(episode_ids, return_inverse=True)
    if len(ids) < 2 or len(episode_ids) != len(delta):
        raise ValueError("Need at least two identified source episodes.")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(len(ids), size=(N_RESAMPLES, len(ids)))

    def resampled_totals(per_pair):
        per_episode = np.zeros((len(ids), per_pair.shape[1]))
        np.add.at(per_episode, groups, per_pair)
        return per_episode[draws].sum(axis=1)

    target_total = target_power.sum(axis=0)
    bootstrap_target = resampled_totals(target_power)
    if np.any(bootstrap_target <= 0) or np.any(target_total <= 0):
        raise ValueError("The target separation must be nonzero to define G.")
    curves, bootstrap_g = {}, {}
    for name, forecast in [("open_loop", open_path), ("observed_context", observed_path)]:
        forecast = np.asarray(forecast, dtype=np.float64)
        pred_gap = forecast[:, 1] - forecast[:, 0]
        error_power = np.mean((pred_gap - delta)**2, axis=-1)
        gap_g = 1 - error_power.sum(axis=0) / target_total
        bootstrap_g[name] = 1 - resampled_totals(error_power) / bootstrap_target
        intervals = np.quantile(bootstrap_g[name], [.025, .975], axis=0).T
        target_rms = np.sqrt(target_power.mean(axis=0))
        pred_rms = np.sqrt(np.mean(pred_gap**2, axis=(0, 2)))
        cross = np.mean(delta * pred_gap, axis=(0, 2))
        branch_mse = np.mean((forecast - truth)**2, axis=(0, 1, 3))
        midpoint_mse = np.mean((forecast.mean(axis=1) - truth.mean(axis=1))**2, axis=(0, 2))
        np.testing.assert_allclose(branch_mse, midpoint_mse + error_power.mean(axis=0) / 4)
        curves[name] = []
        for h in range(len(target_total)):
            cosine = float(cross[h] / (target_rms[h] * pred_rms[h])) if pred_rms[h] else None
            curves[name].append(dict(horizon=h + 1, seconds=(h + 1) / 5, gap_gain=float(gap_g[h]),
                                     episode_bootstrap_95=intervals[h].tolist(),
                                     target_gap_rms=float(target_rms[h]), predicted_gap_rms=float(pred_rms[h]),
                                     norm_ratio=float(pred_rms[h] / target_rms[h]), cosine=cosine,
                                     branch_mse=float(branch_mse[h]), midpoint_mse=float(midpoint_mse[h])))
    endpoint_difference = curves["open_loop"][-1]["gap_gain"] - curves["observed_context"][-1]["gap_gain"]
    paired = bootstrap_g["open_loop"][:, -1] - bootstrap_g["observed_context"][:, -1]
    return dict(pairs=len(episode_ids), episodes=len(ids), bootstrap_seed=BOOTSTRAP_SEED,
                bootstrap_resamples=N_RESAMPLES, curves=curves,
                endpoint_open_minus_observed=dict(estimate=endpoint_difference,
                                                  episode_bootstrap_95=np.quantile(paired, [.025, .975]).tolist()))


def physical_paths(qpos, qvel, fingertip_xy, z):
    """Summarize physical separation and changes in the direction of the encoded gap."""
    # For hinge angles, use the shortest signed difference on the circle.
    difference = qpos[:, 1] - qpos[:, 0]
    angle = np.rad2deg(np.arctan2(np.sin(difference), np.cos(difference)))
    speed = qvel[:, 1] - qvel[:, 0]
    fingertip_mm = 1000 * np.linalg.norm(fingertip_xy[:, 1] - fingertip_xy[:, 0], axis=-1)
    z = np.asarray(z, dtype=np.float64)
    latent = z[:, 1] - z[:, 0]

    def cosine_to_first_future(vectors, t):
        start, current = vectors[:, 3], vectors[:, t]
        norm = np.linalg.norm(start) * np.linalg.norm(current)
        if norm == 0:
            return None
        return float(np.clip(np.sum(start * current) / norm, -1, 1))

    return [dict(seconds=(t - 2) / 5,
                 shoulder_wrist_abs_angle_gap_deg=np.mean(np.abs(angle[:, t]), axis=0).tolist(),
                 shoulder_wrist_abs_velocity_gap_rad_s=np.mean(np.abs(speed[:, t]), axis=0).tolist(),
                 mean_fingertip_gap_mm=float(fingertip_mm[:, t].mean()),
                 true_latent_gap_rms=float(np.sqrt(np.mean(latent[:, t]**2))),
                 angle_gap_cosine_to_first_future=cosine_to_first_future(angle, t),
                 latent_gap_cosine_to_first_future=cosine_to_first_future(latent, t))
            for t in range(z.shape[2])]


def evaluate(data=DATA):
    with np.load(data, allow_pickle=False) as archive:
        z, controls, ids, film = (archive[k] for k in ("z", "controls", "episode_id", "example_rgb"))
        physical = physical_paths(archive["qpos"], archive["qvel"], archive["fingertip_xy"], z)
    model = load_model().requires_grad_(False)
    open_path, observed_path = predict_paths(model, z, controls)
    np.testing.assert_allclose(open_path[:, :, 0], observed_path[:, :, 0], rtol=0, atol=0)
    summary = summarize_paths(z[:, :, 3:], open_path, observed_path, ids)
    summary["physical"] = physical
    summary["first_pair_official_rollout_max_abs"] = official_check(model, film, controls[0], open_path[0])
    return summary


def save(summary, output):
    output.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output) as tmp:
        p = Path(tmp) / "reacher_motion_rollout.json"
        p.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        p.replace(output / p.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=DATA)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    report = evaluate(args.data)
    save(report, args.output)
    print(json.dumps(report, indent=2, allow_nan=False))
