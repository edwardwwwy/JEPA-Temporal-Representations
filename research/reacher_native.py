"""Intervene on the frozen LeWM Reacher predictor's three visual inputs.

The complete target and the three action blocks are identical in every condition.
PCA truncation and repeated frames are test-time interventions. All three native
slots remain active, including their learned positional embeddings.
"""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from stage1.lewm_inference import load_model, preprocess_actions
from .reacher_capacity import pca, split_masks


HERE = Path(__file__).resolve().parent
DATA = HERE / "data/reacher_transfer.npz"
WIDTHS = (16, 48, 192)
ALPHAS = (1., .1, .01, .001, .0001)
MEASURES = ("latent_mse", "angle_mae_deg")


def fit_angle_probe(fit_z, fit_angles, val_z, val_angles):
    """Select a single ridge decoder using real frames, then freeze it for all predictions."""
    train = fit_z.reshape(-1, 192).astype(float)
    mean, sd = train.mean(0), train.std(0)
    if np.any(sd == 0):
        raise ValueError("The full training code contains a constant coordinate.")
    x = (train - mean) / sd
    y = np.stack((np.cos(fit_angles), np.sin(fit_angles)), axis=-1).reshape(-1, 4)
    y_val = np.stack((np.cos(val_angles), np.sin(val_angles)), axis=-1).reshape(-1, 4)
    bias = y.mean(0)
    gram = x.T @ x / len(x)
    cross = x.T @ (y-bias) / len(x)
    x_val = (val_z.reshape(-1, 192).astype(float) - mean) / sd
    val_losses, candidates = [], []
    for alpha in ALPHAS:
        coef = np.linalg.solve(gram + alpha*np.eye(192), cross)
        candidates.append(coef)
        val_losses.append(float(np.mean((x_val @ coef + bias - y_val)**2)))
    choice = int(np.argmin(val_losses))  # candidates descend, so ties prefer larger alpha
    coefficient = candidates[choice]
    def decode(z):
        xy = (((z.astype(float)-mean)/sd) @ coefficient + bias).reshape(*z.shape[:-1], 2, 2)
        if np.any(np.all(xy == 0, axis=-1)):
            raise ValueError("Predicted zero-length angle vector.")
        return np.arctan2(xy[..., 1], xy[..., 0])
    return decode, ALPHAS[choice], dict(zip(ALPHAS, val_losses))


def joint_error(prediction, target):
    """Absolute wrapped error in degrees, per episode and hinge."""
    gap = prediction - target
    return np.rad2deg(np.abs(np.arctan2(np.sin(gap), np.cos(gap)))).mean(axis=1)


def reconstruct_inputs(z, mean, axes, width):
    if width == 192:
        return z
    basis = axes[:, :width]
    return (((z-mean) @ basis) @ basis.T + mean).astype("float32")


@torch.inference_mode()
def predict_windows(model, z, raw_action, device, repeated):
    # Target is index 3+i. The three controls start at i, i+1 and i+2.
    visual = torch.from_numpy(z)
    controls = preprocess_actions(raw_action)
    context = torch.stack([visual[:, shift:shift+38] for shift in range(3)], dim=2)
    actions = torch.stack([controls[:, shift:shift+38] for shift in range(3)], dim=2)
    context = context.reshape(-1, 3, 192)
    actions = actions.reshape(-1, 3, 10)
    if repeated:
        context = context[:, -1:].expand_as(context)
    outputs = []
    for x, a in zip(context.split(64), actions.split(64), strict=True):
        encoded_action = model.action_encoder(a.to(device))
        prediction = model.predict(x.to(device), encoded_action)
        outputs.append(prediction[:, -1].cpu().numpy())
    return np.concatenate(outputs).reshape(len(z), 38, 192)


@torch.inference_mode()
def single_window_check(model, z, raw_action, device, repeated, prediction):
    """Recreate two individual native predictions from slices of the original trajectories."""
    discrepancies = []
    for episode, start in ((0, 0), (len(z)-1, 37)):
        observed = z[episode, start:start+3]
        if repeated:
            observed = np.repeat(observed[-1:], 3, axis=0)
        motor = preprocess_actions(raw_action[episode, start:start+3][None]).to(device)
        single = model.predict(torch.from_numpy(observed[None]).to(device), model.action_encoder(motor))
        reference = prediction[episode, start]
        actual = single[0, -1].cpu().numpy()
        np.testing.assert_allclose(actual, reference, rtol=1e-4, atol=6e-5)
        discrepancies.append(float(np.max(np.abs(actual-reference))))
    return max(discrepancies)


def summarize(rows, resamples):
    groups = {(d, h): [row for row in rows if row["dimension"] == d and row["history"] == h]
              for d in WIDTHS for h in ("true3", "repeat")}
    scores = []
    for (d, h), group in groups.items():
        scores.append(dict(dimension=d, history=h, **{
            measure: float(np.mean([r[measure] for r in group])) for measure in MEASURES
        }))
    # Signed differences retain their explicit order in the output.
    pairs = [((d, "repeat"), (d, "true3")) for d in WIDTHS]
    pairs += [((16, "true3"), (48, "repeat")), ((16, "repeat"), (48, "repeat"))]
    contrasts = []
    for first, second in pairs:
        group_a, group_b = groups[first], groups[second]
        assert [r["episode_id"] for r in group_a] == [r["episode_id"] for r in group_b]
        for measure in MEASURES:
            delta = np.array([a[measure] - b[measure] for a,b in zip(group_a,group_b,strict=True)])
            low, high = np.quantile(delta[resamples].mean(axis=1), (.025,.975))
            contrasts.append(dict(first=f"{first[0]}_{first[1]}", second=f"{second[0]}_{second[1]}",
                                  measure=measure, difference=float(delta.mean()),
                                  ci_low=float(low), ci_high=float(high), negative=int((delta<0).sum())))
    return scores, contrasts


def evaluate(data=DATA, device="cpu"):
    with np.load(data, allow_pickle=False) as file:
        ids, z, action, angles = [file[name] for name in ("episode_id","z","action","qpos")]
        np.testing.assert_array_equal(file["frame_step"], np.arange(0,201,5))
    np.testing.assert_array_equal(ids, np.arange(41,169))
    if z.shape != (128,41,192) or action.shape != (128,40,5,2) or angles.shape != (128,41,2):
        raise ValueError("Require full matched official Reacher trajectories for all 128 IDs.")
    if not all(np.isfinite(x).all() for x in (z, action, angles)):
        raise ValueError("Expected finite actions, joint angles and visual features.")
    fit, val, test = split_masks(ids)
    mean, axes, fractions = pca(z[fit])
    decode, alpha, val_mse = fit_angle_probe(z[fit], angles[fit], z[val], angles[val])
    test_ids, frames, controls, truth = ids[test], z[test], action[test], angles[test, 3:]
    observed_errors = joint_error(decode(frames[:, 3:]), truth)
    hold_errors = joint_error(angles[test, 2:-1], truth)
    model = load_model().eval().requires_grad_(False).to(device)
    rows, checks = [], {}
    for d in WIDTHS:
        reconstructed = reconstruct_inputs(frames, mean, axes, d)
        for h in ("true3", "repeat"):
            estimate = predict_windows(model, reconstructed, controls, device, h == "repeat")
            if d == 192:
                checks[h] = single_window_check(model, frames, controls, device, h == "repeat", estimate)
            mse = np.mean((estimate.astype(float)-frames[:, 3:])**2, axis=(1,2))
            degrees = joint_error(decode(estimate), truth)
            for j, episode in enumerate(test_ids):
                rows.append(dict(episode_id=int(episode), dimension=d, history=h,
                                 latent_mse=float(mse[j]), angle_mae_deg=float(degrees[j].mean()),
                                 shoulder_mae_deg=float(degrees[j,0]), wrist_mae_deg=float(degrees[j,1]),
                                 observed_angle_mae_deg=float(observed_errors[j].mean()),
                                 oracle_hold_angle_mae_deg=float(hold_errors[j].mean())))
    resamples = np.random.default_rng(91246).integers(len(test_ids), size=(5000,len(test_ids)))
    scores, contrasts = summarize(rows, resamples)
    summary = dict(test_episodes=len(test_ids), windows_per_episode=38, ridge_alpha=alpha,
                   validation_losses=val_mse, two_single_window_max_abs_errors=checks,
                   retained_pca_variance={d:float(fractions[:d].sum()) for d in WIDTHS},
                   decoded_observed_future_mae_deg=float(observed_errors.mean()),
                   oracle_hold_current_angle_mae_deg=float(hold_errors.mean()), scores=scores)
    return dict(rows=rows, contrasts=contrasts, summary=summary)


def save(result, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as temp:
        stage = Path(temp)
        for name, records in (("native_episodes", result["rows"]), ("native_contrasts", result["contrasts"])):
            with (stage/f"reacher_{name}.csv").open("w", encoding="utf8",newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
        (stage/"reacher_native_summary.json").write_text(
            json.dumps(result["summary"], indent=2, allow_nan=False)+"\n", encoding="utf8")
        for file in stage.iterdir():
            file.replace(output / file.name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", type=Path, default=DATA)
    cli.add_argument("--output", type=Path, default=HERE/"results")
    cli.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    args = cli.parse_args()
    result = evaluate(args.data, args.device)
    save(result, args.output)
    print(json.dumps(result["summary"], indent=2))
