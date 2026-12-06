"""Score the same two action branches in LeWM's latent space and in world units.

Usage: python -m branches.evaluate {reacher,tworoom,reacher_close}
"""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from baseline.prediction import write_csv


HERE = Path(__file__).resolve().parent
MEASURES = ("total", "center", "contrast", "regret")


@torch.inference_mode()
def predict_branches(model, context_z, raw_actions, action_mean, action_std, condition):
    """Return [window, branch, coordinate] forecasts using identical recorded actions."""
    n = len(context_z)
    if model.training or context_z.shape != (n, 3, 192) or raw_actions.shape != (n, 2, 3, 5, 2):
        raise ValueError("Expected an eval-mode model, three frames and two standard action branches.")
    if condition not in ("real", "repeated", "single"):
        raise ValueError(f"Unknown visual context: {condition}")
    np.testing.assert_array_equal(raw_actions[:, 0, :2], raw_actions[:, 1, :2])
    mean, std = np.asarray(action_mean, dtype=float), np.asarray(action_std, dtype=float)
    if mean.shape != (2,) or std.shape != (2,) or np.any(std <= 0):
        raise ValueError("Expected per-motor training means and positive standard deviations.")
    commands = ((raw_actions - mean) / std).astype(np.float32).reshape(n, 2, 3, 10)
    z = torch.from_numpy(np.asarray(context_z, dtype=np.float32))
    if condition == "repeated":
        z = z[:, -1:].expand_as(z)
    if condition == "single":
        z, commands = z[:, -1:], commands[:, :, -1:]
    predictions = []
    for start in range(0, n, 32):
        batch = z[start:start + 32].repeat_interleave(2, dim=0)
        controls = torch.from_numpy(commands[start:start + 32]).reshape(len(batch), z.shape[1], 10)
        output = model.predict(batch, model.action_encoder(controls))[:, -1]
        predictions.append(output.reshape(-1, 2, 192).numpy())
    return np.concatenate(predictions)


def score_branches(pred, target_z, future_xy):
    """MSE decomposition plus physical cost of selecting a branch for each goal."""
    pred, target = np.asarray(pred, dtype=float), np.asarray(target_z, dtype=float)
    xy = np.asarray(future_xy, dtype=float)
    if pred.shape != target.shape or pred.ndim != 3 or pred.shape[1] != 2 or xy.shape != (*pred.shape[:2], 2):
        raise ValueError("Each window needs two predictions, two encoded goals and two physical endpoints.")
    if not all(np.isfinite(x).all() for x in (pred, target, xy)):
        raise ValueError("Nonfinite prediction or target.")
    residual = pred - target
    total = (residual ** 2).mean(axis=(1, 2))
    center = (residual.mean(axis=1) ** 2).mean(axis=1)
    contrast = (((residual[:, 0] - residual[:, 1]) / 2) ** 2).mean(axis=1)
    np.testing.assert_allclose(total, center + contrast, atol=1e-13, rtol=1e-12)

    # Columns refer to goals A and B. For each goal, compare its two possible actions.
    cost_correct = (residual ** 2).mean(axis=-1)
    cost_swapped = ((pred[:, ::-1] - target) ** 2).mean(axis=-1)
    wrong = (cost_correct > cost_swapped) + 0.5 * (cost_correct == cost_swapped)
    separation = np.linalg.norm(xy[:, 0] - xy[:, 1], axis=-1)
    goal_costs = wrong * separation[:, None]
    return dict(total=total, center=center, contrast=contrast, regret=goal_costs.mean(axis=1),
                regret_a=goal_costs[:, 0], regret_b=goal_costs[:, 1],
                wrong_a=wrong[:, 0], wrong_b=wrong[:, 1])


def collect(world, batch):
    """Return one metric array per condition and measurement, plus common references."""
    if world in ("reacher", "reacher_close"):
        from stage1.lewm_inference import load_model
    elif world == "tworoom":
        from branches.tworoom import load_model
    else:
        raise ValueError(f"Unknown environment {world}.")
    model = load_model().requires_grad_(False).eval()
    target, xy = batch["future_z"], batch["future_xy"]
    conditions = ("real", "repeated", "single") if world == "tworoom" else ("real", "repeated")
    separation = np.linalg.norm(np.asarray(xy[:, 0], float) - xy[:, 1], axis=1)
    opposite = np.asarray(target[:, 0], float) - target[:, 1]
    goal_cross_mse = (opposite ** 2).mean(axis=1)
    columns = dict(separation=separation, blind_regret=separation / 2,
                   goal_cross_mse=goal_cross_mse, target_contrast_energy=goal_cross_mse / 4,
                   oracle_regret=score_branches(target, target, xy)["regret"])
    for condition in conditions:
        pred = predict_branches(model, batch["context_z"], batch["raw_actions"],
                                batch["action_mean"], batch["action_std"], condition)
        for name, values in score_branches(pred, target, xy).items():
            columns[f"{condition}_{name}"] = values
    for name in MEASURES:
        columns[f"delta_{name}"] = columns[f"repeated_{name}"] - columns[f"real_{name}"]
    return columns


def evaluate(world, output=HERE / "results"):
    with np.load(HERE / "data" / f"{world}.npz", allow_pickle=False) as batch:
        ids = batch["episode_id"]
        steps, donors = batch["current_step"], batch["donor_id"]
        if not (ids.ndim == 1 and ids.shape == steps.shape == donors.shape and len(set(zip(ids, steps))) == len(ids)):
            raise ValueError("Expected one record per distinct (episode, current step).")
        columns = collect(world, batch)

    windows = [dict(episode_id=int(ep), current_step=int(step), donor_id=int(donor),
                    **{key: float(arr[i]) for key, arr in columns.items()})
               for i, (ep, step, donor) in enumerate(zip(ids, steps, donors, strict=True))]
    episodes = []
    for ep in np.unique(ids):
        mask = ids == ep
        episodes.append(dict(episode_id=int(ep), n_windows=int(mask.sum()),
                             **{key: float(values[mask].mean()) for key, values in columns.items()}))
    # Pair the conditions within each episode before resampling entire episodes.
    draws = np.random.default_rng(20261206).integers(len(episodes), size=(10000, len(episodes)))
    effects = {}
    for name in MEASURES:
        delta = np.array([row[f"delta_{name}"] for row in episodes])
        effects[name] = dict(mean=float(delta.mean()), real_lower_episodes=int((delta > 0).sum()),
                             repeated_lower_episodes=int((delta < 0).sum()), tied_episodes=int((delta == 0).sum()),
                             paired_episode_bootstrap_95=np.quantile(delta[draws].mean(axis=1), [.025, .975]).tolist())
    choices = {}
    for condition in ("real", "repeated", "single") if world == "tworoom" else ("real", "repeated"):
        decisions = np.concatenate([columns[f"{condition}_wrong_a"], columns[f"{condition}_wrong_b"]])
        choices[condition] = dict(correct=int((decisions == 0).sum()), wrong=int((decisions == 1).sum()),
                                  tied=int((decisions == .5).sum()))
    summary = dict(world=world, physical_unit="px" if world == "tworoom" else "m",
                   n_episodes=len(episodes), n_windows=len(windows),
                   action_choices=choices,
                   episode_means={key: float(np.mean([row[key] for row in episodes])) for key in columns},
                   repeated_minus_real=effects)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as staging:
        stage = Path(staging)
        write_csv(stage / f"{world}_windows.csv", windows)
        write_csv(stage / f"{world}_episodes.csv", episodes)
        (stage / f"{world}_summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n",
                                                      encoding="utf-8")
        for path in stage.iterdir():
            path.replace(output / path.name)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("world", choices=("reacher", "tworoom", "reacher_close"))
    cli.add_argument("--output", type=Path, default=HERE / "results")
    args = cli.parse_args()
    print(json.dumps(evaluate(args.world, args.output), indent=2))
