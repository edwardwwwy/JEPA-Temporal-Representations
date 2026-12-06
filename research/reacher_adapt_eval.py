"""Read out and compare matched LeWM last-block updates on fresh Reacher trajectories."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .reacher_capacity import ridge_predictions, window_features
from .reacher_native import joint_error


HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data"
WEIGHTS = HERE / "results/reacher_adapt_weights.npz"
SEEDS = (17, 31, 47)
MEASURES = ("angle_mae_deg", "shoulder_mae_deg", "wrist_mae_deg", "next_z_k1", "next_z_k3")


def evaluation_data(directory):
    """Fitting/selection from the original sets; test exclusively 169..200."""
    directory = Path(directory)
    with (np.load(directory/"reacher_transfer.npz", allow_pickle=False) as original,
          np.load(directory/"reacher_last_block.npz", allow_pickle=False) as states,
          np.load(directory/"reacher_confirmation.npz", allow_pickle=False) as fresh):
        steps = np.arange(0, 201, 5)
        for file in (original, states, fresh):
            np.testing.assert_array_equal(file["frame_step"], steps)
        np.testing.assert_array_equal(original["episode_id"], np.arange(41, 169))
        np.testing.assert_array_equal(states["episode_id"], original["episode_id"])
        np.testing.assert_array_equal(fresh["episode_id"], np.arange(169, 201))
        keep = original["episode_id"] <= 136
        data = {name: np.concatenate([original[name][keep], fresh[name]])
                for name in ("episode_id", "z", "action", "qpos")}
        data["residual"] = np.concatenate([states["residual"][keep], fresh["residual"]])
    ids = data["episode_id"]
    masks = ids <= 104, (ids >= 105) & (ids <= 136), ids >= 169
    if tuple(mask.sum() for mask in masks) != (64,32,32):
        raise ValueError("Expected 64/32/32 entire fitting/validation/confirmation trajectories.")
    return data, masks


def readouts(code, data, masks):
    """All single-frame angle labels and both probe horizons use the same trajectory split."""
    train, _, test = masks
    angle = data["qpos"].astype(float)
    physical = np.stack((np.cos(angle), np.sin(angle)), axis=-1).reshape(*angle.shape[:2], 4)
    xy, alpha, _ = ridge_predictions(code, physical, np.ones(4), masks)
    xy = xy.reshape(*xy.shape[:2], 2, 2)
    if np.any(np.all(xy == 0, axis=-1)):
        raise ValueError("Undefined decoded angle.")
    predicted_angle = np.arctan2(xy[...,1], xy[...,0])
    per_joint = joint_error(predicted_angle, angle[test])
    errors = dict(angle_mae_deg=per_joint.mean(axis=1), shoulder_mae_deg=per_joint[:,0],
                  wrist_mae_deg=per_joint[:,1])
    diagnostics = dict(angle_penalty=alpha)
    future_z = data["z"][:, 3:].astype(float)
    for k in (1, 3):
        x = window_features(code, data["action"], code.shape[-1], k)
        prediction, penalty, _ = ridge_predictions(x, future_z, np.ones(192), masks)
        errors[f"next_z_k{k}"] = ((prediction-future_z[test])**2).mean(axis=(1,2))
        diagnostics[f"k{k}_penalty"] = penalty
    flat = code[train].reshape(-1, code.shape[-1])
    sd = flat.std(axis=0)
    eig = np.linalg.eigvalsh(np.cov(flat, rowvar=False))
    diagnostics.update(sd_min=float(sd.min()), sd_max=float(sd.max()),
                       effective_rank=float(eig.sum()**2 / (eig @ eig)) if np.any(eig) else 0.)
    return errors, diagnostics, sd


def comparisons(episodes):
    """Difference H3−H1, plus changes from the common starting encoder.

    Training replicates use matched seeds. The interval for their mean resamples
    trajectories after averaging the three seed differences for each trajectory.
    """
    indexed = {(r["history"], r["seed"], r["episode_id"]): r for r in episodes}
    test_ids = np.arange(169, 201)
    draws = np.random.default_rng(91247).integers(len(test_ids), size=(5000,len(test_ids)))
    rows = []
    for contrast, h, ref in (("H3-H1",3,1), ("H1-initial",1,0), ("H3-initial",3,0)):
        metrics = (*MEASURES, "own_mse") if ref else MEASURES[:3]
        for metric in metrics:
            paired = []
            for seed in SEEDS:
                ref_seed = seed if ref else 0
                diffs = np.array([indexed[h,seed,e][metric] - indexed[ref,ref_seed,e][metric]
                                  for e in test_ids])
                paired.append(diffs)
            for seed, diffs in zip((*SEEDS,"mean"), [*paired,np.mean(paired,axis=0)], strict=True):
                lo, hi = np.quantile(diffs[draws].mean(axis=1), [.025,.975])
                rows.append(dict(contrast=contrast, metric=metric, seed=seed, difference=float(diffs.mean()),
                                 lower=float(lo), upper=float(hi), negative_episodes=int((diffs<0).sum())))
    return rows


def evaluate(weights_path=WEIGHTS, data_dir=DATA_DIR, device="cpu"):
    from .reacher_adapt import load_tail, encode_array, predict_array

    data, masks = evaluation_data(data_dir)
    test_ids = data["episode_id"][masks[2]]
    conditions = [(0,0)] + [(h,seed) for seed in SEEDS for h in (1,3)]
    summary, episodes = [], []
    with np.load(weights_path, allow_pickle=False) as archive:
        for h, seed in conditions:
            model, basis, center = load_tail(archive, h, seed, device=device)
            encoded = encode_array(model, data["residual"], basis, center)
            if encoded.shape != (128,41,16) or not np.isfinite(encoded).all():
                raise ValueError("Expected one finite 16D code per frame.")
            errors, diagnostics, sd = readouts(encoded.astype(float), data, masks)
            # After the specified matched-history comparison, cross the test histories
            # within each fixed encoder to separate a changed evaluation window.
            for k in (1, 3):
                past = encoded[masks[2]]
                prediction = predict_array(model, past, data["action"][masks[2]], k, basis, center)
                observed = past[:,3:]
                if prediction.shape != observed.shape or not np.isfinite(prediction).all():
                    raise ValueError("Unexpected native prediction.")
                own = (((prediction.astype(float)-observed)/sd)**2).mean(axis=(1,2)) if np.all(sd>0) else np.full(len(past),np.nan)
                errors[f"own_h{k}"] = own
            if h:
                errors["own_mse"] = errors[f"own_h{h}"]
            fields = dict(history=h, seed=seed)
            summary.append(dict(**fields, **diagnostics, **{k:float(v.mean()) for k,v in errors.items()}))
            for i, ep in enumerate(test_ids):
                episodes.append(dict(**fields, episode_id=int(ep), **{k:float(v[i]) for k,v in errors.items()}))
    return dict(summary=summary, episodes=episodes, comparisons=comparisons(episodes))


def save(scores, directory):
    directory = Path(directory)
    directory.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=directory) as tmp:
        for table, rows in scores.items():
            keys = list(dict.fromkeys(key for row in rows for key in row))
            with (Path(tmp)/f"reacher_adapt_{table}.csv").open("w", newline="",encoding="utf8") as file:
                writer = csv.DictWriter(file, fieldnames=keys)
                writer.writeheader()
                writer.writerows(rows)
        for file in Path(tmp).iterdir():
            file.replace(directory/file.name)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--weights", type=Path, default=WEIGHTS)
    cli.add_argument("--data-dir", type=Path, default=DATA_DIR)
    cli.add_argument("--output", type=Path, default=HERE/"results")
    cli.add_argument("--device", choices=("cpu","cuda"), default="cpu")
    args = cli.parse_args()
    scores = evaluate(args.weights, args.data_dir, args.device)
    save(scores,args.output)
    for r in scores["comparisons"]:
        if r["seed"] == "mean":
            print(r["contrast"], r["metric"], f"{r['difference']:.5f} [{r['lower']:.5f}, {r['upper']:.5f}]")
