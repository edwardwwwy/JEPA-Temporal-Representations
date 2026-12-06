"""Train small joint-embedding predictors and probe their frozen single-frame encoders.

From the repository root, run python -m capacity.visual to train on GPU or CPU.
Use python -m capacity.visual --probe-only to rescore the published encodings on CPU.
"""
import argparse
import csv
from copy import deepcopy
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

from dynamics.direction import fit_ridge


HERE = Path(__file__).resolve().parent
SEEDS = (11, 23, 37)
DIMENSIONS = (2, 8)
HISTORIES = (1, 3)
STEPS, BATCH_SIZE = 600, 64


class VisualJEPA(nn.Module):
    """The encoder sees just one image. Only the predictor sees time and controls."""

    def __init__(self, dimension):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 12, 5, stride=4, padding=2), nn.SiLU(),
            nn.Conv2d(12, 24, 3, stride=2, padding=1), nn.SiLU(),
            nn.Conv2d(24, 32, 3, stride=2, padding=1), nn.SiLU(),
            nn.Flatten(), nn.Linear(32 * 4 * 4, dimension),
        )
        self.predictor = nn.Sequential(
            nn.Linear(3 * dimension + 30, 64), nn.SiLU(), nn.Linear(64, dimension),
        )

    def predict(self, z, commands, history):
        observed = z[:, :3]
        if history == 1:
            observed = torch.cat((torch.zeros_like(observed[:, :2]), observed[:, 2:]), dim=1)
        elif history != 3:
            raise ValueError("Expected one or three visual observations.")
        return self.predictor(torch.cat((observed.flatten(1), commands.flatten(1)), dim=1))


def loss_terms(z, prediction):
    """Each batch has four independently encoded images per window; target gradients flow."""
    match = (prediction - z[:, 3]).square().mean()
    frames = z.flatten(0, 1)
    centered = frames - frames.mean(0)
    covariance = centered.T @ centered / len(frames)
    deviation = torch.sqrt(covariance.diagonal() + 1e-4)
    spread = (1 - deviation).relu().mean()
    correlation = covariance / (deviation[:, None] * deviation[None, :])
    off_diagonal = ~torch.eye(z.shape[-1], device=z.device, dtype=torch.bool)
    redundancy = correlation[off_diagonal].square().mean()
    return match, spread, redundancy


def batch_schedule(seed):
    """Each index identifies one of 24 training episodes and one of 38 windows."""
    return np.random.default_rng(10000 + seed).integers(24 * 38, size=(STEPS, BATCH_SIZE))


def image_tensor(rgb, device):
    return torch.as_tensor(rgb, device=device).permute(0, 1, 4, 2, 3).float().div_(255)


@torch.inference_mode()
def encode_frames(encoder, images):
    """Run each distinct frame through the frozen encoder once."""
    flat = images.flatten(0, 1)
    outputs = [encoder(chunk).cpu().numpy() for chunk in flat.split(128)]
    return np.concatenate(outputs).reshape(*images.shape[:2], -1)


def train_condition(rgb, actions, dimension, history, seed, device):
    """Only training trajectories enter optimization. Return initial and final encoders."""
    if rgb.shape != (24, 41, 64, 64, 3) or actions.shape != (24, 40, 5, 2):
        raise ValueError("Expected 24 training trajectories with 41 frames and 40 action blocks.")
    torch.manual_seed(seed)
    model = VisualJEPA(dimension)
    initial = deepcopy(model.encoder)
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=.001, weight_decay=.0001)
    images = image_tensor(rgb, device)
    # The two motor channels are standardized using only the 24 training records.
    mean, scale = actions.mean(axis=(0, 1, 2)), actions.std(axis=(0, 1, 2))
    controls = torch.as_tensor((actions - mean) / scale, device=device, dtype=torch.float32)
    image_offsets = torch.arange(4, device=device)
    schedule = batch_schedule(seed)
    schedule_gpu = torch.as_tensor(schedule, device=device)
    for indices in schedule_gpu.unbind():
        episode, start = indices // 38, indices % 38
        times = start[:, None] + image_offsets
        batch_rgb = images[episode[:, None], times]
        commands = controls[episode[:, None], times[:, :3]]
        z = model.encoder(batch_rgb.flatten(0, 1)).reshape(BATCH_SIZE, 4, dimension)
        predicted = model.predict(z, commands, history)
        match, spread, redundancy = loss_terms(z, predicted)
        loss = match + spread + .1 * redundancy
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    if not torch.isfinite(loss).item():
        raise ValueError("Nonfinite final training loss.")
    return initial.eval().to(device), model.encoder.eval(), hashlib.sha256(schedule.tobytes()).hexdigest()


def probe_angles(z, qpos, episode_id):
    """Read the shoulder and wrist angles on unseen episodes. Returns per-frame errors (deg)."""
    if z.shape[:2] != qpos.shape[:2] or qpos.shape != (32, 41, 2):
        raise ValueError("Require simultaneous shoulder and wrist angles for every unique frame.")
    np.testing.assert_array_equal(episode_id, np.arange(9, 41))
    train = episode_id <= 32
    targets = np.stack((np.cos(qpos[train]), np.sin(qpos[train])), axis=-1)
    probe = fit_ridge(z[train].reshape(-1, z.shape[-1]), targets.reshape(-1, 4), penalty=.1)
    xy = probe(z[~train]).reshape(8, 41, 2, 2)
    if np.any(np.all(xy == 0, axis=-1)):
        raise ValueError("The angle is undefined for an exactly zero readout vector.")
    angle = np.arctan2(xy[..., 1], xy[..., 0])
    delta = angle - qpos[~train]
    return np.abs(np.rad2deg(np.arctan2(np.sin(delta), np.cos(delta))))


def summaries(features):
    """Ground-truth labels are opened here, after images have been encoded."""
    with np.load(HERE.parent / "dynamics/data/joints.npz", allow_pickle=False) as joints:
        for key in ("episode_id", "frame_step"):
            np.testing.assert_array_equal(features[key], joints[key])
        angles = joints["qpos"]
    episode_id = features["episode_id"]
    rows, episodes = [], []
    for d in DIMENSIONS:
        for seed in SEEDS:
            initial = features[f"initial_d{d}_s{seed}"]
            initial_angles = probe_angles(initial, angles, episode_id).mean(axis=(0, 1))
            for h in HISTORIES:
                z = features[f"final_d{d}_h{h}_s{seed}"]
                error = probe_angles(z, angles, episode_id)
                per_ep = error.mean(axis=1)
                shoulder, wrist = per_ep.mean(axis=0)
                train_z = z[episode_id <= 32].reshape(-1, d).astype(float)
                variances = np.linalg.eigvalsh(np.cov(train_z, rowvar=False))
                squared_sum = variances @ variances
                rank = variances.sum()**2 / squared_sum if squared_sum else 0.0
                rows.append(dict(dimension=d, seed=seed, history=h, updates=STEPS,
                                 batch_size=BATCH_SIZE, batch_sha256=str(features[f"batch_s{seed}"]),
                                 initial_shoulder_deg=initial_angles[0], initial_wrist_deg=initial_angles[1],
                                 shoulder_deg=shoulder, wrist_deg=wrist, mean_deg=(shoulder+wrist)/2,
                                 min_training_sd=train_z.std(axis=0).min(), participation_ratio=rank))
                for ep, (s, w) in zip(episode_id[episode_id > 32], per_ep, strict=True):
                    episodes.append(dict(dimension=d, seed=seed, history=h, episode_id=int(ep),
                                         shoulder_deg=s, wrist_deg=w, mean_deg=(s+w)/2))
    return rows, episodes


def save_csv(path, rows):
    with path.open("w", encoding="utf8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def run(device, output):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(min(4, torch.get_num_threads()))
    with np.load(HERE / "data/reacher64.npz", allow_pickle=False) as archive:
        ids, steps = archive["episode_id"], archive["frame_step"]
        np.testing.assert_array_equal(ids, np.arange(9, 41))
        np.testing.assert_array_equal(steps, np.arange(0, 201, 5))
        rgb, actions = archive["rgb"], archive["action"]
    if rgb.dtype != np.uint8 or not np.isfinite(actions).all():
        raise ValueError("Invalid image or control values.")
    features = {"episode_id": ids, "frame_step": steps}
    images = image_tensor(rgb, device)
    train = ids <= 32
    for d in DIMENSIONS:
        for seed in SEEDS:
            for h in HISTORIES:
                initial, encoder, digest = train_condition(rgb[train], actions[train], d, h, seed, device)
                initial_z = encode_frames(initial, images)
                initial_key = f"initial_d{d}_s{seed}"
                if initial_key in features:
                    np.testing.assert_array_equal(initial_z, features[initial_key])
                features[initial_key] = initial_z
                features[f"batch_s{seed}"] = digest
                features[f"final_d{d}_h{h}_s{seed}"] = encode_frames(encoder, images)
                print(f"Completed d={d}, seed={seed}, H={h}", flush=True)
    rows, episodes = summaries(features)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as scratch:
        stage = Path(scratch)
        np.savez_compressed(stage / "visual_encodings.npz", **features)
        save_csv(stage / "visual_runs.csv", rows)
        save_csv(stage / "visual_episodes.csv", episodes)
        for file in stage.iterdir():
            file.replace(output / file.name)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    if args.probe_only:
        with np.load(args.output / "visual_encodings.npz", allow_pickle=False) as features:
            results, _ = summaries(features)
    else:
        results = run(args.device, args.output)
    for row in results:
        print(f"d={row['dimension']} seed={row['seed']} H={row['history']}: "
              f"shoulder {row['shoulder_deg']:.2f}°, wrist {row['wrist_deg']:.2f}°")
