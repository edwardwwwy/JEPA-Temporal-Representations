"""Rebuild two action-conditioned futures in the fixed-layout TwoRoom recordings.

Run from the repository root: python -m branches.tworoom
"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from baseline.archive_io import open_h5_prefix
from baseline.official_tworoom import (
    CONFIG_SHA, DATA_URL, LOCAL, MODEL_BASE, PREFIX_BYTES, PREFIX_SHA, WEIGHT_SHA, get_asset,
)
from branches.tworoom_actions import action_statistics
from stage1.lewm_inference import load_lewm_tiny, preprocess_rgb


OUTPUT = Path(__file__).resolve().parent / "data/tworoom.npz"


def load_model():
    # The two released architecture configs are byte-identical; the weights differ.
    get_asset(LOCAL / "config.json", MODEL_BASE + "config.json", CONFIG_SHA)
    weights = get_asset(LOCAL / "weights.pt", MODEL_BASE + "weights.pt", WEIGHT_SHA)
    return load_lewm_tiny(weights).requires_grad_(False)


def advance(start, actions):
    """Five native steps of the fixed-layout TwoRoom-v1, in pixel coordinates."""
    position = start.copy()
    path = []
    for action in actions:
        proposed = np.clip(position + 5 * np.clip(action, -1, 1), 21, 203)
        # Vertical wall at x=112, half-width 5. Radius 7, door center 49,
        # half-width 14, and 1.75 units of door margin (upstream env.py).
        if abs(proposed[1] - 49) > 15.75:
            if position[0] < 112 and proposed[0] > 100:
                proposed[0] = 99.5
            elif position[0] >= 112 and proposed[0] < 124:
                proposed[0] = 124.5
        path.append(proposed)
        position = proposed
    return np.stack(path)


def render(position):
    """Render the published fixed layout with its normalized red Gaussian dot."""
    grid = torch.arange(224, dtype=torch.float32)
    y, x = torch.meshgrid(grid, grid, indexing="ij")
    wall = (abs(x - 112) <= 5) & (abs(y - 49) > 14)
    for axis in (x, y):
        wall |= ((axis >= 10) & (axis < 14)) | ((axis >= 210) & (axis < 214))
    background = (~wall).float() * 255
    radius = 7.0
    alpha = torch.exp(-((x - float(position[0])) ** 2 + (y - float(position[1])) ** 2)
                      / (2 * radius * radius))
    alpha /= alpha.max()
    base = background * (1.0 - alpha)
    return torch.stack([base + 255.0 * alpha, base, base], dim=-1).to(torch.uint8).numpy()


@torch.inference_mode()
def build(output=OUTPUT):
    model = load_model()
    prefix = get_asset(LOCAL / "prefix.zst", DATA_URL, PREFIX_SHA, PREFIX_BYTES)
    collected = []
    example = None
    with open_h5_prefix(prefix, "tworoom.h5") as (ds, _):
        offsets, lengths = ds["ep_offset"][:32], ds["ep_len"][:32]
        ticks = np.stack([np.linspace(10, length - 6, 4, dtype=int) for length in lengths])
        if np.any(np.diff(ticks, axis=1) <= 0):
            raise ValueError("An episode is too short for all four windows")
        for episode, times in enumerate(ticks):
            donor = (episode + 1) % len(ticks)
            for index, t in enumerate(times):
                row = int(offsets[episode] + t)
                donor_start = int(offsets[donor] + ticks[donor, index])
                rows = np.arange(row - 10, row + 6)
                np.testing.assert_array_equal(ds["ep_idx"][rows], np.full(16, episode))
                np.testing.assert_array_equal(ds["step_idx"][rows], np.arange(t-10, t+6))
                np.testing.assert_array_equal(ds["ep_idx"][donor_start:donor_start+5], np.full(5, donor))
                state = ds["observation"][row]
                np.testing.assert_array_equal(state[4:], [112, 49, 0, 0, 0, 0])
                np.testing.assert_equal(state[:2], ds["pos_agent"][row])
                np.testing.assert_equal(state[2:4], ds["pos_target"][row])
                current_xy = ds["pos_agent"][row]
                recorded = ds["action"][row-10:row+5].reshape(3, 5, 2)
                changed = recorded.copy()
                changed[-1] = ds["action"][donor_start:donor_start+5]
                actions = np.stack([recorded, changed])
                if not np.isfinite(actions).all():
                    raise ValueError("Missing action in a valid window")
                paths = np.stack([advance(current_xy, block[-1]) for block in actions])
                # Validate every intermediate position on the recorded (A) branch.
                np.testing.assert_allclose(paths[0], ds["pos_agent"][row+1:row+6], rtol=0, atol=1e-5)
                futures = paths[:, -1]
                observed = ds["pixels"][row-10:row+1:5]
                targets = np.stack([render(p) for p in futures])
                # Both target encodings come from the same renderer; check the
                # counterfactual pipeline against the unmodified original RGB.
                pixel_error = np.abs(targets[0].astype(np.int16) - ds["pixels"][row+5])
                if pixel_error.max() > 1:
                    raise ValueError("Replayed image differs by more than one uint8 level")
                rgb = np.concatenate([observed, targets])
                if example is None:
                    example = rgb.copy()
                z = model.encode({"pixels": preprocess_rgb(rgb[None])})["emb"][0].numpy()
                reached_goal = np.linalg.norm(paths - state[2:4], axis=-1) < 16
                collected.append((episode, t, donor, z[:3], z[3:], actions,
                                  futures, reached_goal, np.count_nonzero(pixel_error),
                                  pixel_error.max()))

    names = ("episode_id", "current_step", "donor_id", "context_z", "future_z",
             "raw_actions", "future_xy", "goal_reached_by_step",
             "rgb_different_channels", "rgb_max_abs")
    data = {k: np.stack(v) for k, v in zip(names, zip(*collected, strict=True), strict=True)}
    data["action_mean"], data["action_std"] = action_statistics()
    data["example_rgb"] = example
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as staging:
        temp = Path(staging) / "dataset.npz"
        np.savez_compressed(temp, **data)
        temp.replace(output)
    print(f"Saved {len(collected)} forks; every recorded position and target RGB passed replay.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    build(parser.parse_args().output)
