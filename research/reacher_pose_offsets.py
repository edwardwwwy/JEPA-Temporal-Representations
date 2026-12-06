"""Render a 2×2 control on the same Reacher poses, with no simulation steps.

Choose the mean pose c and angular difference d separately from 0.2 s or
1.0 s. Encode the two images at c−d/2 and c+d/2, and store their difference.
Only the two diagonal combinations belong to the original simulated paths.
From the project root run `python -m research.reacher_pose_offsets`. Use the
same rebuild dependencies as research.reacher_motion_paths. Only NumPy and
the bundled archive are needed for control_cosines in the notebook.
"""
from argparse import ArgumentParser
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
PATHS = HERE / "data/reacher_motion_paths.npz"
OUTPUT = HERE / "data/reacher_pose_offsets.npz"
ENDPOINTS = [3, 7]


def control_cosines(gap_z, episode_id):
    """Cosines of concatenated gap vectors, with paired source-episode resampling."""
    gap = np.asarray(gap_z, dtype=np.float64)
    ids, group = np.unique(episode_id, return_inverse=True)
    if gap.shape != (len(group), 2, 2, 192) or not np.isfinite(gap).all():
        raise ValueError("Expected finite [window, early/late center, early/late offset, 192] gaps.")
    contrasts = {"change_center_early_offset": ((0, 0), (1, 0)),
                 "change_center_late_offset": ((0, 1), (1, 1)),
                 "change_offset_early_center": ((0, 0), (0, 1)),
                 "change_offset_late_center": ((1, 0), (1, 1)),
                 "diagonal": ((0, 0), (1, 1))}
    draws = np.random.default_rng(61207).integers(len(ids), size=(10000, len(ids)))
    results = {}
    for name, ((i, j), (k, l)) in contrasts.items():
        x, y = gap[:, i, j], gap[:, k, l]
        moments = np.column_stack([(x * y).sum(1), (x * x).sum(1), (y * y).sum(1)])
        episode_totals = np.zeros((len(ids), 3))
        np.add.at(episode_totals, group, moments)
        def cosine(totals):
            cross, x2, y2 = totals.T
            if np.any(x2 * y2 <= 0):
                raise ValueError("A zero-norm set of gaps has no direction.")
            return np.clip(cross / np.sqrt(x2 * y2), -1., 1.)
        samples = cosine(episode_totals[draws].sum(axis=1))
        results[name] = dict(cosine=float(cosine(episode_totals.sum(axis=0))),
                             episode_bootstrap_95=np.quantile(samples, [.025, .975]).tolist())
    return results


def build(paths=PATHS, output=OUTPUT):
    from importlib.metadata import distribution, version
    import mujoco as mj
    import torch
    from branches.reacher import camera_image, reset_state
    from research.reacher_data import PREFIX, open_reacher, save_npz
    from stage1.lewm_inference import load_model, preprocess_rgb

    if mj.__version__ != "3.3.7" or version("dm-control") != "1.0.34":
        raise ValueError("Use the Reacher XML and renderer versions from the trajectory rebuild.")
    xml = distribution("dm-control").locate_file("dm_control/suite/reacher.xml")
    physics = mj.MjModel.from_xml_path(str(xml))
    physics.mat("target").rgba[-1] = 0
    physics.light("light").diffuse[:] = .7
    encoder = load_model().eval().requires_grad_(False)
    with np.load(paths, allow_pickle=False) as archive:
        ids, steps = archive["episode_id"], archive["current_step"]
        q = archive["qpos"][:, :, ENDPOINTS]
        v = archive["qvel"][:, :, ENDPOINTS]
        original_z = archive["z"][:, :, ENDPOINTS]
        original_example = archive["example_rgb"][:, ENDPOINTS]
        np.testing.assert_array_equal(archive["frame_offsets"][ENDPOINTS], [5, 25])
    np.testing.assert_array_equal(ids, np.repeat(np.arange(169, 201), 2))
    np.testing.assert_array_equal(steps, np.tile([65, 155], 32))
    d = np.arctan2(np.sin(q[:, 1] - q[:, 0]), np.cos(q[:, 1] - q[:, 0]))
    c = q[:, 0] + d / 2
    gaps, z_errors, rgb_errors, rgb_moments = [], [], [], []
    with (open_reacher(PREFIX) as source, mj.Renderer(physics, height=224, width=224) as renderer,
          torch.inference_mode()):
        for n, (ep, step) in enumerate(zip(ids, steps, strict=True)):
            row = int(source["ep_offset"][ep]) + step
            physics.geom("target").pos[:2] = source["target_pos"][row]
            def snapshot(angles, speed):
                return camera_image(renderer, reset_state(mj, physics, angles, speed))
            images = np.array([[[snapshot(center + sign * offset / 2, np.zeros(2))
                                 for sign in (-1, 1)] for offset in d[n]] for center in c[n]])
            # Keep the early angular offset fixed when comparing camera differences.
            # Sign first, then sum in float64 to avoid unsigned or integer overflow.
            pixel_gap = images[:, 0, 1].astype(np.float64) - images[:, 0, 0]
            early, late = pixel_gap
            rgb_moments.append([np.sum(early * late), np.sum(early**2), np.sum(late**2)])
            # Compare both reconstructed diagonal pairs to the original moving poses.
            moving_rgb = np.array([[snapshot(q[n, b, t], v[n, b, t]) for t in (0, 1)] for b in (0, 1)])
            if n == 0:
                np.testing.assert_array_equal(moving_rgb, original_example)
                example_fixed_early_rgb = images[:, 0].copy()
            diagonal_rgb = np.stack([images[0, 0], images[1, 1]], axis=1)
            rgb_error = np.max(np.abs(diagonal_rgb.astype(np.int16) - moving_rgb))
            if rgb_error > 1:
                raise ValueError(f"Diagonal rendering mismatch at {ep}/{step}: {rgb_error} color levels.")
            # The encoder sees eight independent images; the 2×2 ordering is only for analysis.
            batch = images.reshape(1, 8, 224, 224, 3)
            features = encoder.encode({"pixels": preprocess_rgb(batch)})["emb"].cpu().numpy()
            features = features.reshape(2, 2, 2, 192).astype(np.float64)
            diagonal_z = np.stack([features[0, 0], features[1, 1]], axis=1)
            z_error = np.max(np.abs(diagonal_z - original_z[n]))
            if not np.isfinite(features).all() or z_error > 1e-4:
                raise ValueError(f"Diagonal encoding mismatch at {ep}/{step}: {z_error}")
            gaps.append(features[:, :, 1] - features[:, :, 0])
            z_errors.append(z_error)
            rgb_errors.append(rgb_error)
    save_npz(output, episode_id=ids, current_step=steps, gap_z=np.stack(gaps), center_q=c, offset_q=d,
             diagonal_z_max_abs=np.array(z_errors), diagonal_rgb_max_abs=np.array(rgb_errors),
             rgb_early_offset_moments=np.array(rgb_moments), example_fixed_early_rgb=example_fixed_early_rgb)
    print(f"Saved {len(ids)} pose controls to {output}. Max diagonal errors: {max(rgb_errors)} levels, {max(z_errors):.3g} latent.")
    for name, row in control_cosines(np.stack(gaps), ids).items():
        print(name, row)


if __name__ == "__main__":
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("--paths", type=Path, default=PATHS)
    cli.add_argument("--output", type=Path, default=OUTPUT)
    args = cli.parse_args()
    build(args.paths, args.output)
