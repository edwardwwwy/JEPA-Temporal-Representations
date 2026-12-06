"""Continue the two Section 10 Reacher states under five shared control blocks.

From the repository root run `python -m research.reacher_motion_paths`.
Rebuilding uses the original HDF5 archive prefix and the same official weights,
MuJoCo 3.3.7 and dm-control 1.0.34 XML as research.reacher_motion_pairs.
The two adjusted initial speeds are already fixed in reacher_motion_pairs.npz.
No parameters are trained, windows selected, or later observations used to
steer the simulator. Each block contains five recorded double-motor controls.

Arrays z, qpos, qvel and fingertip_xy are [window, branch, time, coordinate].
The two branches are the −2 and +2 rad/s initial shoulder interventions. Time
indices 0, 1, 2 are the supplied context, and 3..7 are the five future frames.
State units are rad, rad/s and metres. controls are raw motor commands and
example_rgb contains the first pair in the same branch/time order.
"""
from argparse import ArgumentParser
from importlib.metadata import distribution, version
from pathlib import Path

import numpy as np
import torch

from branches.reacher import camera_image, reset_state
from research.reacher_data import PREFIX, open_reacher, save_npz
from research.reacher_motion_pairs import OUTPUT as PAIRS, positions_and_velocities, render_states
from stage1.lewm_inference import load_model, preprocess_rgb


OUTPUT = Path(__file__).parent / "data/reacher_motion_paths.npz"
FRAME_OFFSETS = np.arange(-10, 26, 5)


def branch_path(mj, physics, renderer, past_q, past_v, future_controls):
    # Integrate once from the matched current pose; do not reset to later frames.
    future_q, future_v = positions_and_velocities(mj, physics, past_q[2], past_v[2], future_controls)
    q = np.concatenate((past_q[:2], future_q))
    v = np.concatenate((past_v[:2], future_v))
    rgb, tips = [], []
    for angles, speed in zip(q, v, strict=True):
        display = reset_state(mj, physics, angles, speed)
        rgb.append(camera_image(renderer, display))
        tips.append(display.geom("finger").xpos[:2].copy())
    return q, v, np.stack(rgb), np.stack(tips)


@torch.inference_mode()
def build(pairs_path=PAIRS, prefix=PREFIX, output=OUTPUT):
    import mujoco as mj

    if mj.__version__ != "3.3.7" or version("dm-control") != "1.0.34":
        raise ValueError("Rebuild with mujoco==3.3.7 and dm-control==1.0.34.")
    xml = distribution("dm-control").locate_file("dm_control/suite/reacher.xml")
    physics = mj.MjModel.from_xml_path(str(xml))
    if (physics.nq, physics.nv, physics.nu, physics.na, physics.opt.timestep) != (2, 2, 2, 0, .02):
        raise ValueError("Unexpected Reacher physics.")
    physics.mat("target").rgba[-1] = 0
    physics.light("light").diffuse[:] = .7
    with np.load(pairs_path, allow_pickle=False) as data:
        ids, steps, old_q, old_v, old_z, old_actions, old_rgb = [
            data[k] for k in ("episode_id", "current_step", "qpos", "qvel", "z", "controls", "example_rgb")]
        np.testing.assert_array_equal(data["frame_offsets"], FRAME_OFFSETS[:4])
    np.testing.assert_array_equal(ids, np.repeat(np.arange(169, 201), 2))
    np.testing.assert_array_equal(steps, np.tile([65, 155], 32))
    encoder = load_model().eval().requires_grad_(False)

    rows = []
    with open_reacher(prefix) as source, mj.Renderer(physics, height=224, width=224) as renderer:
        for i, (ep, step) in enumerate(zip(ids, steps, strict=True)):
            offset = int(source["ep_offset"][ep])
            frames = offset + step + FRAME_OFFSETS
            interval = slice(frames[0], frames[-1] + 1)
            np.testing.assert_array_equal(source["ep_idx"][interval], np.full(36, ep))
            np.testing.assert_array_equal(source["step_idx"][interval], np.arange(step-10, step+26))
            controls = source["action"][frames[0]:frames[-1]].reshape(7, 5, 2)
            np.testing.assert_array_equal(controls[:3], old_actions[i])
            if not np.isfinite(controls).all():
                raise ValueError(f"Non-finite control in episode {ep}, step {step}.")
            physics.geom("target").pos[:2] = source["target_pos"][frames[2]]

            # Check all times against the recorded unperturbed trajectory.
            factual_q, factual_v = source["qpos"][frames], source["qvel"][frames]
            np.testing.assert_array_equal(old_q[i, 0, 2], factual_q[2])
            np.testing.assert_array_equal(old_q[i, 1, 2], factual_q[2])
            replay_q, replay_v = positions_and_velocities(mj, physics, factual_q[0], factual_v[0], controls)
            replay_error = np.column_stack((abs(replay_q - factual_q).max(axis=1),
                                            abs(replay_v - factual_v).max(axis=1)))
            if not np.all(replay_error < 1e-7):
                raise ValueError(f"Factual playback disagrees with episode {ep}, step {step}.")
            replay_rgb = render_states(mj, physics, renderer, replay_q, replay_v)
            factual_rgb_error = abs(replay_rgb.astype(np.int16) - source["pixels"][frames]).mean(axis=(1, 2, 3))

            branches = [branch_path(mj, physics, renderer, old_q[i, b], old_v[i, b], controls[2:])
                        for b in (0, 1)]
            qb, vb, images, tips = map(np.stack, zip(*branches, strict=True))
            np.testing.assert_allclose(qb[:, :4], old_q[i], rtol=0, atol=1e-12)
            np.testing.assert_allclose(vb[:, :4], old_v[i], rtol=0, atol=1e-12)
            np.testing.assert_array_equal(images[0, 2], images[1, 2])
            if i == 0:
                np.testing.assert_array_equal(images[:, :4], old_rgb)
                example_rgb = images.copy()

            # Check the historical codes from pixels before reusing them exactly.
            features = encoder.encode({"pixels": preprocess_rgb(images)})["emb"].cpu().numpy()
            overlap_error = np.max(abs(features[:, :4] - old_z[i]))
            if not np.isfinite(features).all() or overlap_error > 1e-4:
                raise ValueError(f"Unexpected encoded trajectory at {ep}/{step}: {overlap_error}")
            features[:, :4] = old_z[i]
            rows.append(dict(qpos=qb, qvel=vb, fingertip_xy=tips, controls=controls, z=features,
                             factual_qv_max_abs=replay_error, factual_rgb_mae=factual_rgb_error,
                             overlap_z_max_abs=overlap_error))

    arrays = {k: np.stack([row[k] for row in rows]) for k in rows[0]}
    save_npz(output, frame_offsets=FRAME_OFFSETS, episode_id=ids, current_step=steps,
             example_rgb=example_rgb, **arrays)
    print(f"Saved {len(ids)} matched paths in {output}")
    print("Max error vs recorded states [rad, rad/s]:", arrays["factual_qv_max_abs"].max(axis=(0, 1)))
    print("Mean factual pixel error [0..255]:", arrays["factual_rgb_mae"].mean())
    print("Max error re-encoding the overlapping frames:", arrays["overlap_z_max_abs"].max())


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=PAIRS)
    parser.add_argument("--prefix", type=Path, default=PREFIX)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    build(args.pairs, args.prefix, args.output)
