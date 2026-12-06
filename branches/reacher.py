"""Replay recorded Reacher states and change only the last block of controls.

Run from the repository root: python -m branches.reacher
Add --closer for the separate one-quarter action displacement follow-up.
For rebuilding only, install the HDF5 dependencies listed in baseline/README.md,
then python -m pip install mujoco==3.3.7 and
python -m pip install --no-deps dm-control==1.0.34
Only the latter wheel's official Reacher XML and its assets are needed.
"""
import argparse
from importlib.metadata import distribution, version
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from baseline.archive_io import open_h5_prefix
from baseline.prediction_inputs import EPISODES, PREFIX_PATH, fetch_prefix
from stage1.lewm_inference import HERE as STAGE1, load_model, preprocess_rgb


HERE = Path(__file__).resolve().parent
CURRENT_STEPS = (20, 65, 110, 155)


def reset_state(mj, model, qpos, qvel):
    # The two unfiltered hinge motors have no actuator activation state.
    data = mj.MjData(model)
    data.qpos[:] = qpos
    data.qvel[:] = qvel
    mj.mj_forward(model, data)
    return data


def camera_image(renderer, data):
    renderer.update_scene(data, camera=0)
    return renderer.render().copy()


def run_to_target(mj, model, renderer, qpos, qvel, controls):
    data = reset_state(mj, model, qpos, qvel)
    for motor_pair in controls:
        data.ctrl[:] = motor_pair
        mj.mj_step(model, data, nstep=2)  # Wrapper repeats each control for 2 × 0.02 s.
    # mj_step integrates qpos; recompute geometry from that final qpos before reading it.
    mj.mj_forward(model, data)
    return (camera_image(renderer, data), data.geom("finger").xpos[:2].copy(),
            data.qpos.copy(), data.qvel.copy())


def one_window(mj, model, renderer, source, episode, donor, step, closer=False):
    offset = int(source["ep_offset"][episode])
    donor_offset = int(source["ep_offset"][donor])
    frame_indices = offset + np.array([step - 10, step - 5, step, step + 5])
    np.testing.assert_array_equal(source["ep_idx"][frame_indices], np.full(4, episode))
    np.testing.assert_array_equal(source["step_idx"][frame_indices], frame_indices - offset)
    current = offset + step
    donor_rows = slice(donor_offset + step, donor_offset + step + 5)
    np.testing.assert_array_equal(source["ep_idx"][donor_rows], np.full(5, donor))
    np.testing.assert_array_equal(source["step_idx"][donor_rows], step + np.arange(5))
    original = source["action"][current - 10:current + 5].reshape(3, 5, 2)
    controls = np.stack([original, original])
    controls[1, -1] = source["action"][donor_rows]
    if closer:
        # Only the post-state controls change, in the original motor units.
        controls[1, -1] = original[-1] + .25 * (controls[1, -1] - original[-1])
    if not np.isfinite(controls).all():
        raise ValueError("Action block contains a missing or terminal control.")

    qpos, qvel = source["qpos"][frame_indices], source["qvel"][frame_indices]
    # The task target is hidden. Restore its recorded position identically for both branches.
    model.geom("target").pos[:2] = source["target_pos"][current]
    images = [camera_image(renderer, reset_state(mj, model, q, v))
              for q, v in zip(qpos[:3], qvel[:3])]
    branch_ends = [run_to_target(mj, model, renderer, qpos[2], qvel[2], u[-1]) for u in controls]
    images.extend(end[0] for end in branch_ends)
    xy = np.stack([end[1] for end in branch_ends])
    checks = np.array([np.max(np.abs(branch_ends[0][2] - qpos[-1])),
                       np.max(np.abs(branch_ends[0][3] - qvel[-1])),
                       np.max(np.abs(xy[0] - source["finger_pos"][frame_indices[-1]]))])
    if np.any(checks > 1e-7):
        raise ValueError(f"Factual replay disagrees with source for episode {episode}, step {step}: {checks}")
    recorded_pixels = source["pixels"][frame_indices]
    rgb_error = np.abs(np.asarray(images[:4], dtype=np.int16) - recorded_pixels).mean(axis=(1, 2, 3))
    return np.stack(images), controls, xy, checks, rgb_error


@torch.inference_mode()
def make_data(output=None, closer=False):
    import mujoco

    if output is None:
        output = HERE / "data" / ("reacher_close.npz" if closer else "reacher.npz")
    if version("dm-control") != "1.0.34" or mujoco.__version__ != "3.3.7":
        raise ValueError("Rebuild with the MuJoCo and DM Control versions in the module docstring.")
    xml = distribution("dm-control").locate_file("dm_control/suite/reacher.xml")
    physics = mujoco.MjModel.from_xml_path(str(xml))
    assert physics.nq == physics.nv == physics.nu == 2 and physics.na == 0
    assert physics.opt.timestep == .02
    # Match the author wrapper's default rendering variations at reset.
    physics.mat("target").rgba[-1] = 0
    physics.light("light").diffuse[:] = .7
    encoder = load_model().requires_grad_(False)
    windows, features, actions, endpoints, physics_checks, rgb_checks = [], [], [], [], [], []
    with (mujoco.Renderer(physics, height=224, width=224) as renderer,
          open_h5_prefix(fetch_prefix(PREFIX_PATH), "reacher.h5") as (source, _)):
        for i, episode in enumerate(EPISODES):
            donor = EPISODES[(i + 1) % len(EPISODES)]
            for step in CURRENT_STEPS:
                images, controls, xy, physical_error, image_error = one_window(
                    mujoco, physics, renderer, source, episode, donor, step, closer
                )
                if not windows:
                    example_rgb = images.copy()
                windows.append((episode, step, donor))
                features.append(encoder.encode({"pixels": preprocess_rgb(images[None])})["emb"][0].numpy())
                actions.append(controls)
                endpoints.append(xy)
                physics_checks.append(physical_error)
                rgb_checks.append(image_error)

    ids, steps, donors = np.asarray(windows).T
    z = np.stack(features)
    stats = json.loads((STAGE1 / "data/action_normalization.json").read_text(encoding="utf8"))
    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        path = Path(tmp) / "branches.npz"
        np.savez_compressed(path, episode_id=ids, current_step=steps, donor_id=donors,
                            context_z=z[:, :3], future_z=z[:, 3:], raw_actions=np.stack(actions),
                            future_xy=np.stack(endpoints), action_mean=stats["mean"],
                            action_std=stats["std_ddof1"], example_rgb=example_rgb,
                            replay_state_max_abs=np.stack(physics_checks),
                            source_rgb_mae_uint8=np.stack(rgb_checks))
        path.replace(output)
    print("Windows:", len(windows))
    print("Largest absolute replay discrepancies in qpos (rad), qvel (rad/s), finger xy (m):",
          np.max(physics_checks, axis=0))
    print("Rendered vs recorded factual RGB MAE across 3 history frames and the A target, 0–255:",
          np.mean(rgb_checks), "maximum frame mean:", np.max(rgb_checks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--closer", action="store_true", help="Use a quarter of the original A-to-B action change.")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    make_data(args.output, closer=args.closer)
