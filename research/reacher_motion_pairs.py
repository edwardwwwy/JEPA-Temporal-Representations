"""Build simulated twin Reacher histories with matching current images and actions.

From the repository root run `python -m research.reacher_motion_pairs`. Use the
baseline HDF5 dependencies, scipy, mujoco==3.3.7 and dm-control==1.0.34
(only its XML/assets are needed). research.reacher_data.open_reacher verifies
the official archive prefix; stage1.lewm_inference.load_model verifies the
published Reacher weight hash. The encoder runs on CPU in evaluation mode.

For each recorded episode 169..200 at control steps 65 and 155, the initial
shoulder velocity is perturbed at t-10 by -2 and +2 rad/s. Independently
adjust each branch's two *initial positions* by forward shooting from the
recorded initial position. The target is the recorded joint pose at time t.
All 15 subsequent control pairs come from the same recording. The authors
describe the collection policy as Soft Actor-Critic in Appendix E
(https://arxiv.org/html/2603.19312v3). Replay is open loop after perturbation.
One control step is 0.04 s. Use the original camera/light and invisible target.
After shooting, set current qpos to the common target (max correction 1e-7
rad), keep the achieved branch qvel, then apply the last five shared controls.

The first axis in z, qpos, qvel and controls contains every successful pair.
The branch axis in z/qpos/qvel is minus, plus; the four observation times are
t-10, t-5, t, t+5. The controls are unstandardized. Every attempted pair is
listed under attempt_*, including failures. observed_shoulder_velocity holds
the original 201 observations for each of the 32 source episodes, for checking
how the intervention compares with their empirical velocity range.
example_rgb shows the first
accepted pair. Velocities and positions use rad/s and rad. These are simulated
counterfactual trajectories seeded by recordings, not recorded trajectory twins.
"""
from argparse import ArgumentParser
from importlib.metadata import distribution, version
from pathlib import Path

import numpy as np
from scipy.optimize import root
import torch

from branches.reacher import camera_image, reset_state
from research.reacher_data import CONFIRMATION_EPISODES, PREFIX, open_reacher, save_npz
from stage1.lewm_inference import load_model, preprocess_rgb


OUTPUT = Path(__file__).parent / "data/reacher_motion_pairs.npz"
CURRENT_STEPS = (65, 155)
VELOCITY_OFFSETS = np.array([-2., 2.])
FRAME_OFFSETS = np.array([-10, -5, 0, 5])
TOLERANCE = 1e-7


def advance(mj, model, data, controls):
    for control in controls:
        data.ctrl[:] = control
        mj.mj_step(model, data, nstep=2)


def positions_and_velocities(mj, model, q0, v0, blocks):
    data = reset_state(mj, model, q0, v0)
    positions, velocities = [q0.copy()], [v0.copy()]
    for block in blocks:
        advance(mj, model, data, block)
        positions.append(data.qpos.copy())
        velocities.append(data.qvel.copy())
    return np.stack(positions), np.stack(velocities)


def close_history(mj, model, q0, v0, current_q, controls):
    def miss(initial_q):
        data = reset_state(mj, model, initial_q, v0)
        advance(mj, model, data, controls[:2].reshape(10, 2))
        return data.qpos.copy() - current_q

    solution = root(miss, q0, method="hybr", options={"xtol": 1e-10})
    error = float(np.max(np.abs(miss(solution.x))))
    if not solution.success or not np.isfinite(error) or error > TOLERANCE:
        return None, error, int(solution.status), str(solution.message)
    qs, vs = positions_and_velocities(mj, model, solution.x, v0, controls[:2])
    # Remove sub-tolerance closure error. Thus velocities alone can distinguish
    # the two physical states at t; both branches receive the identical image.
    qs[-1] = current_q
    future_q, future_v = positions_and_velocities(mj, model, current_q, vs[-1], controls[2:])
    return (np.vstack((qs, future_q[-1])), np.vstack((vs, future_v[-1]))), error, int(solution.status), "ok"


def render_states(mj, model, renderer, qs, vs):
    return np.stack([camera_image(renderer, reset_state(mj, model, q, v))
                     for q, v in zip(qs, vs)])


@torch.inference_mode()
def build(prefix=PREFIX, output=OUTPUT):
    import mujoco as mj

    if mj.__version__ != "3.3.7" or version("dm-control") != "1.0.34":
        raise ValueError("Use mujoco==3.3.7 and dm-control==1.0.34 to replay trajectories.")
    xml = distribution("dm-control").locate_file("dm_control/suite/reacher.xml")
    model = mj.MjModel.from_xml_path(str(xml))
    if (model.nq, model.nv, model.nu, model.na, model.opt.timestep) != (2, 2, 2, 0, .02):
        raise ValueError("Unexpected Reacher dynamics.")
    model.mat("target").rgba[-1] = 0
    model.light("light").diffuse[:] = .7
    encoder = load_model().eval().requires_grad_(False)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    kept, attempts, observed_v = [], [], []
    example = None
    with open_reacher(prefix) as source, mj.Renderer(model, height=224, width=224) as renderer:
        for episode in CONFIRMATION_EPISODES:
            offset = int(source["ep_offset"][episode])
            episode_slice = slice(offset, offset + 201)
            np.testing.assert_array_equal(source["ep_idx"][episode_slice], np.full(201, episode))
            np.testing.assert_array_equal(source["step_idx"][episode_slice], np.arange(201))
            observed_v.extend(source["qvel"][episode_slice, 0])
            for step in CURRENT_STEPS:
                rows = offset + step + FRAME_OFFSETS
                q = source["qpos"][rows]
                v = source["qvel"][rows]
                # Apply the archive's raw motor commands before LeWM standardization.
                controls = source["action"][rows[0]:rows[-1]].reshape(3, 5, 2)
                if not all(np.isfinite(a).all() for a in (q, v, controls)):
                    raise ValueError(f"Missing recorded state or action at {episode}/{step}.")
                model.geom("target").pos[:2] = source["target_pos"][rows[2]]
                replay_q, replay_v = positions_and_velocities(mj, model, q[0], v[0], controls)
                replay_error = [np.max(np.abs(replay_q - q)), np.max(np.abs(replay_v - v))]
                recorded = source["pixels"][rows].astype(np.int16)
                rendered = render_states(mj, model, renderer, replay_q, replay_v)
                rgb_mae = np.abs(rendered.astype(np.int16) - recorded).mean(axis=(1, 2, 3))
                branches, errors, status, reasons = [], [], [], []
                for delta in VELOCITY_OFFSETS:
                    initial_velocity = v[0] + [delta, 0.]
                    state, err, code, reason = close_history(mj, model, q[0], initial_velocity, q[2], controls)
                    branches.append(state)
                    errors.append(err)
                    status.append(code)
                    reasons.append(reason)
                success = all(state is not None for state in branches) and max(replay_error) <= TOLERANCE
                if max(replay_error) > TOLERANCE:
                    reasons = [f"{r}; factual replay exceeded tolerance" for r in reasons]
                attempts.append(dict(episode_id=episode, current_step=step, success=success,
                                     closure_rad=errors, solver_status=status, reason=reasons,
                                     factual_qv_max_abs=replay_error, factual_rgb_mae=rgb_mae,
                                     initial_shoulder_velocity=v[0, 0] + VELOCITY_OFFSETS))
                if not success:
                    continue
                qs, vs = (np.stack(items) for items in zip(*branches))
                images = np.stack([render_states(mj, model, renderer, qb, vb) for qb, vb in zip(qs, vs)])
                np.testing.assert_array_equal(images[0, 2], images[1, 2])
                # Encode the shared image once, then reuse its exact feature in both
                # branches. The map below indexes the seven unique frame slots.
                slots = np.array([[0, 1, 2, 3], [4, 5, 2, 6]])
                unique_rgb = np.concatenate((images[0], images[1, [0, 1, 3]]))
                codes = encoder.encode({"pixels": preprocess_rgb(unique_rgb[None])})["emb"][0]
                z = codes.cpu().numpy()[slots]
                if z.shape != (2, 4, 192) or not np.isfinite(z).all():
                    raise ValueError("Invalid checkpoint features.")
                if example is None:
                    example = images.copy()
                kept.append(dict(episode_id=episode, current_step=step, z=z, qpos=qs, qvel=vs,
                                 controls=controls, recorded_qpos=q, recorded_qvel=v))

    arrays = {"attempt_" + key: np.stack([entry[key] for entry in attempts]) for key in attempts[0]}
    arrays.update(frame_offsets=FRAME_OFFSETS, velocity_offsets=VELOCITY_OFFSETS,
                  observed_shoulder_velocity=np.asarray(observed_v))
    if kept:
        arrays.update({key: np.stack([entry[key] for entry in kept]) for key in kept[0]})
        arrays["example_rgb"] = example
    save_npz(output, **arrays)
    print(f"Saved {len(kept)}/{len(attempts)} solved pairs to {output}")
    print("Maximum recorded-state replay discrepancy [rad, rad/s]:",
          arrays["attempt_factual_qv_max_abs"].max(axis=0))
    print("Mean recorded-to-rendered pixel difference [0..255]:", arrays["attempt_factual_rgb_mae"].mean())
    print("Observed shoulder velocity quantiles 0%, 5%, 50%, 95%, 100% [rad/s]:",
          np.percentile(observed_v, [0, 5, 50, 95, 100]))
    return arrays


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--prefix", type=Path, default=PREFIX)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()
    build(args.prefix, args.output)
