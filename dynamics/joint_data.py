"""Extract simultaneous shoulder/wrist state for the existing Reacher frames.

Run from the project root with the baseline HDF5 dependencies installed:
    python -m dynamics.joint_data

The pinned simulator archive stores qpos in radians and qvel in radians/second.
Their last axis follows the model's hinge order: shoulder, then wrist. Each
recorded control step spans 0.04 s. The visual baseline takes every fifth one.
"""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from baseline.archive_io import open_h5_prefix
from baseline.prediction_inputs import EPISODES, FRAME_STEPS, PREFIX_PATH, fetch_prefix


OUTPUT = Path(__file__).resolve().parent / "data/joints.npz"


def extract(output=OUTPUT):
    angles = []
    velocities = []
    with open_h5_prefix(fetch_prefix(PREFIX_PATH), "reacher.h5") as (data, _):
        for episode in EPISODES:
            offset = int(data["ep_offset"][episode])
            rows = offset + FRAME_STEPS
            np.testing.assert_equal(data["ep_len"][episode], FRAME_STEPS[-1] + 1)
            np.testing.assert_array_equal(data["ep_idx"][rows], np.full(len(rows), episode))
            np.testing.assert_array_equal(data["step_idx"][rows], FRAME_STEPS)

            qpos = data["qpos"][rows]
            qvel = data["qvel"][rows]
            if qpos.shape != (len(rows), 2) or qpos.shape != qvel.shape:
                raise ValueError(f"Expected two hinge coordinates in episode {episode}")
            if not (np.isfinite(qpos).all() and np.isfinite(qvel).all()):
                raise ValueError(f"Nonfinite state in episode {episode}")
            # The simulator observation also stores these coordinates in float32.
            observation = data["observation"][rows]
            np.testing.assert_array_equal(observation[:, :2], qpos.astype(np.float32))
            np.testing.assert_array_equal(observation[:, -2:], qvel.astype(np.float32))
            angles.append(qpos)
            velocities.append(qvel)

    output.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        temporary = Path(scratch) / "joints.npz"
        np.savez_compressed(temporary, episode_id=EPISODES, frame_step=FRAME_STEPS,
                            qpos=np.stack(angles), qvel=np.stack(velocities))
        temporary.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    extract(parser.parse_args().output)
