"""Rebuild the three motion-selected examples from the official Reacher dataset."""
import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from baseline.archive_io import open_h5_prefix
from baseline.prediction_inputs import FRAME_STEPS, PREFIX_PATH, fetch_prefix

OUTPUT = Path(__file__).resolve().parent / "data/motion_clips.npz"
EPISODE = 9
RANKS = np.array([5, 20, 34])


def make_clips(output=OUTPUT):
    with open_h5_prefix(fetch_prefix(PREFIX_PATH), "reacher.h5") as (data, _):
        # The archive stores 201 rows per episode. Verify both keys before indexing.
        rows = EPISODE * 201 + FRAME_STEPS
        np.testing.assert_array_equal(data["ep_idx"][rows], np.full(len(rows), EPISODE))
        np.testing.assert_array_equal(data["step_idx"][rows], FRAME_STEPS)
        q = data["qpos"][rows]
        if q.shape != (41, 2) or not np.isfinite(q).all():
            raise ValueError("Invalid shoulder/wrist coordinate record")
        raw_delta = np.diff(q, axis=0)
        delta = np.rad2deg(np.arctan2(np.sin(raw_delta), np.cos(raw_delta)))

        # Only the first two intervals, already observed when predicting, define the rank.
        moved = np.abs(delta).sum(axis=1)
        observed_travel = moved[:-2] + moved[1:-1]
        starts = np.argsort(observed_travel, kind="stable")[RANKS - 1]
        frame_index = starts[:, None] + np.arange(4)
        rgb = np.stack([data["pixels"][rows[idx]] for idx in frame_index])
        if rgb.shape != (3, 4, 224, 224, 3) or rgb.dtype != np.uint8:
            raise ValueError("Unexpected RGB shape or dtype")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        partial = Path(scratch) / "clips.npz"
        np.savez_compressed(partial, episode_id=np.full(len(starts), EPISODE), rank=RANKS,
                            step=FRAME_STEPS[frame_index], rgb=rgb, qpos=q[frame_index],
                            delta_deg=delta[frame_index[:, :3]], history_travel_deg=observed_travel[starts])
        partial.replace(output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=OUTPUT)
    make_clips(cli.parse_args().output)
