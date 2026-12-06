"""Rebuild the 64-pixel training videos from the authors' 224-pixel recordings."""
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from baseline.prediction_inputs import EPISODES, FRAME_STEPS, INPUT_PATH, raw_episodes


OUTPUT = Path(__file__).resolve().parent / "data/reacher64.npz"


def build(output=OUTPUT):
    images, controls, ids = [], [], []
    for episode, rgb, action in raw_episodes():
        resized = [np.asarray(Image.fromarray(frame).resize((64, 64), Image.Resampling.BOX))
                   for frame in rgb]
        images.append(np.stack(resized))
        controls.append(action)
        ids.append(episode)

    with np.load(INPUT_PATH, allow_pickle=False) as reference:
        np.testing.assert_array_equal(ids, EPISODES)
        np.testing.assert_array_equal(reference["episode_id"], ids)
        np.testing.assert_array_equal(reference["frame_step"], FRAME_STEPS)
        np.testing.assert_array_equal(reference["action"], controls)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        temp = Path(scratch) / "frames.npz"
        np.savez_compressed(temp, rgb=np.stack(images), action=np.stack(controls),
                            episode_id=ids, frame_step=FRAME_STEPS)
        temp.replace(output)


if __name__ == "__main__":
    build()
