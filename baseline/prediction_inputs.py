"""Recreate the frozen single-frame features from the authors' original RGB and actions.

From the repository root: python -m baseline.prediction_inputs
"""
import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

import numpy as np
import torch

from baseline.archive_io import open_h5_prefix
from stage1.lewm_inference import load_model, preprocess_rgb
from stage1.rebuild_data import URL


HERE = Path(__file__).resolve().parent
EPISODES = np.arange(9, 41)
FRAME_STEPS = np.arange(0, 201, 5)
PREFIX_BYTES = 120 * 1024**2
PREFIX_SHA256 = "534e6e93fa7bb371251a14c34b0db39037733930b82e4e986eb1c2a0a0ef9662"
PREFIX_PATH = HERE.parent / "local_inputs/baseline/reacher_120MiB.zst"
INPUT_PATH = HERE / "data/prediction_inputs.npz"


def fetch_prefix(path):
    if not path.exists():
        request = Request(URL + f"?baseline-prefix={PREFIX_BYTES}",
                          headers={"Range": f"bytes=0-{PREFIX_BYTES - 1}"})
        with urlopen(request, timeout=120) as response:
            if response.status != 206:
                raise ValueError("The upstream server did not serve a byte range.")
            compressed = response.read(PREFIX_BYTES + 1)
        if hashlib.sha256(compressed).hexdigest() != PREFIX_SHA256:
            raise ValueError("Unexpected Reacher archive prefix from server.")
        path.parent.mkdir(exist_ok=True, parents=True)
        with TemporaryDirectory(dir=path.parent) as scratch:
            tmp = Path(scratch) / "prefix"
            tmp.write_bytes(compressed)
            tmp.replace(path)
    with path.open("rb") as cached:
        if path.stat().st_size != PREFIX_BYTES or hashlib.file_digest(cached, "sha256").hexdigest() != PREFIX_SHA256:
            raise ValueError(f"Unexpected cached Reacher prefix: {path}")
    return path


def raw_episodes(path=PREFIX_PATH):
    with open_h5_prefix(fetch_prefix(path), "reacher.h5") as (source, _):
        for episode in EPISODES:
            start = 201 * int(episode)
            rows = slice(start, start + 201)
            np.testing.assert_array_equal(source["step_idx"][rows], np.arange(201))
            np.testing.assert_equal(source["ep_idx"][rows], np.full(201, episode))
            rgb = source["pixels"][start:start + 201:5]
            actions = source["action"][start:start + 200].reshape(40, 5, 2)
            if rgb.shape != (41, 224, 224, 3) or rgb.dtype != np.uint8 or not np.isfinite(actions).all():
                raise ValueError(f"Unexpected raw data in episode {episode}.")
            yield int(episode), rgb, actions


@torch.inference_mode()
def build_inputs(output=INPUT_PATH):
    model = load_model()
    encodings, controls = [], []
    for episode, rgb, action in raw_episodes():
        # The eval-mode visual encoder operates on one image at a time. Batching
        # only avoids re-encoding the same image in overlapping prediction windows.
        chunks = []
        for first in range(0, len(rgb), 8):
            pixels = preprocess_rgb(rgb[None, first:first + 8])
            chunks.append(model.encode({"pixels": pixels})["emb"][0].numpy())
        encodings.append(np.concatenate(chunks))
        controls.append(action)
        print(f"Encoded episode {episode}", flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as scratch:
        tmp = Path(scratch) / "encodings.npz"
        np.savez_compressed(tmp, episode_id=EPISODES, frame_step=FRAME_STEPS,
                            z=np.stack(encodings), action=np.stack(controls))
        tmp.replace(output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=INPUT_PATH)
    build_inputs(parser.parse_args().output)
