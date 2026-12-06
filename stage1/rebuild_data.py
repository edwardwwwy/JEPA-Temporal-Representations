"""Rebuild the small lesson inputs from a verified 32 MiB prefix of the public dataset."""
import argparse
import hashlib
import io
import json
import tarfile
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

HERE = Path(__file__).resolve().parent
REV = "e70a080d0d04c6072123c9ebd343acf7fff28dbf"
URL = f"https://huggingface.co/datasets/quentinll/lewm-reacher/resolve/{REV}/reacher.tar.zst"
PREFIX_BYTES = 32 * 1024**2
PREFIX_SHA = "e00fef082701537a7f1cca66d3629a4aef801baf6ae65b8fb26142068fb4f5e3"
MIRROR = "https://huggingface.co/datasets/JU9999/lewm_reacher_64px/resolve/d8152761e83cb9b51cf169c84909b016d8c0cf5f/"
ACTION_SHA = "912e82536d67a04734c66966e5f042389ea826ea0e349b37b99dbaa88c0330c1"


def download_rows():
    import h5py
    import hdf5plugin  # Registers the archive's Blosc pixel filter.
    import zstandard

    request = Request(URL + f"?range={PREFIX_BYTES}", headers={"Range": f"bytes=0-{PREFIX_BYTES-1}"})
    with urlopen(request, timeout=90) as response:
        if response.status != 206:
            raise ValueError("Expected HTTP partial content for the fixed archive.")
        blob = response.read(PREFIX_BYTES + 1)
    if hashlib.sha256(blob).hexdigest() != PREFIX_SHA:
        raise ValueError("Official archive prefix checksum mismatch.")
    with zstandard.ZstdDecompressor().stream_reader(io.BytesIO(blob)) as reader:
        tar = reader.read()
    member = tarfile.TarInfo.frombuf(tar[:512], "utf8", "strict")
    if member.name != "reacher.h5":
        raise ValueError("Unexpected TAR member.")

    class H5Prefix(io.BytesIO):
        def seek(self, offset, whence=0):
            if whence == 2:
                return super().seek(member.size + offset)
            return super().seek(offset, whence)

        def readinto(self, target):
            length = super().readinto(target)
            if length < len(target):
                raise ValueError("The requested HDF5 chunk exceeds the public prefix.")
            return length

    episodes = []
    with h5py.File(H5Prefix(tar[512:]), "r") as data:
        for episode in range(9):
            steps = np.arange(0, 161 if episode == 0 else 16, 5)
            start = 201 * episode
            np.testing.assert_array_equal(data["step_idx"][start + steps], steps)
            action = data["action"][start:start + steps[-1]].reshape(-1, 5, 2)
            episodes.append(dict(rgb=data["pixels"][start + steps], action=action,
                                 qpos=data["qpos"][start + steps], qvel=data["qvel"][start + steps]))
        first_actions = data["action"][:1000]
    return episodes, first_actions


def recompute_action_stats(first_actions):
    with urlopen(MIRROR + "tensordict/action.memmap", timeout=90) as response:
        raw = response.read()
    if hashlib.sha256(raw).hexdigest() != ACTION_SHA:
        raise ValueError("Action-column checksum mismatch.")
    mirror = np.frombuffer(raw, dtype="<f4").reshape(10000, 201, 2)
    finite = np.isfinite(first_actions).all(axis=1)
    np.testing.assert_array_equal(np.flatnonzero(~finite), np.arange(200, 1000, 201))
    reference = mirror.reshape(-1, 2)[:1000][finite]
    np.testing.assert_array_equal(reference, first_actions[finite].astype("float32"))
    valid = mirror[:, :200].astype("float64").reshape(-1, 2)
    with urlopen(MIRROR + "stats/normalization.json", timeout=90) as response:
        published = json.load(response)["action"]
    np.testing.assert_allclose(valid.mean(axis=0), published["mean"], atol=1e-12, rtol=0)
    np.testing.assert_allclose(valid.std(axis=0), published["std"], atol=1e-12, rtol=0)
    return dict(mean=valid.mean(axis=0).tolist(), std_ddof1=valid.std(axis=0, ddof=1).tolist(),
                valid_rows=len(valid), original_rows=mirror.shape[0]*mirror.shape[1],
                mirror_sha256=ACTION_SHA, prefix_sha256=PREFIX_SHA, checked_original_rows=len(first_actions),
                checked_valid_rows=int(finite.sum()), checked_max_rounding=float(abs(reference-first_actions[finite]).max()))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "data")
    args = parser.parse_args()
    rows, first_actions = download_rows()
    args.output.mkdir(parents=True, exist_ok=True)
    frame_index = np.arange(0, 161, 5)
    np.savez_compressed(args.output / "reacher_clip.npz", **rows[0], frame_index=frame_index, episode_id=0)
    train = {key: np.stack([row[key] for row in rows[1:]]) for key in ("rgb", "action")}
    np.savez_compressed(args.output / "reacher_train8.npz", **train, frame_index=frame_index[:4],
                        episode_ids=np.arange(1, 9))
    stats = recompute_action_stats(first_actions)
    (args.output / "action_normalization.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
