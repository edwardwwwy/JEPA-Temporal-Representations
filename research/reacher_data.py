"""Rebuild frozen LeWM features for new official Reacher episodes, 41 through 200.

Run from the repository root: python -m research.reacher_data --device cuda
Raw RGB, qpos and qvel can also be streamed with raw_episodes(prefix, episode_ids).
"""
import argparse
import hashlib
import io
import shutil
import tarfile
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import Request, urlopen

import numpy as np
import torch

from baseline.prediction_inputs import INPUT_PATH
from stage1.lewm_inference import load_model, preprocess_rgb
from stage1.rebuild_data import URL


ROOT = Path(__file__).resolve().parents[1]
EPISODES = np.arange(41, 169)
CONFIRMATION_EPISODES = np.arange(169, 201)
FRAME_STEPS = np.arange(0, 201, 5)
PREFIX_BYTES = 512 * 1024**2
PREFIX_SHA256 = "60baf113b435f2ca171839760b1f29bdc0a4f5727caaa971a36362bf1e64af5b"
PREFIX = ROOT / "local_inputs/reacher-transfer/reacher-512MiB.zst"
OUTPUT = ROOT / "research/data/reacher_transfer.npz"
RESIDUAL_OUTPUT = ROOT / "research/data/reacher_last_block.npz"
CONFIRMATION_OUTPUT = ROOT / "research/data/reacher_confirmation.npz"


def verified_prefix(path):
    path = Path(path)
    if path.exists():
        with path.open("rb") as stream:
            if path.stat().st_size != PREFIX_BYTES or hashlib.file_digest(stream, "sha256").hexdigest() != PREFIX_SHA256:
                raise ValueError(f"Cached prefix checksum mismatch: {path}")
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    # Hugging Face supports range requests against the pinned 23.75-GB tar.zst.
    with TemporaryDirectory(dir=path.parent) as directory:
        pending = Path(directory) / "prefix.zst"
        with pending.open("wb") as stream:
            for lo in range(0, PREFIX_BYTES, 32 * 1024**2):
                hi = min(lo + 32 * 1024**2, PREFIX_BYTES) - 1
                request = Request(URL + f"?reacher-transfer={lo}-{hi}", headers={"Range": f"bytes={lo}-{hi}"})
                with urlopen(request, timeout=120) as response:
                    if response.status != 206 or not response.headers["Content-Range"].startswith(f"bytes {lo}-{hi}/"):
                        raise ValueError("Expected the requested upstream archive byte range.")
                    shutil.copyfileobj(response, stream, length=1024**2)
        with pending.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != PREFIX_SHA256:
                raise ValueError("Downloaded Reacher prefix checksum mismatch.")
        pending.replace(path)
    return path


@contextmanager
def open_reacher(prefix):
    """Materialize the decompressed prefix on disk, with no full-archive allocation."""
    import h5py
    import hdf5plugin  # Registers the official Blosc pixel filter.
    import zstandard

    prefix = verified_prefix(prefix)
    with TemporaryDirectory(dir=prefix.parent) as directory:
        decompressed = Path(directory) / "reacher.h5.part"
        with prefix.open("rb") as source, zstandard.ZstdDecompressor().stream_reader(source) as stream:
            member = tarfile.TarInfo.frombuf(stream.read(512), "utf8", "strict")
            if member.name != "reacher.h5" or not member.isfile():
                raise ValueError("Unexpected archive member.")
            with decompressed.open("wb") as dest:
                shutil.copyfileobj(stream, dest, length=4 * 1024**2)

        class PrefixReader(io.FileIO):
            # HDF5 checks the declared file size. The original chunks still have
            # to exist in the prefix; short reads cannot create fake image data.
            def seek(self, position, whence=0):
                if whence == 2:
                    return super().seek(member.size + position)
                return super().seek(position, whence)

            def readinto(self, dest):
                count = super().readinto(dest)
                if count != len(dest):
                    raise EOFError("Requested a chunk outside the verified Reacher prefix.")
                return count

        with PrefixReader(decompressed, "rb") as file, h5py.File(file, "r") as h5:
            yield h5


def raw_episodes(prefix=PREFIX, episode_ids=EPISODES):
    """Yield episode id, 41 RGB frames, 40 action blocks, two angles and two angular velocities."""
    with open_reacher(prefix) as h5:
        for ep in episode_ids:
            offset = int(h5["ep_offset"][ep])
            rows = offset + FRAME_STEPS
            all_steps = slice(offset, offset + 201)
            np.testing.assert_equal(h5["ep_len"][ep], 201)
            np.testing.assert_array_equal(h5["ep_idx"][all_steps], np.full(201, ep))
            np.testing.assert_array_equal(h5["step_idx"][all_steps], np.arange(201))
            rgb = h5["pixels"][offset:offset+201:5]
            action = h5["action"][offset:offset+200].reshape(40, 5, 2)
            qpos, qvel = h5["qpos"][rows], h5["qvel"][rows]
            obs = h5["observation"][rows]
            np.testing.assert_array_equal(qpos.astype(np.float32), obs[:, :2])
            np.testing.assert_array_equal(qvel.astype(np.float32), obs[:, -2:])
            if rgb.shape != (41, 224, 224, 3) or rgb.dtype != np.uint8:
                raise ValueError(f"Invalid frames in episode {ep}.")
            if not all(np.isfinite(x).all() for x in (action, qpos, qvel)):
                raise ValueError(f"Nonfinite action or state in episode {ep}.")
            yield int(ep), rgb, action, qpos, qvel


def save_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as directory:
        pending = Path(directory) / "data.npz"
        np.savez_compressed(pending, **arrays)
        pending.replace(path)


@torch.inference_mode()
def build(prefix=PREFIX, output=OUTPUT, cls_output=None, device="cpu", residual_output=RESIDUAL_OUTPUT,
          confirmation_output=CONFIRMATION_OUTPUT, only_confirmation=False):
    requested = CONFIRMATION_EPISODES if only_confirmation else np.r_[EPISODES, CONFIRMATION_EPISODES]
    model = load_model().eval().requires_grad_(False).to(device)
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.allow_tf32 = False  # Patch-embedding convolution in full FP32.
    ids, features, actions, positions, velocities = [], [], [], [], []
    all_cls, all_residual = [], []
    cls_rows, residual_rows = [], []
    example = None

    def capture_cls(module, inputs):
        cls_rows.append(inputs[0].detach().cpu().numpy())

    def capture_residual(module, inputs):
        # The last transformer MLP acts independently on each token. This
        # saved CLS residual suffices to replay the exact final MLP and norm.
        residual_rows.append(inputs[0][:, 0].contiguous().detach().cpu().numpy())

    hooks = []
    if cls_output is not None:
        hooks.append(model.projector.register_forward_pre_hook(capture_cls))
    last_block = model.encoder.encoder.layer[-1]
    hooks.append(last_block.layernorm_after.register_forward_pre_hook(capture_residual))
    with np.load(INPUT_PATH) as earlier:
        ep9 = earlier["z"][earlier["episode_id"] == 9][0]
    try:
        for ep, rgb, action, qpos, qvel in raw_episodes(prefix, np.r_[9, requested]):
            cls_rows.clear()
            residual_rows.clear()
            parts = []
            for start in range(0, len(rgb), 16):
                pixels = preprocess_rgb(rgb[None,start:start+16]).to(device)
                parts.append(model.encode({"pixels": pixels})["emb"][0].cpu().numpy())
            z = np.concatenate(parts)
            if z.shape != (41, 192) or not np.isfinite(z).all():
                raise ValueError(f"Invalid frozen encoding in episode {ep}.")
            if ep == 9:
                delta = np.abs(z-ep9).max()
                np.testing.assert_allclose(z, ep9, atol=1e-4, rtol=2e-5)
                print(f"Cross-check vs archived CPU episode 9, max absolute error {delta:.3g}", flush=True)
                continue
            if ep == 137:
                example = rgb[18:22].copy()  # Original steps 90, 95, 100 and 105.
            ids.append(ep)
            features.append(z)
            if cls_output is not None:
                all_cls.append(np.concatenate(cls_rows))
            all_residual.append(np.concatenate(residual_rows))
            actions.append(action)
            positions.append(qpos)
            velocities.append(qvel)
            if len(ids) % 16 == 0:
                print(f"Encoded {len(ids)} of {len(requested)} episodes", flush=True)
    finally:
        for hook in hooks:
            hook.remove()
    np.testing.assert_array_equal(ids, requested)
    ids = np.asarray(ids)
    arrays = dict(z=np.stack(features), action=np.stack(actions), qpos=np.stack(positions), qvel=np.stack(velocities))
    residual = np.stack(all_residual)
    confirm = np.isin(ids, CONFIRMATION_EPISODES)
    save_npz(confirmation_output, **{key: data[confirm] for key, data in arrays.items()},
             residual=residual[confirm], episode_id=ids[confirm], frame_step=FRAME_STEPS)
    if only_confirmation:
        return Path(confirmation_output)
    shared = dict(episode_id=ids[~confirm], frame_step=FRAME_STEPS)
    if cls_output is not None:
        save_npz(cls_output, cls=np.stack(all_cls)[~confirm], **shared)
    save_npz(residual_output, residual=residual[~confirm], **shared)
    save_npz(output, **{key: data[~confirm] for key, data in arrays.items()}, **shared)
    if example is None:
        raise ValueError("Missing prespecified display episode 137.")
    save_npz(Path(output).with_name("reacher_example.npz"), rgb=example, episode_id=137,
             frame_step=FRAME_STEPS[18:22])
    return Path(output)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", choices=("cpu", "cuda"), default="cuda" if torch.cuda.is_available() else "cpu")
    cli.add_argument("--prefix", type=Path, default=PREFIX)
    cli.add_argument("--output", type=Path, default=OUTPUT)
    cli.add_argument("--cls-output", type=Path, help="Optional unprojected ViT CLS output for episodes 41..168.")
    cli.add_argument("--residual-output", type=Path, default=RESIDUAL_OUTPUT)
    cli.add_argument("--confirmation-output", type=Path, default=CONFIRMATION_OUTPUT)
    cli.add_argument("--only-confirmation", action="store_true", help="Rebuild only episodes 169..200.")
    args = cli.parse_args()
    print(build(args.prefix, args.output, args.cls_output, args.device, args.residual_output,
                args.confirmation_output, args.only_confirmation))
