"""Recompute training preprocessing from the original TwoRoom action column."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
from tempfile import TemporaryDirectory
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np
import torch

from baseline.archive_io import open_h5_prefix
from baseline.official_tworoom import DATA_URL, LOCAL, PREFIX_BYTES, PREFIX_SHA, get_asset


# This mirror exposes the uncompressed HDF5. The original archive's HDF5 chunk
# index tells us exactly which bytes to read (7.4 MB total, no RGB downloaded).
MIRROR = ("https://huggingface.co/datasets/LeWAM/lewam-tworoom/resolve/"
          "4b33ce2e480e13590e2dc43c3d09aee14ab0caeb/tworoom.h5")
CACHE = LOCAL / "action-float32.npy"
COLUMN_SHA = "e771a2d25ae016ab2d977fbaec092ec06ef9fcd17b2926928fc742a84a55057d"


def training_actions():
    if CACHE.exists():
        actions = np.load(CACHE, allow_pickle=False)
    else:
        prefix = get_asset(LOCAL / "prefix.zst", DATA_URL, PREFIX_SHA, PREFIX_BYTES)
        with open_h5_prefix(prefix, "tworoom.h5") as (file, _):
            table = file["action"]
            assert table.shape == (920809, 2) and table.chunks == (1000, 2)
            assert table.id.get_create_plist().get_nfilters() == 0 and table.dtype.str == "<f4"
            chunks = [table.id.get_chunk_info(i) for i in range(table.id.get_num_chunks())]
            assert all(c.size == 8000 for c in chunks)
            first_rows = table[:7000]
        with urlopen(Request(MIRROR + "?action-column=head", method="HEAD"), timeout=45) as head:
            address = head.geturl()
        def fetch(chunk):
            start = chunk.byte_offset
            end = start + chunk.size - 1
            req = Request(address, headers={"Range": f"bytes={start}-{end}"})
            for attempt in range(3):
                try:
                    with urlopen(req, timeout=30) as response:
                        if response.getheader("Content-Range") != f"bytes {start}-{end}/12775849984":
                            raise IOError("Wrong HDF5 byte range for action chunk")
                        raw = response.read(chunk.size + 1)
                    if len(raw) != chunk.size:
                        raise IOError("Incomplete action chunk")
                    return chunk.chunk_offset[0], np.frombuffer(raw, "<f4").reshape(1000, 2)
                except OSError:
                    if attempt == 2:
                        raise
        actions = np.empty((920809, 2), dtype=np.float32)
        with ThreadPoolExecutor(max_workers=12) as pool:
            for row, values in pool.map(fetch, chunks):
                n = min(len(actions) - row, len(values))
                actions[row:row + n] = values[:n]
        np.testing.assert_equal(actions[:len(first_rows)], first_rows)
    if actions.shape != (920809, 2) or hashlib.sha256(actions.tobytes()).hexdigest() != COLUMN_SHA:
        raise ValueError("Invalid TwoRoom action cache")
    if not CACHE.exists():
        with TemporaryDirectory(dir=LOCAL) as tmp:
            complete = Path(tmp) / "action.npy"
            np.save(complete, actions, allow_pickle=False)
            complete.replace(CACHE)
    return actions


def action_statistics():
    actions = training_actions()
    valid = torch.from_numpy(actions[~np.isnan(actions).any(axis=1)])
    assert valid.shape == (910809, 2)
    return valid.mean(dim=0).numpy(), valid.std(dim=0).numpy()


if __name__ == "__main__":
    print("Float32 column SHA-256:", hashlib.sha256(training_actions().tobytes()).hexdigest())
    print("Mean and sample standard deviation:", action_statistics())
