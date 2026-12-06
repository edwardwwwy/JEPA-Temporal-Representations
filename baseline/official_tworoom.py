"""Small reproduction of LeWorldModel Table 3: a frozen TwoRoom position probe."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
FEATURES = HERE / "data/tworoom_probe.npz"
RESULTS = HERE / "results"
LOCAL = ROOT / "local_inputs/tworoom"
MODEL_REV = "77adaae0bc31deab21c93740d1f8bb947cd0bdec"
DATA_REV = "6903a2de048b13819d812da0b4dd661290bc01e4"
MODEL_BASE = f"https://huggingface.co/quentinll/lewm-tworooms/resolve/{MODEL_REV}/"
DATA_URL = f"https://huggingface.co/datasets/quentinll/lewm-tworooms/resolve/{DATA_REV}/tworoom.tar.zst"
WEIGHT_SHA = "566f223624ea4bfb39dbfe6ae731198dd6ea73b7b8919fed6b1ecafca810f7dd"
CONFIG_SHA = "2564086e961e7b5c7c04dffc451091115b389a590645ff19653c64fd0bc16e09"
PREFIX_BYTES = 32 * 1024**2
PREFIX_SHA = "772abe98aa01852c31526663a8621b4383a09e06c720ace121e8d625db295530"


def get_asset(path, url, sha, count=None):
    if not path.exists():
        request = Request(url if count is None else url + f"?range={count}")
        if count:
            request.add_header("Range", f"bytes=0-{count-1}")
        with urlopen(request, timeout=90) as response:
            if count and response.status != 206:
                raise ValueError("Expected a partial response for the TwoRoom archive.")
            data = response.read(count + 1 if count else -1)
        if hashlib.sha256(data).hexdigest() != sha:
            raise ValueError(f"Official download checksum mismatch: {path.name}")
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".partial")
        part.write_bytes(data)
        part.replace(path)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != sha:
            raise ValueError(f"Local file checksum mismatch: {path}")
    return path


def rebuild_features():
    """Encode original single frames on CPU; the probe can also run from cached vectors."""
    import torch
    from torch import nn
    from transformers import ViTConfig, ViTModel

    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from baseline.archive_io import open_h5_prefix
    from stage1.lewm_inference import preprocess_rgb
    from stage1.official_modules import load_official_modules

    weights = get_asset(LOCAL / "weights.pt", MODEL_BASE + "weights.pt", WEIGHT_SHA)
    config = json.loads(get_asset(LOCAL / "config.json", MODEL_BASE + "config.json", CONFIG_SHA).read_text())
    prefix = get_asset(LOCAL / "prefix.zst", DATA_URL, PREFIX_SHA, PREFIX_BYTES)
    vision_cfg = config["encoder"]
    assert vision_cfg["size"] == "tiny" and config["projector"]["output_dim"] == 192
    vit = ViTConfig(image_size=vision_cfg["image_size"], patch_size=vision_cfg["patch_size"],
                    hidden_size=192, num_hidden_layers=12, num_attention_heads=3, intermediate_size=768)
    net = nn.Module()
    net.encoder = ViTModel(vit, add_pooling_layer=False, use_mask_token=vision_cfg["use_mask_token"])
    _, layers = load_official_modules()
    cfg = config["projector"]
    net.projector = layers.MLP(cfg["input_dim"], cfg["hidden_dim"], cfg["output_dim"], norm_fn=nn.BatchNorm1d)
    state = torch.load(weights, weights_only=True, map_location="cpu")
    net.load_state_dict({k: v for k, v in state.items() if k.startswith(("encoder.", "projector."))}, strict=True)
    torch.set_num_threads(min(4, torch.get_num_threads()))
    net.eval()
    zs, positions, times = [], [], []
    with torch.inference_mode(), open_h5_prefix(prefix, "tworoom.h5") as opened:
        ds = opened[0]
        for ep in range(80):
            length = int(ds["ep_len"][ep])
            steps = np.linspace(0, length - 1, 16, dtype=int)
            if len(set(steps)) != 16:
                raise ValueError(f"Too few distinct frames for episode {ep}.")
            indices = int(ds["ep_offset"][ep]) + steps
            np.testing.assert_array_equal(ds["ep_idx"][indices], np.full(16, ep))
            np.testing.assert_array_equal(ds["step_idx"][indices], steps)
            images = preprocess_rgb(ds["pixels"][indices][None])[0]
            cls = net.encoder(images, interpolate_pos_encoding=True).last_hidden_state[:, 0]
            zs.append(net.projector(cls).numpy())
            positions.append(ds["pos_agent"][indices])
            times.append(steps)
    FEATURES.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(FEATURES, episode=np.arange(80), step=np.stack(times),
                        z=np.stack(zs), position=np.stack(positions))


def fit_probe(z, position, episode):
    """Fit on trajectories 0–63, evaluate on 64–79. Arrays in returned rows follow test order."""
    if z.shape != (80, 16, 192) or position.shape != (80, 16, 2):
        raise ValueError("Expected exactly 80 trajectories, each with 16 feature/label pairs.")
    np.testing.assert_array_equal(episode, np.arange(80))
    z = z.astype(np.float64)
    position = position.astype(np.float64)
    train, test = episode < 64, episode >= 64
    x = z[train].reshape(-1, 192)
    y = position[train].reshape(-1, 2)
    truth = position[test]
    # Centering implements an unpenalized intercept and leaves positions in their native units.
    xbar, ybar = x.mean(axis=0), y.mean(axis=0)
    slope, _, rank, _ = np.linalg.lstsq(x - xbar, y - ybar, rcond=None)
    estimate = (z[test] - xbar) @ slope + ybar
    std = y.std(axis=0, ddof=0)
    delta = estimate - truth
    actual = truth.reshape(-1, 2)
    predicted = estimate.reshape(-1, 2)
    r_xy = [float(np.corrcoef(actual[:, j], predicted[:, j])[0, 1]) for j in range(2)]
    raw = np.mean(delta**2, axis=(0, 1))
    metrics = dict(train_episodes=64, test_episodes=16, train_frames=len(y), test_frames=len(actual),
                   train_position_mean=ybar.tolist(), train_position_std=std.tolist(), design_rank=int(rank),
                   raw_mse_by_axis=raw.tolist(), raw_mse=float(raw.mean()),
                   standardized_mse_by_axis=(raw/std**2).tolist(), standardized_mse=float(np.mean(raw/std**2)),
                   train_mean_raw_mse=float(np.mean((truth-ybar)**2)),
                   train_mean_standardized_mse=float(np.mean(((truth-ybar)/std)**2)),
                   pearson_by_axis=r_xy, pearson_macro=float(np.mean(r_xy)))
    return estimate, metrics


def run():
    with np.load(FEATURES, allow_pickle=False) as f:
        episode, step, position, z = (f[k] for k in ("episode", "step", "position", "z"))
    test = episode >= 64
    estimate, report = fit_probe(z, position, episode)
    report.update(model_revision=MODEL_REV, data_revision=DATA_REV, position_key="pos_agent",
                  model_weight_sha256=WEIGHT_SHA, dataset_prefix_sha256=PREFIX_SHA,
                  features_sha256=hashlib.sha256(z.tobytes()).hexdigest())
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "official_tworoom_predictions.csv"
    with path.open("w", encoding="utf-8", newline="") as f:
        out = csv.writer(f)
        out.writerow(("episode", "step", "true_x", "true_y", "estimated_x", "estimated_y"))
        for ep, steps, truth, predictions in zip(episode[test], step[test], position[test], estimate):
            for t, target, predicted in zip(steps, truth, predictions):
                out.writerow((int(ep), int(t), *target.astype(float), *predicted))
    (RESULTS / "official_tworoom.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rebuild", action="store_true", help="First encode the fixed public TwoRoom RGB frames.")
    if parser.parse_args().rebuild:
        rebuild_features()
    run()
