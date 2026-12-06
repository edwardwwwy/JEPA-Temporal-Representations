"""Train a shared single-frame encoder and a linear temporal head on oscillator images."""
import argparse
from copy import deepcopy
import hashlib
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn


HERE = Path(__file__).resolve().parent
DIMENSIONS = (1, 2)
HISTORIES = (1, 2)
SEEDS = (11, 23, 37, 53)
TRAIN_EPISODES, TRAIN_SEED = 1024, 47211
STEPS, BATCH_SIZE = 1000, 256


class PixelJEPA(nn.Module):
    """The encoder only sees the current dot image, including on the target side."""

    def __init__(self, dimension):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Flatten(start_dim=1), nn.Linear(16 * 16, 64), nn.SiLU(), nn.Linear(64, dimension),
        )
        self.head = nn.Linear(2 * dimension, dimension)

    def encode_pixels(self, pixels):
        return self.encoder(16 * pixels)

    def predict(self, normalized, history):
        previous, current = normalized[:, 0], normalized[:, 1]
        if history == 1:
            previous = torch.zeros_like(previous)
        elif history != 2:
            raise ValueError("The predictor reads either one or two images.")
        return self.head(torch.cat([previous, current], dim=-1))


@torch.inference_mode()
def encode(model, pixels, device="cpu"):
    """Encode each image separately, without batch statistics or temporal context."""
    source = torch.as_tensor(pixels)
    if source.shape[-2:] != (16, 16):
        raise ValueError("Each observation must be one 16 × 16 image.")
    model = model.eval().to(device)
    flat = source.reshape(-1, 16, 16)
    chunks = [model.encode_pixels(batch.to(device=device, dtype=torch.float32)).cpu().numpy()
              for batch in flat.split(2048)]
    return np.concatenate(chunks).reshape(*source.shape[:-2], -1)


def training_loss(model, raw, history):
    """Use one set of statistics for all three times. Gradients also flow through the target."""
    centered = raw - raw.mean(dim=(0, 1))
    sd = torch.sqrt(centered.square().mean(dim=(0, 1)) + 1e-6)
    normalized = centered / sd
    forecast = model.predict(normalized, history)
    match = (forecast - normalized[:, 2]).square().mean()
    spread = (.5 - sd).relu().mean()
    # Only the two-coordinate model has a pair of distinct coordinates.
    redundancy = raw.new_zeros(())
    if raw.shape[-1] == 2:
        correlation = (normalized[..., 0] * normalized[..., 1]).mean()
        redundancy = correlation.square()
    return match, spread, redundancy


def batch_schedule(seed):
    """For a given seed, reuse exactly these episode/start pairs for both histories and widths."""
    rng = np.random.default_rng(60000 + seed)
    return rng.integers(TRAIN_EPISODES * 30, size=(STEPS, BATCH_SIZE), dtype=np.int64)


def configure_torch():
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(min(4, torch.get_num_threads()))


def train_condition(pixels, dimension, history, seed, device="cpu"):
    """Return (initial model, final model, schedule digest, final training-batch diagnostics)."""
    if dimension not in DIMENSIONS or history not in HISTORIES:
        raise ValueError("Expect d = 1 or 2, H = 1 or 2.")
    images = torch.as_tensor(pixels, device=device, dtype=torch.float32)
    if images.shape != (TRAIN_EPISODES, 32, 16, 16):
        raise ValueError("Each training run requires 1,024 trajectories of 32 images.")
    configure_torch()
    torch.manual_seed(seed)
    model = PixelJEPA(dimension)
    initial = deepcopy(model).eval()
    model = model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    schedule = batch_schedule(seed)
    offsets = torch.arange(3, device=device)
    for indices in torch.as_tensor(schedule, device=device).unbind():
        episode, start = indices // 30, indices % 30
        window = images[episode[:, None], start[:, None] + offsets]
        raw = model.encode_pixels(window.flatten(0, 1)).reshape(BATCH_SIZE, 3, dimension)
        match, spread, redundancy = training_loss(model, raw, history)
        loss = match + spread + .5 * redundancy
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    terms = torch.stack((match, spread, redundancy)).detach().cpu().numpy()
    if not np.isfinite(terms).all():
        raise FloatingPointError("Nonfinite loss at the last training update.")
    digest = hashlib.sha256(schedule.tobytes()).hexdigest()
    return initial, model.eval().cpu(), digest, terms


def save_parameters(archive, prefix, model):
    for key, tensor in model.state_dict().items():
        archive[f"{prefix}_{key}"] = tensor.detach().cpu().numpy().copy()


def load_model(archive, dimension, history, seed, initial=False):
    """Recreate an entire fitted model, or its common paired initialization, from an open NPZ."""
    model = PixelJEPA(dimension)
    prefix = f"initial_d{dimension}_s{seed}" if initial else f"final_d{dimension}_h{history}_s{seed}"
    weights = {key: torch.from_numpy(archive[f"{prefix}_{key}"]) for key in model.state_dict()}
    model.load_state_dict(weights)
    return model.eval()


def run(device="cpu", output=HERE / "results"):
    """Train all paired conditions, without loading calibration states, test states or labels."""
    from .oscillator_pixels import render, states

    configure_torch()
    pixels = render(states(TRAIN_EPISODES, TRAIN_SEED))
    archive = {"train_pixels_sha256": np.array(hashlib.sha256(pixels.tobytes()).hexdigest()),
               "steps": np.array(STEPS), "batch_size": np.array(BATCH_SIZE)}
    images = torch.as_tensor(pixels, device=device, dtype=torch.float32)
    for dimension in DIMENSIONS:
        for seed in SEEDS:
            initial_prefix = f"initial_d{dimension}_s{seed}"
            for history in HISTORIES:
                initial, final, digest, terms = train_condition(images, dimension, history, seed, device)
                if history == 1:
                    save_parameters(archive, initial_prefix, initial)
                else:
                    for key, tensor in initial.state_dict().items():
                        np.testing.assert_array_equal(tensor.numpy(), archive[f"{initial_prefix}_{key}"])
                digest_key = f"batch_sha256_s{seed}"
                if digest_key in archive and archive[digest_key] != digest:
                    raise ValueError("Paired runs used different training windows.")
                archive[digest_key] = np.array(digest)
                prefix = f"final_d{dimension}_h{history}_s{seed}"
                save_parameters(archive, prefix, final)
                archive[f"{prefix}_last_loss_terms"] = terms
                print(f"Trained d={dimension}, H={history}, seed={seed}", flush=True)

    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    path = output / "pixel_models.npz"
    with TemporaryDirectory(dir=output) as tmp:
        staged = Path(tmp) / path.name
        np.savez_compressed(staged, **archive)
        staged.replace(path)
    return path


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--device", choices=("cpu", "cuda"),
                     default="cuda" if torch.cuda.is_available() else "cpu")
    cli.add_argument("--output", type=Path, default=HERE / "results")
    args = cli.parse_args()
    print(run(args.device, args.output))
