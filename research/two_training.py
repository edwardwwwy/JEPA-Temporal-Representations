"""Train two-panel image encoders with matched predictor histories and a fixed batch order."""
import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

from capacity.pixel_jepa import configure_torch, save_parameters


HERE = Path(__file__).resolve().parent
ANGLES = (60, 120)
DIMENSIONS = (1, 2)
HISTORIES = (1, 4)
SEEDS = (71, 83, 97, 109)
TRAIN_EPISODES, TRAIN_SEED, FRAMES = 1024, 61211, 32
STEPS, BATCH_SIZE, BATCH_SEED = 1000, 256, 69301
CONTEXT = 4
WINDOWS = FRAMES - CONTEXT


class TwoPanelJEPA(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Flatten(start_dim=1), nn.Linear(16 * 32, 64), nn.SiLU(), nn.Linear(64, dimension)
        )
        self.head = nn.Linear(CONTEXT * dimension, dimension)

    def encode_pixels(self, images):
        return self.encoder(16 * images)

    def predict(self, past, history):
        if history == 1:
            past = torch.cat((torch.zeros_like(past[:, :-1]), past[:, -1:]), dim=1)
        elif history != CONTEXT:
            raise ValueError("Expected one or four context frames.")
        return self.head(past.flatten(1))


def loss_terms(model, raw, history):
    """All five times contribute to the shared training statistics in both conditions."""
    centered = raw - raw.mean(dim=(0, 1))
    sd = torch.sqrt(centered.square().mean(dim=(0, 1)) + 1e-6)
    normalized = centered / sd
    estimate = model.predict(normalized[:, :CONTEXT], history)
    match = (estimate - normalized[:, CONTEXT]).square().mean()
    spread = (.5 - sd).relu().mean()
    redundancy = raw.new_zeros(())
    if raw.shape[-1] == 2:
        redundancy = (normalized[..., 0] * normalized[..., 1]).mean().square()
    return match, spread, redundancy


def batch_schedule():
    """Rows index a common sequence of windows for every initialization and condition."""
    rng = np.random.default_rng(BATCH_SEED)
    return rng.integers(TRAIN_EPISODES * WINDOWS, size=(STEPS, BATCH_SIZE), dtype=np.int64)


def train_condition(model, images, schedule, history):
    """Update the supplied initialized model on images only; return final diagnostics."""
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    offsets = torch.arange(CONTEXT + 1, device=images.device)
    for indices in schedule.unbind():
        episode, start = indices // WINDOWS, indices % WINDOWS
        window = images[episode[:, None], start[:, None] + offsets]
        raw = model.encode_pixels(window.flatten(0, 1)).reshape(BATCH_SIZE, CONTEXT + 1, -1)
        match, spread, redundancy = loss_terms(model, raw, history)
        loss = match + spread + .5 * redundancy
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    terms = torch.stack((match, spread, redundancy)).detach().cpu().numpy()
    if not np.isfinite(terms).all():
        raise FloatingPointError("Nonfinite training loss on the final batch.")
    return terms


def load(archive, d, h, seed, angle2, initial=False):
    """Load a complete shared initialization or a final encoder and its temporal head."""
    model = TwoPanelJEPA(d)
    key = f"initial_d{d}_s{seed}" if initial else f"final_a{angle2}_d{d}_h{h}_s{seed}"
    model.load_state_dict({name: torch.from_numpy(archive[f"{key}_{name}"])
                           for name in model.state_dict()})
    return model.eval()


@torch.inference_mode()
def encode(model, images, device="cpu"):
    """Return raw single-image codes and retain episode/time axes of the input."""
    tensor = torch.as_tensor(images)
    if tensor.shape[-2:] != (16, 32):
        raise ValueError("Expected a 16 × 32 image containing both panels.")
    model = model.eval().to(device)
    outputs = []
    for batch in tensor.reshape(-1, 16, 32).split(2048):
        outputs.append(model.encode_pixels(batch.to(device=device, dtype=torch.float32)).cpu().numpy())
    return np.concatenate(outputs).reshape(*tensor.shape[:-2], -1)


def run(device, output):
    from .two_modes import panels, states

    configure_torch()
    indices = batch_schedule()
    schedule = torch.as_tensor(indices, device=device)
    archive = {
        "batch_sha256": np.array(hashlib.sha256(indices.tobytes()).hexdigest()),
        "batch_seed": BATCH_SEED, "train_seed": TRAIN_SEED, "steps": STEPS,
        "batch_size": BATCH_SIZE, "train_episodes": TRAIN_EPISODES, "frames": FRAMES,
    }
    for angle2 in ANGLES:
        pixels = panels(states(TRAIN_EPISODES, TRAIN_SEED, angle2))
        if pixels.shape != (TRAIN_EPISODES, FRAMES, 16, 32) or pixels.dtype != np.float32:
            raise ValueError("Expected the specified two-panel float32 training images.")
        archive[f"train_pixels_a{angle2}_sha256"] = np.array(hashlib.sha256(pixels.tobytes()).hexdigest())
        images = torch.as_tensor(pixels, device=device)
        for d in DIMENSIONS:
            for seed in SEEDS:
                initial = f"initial_d{d}_s{seed}"
                for h in HISTORIES:
                    torch.manual_seed(seed)
                    model = TwoPanelJEPA(d)
                    if angle2 == ANGLES[0] and h == HISTORIES[0]:
                        save_parameters(archive, initial, model)
                    else:
                        for name, tensor in model.state_dict().items():
                            np.testing.assert_array_equal(tensor.numpy(), archive[f"{initial}_{name}"])
                    terms = train_condition(model.to(device), images, schedule, h)
                    final = f"final_a{angle2}_d{d}_h{h}_s{seed}"
                    save_parameters(archive, final, model)
                    archive[f"{final}_last_loss_terms"] = terms
                    print(f"Trained angle2={angle2}, d={d}, H={h}, seed={seed}", flush=True)

    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    path = output / "two_models.npz"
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
