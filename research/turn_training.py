"""Repeat the image-only JEPA training under random turn directions."""
import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from capacity.pixel_jepa import configure_torch, save_parameters
from .turn_dynamics import SIGN_STREAM, states
from .two_modes import panels
from .two_training import (
    BATCH_SEED, BATCH_SIZE, DIMENSIONS, FRAMES, HERE, HISTORIES, SEEDS, STEPS,
    TRAIN_EPISODES, TRAIN_SEED, TwoPanelJEPA, batch_schedule, train_condition,
)


def load(archive, d, h, seed, initial=False):
    """Restore the trained image encoder and head, or their common initialization."""
    prefix = f"initial_d{d}_s{seed}" if initial else f"final_d{d}_h{h}_s{seed}"
    model = TwoPanelJEPA(d)
    model.load_state_dict({name: torch.from_numpy(archive[f"{prefix}_{name}"])
                           for name in model.state_dict()})
    return model.eval()


def run(device, output, baseline_path=HERE / "results/two_models.npz"):
    configure_torch()
    indices = batch_schedule()
    schedule = torch.as_tensor(indices, device=device)
    pixels = panels(states(TRAIN_EPISODES, TRAIN_SEED, "random", FRAMES))
    images = torch.as_tensor(pixels, device=device)
    archive = dict(regime="random", sign_stream=SIGN_STREAM, steps=STEPS, batch_seed=BATCH_SEED,
                   train_seed=TRAIN_SEED, batch_size=BATCH_SIZE, frames=FRAMES,
                   train_episodes=TRAIN_EPISODES,
                   batch_sha256=hashlib.sha256(indices.tobytes()).hexdigest(),
                   train_pixels_sha256=hashlib.sha256(pixels.tobytes()).hexdigest())
    with np.load(baseline_path, allow_pickle=False) as baseline:
        np.testing.assert_array_equal(archive["batch_sha256"], baseline["batch_sha256"])
        for d in DIMENSIONS:
            for seed in SEEDS:
                initial = f"initial_d{d}_s{seed}"
                for h in HISTORIES:
                    torch.manual_seed(seed)
                    model = TwoPanelJEPA(d)
                    for name, tensor in model.state_dict().items():
                        np.testing.assert_array_equal(tensor.numpy(), baseline[f"{initial}_{name}"])
                    if h == HISTORIES[0]:
                        save_parameters(archive, initial, model)
                    # The optimizer receives image windows only. Nothing here reads a
                    # physical target, turn direction or future innovation from the simulator.
                    terms = train_condition(model.to(device), images, schedule, h)
                    final = f"final_d{d}_h{h}_s{seed}"
                    save_parameters(archive, final, model)
                    archive[f"{final}_last_loss_terms"] = terms
                    print(f"Trained random turns d={d}, H={h}, seed={seed}", flush=True)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    path = output / "turn_models.npz"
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
