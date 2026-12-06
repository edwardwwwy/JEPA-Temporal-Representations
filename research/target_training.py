"""Auxiliary-target intervention for the two-oscillator pixel JEPA."""
import argparse
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch import nn

from capacity.pixel_jepa import configure_torch, save_parameters
from .two_modes import panels, states
from .two_training import (
    BATCH_SEED, BATCH_SIZE, CONTEXT, DIMENSIONS, FRAMES, HERE, HISTORIES, SEEDS, STEPS,
    TRAIN_EPISODES, TRAIN_SEED, WINDOWS, TwoPanelJEPA, batch_schedule, loss_terms,
)


ANGLE2 = 120
LEFT_WEIGHTS = (.9, .5, .1)
AUX_WEIGHT = 4.0
BASELINE = HERE / "results/two_models.npz"


class TargetJEPA(TwoPanelJEPA):
    def __init__(self, dimension):
        # Construct the original encoder/head first to preserve their exact RNG draws.
        super().__init__(dimension)
        self.physical_head = nn.Linear(CONTEXT * dimension, 4)

    def predict_state(self, past, history):
        """Use raw past codes so the auxiliary readout has no future-dependent statistics."""
        if history == 1:
            past = torch.cat((torch.zeros_like(past[:, :-1]), past[:, -1:]), dim=1)
        elif history != CONTEXT:
            raise ValueError("Expected a one- or four-frame predictor.")
        return self.physical_head(past.flatten(1))


def key(d, h, seed, p):
    if p not in LEFT_WEIGHTS:
        raise ValueError(f"Expected left weight in {LEFT_WEIGHTS}.")
    return f"final_d{d}_h{h}_s{seed}_p{round(100*p)}"


def load(archive, d, h, seed, p, initial=False):
    """Load a model from the NPZ; encode predictions with research.two_training.encode."""
    model = TargetJEPA(d)
    prefix = f"initial_d{d}_s{seed}" if initial else key(d, h, seed, p)
    model.load_state_dict({name: torch.from_numpy(archive[f"{prefix}_{name}"])
                           for name in model.state_dict()})
    return model.eval()


def verify_start(model, reference, archive, d, seed):
    prefix = f"initial_d{d}_s{seed}"
    for name, tensor in model.state_dict().items():
        name_in_file = f"{prefix}_{name}"
        if not name.startswith("physical_head."):
            np.testing.assert_array_equal(tensor.numpy(), reference[name_in_file])
        if name_in_file in archive:
            np.testing.assert_array_equal(tensor.numpy(), archive[name_in_file])
    if f"{prefix}_physical_head.weight" not in archive:
        save_parameters(archive, prefix, model)


def train_condition(model, images, physical_state, schedule, history, p, strength=AUX_WEIGHT):
    optimizer = torch.optim.Adam(model.parameters(), lr=.001)
    offsets = torch.arange(CONTEXT + 1, device=images.device)
    for indices in schedule.unbind():
        episode, start = indices // WINDOWS, indices % WINDOWS
        window = images[episode[:, None], start[:, None] + offsets]
        raw = model.encode_pixels(window.flatten(0, 1)).reshape(BATCH_SIZE, CONTEXT + 1, -1)
        match, spread, redundancy = loss_terms(model, raw, history)
        prediction = model.predict_state(raw[:, :CONTEXT], history)
        target = physical_state[episode, start + CONTEXT]
        errors = (prediction - target).square()
        left, right = errors[:, :2].mean(), errors[:, 2:].mean()
        auxiliary = p * left + (1-p) * right
        loss = match + spread + .5 * redundancy + strength * auxiliary
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    terms = torch.stack((match, spread, redundancy, left, right)).detach().cpu().numpy()
    if not np.isfinite(terms).all():
        raise FloatingPointError("Nonfinite loss on the final batch.")
    return terms


def training_inputs(device, reference, archive):
    indices = batch_schedule()
    physical = states(TRAIN_EPISODES, TRAIN_SEED, ANGLE2, frames=FRAMES)
    pixels = panels(physical)
    for name, data in (("batch_sha256", indices), ("train_pixels_a120_sha256", pixels)):
        digest = hashlib.sha256(data.tobytes()).hexdigest()
        np.testing.assert_array_equal(digest, reference[name])
        archive[name] = np.array(digest)
    images = torch.as_tensor(pixels, device=device)
    state = torch.as_tensor(physical.reshape(TRAIN_EPISODES, FRAMES, 4),
                            device=device, dtype=torch.float32)
    return images, state, torch.as_tensor(indices, device=device)


def run(device, output, check_zero=False):
    configure_torch()
    archive = dict(batch_seed=BATCH_SEED, batch_size=BATCH_SIZE, steps=STEPS, train_seed=TRAIN_SEED,
                   train_episodes=TRAIN_EPISODES, frames=FRAMES, angle2=ANGLE2,
                   left_weights=LEFT_WEIGHTS, auxiliary_strength=AUX_WEIGHT,
                   last_loss_names=["match", "spread", "redundancy", "left_mse", "right_mse"])
    with np.load(BASELINE, allow_pickle=False) as baseline:
        images, state, schedule = training_inputs(device, baseline, archive)
        if check_zero:
            # Check the unmodified objective against old weights on the same training backend.
            d, h, seed = 2, 4, 83
            torch.manual_seed(seed)
            model = TargetJEPA(d).to(device)
            train_condition(model, images, state, schedule, h, .5, strength=0)
            prefix = f"final_a{ANGLE2}_d{d}_h{h}_s{seed}"
            for name, tensor in model.state_dict().items():
                if not name.startswith("physical_head."):
                    np.testing.assert_array_equal(tensor.cpu().numpy(), baseline[f"{prefix}_{name}"])
            print("Zero auxiliary weight exactly reproduced all original model tensors.")
            return
        for d in DIMENSIONS:
            for seed in SEEDS:
                for h in HISTORIES:
                    for p in LEFT_WEIGHTS:
                        torch.manual_seed(seed)
                        model = TargetJEPA(d)
                        verify_start(model, baseline, archive, d, seed)
                        terms = train_condition(model.to(device), images, state, schedule, h, p)
                        prefix = key(d, h, seed, p)
                        save_parameters(archive, prefix, model)
                        archive[f"{prefix}_last_loss_terms"] = terms
                        print(f"Trained d={d}, H={h}, seed={seed}, p_left={p}", flush=True)

    output = Path(output)
    output.mkdir(exist_ok=True, parents=True)
    path = output / "target_models.npz"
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
    cli.add_argument("--check-zero", action="store_true",
                     help="Verify one zero-coefficient control against the archived GPU run.")
    args = cli.parse_args()
    result = run(args.device, args.output, check_zero=args.check_zero)
    if result is not None:
        print(result)
