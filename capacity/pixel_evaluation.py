"""Probe frozen oscillator image encoders on independent trajectories."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from .oscillator_pixels import oracle_scores, physical_probe, render, states
from .pixel_jepa import DIMENSIONS, HERE, HISTORIES, SEEDS, encode, load_model


def refit_heads(calibration, test):
    """Both heads predict identical future codes. Scale MSE using calibration frames only."""
    dimension = calibration.shape[-1]
    cal_flat = calibration.reshape(-1, dimension)
    center, scale = cal_flat.mean(axis=0), cal_flat.std(axis=0)
    if np.any(scale == 0):
        return np.nan, np.nan
    cal, heldout = (calibration - center) / scale, (test - center) / scale

    def examples(series, history):
        current = series[:, 1:-1]
        if history == 2:
            current = np.concatenate((series[:, :-2], current), axis=-1)
        flat = current.reshape(-1, history * dimension)
        inputs = np.column_stack((np.ones(len(flat)), flat))
        return inputs, series[:, 2:].reshape(-1, dimension)

    scores = []
    for history in HISTORIES:
        x, y = examples(cal, history)
        slope = np.linalg.lstsq(x, y, rcond=None)[0]
        x, y = examples(heldout, history)
        scores.append(float(np.mean((x @ slope - y)**2)))
    return tuple(scores)


def evaluate(models=HERE / "results/pixel_models.npz"):
    torch.set_num_threads(min(4, torch.get_num_threads()))
    state_cal, state_test = states(256, 47212), states(512, 47213)
    images_cal, images_test = render(state_cal), render(state_test)
    oracle = oracle_scores(state_test, images_test)
    rows = []
    with np.load(models, allow_pickle=False) as archive:
        for d in DIMENSIONS:
            for seed in SEEDS:
                # H=0 denotes the paired initialization shared by H=1 and H=2.
                for h in (0, *HISTORIES):
                    model = load_model(archive, d, h, seed, initial=(h == 0))
                    cal = encode(model, images_cal).astype(np.float64)
                    test = encode(model, images_test).astype(np.float64)
                    scores = physical_probe(cal, state_cal, test, state_test)
                    one, two = refit_heads(cal, test)
                    flat = cal.reshape(-1, d)
                    variance = np.linalg.eigvalsh(np.atleast_2d(np.cov(flat.T)))
                    squared = variance @ variance
                    rank = variance.sum()**2 / squared if squared > 0 else 0.
                    rows.append(dict(dimension=d, seed=seed, history=h, **scores,
                                     one_head_mse=one, two_head_mse=two,
                                     min_cal_sd=float(flat.std(axis=0).min()),
                                     participation_ratio=float(rank)))
    return rows, oracle


def paired_effects(rows):
    indexed = {(r["dimension"], r["seed"], r["history"]): r for r in rows}
    effects = []
    for d in DIMENSIONS:
        for seed in SEEDS:
            one, two = (indexed[d, seed, h] for h in HISTORIES)
            phase = two["r2_phase"] - one["r2_phase"]
            energy = two["r2_energy"] - one["r2_energy"]
            switch = (one["r2_energy"] > one["r2_phase"] and two["r2_phase"] > two["r2_energy"])
            effects.append(dict(dimension=d, seed=seed, delta_phase=phase, delta_energy=energy,
                                delta_contrast=phase-energy, dominance_flip=bool(switch)))
    return effects


def write_results(rows, oracle, output):
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        folder = Path(tmp)
        for name, records in [("pixel_probes.csv", rows), ("pixel_pairs.csv", paired_effects(rows))]:
            with (folder / name).open("w", encoding="utf-8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
        (folder / "pixel_oracle.json").write_text(
            json.dumps(oracle, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for file in folder.iterdir():
            file.replace(output / file.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=HERE / "results/pixel_models.npz")
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    rows, oracle = evaluate(args.models)
    write_results(rows, oracle, args.output)
    print("Centroid readout:", oracle)
    for effect in paired_effects(rows):
        print(effect)
