"""Test separately what predictor history changes during training and during readout."""
import argparse
import csv
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from capacity.oscillator_pixels import physical_probe
from .two_modes import panels, states
from .two_training import ANGLES, DIMENSIONS, HISTORIES, SEEDS, encode, load


RESULTS = Path(__file__).resolve().parent / "results"
CAL_EPISODES, TEST_EPISODES = 256, 512


def history_windows(z, k):
    """The targets are frames 4..31 (zero-based) for *both* physical readouts."""
    if k not in HISTORIES:
        raise ValueError("Expected k=1 or k=4.")
    frames = z.shape[1]
    # For target index t, concatenate codes from t-k through t-1, oldest first.
    return np.concatenate([z[:, 4-lag:frames-lag] for lag in range(k, 0, -1)], axis=-1)


def episode_errors(cal, cal_state, test, test_state, k):
    """Fit four physical labels on calibration windows, return [episode,coordinate] MSE."""
    x = history_windows(cal, k).reshape(-1, k*cal.shape[-1])
    y = cal_state[:, 4:].reshape(-1, 4)
    x_mean, y_mean = x.mean(axis=0), y.mean(axis=0)
    slope = np.linalg.lstsq(x-x_mean, y-y_mean, rcond=None)[0]
    predictive_mean = (history_windows(test, k)-x_mean) @ slope + y_mean
    errors = predictive_mean - test_state[:, 4:].reshape(predictive_mean.shape)
    return np.mean(errors**2, axis=1)


def single_frame(cal, cal_state, test, test_state):
    scores = {}
    for j, label in enumerate(("left", "right")):
        probe = physical_probe(cal, cal_state[:, :, j], test, test_state[:, :, j])
        scores[label + "_plane_r2"] = probe["r2_plane"]
        scores[label + "_energy_r2"] = probe["r2_energy"]
    flat = cal.reshape(-1, cal.shape[-1])
    sd = flat.std(axis=0)
    eigenvalues = np.linalg.eigvalsh(np.atleast_2d(np.cov(flat.T)))
    denominator = eigenvalues @ eigenvalues
    scores.update(sd_1=float(sd[0]), sd_2=float(sd[1]) if len(sd) == 2 else None,
                  participation_ratio=float(eigenvalues.sum()**2/denominator) if denominator else 0.)
    return scores


def compare(forecasts, episodes):
    """Decompose paired MSE and resample whole trajectories shared by every model."""
    keys = ("angle2", "dimension", "history", "seed", "k")
    # Each element retains all four physical coordinates until after computing MSE.
    by_condition = {tuple(row[k] for k in keys): errors.mean(axis=-1)
                    for row, errors in zip(forecasts, episodes, strict=True)}
    rng = np.random.Generator(np.random.PCG64(61214))
    resample = rng.integers(TEST_EPISODES, size=(4000, TEST_EPISODES))
    compensation, decomposition, intervals = [], [], []
    for angle in ANGLES:
        differences = {"A-B": [], "B-C": []}
        for seed in SEEDS:
            a = by_condition[angle, 1, 1, seed, 1]
            b = by_condition[angle, 1, 4, seed, 4]
            c = by_condition[angle, 2, 1, seed, 1]
            d4 = by_condition[angle, 2, 4, seed, 4]
            ma, mb, mc, md = (float(arr.mean()) for arr in (a,b,c,d4))
            if ma <= mc:
                status = "no_gap"
            elif mb <= mc:
                status = "closed"
            elif mb < ma:
                status = "partial"
            else:
                status = "no_gain"
            compensation.append(dict(angle2=angle, seed=seed, A=ma, B=mb, C=mc, D=md, status=status))
            differences["A-B"].append(a-b)
            differences["B-C"].append(b-c)
            for width in DIMENSIONS:
                initial = by_condition[angle, width, 1, seed, 1].mean()
                intermediate = by_condition[angle, width, 1, seed, 4].mean()
                final = by_condition[angle, width, 4, seed, 4].mean()
                total, readout, training = initial-final, initial-intermediate, intermediate-final
                np.testing.assert_allclose(total, readout + training, rtol=0, atol=1e-14)
                decomposition.append(dict(angle2=angle, dimension=width, seed=seed, total=float(total),
                                          readout=float(readout), training=float(training)))
        for contrast, per_seed in differences.items():
            # Average fixed model seeds first; bootstrapping seed/window rows would
            # change the quantity measured and ignore repeated frames.
            paired = np.mean(per_seed, axis=0)
            lower, upper = np.quantile(paired[resample].mean(axis=1), [.025, .975])
            intervals.append(dict(angle2=angle, contrast=contrast, estimate=float(paired.mean()),
                                  lower=float(lower), upper=float(upper)))
    return compensation, decomposition, intervals


def evaluate(models_path=RESULTS / "two_models.npz"):
    torch.set_num_threads(min(torch.get_num_threads(), 4))
    forecasts, probes, episode_mse = [], [], []
    with np.load(models_path, allow_pickle=False) as archive:
        for angle in ANGLES:
            cal_state = states(CAL_EPISODES, 61212, angle)
            test_state = states(TEST_EPISODES, 61213, angle)
            cal_pixels, test_pixels = panels(cal_state), panels(test_state)
            for d in DIMENSIONS:
                for h in HISTORIES:
                    for seed in SEEDS:
                        model = load(archive, d, h, seed, angle)
                        cal = encode(model, cal_pixels).astype(np.float64)
                        test = encode(model, test_pixels).astype(np.float64)
                        run = dict(angle2=angle, dimension=d, history=h, seed=seed)
                        probes.append(dict(**run, **single_frame(cal, cal_state, test, test_state)))
                        for k in HISTORIES:
                            error = episode_errors(cal, cal_state, test, test_state, k)
                            coord = error.mean(axis=0)
                            forecasts.append(dict(**run, k=k, mse=float(coord.mean()),
                                                  left_mse=float(coord[:2].mean()),
                                                  right_mse=float(coord[2:].mean()),
                                                  x1_mse=coord[0], v1_mse=coord[1],
                                                  x2_mse=coord[2], v2_mse=coord[3]))
                            episode_mse.append(error)
    episode_mse = np.stack(episode_mse)
    compensation, decomposition, bootstrap = compare(forecasts, episode_mse)
    return dict(forecasts=forecasts, probes=probes, episode_mse=episode_mse,
                compensation=compensation, decomposition=decomposition, bootstrap=bootstrap)


def save(scores, output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        folder = Path(tmp)
        for key in ("forecasts", "probes", "compensation", "decomposition", "bootstrap"):
            name = "intervals" if key == "bootstrap" else key
            rows = scores[key]
            with (folder / f"two_{name}.csv").open("w", encoding="utf8", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
        identifiers = ("angle2", "dimension", "history", "seed", "k")
        run_ids = [[r[k] for k in identifiers] for r in scores["forecasts"]]
        np.savez_compressed(folder / "two_episodes.npz", episode_mse=scores["episode_mse"],
                            run_ids=np.asarray(run_ids), run_columns=identifiers,
                            coordinates=["x1", "v1", "x2", "v2"],
                            episode=np.arange(TEST_EPISODES), data_seed=61213)
        for file in folder.iterdir():
            file.replace(output / file.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", type=Path, default=RESULTS / "two_models.npz")
    parser.add_argument("--output", type=Path, default=RESULTS)
    args = parser.parse_args()
    results = evaluate(args.models)
    save(results, args.output)
    for row in results["compensation"] + results["bootstrap"]:
        print(row)
