"""Train a one-coordinate predictive encoder on two visible dynamical signals.

Reproduce the paired runs at the repository root: python -m capacity.controlled
"""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch


HERE = Path(__file__).resolve().parent
COS_OMEGA, RHO = 0.35, 0.85
INITIAL_ANGLES = (10, 30, 45, 60, 80)
STEPS, LR = 800, 0.025


def trajectories(episodes, seed, length=32):
    """Each observed frame has two independent, unit-population-variance features."""
    rng = np.random.default_rng(seed)
    u, v = rng.normal(size=(2, episodes, 1))
    time = np.arange(length) * np.arccos(COS_OMEGA)
    x = u * np.cos(time) + v * np.sin(time)
    noise = rng.normal(size=(episodes, length))
    y = np.empty_like(noise)
    y[:, 0] = noise[:, 0]
    for t in range(1, length):
        y[:, t] = RHO * y[:, t - 1] + np.sqrt(1 - RHO ** 2) * noise[:, t]
    return np.stack([x, y], axis=-1)


def four_frame_windows(series):
    """Shape [windows, 4, 2]. Each window lies wholly inside one trajectory."""
    n = series.shape[1] - 3
    return np.stack([series[:, i:i + n] for i in range(4)], axis=2).reshape(-1, 4, 2)


def readout_r2(weights, train, test):
    """Fit x and y from a single scalar encoding with an unpenalized intercept."""
    train, test = train.reshape(-1, 2), test.reshape(-1, 2)
    z_train, z_test = train @ weights, test @ weights
    design = np.column_stack([np.ones(len(z_train)), z_train])
    intercept, slope = np.linalg.lstsq(design, train, rcond=None)[0]
    guess = intercept + z_test[:, None] * slope
    return 1 - ((test - guess) ** 2).sum(axis=0) / ((test - test.mean(axis=0)) ** 2).sum(axis=0)


def train_pair_member(windows, history, phi_degrees, initial_predictor):
    """Jointly learn the scalar encoder and three predictor coefficients."""
    if history not in (1, 3):
        raise ValueError("History must be one or three frames.")
    phi = torch.tensor(np.deg2rad(phi_degrees), dtype=torch.float64, requires_grad=True)
    predictor = torch.tensor(initial_predictor, dtype=torch.float64, requires_grad=True)
    mask = windows.new_tensor([history == 3, history == 3, True])
    optimizer = torch.optim.Adam([phi, predictor], lr=LR)
    for _ in range(STEPS):
        # Both context and target use this trainable unit vector; variance is 1 in population.
        encoder = torch.stack([phi.cos(), phi.sin()])
        z = windows @ encoder
        next_z = z[:, :3] @ (predictor * mask)
        loss = (next_z - z[:, 3]).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    with torch.no_grad():
        encoder = torch.stack([phi.cos(), phi.sin()])
        return encoder.numpy(), (predictor * mask).numpy()


def evaluate(output=HERE / "results"):
    train = trajectories(512, 61703)
    test = trajectories(256, 61704)
    train_windows = torch.from_numpy(four_frame_windows(train))
    test_windows = four_frame_windows(test)
    rows = []
    previous_threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        for i, angle in enumerate(INITIAL_ANGLES):
            seed = 2101 + i
            initial = np.random.default_rng(seed).normal(scale=0.05, size=3)
            for history in (1, 3):
                w, coefficients = train_pair_member(train_windows, history, angle, initial)
                z = test_windows @ w
                residual = z[:, :3] @ coefficients - z[:, 3]
                r2 = readout_r2(w, train, test)
                rows.append(dict(seed=seed, initial_angle_deg=angle, history=history,
                                 weight_x=float(w[0]), weight_y=float(w[1]),
                                 weight_x_squared=float(w[0] ** 2), weight_y_squared=float(w[1] ** 2),
                                 r2_x=float(r2[0]), r2_y=float(r2[1]),
                                 prediction_mse=float(np.mean(residual ** 2)),
                                 predictor_oldest=float(coefficients[0]), predictor_previous=float(coefficients[1]),
                                 predictor_current=float(coefficients[2])))
    finally:
        torch.set_num_threads(previous_threads)

    x, y = test_windows[:, :, 0], test_windows[:, :, 1]
    recurrence_error = np.max(np.abs(x[:, 3] - 2 * COS_OMEGA * x[:, 2] + x[:, 1]))
    assert recurrence_error < 1e-12
    summary = {
        "steps": STEPS, "learning_rate": LR, "train_episodes": len(train), "test_episodes": len(test),
        "train_seed": 61703, "test_seed": 61704, "frames_per_episode": train.shape[1],
        "train_windows": len(train_windows), "test_windows": len(test_windows),
        "cos_omega": COS_OMEGA, "rho": RHO, "initial_angles_deg": list(INITIAL_ANGLES),
        "population_min_mse": {"one_frame": 1 - RHO ** 2, "three_frames": 0.0},
        "test_reference_mse": {"one_frame_y": float(np.mean((y[:, 3] - RHO * y[:, 2]) ** 2)),
                               "three_frames_x": float(np.mean((x[:, 3] - 2 * COS_OMEGA * x[:, 2] + x[:, 1]) ** 2))},
    }
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as scratch:
        folder = Path(scratch)
        with (folder / "controlled_runs.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        (folder / "controlled_summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        for name in ("controlled_runs.csv", "controlled_summary.json"):
            (folder / name).replace(output / name)
    return rows, summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "results")
    args = parser.parse_args()
    runs, _ = evaluate(args.output)
    for run in runs:
        print(f"Start {run['initial_angle_deg']:2d}°, H={run['history']}: "
              f"x share {run['weight_x_squared']:.4f}, test MSE {run['prediction_mse']:.5f}")
