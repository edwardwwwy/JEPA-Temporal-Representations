"""Select position or centered energy by forecasting one scalar oscillator encoding.

Run at the repository root: python -m capacity.phase_energy
"""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


HERE = Path(__file__).resolve().parent
RADIUS = 0.8
THETA = np.pi / 3


def states(episodes, seed, frames=32):
    """Generate stationary noisy rotations. Last axis is (position, velocity)."""
    rng = np.random.default_rng(seed)
    rotation = np.array([[np.cos(THETA), -np.sin(THETA)], [np.sin(THETA), np.cos(THETA)]])
    state = rng.normal(size=(episodes, 2))
    path = np.empty((episodes, frames, 2))
    for t in range(frames):
        path[:, t] = state
        if t + 1 < frames:
            noise = rng.normal(size=state.shape)
            state = RADIUS * (state @ rotation.T) + np.sqrt(1 - RADIUS ** 2) * noise
    return path


def centered_energy(state):
    return (np.sum(state ** 2, axis=-1) - 2) / 2


def oscillator(episodes, seed, frames=32):
    """Return position and centered energy for stationary noisy rotations."""
    path = states(episodes, seed, frames)
    return np.stack((path[..., 0], centered_energy(path)), axis=-1)


def population_risk(angle_deg, history):
    """Exact best linear forecast MSE for this fixed encoder and head length."""
    phi = np.deg2rad(angle_deg)
    lag = np.arange(3)
    gamma = (np.cos(phi) ** 2 * RADIUS ** lag * np.cos(lag * THETA)
             + np.sin(phi) ** 2 * RADIUS ** (2 * lag))
    if history == 1:
        return float(gamma[0] - gamma[1] ** 2 / gamma[0])
    if history != 2:
        raise ValueError("History length must be one or two.")
    covariance = np.array([[gamma[0], gamma[1]], [gamma[1], gamma[0]]])
    to_future = gamma[[2, 1]]
    coefficients = np.linalg.solve(covariance, to_future)
    return float(gamma[0] - to_future @ coefficients)


def encode(features, angle_deg):
    phi = np.deg2rad(angle_deg)
    return np.cos(phi) * features[..., 0] + np.sin(phi) * features[..., 1]


def design(z, history):
    """The common targets have indices 2..31. Include an intercept in each head."""
    current = z[:, 1:-1].ravel()
    columns = [np.ones_like(current)]
    if history == 2:
        columns.append(z[:, :-2].ravel())
    elif history != 1:
        raise ValueError("History length must be one or two.")
    columns.append(current)
    return np.column_stack(columns), z[:, 2:].ravel()


def fit_head(z, history):
    x, target = design(z, history)
    weights = np.linalg.lstsq(x, target, rcond=None)[0]
    return weights, float(np.mean((x @ weights - target) ** 2))


def single_frame_r2(z_train, train, z_test, test):
    train_design = np.column_stack([np.ones(z_train.size), z_train.ravel()])
    coef = np.linalg.lstsq(train_design, train.reshape(-1, 2), rcond=None)[0]
    truth = test.reshape(-1, 2)
    error = coef[0] + z_test.reshape(-1, 1) * coef[1] - truth
    return 1 - (error ** 2).sum(axis=0) / ((truth - truth.mean(axis=0)) ** 2).sum(axis=0)


def evaluate(output=HERE / "results"):
    train = oscillator(4096, seed=81501)
    search = []
    for angle in range(-90, 90):
        z = encode(train, angle)
        for history in (1, 2):
            _, mse = fit_head(z, history)
            search.append(dict(history=history, angle_deg=angle, train_mse=mse))
    selected = {}
    for h in (1, 2):
        candidates = (r for r in search if r["history"] == h)
        selected[h] = min(candidates, key=lambda row: row["train_mse"])["angle_deg"]

    # Only now generate held-out trajectories. Each fixed encoder gets both heads.
    test = oscillator(2048, seed=81502)
    runs = []
    for selected_with, angle in selected.items():
        z_train, z_test = encode(train, angle), encode(test, angle)
        r2 = single_frame_r2(z_train, train, z_test, test)
        for h in (1, 2):
            head, train_mse = fit_head(z_train, h)
            design_test, actual = design(z_test, h)
            mse = np.mean((design_test @ head - actual) ** 2)
            runs.append(dict(selected_with_history=selected_with, fitted_head_history=h, angle_deg=angle,
                             train_mse=train_mse, prediction_mse=float(mse),
                             r2_position=float(r2[0]), r2_energy=float(r2[1]),
                             head_intercept=float(head[0]), head_previous=float(head[-2]) if h == 2 else 0.0,
                             head_current=float(head[-1])))

    summary = dict(radius=RADIUS, rotation_deg=60, train_seed=81501, test_seed=81502,
                   train_episodes=len(train), test_episodes=len(test), frames_per_episode=32,
                   train_windows=len(train) * 30, test_windows=len(test) * 30,
                   encoder_angles_degrees="integers -90 to 89 inclusive", selected_angle_deg=selected,
                   population_mse={key: [population_risk(angle, h) for h in (1, 2)]
                                   for key, angle in (("position", 0), ("energy", -90))})
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as tmp:
        staging = Path(tmp)
        for name, rows in (("phase_energy_search.csv", search), ("phase_energy_runs.csv", runs)):
            with (staging / name).open("w", newline="", encoding="utf8") as stream:
                writer = csv.DictWriter(stream, fieldnames=rows[0])
                writer.writeheader()
                writer.writerows(rows)
        (staging / "phase_energy_summary.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf8")
        for file in staging.iterdir():
            file.replace(output / file.name)
    return runs, summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--output", type=Path, default=HERE / "results")
    runs, summary = evaluate(cli.parse_args().output)
    print("Linear population risk [one, two frames]:", summary["population_mse"])
    for row in runs:
        print(f"H={row['selected_with_history']} encoder ({row['angle_deg']}°), "
              f"H={row['fitted_head_history']} head: MSE {row['prediction_mse']:.6f}, "
              f"single-frame R² x={row['r2_position']:.5f}, E={row['r2_energy']:.5f}")
