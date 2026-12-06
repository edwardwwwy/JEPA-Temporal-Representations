"""How self-prediction and physical prediction rank the same linear encoder.

Run from the research worktree: python -m research.target_geometry
All risks are population, per-target-coordinate MSE after an optimal linear head.
"""
import numpy as np

from .two_modes import RADIUS, rotation_pair


def position_mix(weight):
    """Unit-variance scalar with the given fraction of variance from the left panel."""
    if not 0 <= weight <= 1:
        raise ValueError("Left variance share must be between 0 and 1.")
    return np.array([[np.sqrt(weight), 0., np.sqrt(1. - weight), 0.]])


def risks(encoder, history, angle2):
    """Predict W S_next or S_next from the last H values of W S, oldest first.

    The stationary state has covariance I. W has orthonormal rows so every code
    coordinate has unit variance and an irreducible innovation variance of 1-r².
    Conditional on code history, the state-error covariance is P. Estimating its
    linear transform W S with another optimal head yields covariance W P W.T.
    """
    w = np.asarray(encoder, dtype=float)
    if w.ndim != 2 or w.shape[1] != 4 or not 1 <= w.shape[0] <= 4:
        raise ValueError("Expected d orthonormal rows with four state coordinates.")
    if not np.allclose(w @ w.T, np.eye(len(w)), atol=1e-10, rtol=0):
        raise ValueError("Encoder rows must be orthonormal.")
    if not isinstance(history, (int, np.integer)) or history < 1:
        raise ValueError("History must be a positive integer.")

    # At stationarity, Cov(S_i, S_j) = F^(i-j) whenever i >= j.
    f = RADIUS * rotation_pair(angle2)
    lag = [np.linalg.matrix_power(f, k) for k in range(history + 1)]
    state_cov = np.block([[lag[i-j] if i >= j else lag[j-i].T
                           for j in range(history)] for i in range(history)])
    project = np.kron(np.eye(history), w)
    past_cov = project @ state_cov @ project.T
    future_past = np.hstack(lag[history:0:-1]) @ project.T
    state_head = np.linalg.solve(past_cov, future_past.T).T
    residual = np.eye(4) - state_head @ future_past.T
    return dict(self_mse=float(np.trace(w @ residual @ w.T) / len(w)),
                state_mse=float(np.trace(residual) / 4))


if __name__ == "__main__":
    candidates = {
        "left position": position_mix(1.),
        "position sum": position_mix(.5),
        "left state": np.eye(4)[:2],
        "both positions": np.eye(4)[[0, 2]],
    }
    print("right angle    H    encoder              self MSE   state MSE")
    for angle in (60, 120):
        for h in (1, 4):
            for label, w in candidates.items():
                row = risks(w, h, angle)
                print(f"{angle:7}°    {h}    {label:17s}  "
                      f"{row['self_mse']:.6f}   {row['state_mse']:.6f}")
