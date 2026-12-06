"""Two noisy planar rotations, their pixel panels, and physical prediction references.

State coordinates are (x1, v1, x2, v2). All references predict all four coordinates
one step beyond the last observed image. Run `python -m research.two_modes` for the
population results; this module needs no training or external data.
"""
import numpy as np

from capacity.oscillator_pixels import render


RADIUS = 0.8


def rotation_pair(angle2):
    """Act on column states. Angles are measured in degrees."""
    matrix = np.zeros((4, 4))
    for start, degrees in ((0, 60), (2, angle2)):
        angle = np.deg2rad(degrees)
        c, s = np.cos(angle), np.sin(angle)
        matrix[start:start+2, start:start+2] = [[c, -s], [s, c]]
    return matrix


def states(episodes, seed, angle2, frames=32):
    """Return [episode,time,oscillator,coordinate]. Angles share the same noise draws."""
    rng = np.random.Generator(np.random.PCG64(seed))
    state = rng.standard_normal((episodes, 2, 2))
    path = np.empty((episodes, frames, 2, 2))
    transition = RADIUS * rotation_pair(angle2)
    noise_sd = np.sqrt(1 - RADIUS**2)
    for t in range(frames):
        path[:, t] = state
        if t + 1 < frames:
            noise = rng.standard_normal(state.shape)
            mean = state.reshape(episodes, 4) @ transition.T
            state = mean.reshape(episodes, 2, 2) + noise_sd * noise
    return path


def panels(state):
    """Show oscillator 1 on the left and oscillator 2 on the right, in one image."""
    if state.shape[-2:] != (2, 2):
        raise ValueError("Expected two (position, velocity) pairs per observation.")
    return np.concatenate((render(state[..., 0, :]), render(state[..., 1, :])), axis=-1)


def reference(d, h, angle2):
    """Compare fixed position encodings at H observed times 0..H-1, targeting S_H.

    In the clean reference, S0 has covariance I and the dynamics are undamped,
    noiseless rotations. The unobserved directions keep unit variance.
    In the stochastic reference, r=.8 and innovation covariance is (1-r²)I, so
    the stationary state covariance stays I. Both MSEs are averaged over four
    unit-variance physical target coordinates. Neither encoder is trained.
    """
    if d not in (1, 2) or h < 1:
        raise ValueError("Use a one- or two-coordinate observation and positive history.")
    position = np.eye(4)[[0, 2]]
    observe = position.sum(axis=0, keepdims=True) / np.sqrt(2) if d == 1 else position
    rotation = rotation_pair(angle2)
    observability = np.vstack([observe @ np.linalg.matrix_power(rotation, i) for i in range(h)])
    rank = int(np.linalg.matrix_rank(observability))
    # The next rotation preserves length, so the conditional total residual
    # variance equals the number of unobserved directions in the initial state.
    clean_mse = (4-rank) / 4

    transition = RADIUS * rotation
    # For i >= j, Cov(S_i, S_j) = F^(i-j), from independent innovations and Cov(S_j)=I.
    lags = [np.linalg.matrix_power(transition, i) for i in range(h+1)]
    observed_lags = [observe @ lag @ observe.T for lag in lags]
    cov_history = np.block([
        [observed_lags[i-j] if i >= j else observed_lags[j-i].T for j in range(h)]
        for i in range(h)
    ])
    target_to_history = np.hstack([lags[h-i] @ observe.T for i in range(h)])
    slope = target_to_history @ np.linalg.pinv(cov_history, hermitian=True)
    residual = np.eye(4) - slope @ target_to_history.T
    by_coordinate = np.diag(residual)
    return dict(dimension=d, history=h, angle2=angle2, clean_rank=rank, clean_mse=clean_mse,
                stationary_mse=float(by_coordinate.mean()),
                stationary_mse_by_coordinate=by_coordinate.tolist(), innovation_mse=1-RADIUS**2)


if __name__ == "__main__":
    print("angle2  d  H  clean rank  clean MSE  stochastic MSE")
    for angle2 in (60, 120):
        for d in (1, 2):
            for h in (1, 4):
                row = reference(d, h, angle2)
                print(f"{angle2:6d} {d:2d} {h:2d} {row['clean_rank']:11d} "
                      f"{row['clean_mse']:10.4f} {row['stationary_mse']:15.6f}")
