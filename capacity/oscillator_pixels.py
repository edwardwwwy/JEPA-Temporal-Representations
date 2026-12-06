"""Single-frame images and physical readouts for a noisy oscillator in phase space."""
import numpy as np

from capacity.phase_energy import centered_energy, states


SIZE, LIMIT = 16, 4.0


def physics(state):
    """Return x, v, centered energy. Only the evaluation code needs these labels."""
    return np.concatenate((state, centered_energy(state)[..., None]), axis=-1)


def render(state):
    """Draw one unit-brightness point per image. Columns represent x and rows v."""
    xy = np.clip(state.reshape(-1, 2), -LIMIT, LIMIT)
    xy = (xy + LIMIT) * ((SIZE - 1) / (2 * LIMIT))
    lower = np.minimum(xy.astype(np.intp), SIZE - 2)
    dx, dv = (xy - lower).T
    col, row = lower.T
    images = np.zeros((len(xy), SIZE, SIZE), dtype=np.float32)
    i = np.arange(len(xy))
    images[i, row, col] = (1 - dx) * (1 - dv)
    images[i, row, col+1] = dx * (1 - dv)
    images[i, row+1, col] = (1 - dx) * dv
    images[i, row+1, col+1] = dx * dv
    return images.reshape(*state.shape[:-1], SIZE, SIZE)


def _r2(truth, prediction):
    residual = np.sum((prediction - truth) ** 2, axis=0)
    variation = np.sum((truth - np.mean(truth, axis=0)) ** 2, axis=0)
    if np.any(variation == 0):
        raise ValueError("R² requires nonconstant test labels.")
    return 1 - residual / variation


def oracle_scores(state_test, pixels_test):
    """Invert the image centroid, then score against original (unclipped) states."""
    if pixels_test.shape != (*state_test.shape[:-1], SIZE, SIZE):
        raise ValueError("Images must have the same leading axes as the oscillator states.")
    pixels = pixels_test.reshape(-1, SIZE, SIZE)
    scale = np.linspace(-LIMIT, LIMIT, SIZE)
    columns = pixels.sum(axis=1, dtype=float)
    rows = pixels.sum(axis=2, dtype=float)
    total = columns.sum(axis=1)
    if np.any(total <= 0):
        raise ValueError("The centroid requires a positive total brightness.")
    recovered = np.column_stack((columns @ scale, rows @ scale)) / total[:, None]
    truth = state_test.reshape(-1, 2)
    x, v, energy = _r2(physics(truth), physics(recovered))
    clipped = np.any(np.abs(truth) > LIMIT, axis=1).mean()
    return dict(r2_x=float(x), r2_v=float(v), r2_energy=float(energy),
                clipped_frame_fraction=float(clipped))


def _design(z, state):
    if z.shape == state.shape[:-1]:
        z = z[..., None]
    if z.shape[:-1] != state.shape[:-1] or state.shape[-1] != 2:
        raise ValueError("Require one encoding for each state, aligned over all frames.")
    z = z.reshape(-1, z.shape[-1])
    return np.column_stack((np.ones(len(z)), z))


def physical_probe(z_cal, state_cal, z_test, state_test):
    """Read labels from frozen codes and select a signed phase direction on calibration data."""
    calibration = _design(z_cal, state_cal)
    labels = physics(state_cal).reshape(-1, 3)
    coef = np.linalg.lstsq(calibration, labels, rcond=None)[0]

    # A rotation of both phase axes changes no physics. Choose the direction with
    # greatest fitted variance on calibration frames before projecting test states.
    fitted_phase = calibration @ coef[:, :2]
    centered = fitted_phase - fitted_phase.mean(axis=0)
    _, vectors = np.linalg.eigh(centered.T @ centered)
    axis = vectors[:, -1]
    if axis[np.argmax(np.abs(axis))] < 0:
        axis = -axis

    prediction = _design(z_test, state_test) @ coef
    truth = physics(state_test).reshape(-1, 3)
    x, v, energy = _r2(truth, prediction)
    phase = _r2(truth[:, :2] @ axis, prediction[:, :2] @ axis)
    return dict(r2_phase=float(phase), r2_energy=float(energy), r2_x=float(x),
                r2_v=float(v), r2_plane=float((x+v) / 2),
                phase_axis_x=float(axis[0]), phase_axis_v=float(axis[1]))
