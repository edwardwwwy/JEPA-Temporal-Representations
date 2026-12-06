"""Two rotations with either known or independently random turn directions.

Both regimes start at N(0,I) and use exactly the same draws of additive noise
for a given seed. A separate random-number stream supplies the two turn signs.
"""
import numpy as np

from .two_modes import RADIUS, rotation_pair, states as fixed_states


SIGN_STREAM = 82007
ROTATION = rotation_pair(120)
COSINE = np.array([ROTATION[0, 0], ROTATION[2, 2]])
SINE = np.array([ROTATION[1, 0], ROTATION[3, 2]])
NOISE_SD = np.sqrt(1 - RADIUS**2)


def step(state, noise, signs):
    """Advance a (..., oscillator, coordinate) array by one step.

    noise contains *unscaled* standard-normal innovations of the same shape.
    Each element of signs selects the positive or negative turn for one
    oscillator. A negative turn changes the sine terms only.
    """
    state, noise, signs = np.asarray(state), np.asarray(noise), np.asarray(signs)
    if state.shape[-2:] != (2, 2) or noise.shape != state.shape or signs.shape != state.shape[:-1]:
        raise ValueError("Expected matched (...,2,2) state/noise and (...,2) turn signs.")
    if not np.all((signs == 1) | (signs == -1)):
        raise ValueError("Turn directions must be +1 or -1.")
    signed_sine = signs * SINE
    x, v = state[..., 0], state[..., 1]
    rotated = np.stack((COSINE*x - signed_sine*v, signed_sine*x + COSINE*v), axis=-1)
    return RADIUS * rotated + NOISE_SD * noise


def states(episodes, seed, regime, frames=32):
    """Return (episode,time,oscillator,coordinate); both stationary marginals are N(0,I)."""
    if regime == "fixed":
        return fixed_states(episodes, seed, 120, frames=frames)
    if regime != "random":
        raise ValueError("Expected fixed or random turns.")
    rng = np.random.Generator(np.random.PCG64(seed))
    sign_rng = np.random.default_rng(np.random.SeedSequence([seed, SIGN_STREAM]))
    state = rng.standard_normal((episodes, 2, 2))
    path = np.empty((episodes, frames, 2, 2))
    for t in range(frames):
        path[:, t] = state
        if t + 1 < frames:
            noise = rng.standard_normal(state.shape)
            signs = sign_rng.choice((-1, 1), size=state.shape[:-1])
            state = step(state, noise, signs)
    return path
