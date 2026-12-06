"""Population self-prediction risks for two fixed features under random turns.

Each oscillator starts at stationarity with independent standard normal (x, v).
With radius r, the next state is r times a rotated state plus independent
Gaussian noise with covariance (1 - r²) I. A random turn independently chooses
either sign of the angle with equal probability at each time and for each panel.
"""
from math import cos, radians

from .target_geometry import position_mix, risks
from .two_modes import RADIUS


def reference(mode, history, feature):
    """Return unit-variance risk given code history and its full-state noise floor.

    We use the left oscillator's 60° angle. At 120° the fixed-direction position
    autocovariances alternate in sign relative to 60°, leaving residual variance
    unchanged. Random-direction position risk uses cos²(angle); energy is radial.
    """
    if mode not in ("fixed", "random") or history not in (1, 4):
        raise ValueError("Expected mode fixed/random and an available history of 1 or 4.")
    if feature == "position":
        if mode == "fixed":
            # The full state supplies the missing velocity; only process noise remains.
            innovation = 1 - RADIUS**2
            risk = risks(position_mix(1.), history, angle2=120)["self_mse"]
        else:
            # Averaging the two equally likely turns cancels the velocity term.
            # E[x_next | x, v] = r cos(angle) x, already known from one position.
            risk = innovation = 1 - (RADIUS * cos(radians(60)))**2
    elif feature == "energy":
        # For e = (x² + v² - 2) / 2, E[e_next | x, v] = r² e, for either turn.
        # Var(e) = 1, so its unexplained fraction is 1 - r⁴.
        risk = innovation = 1 - RADIUS**4
    else:
        raise ValueError("Expected position or energy.")
    return dict(self_mse=risk, innovation_mse=innovation, excess_mse=risk - innovation)


if __name__ == "__main__":
    print("mode    history  feature    self MSE  innovation  excess")
    for mode in ("fixed", "random"):
        for history in (1, 4):
            for feature in ("position", "energy"):
                row = reference(mode, history, feature)
                print(f"{mode:6s} {history:8d}  {feature:8s} {row['self_mse']:8.5f}  "
                      f"{row['innovation_mse']:9.5f} {row['excess_mse']:8.5f}")
