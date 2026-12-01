"""Rectangular construction and feedback normalization of measured tables."""

from dataclasses import dataclass

import numpy as np
from ao_core.models.control import state_matrix

FUNCTIONS = {
    "C_t_t": (False, False, "mas2"),
    "C_Tc_Tc": (True, True, "nm2"),
    "C_t_Tc": (False, True, "mas nm"),
    "C_Tt_Tc": (True, True, "mas nm"),
    "C_Tt_Tt": (True, True, "mas2"),
    "C_t_Tt": (False, True, "mas2"),
}
NORMALIZATION = {
    name: "b1*b2" if left else "b2" if right else "none"
    for name, (left, right, _) in FUNCTIONS.items()
}


def component_shape(name: str, coma_components: int) -> tuple[int, int]:
    """Return the trailing tilt/OPD component counts for one covariance table."""
    first, second = name[2:].split("_")
    return tuple(coma_components if signal == "Tc" else 2 for signal in (first, second))


@dataclass(frozen=True)
class FilterSettings:
    """The declared fixed integrator and common PH covariance window.

    Feedback strengths must be positive with stable scalar transitions.
    Discard is a saved-frame count, shared by all six functions.
    """

    strengths: tuple[float, ...] = tuple(np.arange(2, 21) / 10)
    gain: float = 0.3
    delay: int = 2
    discard: int = 285

    def __post_init__(self):
        b = np.asarray(self.strengths, float)
        if (
            b.ndim != 1
            or len(b) < 2
            or not np.isfinite(b).all()
            or np.any(b <= 0)
            or np.any(np.diff(b) <= 0)
        ):
            raise ValueError("Feedback values must be increasing, finite and positive")
        if (
            not np.isfinite(self.gain)
            or self.gain <= 0
            or not isinstance(self.delay, int)
            or self.delay < 1
            or not isinstance(self.discard, int)
            or self.discard < 0
        ):
            raise ValueError("Invalid integrator gain, delay or saved-frame cut")
        if any(
            max(abs(np.linalg.eigvals(state_matrix(self.gain, self.delay, value)))) >= 1
            for value in b
        ):
            raise ValueError("Unstable scalar feedback response")

    def record(self) -> dict:
        return {
            "strengths": list(self.strengths),
            "gain": self.gain,
            "delay": self.delay,
            "discard": self.discard,
            "initialization": "first-input equilibrium",
            "centring": "pooled PH/time mean",
            "covariance_divisor": "retained frame count",
            "ph_weight": "equal",
        }


def rectangular_mapping(
    positions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Map the full rectangular grid to the nearest measured points.

    Use one common map for both variables and all covariance blocks. Ties follow
    rectangular y/x order, matching the established science-PSF fill convention.
    """
    positions = np.asarray(positions)
    xs, ys = np.unique(positions[:, 0]), np.unique(positions[:, 1])
    if len(xs) < 2 or len(ys) < 2:
        raise ValueError("Covariance spatial grid needs at least two points per axis")
    grid = np.full((len(xs), len(ys)), -1, int)
    for index, point in enumerate(positions):
        ix, iy = np.searchsorted(xs, point[0]), np.searchsorted(ys, point[1])
        if grid[ix, iy] >= 0:
            raise ValueError("Duplicate measured field coordinate")
        grid[ix, iy] = index
    measured = grid >= 0
    valid_yx = np.argwhere(measured.T)
    vy, vx = valid_yx.T
    for ix, iy in np.argwhere(~measured):
        distance = (xs[vx] - xs[ix]) ** 2 + (ys[vy] - ys[iy]) ** 2
        nearest = np.argmin(distance)
        grid[ix, iy] = grid[vx[nearest], vy[nearest]]
    return xs, ys, grid, measured


def normalize_feedback(name, values, strengths):
    """Multiply by one scalar feedback strength per filtered component."""
    left, right, _ = FUNCTIONS[name]
    for index in range(left + right):
        shape = [1] * values.ndim
        shape[2 + index] = len(strengths)
        values *= strengths.reshape(shape)
    return values


def rectangular_tables(native: dict, *, names=FUNCTIONS) -> dict:
    """Fill and normalize six measured tables with the common linear field map."""
    xs, ys, mapping, mask = rectangular_mapping(native["positions_arcsec"])
    b = native["strengths"]
    result = {}
    for name in names:
        values = native[name][
            mapping.reshape(-1)[:, None], mapping.reshape(-1)[None, :]
        ]
        normalize_feedback(name, values, b)
        result[name] = values.reshape(
            len(xs), len(ys), len(xs), len(ys), *values.shape[2:]
        )
    return {
        **result,
        "x_arcsec": xs,
        "y_arcsec": ys,
        "strengths": b,
        "measured_mask": mask,
        "source_mapping": mapping,
    }
