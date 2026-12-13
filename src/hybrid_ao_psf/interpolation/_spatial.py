"""Shared zero-smoothing thin-plate weights on a sampled field."""

from __future__ import annotations

import h5py
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial.distance import cdist

from ._core import _ReadOnlyRbfInterpolator, read_fitted_rbf, write_fitted_rbf


def _coordinates(nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    center = nodes.mean(axis=0)
    scale = nodes.std(axis=0)
    active = np.flatnonzero(scale > 0)
    if active.size == 2 and np.linalg.matrix_rank((nodes - center) / scale) == 1:
        active = np.array([int(np.argmax(scale))])
    return center[active], scale[active], active


def fit_spatial_spline(nodes: np.ndarray) -> _ReadOnlyRbfInterpolator | None:
    """Fit cardinal weights so one spline can combine every plane and metric."""
    if len(np.unique(nodes, axis=0)) != len(nodes):
        raise ValueError("Duplicate PSF field points.")
    if len(nodes) == 1:
        return None
    center, scale, active = _coordinates(nodes)
    return _ReadOnlyRbfInterpolator(
        RBFInterpolator(
            (nodes[:, active] - center) / scale,
            np.eye(len(nodes)),
            kernel="thin_plate_spline",
            degree=1,
            smoothing=0,
        )
    )


def spatial_weights(
    nodes: np.ndarray,
    spline: _ReadOnlyRbfInterpolator | None,
    positions: np.ndarray,
    *,
    tolerance: float,
) -> np.ndarray:
    """Evaluate weights and return exact cardinal weights at sampled positions."""
    if spline is None:
        return np.ones((len(positions), 1))
    center, scale, active = _coordinates(nodes)
    weights = spline((positions[:, active] - center) / scale)
    distances = cdist(positions, nodes, metric="chebyshev")
    nearest = np.argmin(distances, axis=1)
    rows = np.flatnonzero(distances[np.arange(len(positions)), nearest] <= tolerance)
    weights[rows] = 0.0
    weights[rows, nearest[rows]] = 1.0
    return weights


def validate_spatial_spline(
    nodes: np.ndarray, spline: _ReadOnlyRbfInterpolator | None
) -> None:
    if not len(nodes) or len(np.unique(nodes, axis=0)) != len(nodes):
        raise ValueError("PSF field positions must be nonempty and unique.")
    if len(nodes) == 1 and spline is None:
        return
    if len(nodes) == 1 or spline is None:
        raise ValueError(
            "A spatial spline is required for multiple PSF field positions."
        )
    fit = spline._copy_fit()
    center, scale, active = _coordinates(nodes)
    if (
        np.any(fit.smoothing)
        or not np.array_equal(fit.y, (nodes[:, active] - center) / scale)
        or not np.array_equal(fit.d, np.eye(len(nodes)))
        or np.max(fit.powers.sum(axis=1)) != 1
    ):
        raise ValueError(
            "Stored spatial spline does not match the PSF field positions."
        )


def read_spatial_spline(group: h5py.Group) -> _ReadOnlyRbfInterpolator | None:
    return read_fitted_rbf(group["spline"]) if "spline" in group else None


def write_spatial_spline(
    group: h5py.Group, spline: _ReadOnlyRbfInterpolator | None
) -> None:
    if spline is not None:
        write_fitted_rbf(group.create_group("spline"), spline)
