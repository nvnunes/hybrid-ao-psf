"""Shared interpolation file primitives."""

from __future__ import annotations

from collections.abc import Mapping
from copy import deepcopy
from types import MappingProxyType
from typing import Any

import numpy as np
from astropy import units as u
from scipy._lib._array_api import array_namespace
from scipy.interpolate import RBFInterpolator

from .._units import quantity_value

_RBF_KERNEL = "thin_plate_spline"
_AXIS_ATOL = 1.0e-10


class _ReadOnlyRbfInterpolator:
    """Owned, read-only callable wrapper around one fitted SciPy RBF evaluator."""

    __slots__ = ("__interpolator",)

    def __init__(self, interpolator: RBFInterpolator) -> None:
        object.__setattr__(
            self, "_ReadOnlyRbfInterpolator__interpolator", deepcopy(interpolator)
        )
        _make_object_arrays_read_only(self.__interpolator)

    def __call__(self, coordinates: np.ndarray) -> np.ndarray:
        return self.__interpolator(coordinates)

    def _matches_fit(self, other: _ReadOnlyRbfInterpolator) -> bool:
        lhs, rhs = self.__interpolator, other.__interpolator
        return (
            lhs.kernel == rhs.kernel and lhs.epsilon == rhs.epsilon
            and lhs.neighbors is None and rhs.neighbors is None
            and lhs.d_shape == rhs.d_shape and lhs.d_dtype == rhs.d_dtype
            and all(np.array_equal(getattr(lhs, key), getattr(rhs, key)) for key in (
                "y", "powers", "_shift", "_scale", "_coeffs",
            ))
        )

    def __setattr__(self, name: str, value: object) -> None:
        raise AttributeError(
            f"{type(self).__name__} is read-only; cannot set {name!r}."
        )

    def _copy_fit(self) -> RBFInterpolator:
        return deepcopy(self.__interpolator)


def write_fitted_rbf(group, fit: _ReadOnlyRbfInterpolator) -> None:
    """Store the prepared spline's numeric state for evaluation without fitting."""
    rbf = fit._copy_fit()
    if rbf.kernel != _RBF_KERNEL or rbf.neighbors is not None:
        raise ValueError("Only global thin-plate splines can be stored.")
    group.attrs["epsilon"] = rbf.epsilon
    group.attrs["output_shape"] = rbf.d_shape
    for key, values in (
        ("nodes", rbf.y),
        ("samples", rbf.d),
        ("smoothing", rbf.smoothing),
        ("powers", rbf.powers),
        ("shift", rbf._shift),
        ("scale", rbf._scale),
        ("coefficients", rbf._coeffs),
    ):
        group.create_dataset(key, data=values)


def read_fitted_rbf(group) -> _ReadOnlyRbfInterpolator:
    """Bind stored coefficients to the same SciPy evaluation used when fitting."""
    nodes = group["nodes"][...]
    samples = group["samples"][...]
    powers = group["powers"][...]
    shift = group["shift"][...]
    scale = group["scale"][...]
    coefficients = np.asfortranarray(group["coefficients"][...])
    smoothing = group["smoothing"][...]
    output_shape = tuple(int(item) for item in group.attrs["output_shape"])
    epsilon = float(group.attrs["epsilon"])
    if nodes.ndim != 2 or not all(nodes.shape):
        raise ValueError("Invalid spline node array.")
    count, dimensions = nodes.shape
    if (
        powers.ndim != 2 or powers.shape[1] != dimensions
        or not np.issubdtype(powers.dtype, np.integer) or np.any(powers < 0)
        or shift.shape != (dimensions,) or scale.shape != shift.shape
        or samples.shape != (count, int(np.prod(output_shape)))
        or coefficients.shape != (count + len(powers), samples.shape[1])
        or smoothing.shape != (count,) or np.any(smoothing < 0)
        or np.any(scale <= 0) or not np.isfinite(epsilon) or epsilon <= 0
        or any(not np.all(np.isfinite(values)) for values in (
            nodes, samples, shift, scale, coefficients, smoothing,
        ))
    ):
        raise ValueError("Invalid fitted thin-plate spline arrays.")

    # SciPy's public constructor fits new coefficients. Restore its fitted
    # numerical inputs here and leave interpolation arithmetic to SciPy.
    rbf = RBFInterpolator.__new__(RBFInterpolator)
    rbf.y, rbf.d, rbf.powers = nodes, samples, powers
    rbf._shift, rbf._scale, rbf._coeffs = shift, scale, coefficients
    rbf.d_shape, rbf.d_dtype = output_shape, np.float64
    rbf.smoothing, rbf.epsilon = smoothing, epsilon
    rbf.kernel, rbf.neighbors = _RBF_KERNEL, None
    rbf._xp = array_namespace(nodes)
    return _ReadOnlyRbfInterpolator(rbf)


def _make_object_arrays_read_only(value: object) -> None:
    for item in vars(value).values():
        if isinstance(item, np.ndarray):
            item.flags.writeable = False


def make_read_only(value: Any) -> Any:
    """Return recursively owned, read-only file state where applicable."""
    if isinstance(value, u.Quantity):
        data = make_read_only(np.asarray(value))
        return u.Quantity(data, value.unit, dtype=data.dtype, copy=False)
    if isinstance(value, np.ndarray):
        owner = value
        while isinstance(owner, np.ndarray):
            owner = owner.base
        if isinstance(owner, bytes):
            return value.view()
        return np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)
    if isinstance(value, Mapping):
        return MappingProxyType(
            {str(name): make_read_only(item) for name, item in value.items()}
        )
    if isinstance(value, list | tuple):
        return tuple(make_read_only(item) for item in value)
    return value


def interpolator_views(value: Any) -> Any:
    """Share read-only buffers through views with independent metadata."""
    if isinstance(value, u.Quantity):
        return u.Quantity(np.asarray(value), value.unit, dtype=value.dtype, copy=False)
    if isinstance(value, np.ndarray):
        return value.view()
    if isinstance(value, Mapping):
        return MappingProxyType(
            {name: interpolator_views(item) for name, item in value.items()}
        )
    if isinstance(value, tuple):
        return tuple(interpolator_views(item) for item in value)
    return value


def cast_interpolator_value(value: Any, dtype: np.dtype) -> Any:
    """Copy owned physical/numerical state without altering nonfloating metadata."""
    if isinstance(value, u.Quantity):
        return u.Quantity(value.value, value.unit, dtype=dtype, copy=True)
    if isinstance(value, np.ndarray) and value.dtype.kind in "fc":
        target = (
            dtype
            if value.dtype.kind == "f"
            else (np.complex64 if dtype.itemsize == 4 else np.complex128)
        )
        return value.astype(target)
    if isinstance(value, Mapping):
        return {
            name: cast_interpolator_value(item, dtype) for name, item in value.items()
        }
    if isinstance(value, tuple):
        return tuple(cast_interpolator_value(item, dtype) for item in value)
    return value


def zenith_angle_to_airmass(zenith_angle: u.Quantity) -> u.Quantity:
    """Convert zenith angle in degrees to airmass using ``sec(z)``.

    Args:
        zenith_angle: Scalar or array-like zenith angle values in degrees.

    Returns:
        A NumPy array of airmass values with the input shape.
    """

    values = quantity_value(zenith_angle, u.deg, label="zenith_angle")
    return (1.0 / np.cos(np.deg2rad(values))) * u.dimensionless_unscaled


def require_finite_vector(
    value: Any, *, label: str, length: int | None = None, dtype=None
) -> np.ndarray:
    """Return a finite 1-D float vector."""

    vector = np.asarray(value, dtype=dtype).reshape(-1)
    if length is not None and vector.size != int(length):
        raise ValueError(f"{label} must have length {int(length)}, got {vector.size}.")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{label} must contain only finite values.")
    return vector


def require_positive_vector(
    value: Any, *, label: str, length: int | None = None, dtype=None
) -> np.ndarray:
    """Return a finite positive 1-D float vector."""

    vector = require_finite_vector(value, label=label, length=length, dtype=dtype)
    if np.any(vector <= 0.0):
        raise ValueError(f"{label} must contain only values > 0.")
    return vector


def require_pupil(
    value: Any, *, label: str = "tel_pupil", dtype=np.float32
) -> np.ndarray:
    """Return a finite 2-D telescope pupil array."""

    pupil = np.asarray(value, dtype=dtype)
    if pupil.ndim != 2:
        raise ValueError(f"{label} must be a 2-D array; got shape {pupil.shape}.")
    if not np.all(np.isfinite(pupil)):
        raise ValueError(f"{label} must contain only finite values.")
    return pupil


def normalize_psfs(psfs: np.ndarray) -> np.ndarray:
    """Clip negative PSF pixels and normalize each PSF to unit sum."""

    psf_cube = np.maximum(np.asarray(psfs, dtype=np.float32), 0.0)
    totals = np.sum(psf_cube, axis=(-2, -1), dtype=np.float32, keepdims=True)
    if np.any(totals <= 0.0):
        raise ValueError("Cannot normalize PSFs with non-positive total flux.")
    return (psf_cube / totals).astype(np.float32, copy=False)


def validate_psf_array(
    psfs: Any, *, label: str, ndim: int, dtype=np.float32
) -> np.ndarray:
    """Return a finite PSF array with the expected dimensionality."""

    array = np.asarray(psfs, dtype=dtype)
    if array.ndim != ndim:
        raise ValueError(f"{label} must have ndim={ndim}, got shape {array.shape}.")
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{label} must contain only finite values.")
    if np.any(array < 0.0):
        raise ValueError(f"{label} must not contain negative values.")
    return array


def field_coordinates(x: Any, y: Any) -> np.ndarray:
    """Return validated ``(x, y)`` field coordinates."""

    x = require_finite_vector(quantity_value(x, u.arcsec, label="x"), label="x")
    y = require_finite_vector(
        quantity_value(y, u.arcsec, label="y"), label="y", length=x.size
    )
    if x.size == 0:
        raise ValueError("At least one field coordinate is required.")
    return np.column_stack([x, y])


def validate_rectangular_field_coordinates(
    x_axis: Any,
    y_axis: Any,
    coordinates: np.ndarray,
    *,
    label: str,
    atol: float,
) -> None:
    """Validate requested coordinates against rectangular field-axis bounds."""

    x_axis = require_finite_vector(x_axis, label="x_axis")
    y_axis = require_finite_vector(y_axis, label="y_axis")
    coordinates = np.asarray(coordinates, dtype=float)
    x = np.asarray(coordinates[:, 0], dtype=float)
    y = np.asarray(coordinates[:, 1], dtype=float)
    if np.any(x < x_axis[0] - atol) or np.any(x > x_axis[-1] + atol):
        raise ValueError(
            f"requested x coordinate is outside {label} x range [{x_axis[0]}, {x_axis[-1]}]."
        )
    if np.any(y < y_axis[0] - atol) or np.any(y > y_axis[-1] + atol):
        raise ValueError(
            f"requested y coordinate is outside {label} y range [{y_axis[0]}, {y_axis[-1]}]."
        )


def unique_sorted(values: np.ndarray, *, label: str) -> np.ndarray:
    """Return unique sorted axis values with duplicate detection."""

    values = require_finite_vector(values, label=label)
    if values.size == 0:
        raise ValueError(f"{label} must not be empty.")
    # Ten decimal places are below float32 resolution; scaling by 1e10
    # can itself move representable sample points such as 30 or 60.
    rounded = (
        values if values.dtype == np.dtype("float32") else np.round(values, decimals=10)
    )
    unique = np.asarray(sorted({float(value) for value in rounded}), dtype=float)
    return unique


def axis_index(axis: np.ndarray, value: float, *, label: str) -> int:
    """Return the unique index matching ``value`` on ``axis``."""

    matches = np.where(np.isclose(axis, float(value), rtol=0.0, atol=_AXIS_ATOL))[0]
    if matches.size != 1:
        raise ValueError(f"Could not locate {label} value {value}.")
    return int(matches[0])


def interpolation_axis_weights(
    axis: np.ndarray, value: float, *, label: str
) -> list[tuple[int, float]]:
    """Return linear interpolation weights, rejecting out-of-range values."""

    axis = np.asarray(axis).reshape(-1)
    value = axis.dtype.type(value)
    if axis.size == 0:
        raise ValueError(f"{label} axis is empty.")
    if axis.size == 1:
        if np.isclose(value, axis[0], rtol=0.0, atol=_AXIS_ATOL):
            return [(0, 1.0)]
        raise ValueError(
            f"{label}={value} is outside the sampled range [{axis[0]}, {axis[0]}]."
        )
    if value < axis[0] and not np.isclose(value, axis[0], rtol=0.0, atol=_AXIS_ATOL):
        raise ValueError(
            f"{label}={value} is below the sampled range minimum {axis[0]}."
        )
    if value > axis[-1] and not np.isclose(value, axis[-1], rtol=0.0, atol=_AXIS_ATOL):
        raise ValueError(
            f"{label}={value} is above the sampled range maximum {axis[-1]}."
        )
    if np.isclose(value, axis[0], rtol=0.0, atol=_AXIS_ATOL):
        return [(0, 1.0)]
    if np.isclose(value, axis[-1], rtol=0.0, atol=_AXIS_ATOL):
        return [(axis.size - 1, 1.0)]
    upper = int(np.searchsorted(axis, value, side="right"))
    lower = upper - 1
    if np.isclose(axis[lower], value, rtol=0.0, atol=_AXIS_ATOL):
        return [(lower, 1.0)]
    if np.isclose(axis[upper], value, rtol=0.0, atol=_AXIS_ATOL):
        return [(upper, 1.0)]
    weight = float((value - axis[lower]) / (axis[upper] - axis[lower]))
    return [(lower, 1.0 - weight), (upper, weight)]
