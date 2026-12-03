"""Measured gain/variance interpolation and reusable paired noise samples."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Literal

import numpy as np
from ao_core.models.control import FixedGainIntegrator
from astropy import units as u
from numpy.typing import ArrayLike, DTypeLike, NDArray
from scipy.interpolate import RegularGridInterpolator

from .._units import _angle, _quantity
from .._validation import coarsest_precision, snap_coordinate_range, validate_psf_dtype
from .contracts import (
    CalibrationPhotometry,
    _controller_at_precision,
    _PhysicalRecord,
)
from .sensing_grid import calibration_magnitude_intervals


def _immutable_array(value, dtype=None):
    value = np.ascontiguousarray(value, dtype=dtype)
    return np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)


@dataclass(frozen=True, kw_only=True, eq=False)
class SensingPrediction(_PhysicalRecord):
    """Per-NGS local response and conditional noise for supplied physical inputs.

    Attributes:
        dtype: Real calculation/state precision, float32 by default or float64.
        gain: Positive dimensionless scalar gains, shape (NGS,).
        variance: Positive per-axis angular noise variances, matching gain.
    """

    gain: u.Quantity
    variance: u.Quantity

    dtype: DTypeLike = field(default=np.float32, kw_only=True)

    def __post_init__(self):
        object.__setattr__(self, "dtype", validate_psf_dtype(self.dtype))
        gain = _quantity(self.gain, u.one, "gain", 1, dtype=self.dtype)
        variance = _quantity(self.variance, u.mas**2, "variance", 1, dtype=self.dtype)
        if (
            gain.shape != variance.shape
            or np.any(gain.value <= 0)
            or np.any(variance.value <= 0)
        ):
            raise ValueError("aligned positive sensing gain/variance required")
        object.__setattr__(self, "gain", gain)
        object.__setattr__(self, "variance", variance)


# Fitted response and physical queries


@dataclass(frozen=True, init=False, eq=False)
class SensingResponseModel:
    """Immutable gain/log-variance tables over measured position/magnitude/airmass.

    Built by build_sensing_response; complete runtime persistence belongs to
    SensingModel after the noise-shape fit. Queries use physical positions,
    magnitudes and viewing angle. Unmeasured grid points, magnitude gaps and spatial
    or airmass extrapolation are rejected. No corner truth is invented.
    """

    _arrays: Mapping
    _interpolators: tuple
    _controller: FixedGainIntegrator
    _photometry: CalibrationPhotometry
    _field_radius: u.Quantity
    _intervals: np.ndarray
    _producer_dtype: np.dtype | None
    _grid_precision: np.dtype

    def __init__(self):
        raise TypeError("Use build_sensing_response or load_sensing_calibration")

    @classmethod
    def from_samples(
        cls, *, zenith, x, y, magnitude, gain, variance, measured_mask,
        controller, photometry, field_radius, intervals=None,
        producer_dtype=None, grid_precision=None,
    ) -> SensingResponseModel:
        """Fit gain and positive angular variance in mas² on the physical grid."""
        measured = measured_mask if variance.ndim == measured_mask.ndim else measured_mask[..., None]
        log_variance = np.zeros_like(variance)
        np.log(variance, out=log_variance, where=measured)
        return cls._from_arrays(
            {
                "zenith_deg": zenith,
                "airmass": 1 / np.cos(np.deg2rad(zenith)),
                "x_arcsec": x,
                "y_arcsec": y,
                "magnitude": magnitude,
                "gain": gain,
                "log_variance_mas2": log_variance,
                "measured_mask": measured_mask,
            },
            controller, photometry, field_radius, intervals,
            producer_dtype=producer_dtype, grid_precision=grid_precision,
        )

    @classmethod
    def _from_arrays(
        cls,
        arrays: Mapping[str, NDArray],
        controller: FixedGainIntegrator,
        photometry: CalibrationPhotometry,
        field_radius: u.Quantity,
        intervals: ArrayLike | None,
        producer_dtype: DTypeLike | None = None,
        grid_precision: DTypeLike | None = None,
    ) -> SensingResponseModel:
        """Validate and own fitted response tables for build, load, and preparation.

        Args:
            arrays: Airmass and matching zenith in degrees, x/y in arcseconds,
                and magnitude values. The dimensionless gain, natural log of
                variance in mas squared, and Boolean measured mask
                have axis order ``(airmass, x, y, magnitude)``. Gain and
                log variance can add an axis ordered (one NGS, multiple NGS).
            controller: Fixed integrator used during calibration.
            photometry: Calibration magnitude and photon-count convention.
            field_radius: Positive scalar angular radius of the calibration.
            intervals: Supported magnitude intervals as ``(lower, upper)``
                pairs in magnitudes, or None to infer intervals from the measured magnitudes.
            producer_dtype: Original calibration precision, if recorded.
            grid_precision: Coarsest precision already retained for grid
                comparisons. The model uses the coarsest of this, producer
                precision, and the current gain dtype.

        Returns:
            A response model with read-only copies of the tables and magnitude
            intervals. The gain table determines the calculation precision.

        Raises:
            TypeError: If the controller, photometry, or angular radius has the
                wrong type.
            ValueError: If the grid, tables, mask, radius, intervals, or
                precision are inconsistent.
        """
        dtype = validate_psf_dtype(arrays["gain"].dtype)
        grid_precision = coarsest_precision(dtype, producer_dtype, grid_precision)
        expected = {
            "airmass",
            "zenith_deg",
            "x_arcsec",
            "y_arcsec",
            "magnitude",
            "gain",
            "log_variance_mas2",
            "measured_mask",
        }
        if set(arrays) != expected:
            raise ValueError("unexpected sensing interpolation arrays")
        axes = tuple(
            np.asarray(arrays[key])
            for key in ("airmass", "x_arcsec", "y_arcsec", "magnitude")
        )
        if any(
            a.ndim != 1
            or not len(a)
            or a.dtype.kind not in "fiu"
            or not np.isfinite(a).all()
            or np.any(np.diff(a) <= 0)
            for a in axes
        ):
            raise ValueError("finite increasing sensing interpolation axes required")
        if any(len(a) < 2 for a in axes[1:]):
            raise ValueError(
                "at least two points per spatial and magnitude axis required"
            )
        angles = np.asarray(arrays["zenith_deg"])
        if (
            angles.shape != axes[0].shape
            or not np.isfinite(angles).all()
            or np.any(angles < 0)
            or np.any(angles >= 90)
            or np.any(np.diff(angles) <= 0)
            or not np.allclose(
                axes[0],
                1 / np.cos(np.deg2rad(angles)),
                rtol=max(1e-12, 4 * np.finfo(grid_precision).eps),
                atol=0,
            )
        ):
            raise ValueError("measured sensing zenith/airmass axes disagree")
        shape = tuple(len(a) for a in axes)
        gain, log_variance, measured_mask = (
            np.asarray(arrays[key])
            for key in ("gain", "log_variance_mas2", "measured_mask")
        )
        if (
            gain.shape not in (shape, (*shape, 2))
            or log_variance.shape != gain.shape
            or measured_mask.shape != shape
            or not np.isfinite(gain).all()
            or not np.isfinite(log_variance).all()
            or measured_mask.dtype != bool
            or not np.any(measured_mask)
            or np.any(gain[measured_mask] <= 0)
        ):
            raise ValueError("invalid measured sensing table values")
        if not isinstance(controller, FixedGainIntegrator) or not isinstance(
            photometry, CalibrationPhotometry
        ):
            raise TypeError("typed controller and photometry required")
        radius = _quantity(field_radius, u.arcsec, "field_radius", 0, dtype=dtype)
        if radius.value <= 0:
            raise ValueError("field_radius must be positive")
        intervals = np.array(
            calibration_magnitude_intervals(axes[3], intervals), dtype=dtype
        )
        saved = MappingProxyType(
            {key: _immutable_array(value) for key, value in arrays.items()}
        )
        result = object.__new__(cls)
        for name, value in (
            ("_arrays", saved),
            ("_grid_precision", grid_precision),
            (
                "_producer_dtype",
                None if producer_dtype is None else validate_psf_dtype(producer_dtype),
            ),
            ("_controller", _controller_at_precision(controller, dtype)),
            ("_photometry", photometry),
            ("_field_radius", radius),
            ("_intervals", _immutable_array(intervals)),
        ):
            object.__setattr__(result, name, value)
        frozen_axes = tuple(
            saved[key] for key in ("airmass", "x_arcsec", "y_arcsec", "magnitude")
        )
        object.__setattr__(
            result,
            "_interpolators",
            tuple(
                RegularGridInterpolator(
                    frozen_axes,
                    saved[key].astype(dtype) if key == "measured_mask" else saved[key],
                    bounds_error=True,
                )
                for key in ("gain", "log_variance_mas2", "measured_mask")
            ),
        )
        return result

    @property
    def dtype(self) -> np.dtype:
        """Precision of the loaded or prepared sensor table."""
        return self._arrays["gain"].dtype

    @property
    def producer_dtype(self) -> np.dtype | None:
        """Recorded calibration precision; None for unlabelled older products."""
        return self._producer_dtype

    @property
    def grid_precision(self) -> np.dtype:
        """Coarsest coordinate precision retained through preparation and loading."""
        return self._grid_precision

    @property
    def controller(self) -> FixedGainIntegrator:
        """Return the fixed numerical controller on which the shape calibration rests."""
        return self._controller

    @property
    def photometry(self) -> CalibrationPhotometry:
        """Return the incident photon-count zeropoint used for the calibration."""
        return self._photometry

    @property
    def field_radius(self) -> u.Quantity:
        """Return the declared calibrated circular field radius."""
        return self._field_radius.view()

    @property
    def magnitude_intervals(self) -> u.Quantity:
        """Return disjoint measured intervals, including any deliberate gaps."""
        return u.Quantity(self._intervals, u.mag, copy=False)

    @property
    def zenith_angles(self) -> u.Quantity:
        """Return the measured zenith angles in degrees."""
        return u.Quantity(self._arrays["zenith_deg"], u.deg, copy=False)

    @property
    def x(self) -> u.Quantity:
        """Return rectangular Cartesian x coordinates in arcseconds."""
        return u.Quantity(self._arrays["x_arcsec"], u.arcsec, copy=False)

    @property
    def y(self) -> u.Quantity:
        """Return rectangular Cartesian y coordinates in arcseconds."""
        return u.Quantity(self._arrays["y_arcsec"], u.arcsec, copy=False)

    @property
    def magnitudes(self) -> u.Quantity:
        """Return the measured magnitude values in the photometric convention."""
        return u.Quantity(self._arrays["magnitude"], u.mag, copy=False)

    @property
    def gain_table(self) -> u.Quantity:
        """Return dimensionless gain on (airmass,x,y,magnitude), masked elsewhere."""
        return u.Quantity(self._arrays["gain"], u.one, copy=False)

    @property
    def variance_table(self) -> u.Quantity:
        """Return per-axis variance in mas squared on the rectangular calibration grid.

        Values outside measured_mask are numerical scaffolding, not measurements.
        """
        return np.exp(self._arrays["log_variance_mas2"]) * u.mas**2

    @property
    def measured_mask(self) -> np.ndarray:
        """Return a read-only Boolean mask of measured points on the rectangular grid."""
        return self._arrays["measured_mask"].view()

    def prepare(self, *, dtype: DTypeLike = np.float32) -> SensingResponseModel:
        """Copy runtime state and preserve the original producer precision.

        Args:
            dtype: Numerical precision, either float32 or float64.

        Returns:
            A separate gain and noise-variance provider at the requested precision.

        Raises:
            ValueError: If the precision is unsupported or conversion invalidates the calibrated range.
        """
        dtype = validate_psf_dtype(dtype)
        arrays = {
            key: value.astype(dtype) if value.dtype.kind == "f" else value.copy()
            for key, value in self._arrays.items()
        }
        return self._from_arrays(
            arrays,
            replace(self.controller, dtype=dtype),
            replace(self.photometry, dtype=dtype),
            self.field_radius,
            self._intervals.astype(dtype),
            self.producer_dtype,
            self.grid_precision,
        )

    def predict(
        self,
        *,
        positions: u.Quantity,
        magnitudes: u.Quantity,
        zenith_angle: u.Quantity,
        family: Literal["single", "multi"] | None = None,
    ) -> SensingPrediction:
        """Interpolate local scalar gain and per-axis variance for one NGS list.

        positions is (N,2); magnitudes is length N or a scalar shared by all NGS.
        Viewing angle is scalar. Enforce measured intervals, field radius,
        rectangular bounds and measurements at every nonzero-weight grid point.

        Args:
            positions: Cartesian angular x/y coordinates with shape ``(NGS, 2)``.
            magnitudes: One magnitude per coordinate, or a scalar for all positions.
            zenith_angle: Common angular viewing coordinate.
            family: Asterism family for all queried stars. The default
                selects the family from the number of supplied stars.

        Returns:
            Gain and per-axis angular noise variance in input order.

        Raises:
            TypeError: If a physical input lacks its required quantity.
            ValueError: If a query is invalid, outside calibrated range or needs an
                unmeasured grid point.
        """
        if family not in (None, "single", "multi"):
            raise ValueError("family must be 'single' or 'multi'")
        precision = self.grid_precision
        positions = _quantity(positions, u.arcsec, "positions", 2, dtype=self.dtype)
        angle = _angle(zenith_angle, dtype=self.dtype)
        if positions.shape[1] != 2:
            raise ValueError("positions must have shape (N,2)")
        if not isinstance(magnitudes, u.Quantity):
            raise TypeError("magnitudes must be a physical quantity")
        mag = np.asarray(magnitudes.to_value(u.mag), dtype=self.dtype)
        if (
            mag.dtype.kind not in "fiu"
            or not np.isfinite(mag).all()
            or mag.shape not in ((), (len(positions),))
        ):
            raise ValueError("finite scalar or per-NGS magnitudes required")
        mag = np.broadcast_to(mag, (len(positions),))
        if np.any(
            np.linalg.norm(positions.value, axis=1)
            > self.field_radius.value
            + max(1e-8, 4 * np.finfo(precision).eps * self.field_radius.value)
        ):
            raise ValueError("position outside calibrated sensing field range")
        allowed = np.zeros(len(positions), bool)
        for low, high in self._intervals:
            bound = max(
                1e-10, 2 * np.finfo(precision).eps * max(1.0, abs(low), abs(high))
            )
            allowed |= (mag >= low - bound) & (mag <= high + bound)
        if not allowed.all():
            raise ValueError(
                "magnitude outside measured sensing intervals or in a calibration gap"
            )
        angles = self.zenith_angles.value
        angle = (
            snap_coordinate_range(
                angle.value, angles, dtype=precision, label="zenith angle"
            )
            * u.deg
        )
        x, y = positions.value.T
        x = snap_coordinate_range(x, self.x.value, dtype=precision, label="sensing x")
        y = snap_coordinate_range(y, self.y.value, dtype=precision, label="sensing y")
        mag = snap_coordinate_range(
            mag, self.magnitudes.value, dtype=precision, label="sensing magnitude"
        )
        query = np.column_stack(
            (
                np.full(
                    len(positions),
                    np.clip(
                        1 / np.cos(np.deg2rad(angle.value)),
                        self._arrays["airmass"][0],
                        self._arrays["airmass"][-1],
                    ),
                    dtype=self.dtype,
                ),
                x,
                y,
                mag,
            )
        )
        gain, log_variance, measured_mask = self._interpolators
        if np.any(measured_mask(query) < 1 - 1e-12):
            raise ValueError("requested sensing cell requires unmeasured grid points")
        gain_values = np.asarray(gain(query), dtype=self.dtype)
        log_variances = np.asarray(log_variance(query), dtype=self.dtype)
        if gain_values.ndim == 2:
            family_index = int(len(positions) > 1 if family is None else family == "multi")
            gain_values = gain_values[:, family_index]
            log_variances = log_variances[:, family_index]
        return SensingPrediction(
            dtype=self.dtype,
            gain=gain_values * u.one,
            variance=np.exp(log_variances) * u.mas**2,
        )

    def _measured_zenith_index(self, zenith_angle: u.Quantity) -> int:
        """Locate one measured plane within the rounding of the stored grid."""
        angles = self.zenith_angles.to_value(u.deg)
        bound = 2 * np.finfo(self.grid_precision).eps * np.maximum(1.0, np.abs(angles))
        query = self.dtype.type(zenith_angle.to_value(u.deg))
        matches = np.flatnonzero(np.abs(angles - query) <= bound)
        if len(matches) != 1:
            raise ValueError(
                "drawing noise samples requires an actually measured zenith plane"
            )
        return int(matches[0])


# Fitted response and noise samples for simulation
