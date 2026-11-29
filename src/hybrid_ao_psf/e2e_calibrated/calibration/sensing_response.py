"""Measured gain/variance interpolation and reusable paired noise samples."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from types import MappingProxyType

import numpy as np
from ao_core.models.control import FixedGainIntegrator
from astropy import units as u
from numpy.typing import ArrayLike, DTypeLike, NDArray
from scipy.interpolate import RegularGridInterpolator

from ..._sensing_offsets import MULTI_NGS_DISPLACEMENTS, ONE_NGS_DISPLACEMENTS
from ..._units import _angle, _quantity
from ..._validation import coarsest_precision, snap_coordinate_range, validate_psf_dtype
from .contracts import (
    CalibrationPhotometry,
    _controller_at_precision,
    _count,
    _PhysicalRecord,
)
from .sensing_grid import calibration_magnitude_intervals, rectangular_neighbors
from .sensing_measurements import SensingCalibrationMeasurements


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
        self, *, positions: u.Quantity, magnitudes: u.Quantity, zenith_angle: u.Quantity
    ) -> SensingPrediction:
        """Interpolate local scalar gain and per-axis variance for one NGS list.

        positions is (N,2); magnitudes is length N or a scalar shared by all NGS.
        Use the response for the number of supplied stars. Viewing angle is
        scalar. Enforce measured intervals, field radius,
        rectangular bounds and measurements at every nonzero-weight grid point.

        Args:
            positions: Cartesian angular x/y coordinates with shape ``(NGS, 2)``.
            magnitudes: One magnitude per coordinate, or a scalar for all positions.
            zenith_angle: Common angular viewing coordinate.

        Returns:
            Gain and per-axis angular noise variance in input order.

        Raises:
            TypeError: If a physical input lacks its required quantity.
            ValueError: If a query is invalid, outside calibrated range or needs an
                unmeasured grid point.
        """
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
            family = int(len(positions) > 1)
            gain_values = gain_values[:, family]
            log_variances = log_variances[:, family]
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


@dataclass(frozen=True, init=False, eq=False)
class SensingResponseResult:
    """Prepared response model and paired dimensionless noise samples for offline simulation.

    Build from reusable WFS measurements with build_sensing_response. Noise samples
    preserve the accepted conditional whitening at their configured precision;
    the command simulation uses them to sample paired noise at measured zenith planes.
    """

    _model: SensingResponseModel
    _noise_samples: Mapping
    _spot_metrics: Mapping
    _sampling: object
    _displacement: u.Quantity
    _noise_group_sizes: tuple[tuple[int, ...], ...]
    _displacement_sets: tuple[tuple[float, ...], tuple[float, ...]] | None

    def __init__(self):
        raise TypeError("Use build_sensing_response")

    @property
    def model(self) -> SensingResponseModel:
        """Return the immutable gain/variance provider for the captured measurements."""
        return self._model

    @property
    def measured_point_count(self) -> int:
        """Return the number of measured direction/magnitude/zenith combinations."""
        return len(self._noise_samples)

    def prepare(self, *, dtype: DTypeLike = np.float32) -> SensingResponseResult:
        """Copy model and noise samples at one precision; reject collapsed measurement points.

        Args:
            dtype: Numerical precision, either float32 or float64.

        Returns:
            A separate response model and noise samples at the requested precision.

        Raises:
            ValueError: If the precision is unsupported or conversion invalidates the calibrated range.
        """
        dtype = validate_psf_dtype(dtype)
        noise_samples = {}
        for key, value in self._noise_samples.items():
            prepared_key = tuple(map(float, np.asarray(key, dtype=dtype)))
            if prepared_key in noise_samples:
                raise ValueError(
                    "precision conversion collapses measured noise-sample grid points"
                )
            noise_samples[prepared_key] = (
                tuple(_immutable_array(pool, dtype) for pool in value)
                if self._noise_group_sizes
                else _immutable_array(value, dtype)
            )
        result = object.__new__(type(self))
        object.__setattr__(result, "_model", self.model.prepare(dtype=dtype))
        object.__setattr__(result, "_noise_samples", MappingProxyType(noise_samples))
        metrics = {
            tuple(map(float, np.asarray(key, dtype=dtype))): value
            for key, value in self._spot_metrics.items()
        }
        object.__setattr__(result, "_spot_metrics", MappingProxyType(metrics))
        object.__setattr__(result, "_sampling", self._sampling)
        object.__setattr__(result, "_displacement", self._displacement)
        object.__setattr__(result, "_noise_group_sizes", self._noise_group_sizes)
        object.__setattr__(result, "_displacement_sets", self._displacement_sets)
        return result

    def _draw_noise(
        self,
        *,
        position: u.Quantity,
        magnitude: u.Quantity,
        zenith_angle: u.Quantity,
        rng: np.random.Generator,
        count: int,
        ngs_count: int = 1,
    ) -> np.ndarray:
        """Draw count paired white-noise samples using existing rectangular weights.

        The generator is caller-owned and advanced deterministically. Return
        newly owned (count,2) dimensionless samples. Viewing angle must be a
        captured plane; no between-plane noise-shape interpolation is invented.

        Args:
            position: One Cartesian angular x/y coordinate.
            magnitude: Magnitude in the calibrated convention.
            zenith_angle: A measured zenith plane.
            rng: NumPy random generator, advanced in place.
            count: Positive number of paired draws.
            ngs_count: Number of active stars in the requesting asterism.

        Returns:
            Dimensionless x/y white-noise pairs with shape ``(count, 2)``.

        Raises:
            TypeError: If inputs lack required quantities or the RNG is the wrong type.
            ValueError: If sampling is invalid or requests unavailable calibration data.
        """
        position = _quantity(position, u.arcsec, "position", 1, dtype=self.model.dtype)
        if position.shape != (2,):
            raise ValueError("position must contain x,y")
        mag = _quantity(magnitude, u.mag, "magnitude", 0, dtype=self.model.dtype)
        angle = _angle(zenith_angle, dtype=self.model.dtype)
        _count(count, "count")
        if not isinstance(rng, np.random.Generator):
            raise TypeError("rng must be a NumPy Generator")
        self.model.predict(
            positions=position[None, :], magnitudes=mag, zenith_angle=angle
        )
        precision = self.model.grid_precision
        angle = self.model.zenith_angles[self.model._measured_zenith_index(angle)]
        position = (
            np.array(
                [
                    snap_coordinate_range(
                        position.value[0],
                        self.model.x.value,
                        dtype=precision,
                        label="sensing x",
                    ),
                    snap_coordinate_range(
                        position.value[1],
                        self.model.y.value,
                        dtype=precision,
                        label="sensing y",
                    ),
                ]
            )
            * u.arcsec
        )
        mag = (
            snap_coordinate_range(
                mag.value,
                self.model.magnitudes.value,
                dtype=precision,
                label="sensing magnitude",
            )
            * u.mag
        )
        axes = (self.model.x.value, self.model.y.value, self.model.magnitudes.value)
        neighbors = rectangular_neighbors([*position.value, float(mag.value)], axes)
        if any(
            (float(angle.value), *point) not in self._noise_samples
            for point, weight in neighbors
            if weight > 0
        ):
            raise ValueError(
                "interpolation of noise samples requires every nonzero-weight measured grid point"
            )
        indices = rng.choice(
            len(neighbors),
            count,
            p=np.asarray([weight for _, weight in neighbors], dtype=self.model.dtype),
        )
        result = np.empty((count, 2), dtype=self.model.dtype)
        for index, (point, _weight) in enumerate(neighbors):
            selected = np.flatnonzero(indices == index)
            samples = self._noise_samples[(float(angle.value), *point)]
            if self._noise_group_sizes:
                family = int(ngs_count > 1)
                sizes = np.asarray(self._noise_group_sizes[family])
                starts = np.cumsum(sizes) - sizes
                offsets = rng.integers(len(sizes), size=len(selected))
                draws = starts[offsets] + rng.integers(sizes[offsets])
                result[selected] = samples[family][draws]
            else:
                result[selected] = samples[rng.integers(len(samples), size=len(selected))]
        return result


# Build the response tables and noise samples


def _displacement_indices(amplitudes, displacement_sets):
    """Find each captured amplitude requested for the one- and multi-NGS fits."""
    selections = []
    axes = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]], dtype=amplitudes.dtype)
    for radii in displacement_sets:
        radii = np.asarray(radii, dtype=amplitudes.dtype)
        if radii.ndim != 1 or len(np.unique(radii)) != len(radii):
            raise ValueError("sensing displacement sets require distinct amplitudes")
        shifted = radii[radii != 0]
        indices = np.searchsorted(amplitudes, shifted)
        if (
            not len(indices)
            or np.any(indices >= len(amplitudes))
            or not np.array_equal(amplitudes[indices], shifted)
        ):
            raise ValueError("sensing capture does not cover the requested displacement sets")
        rows = (4 * indices[:, None] + np.arange(4)).ravel()
        offsets = (shifted[:, None, None] * axes).reshape(-1, 2)
        selections.append((rows, offsets, 0 in radii))
    return tuple(selections)


def _response_over_displacements(item, rows, offsets, include_zero):
    """Fit the scalar gain and whiten the equal-offset mixture of noise pairs."""
    shifted = item.samples.shifted.value[rows]
    means = shifted.mean(axis=1)
    gain = np.sum(offsets * means) / np.sum(offsets**2)
    centred = shifted - means[:, None, :]
    blocks = tuple(centred)
    if include_zero:
        zero = item.samples.zero.value
        blocks = (zero - zero.mean(0), *blocks)
    covariance = sum(block.T @ block / len(block) for block in blocks) / len(blocks)
    variance = np.trace(covariance) / 2
    pooled = np.concatenate(blocks)
    white = np.linalg.solve(np.linalg.cholesky(covariance), pooled.T).T
    return gain, variance, _immutable_array(white, item.dtype)


def build_sensing_response(
    measurements: Iterable[SensingCalibrationMeasurements],
    *,
    field_radius: u.Quantity,
    magnitude_intervals: u.Quantity | None = None,
    displacement_sets: tuple[tuple[float, ...], tuple[float, ...]] | None = None,
    dtype: DTypeLike = np.float32,
) -> SensingResponseResult:
    """Build scalar gain/log-variance tables and noise samples without native access.

    Stream captured points, requiring unique coordinates and compatible numerical
    sampling, photometry and controller settings. Preserve gaps unless explicit
    intervals declare calibrated nonuniform magnitude spacing. The runtime
    sensing product is not ready to save until its noise-shape fit is complete.

    Args:
        measurements: Compatible raw WFS measurements over field and magnitude.
        field_radius: Positive angular radius enclosing the sampled directions.
        magnitude_intervals: Optional measured magnitude intervals used to
            bound interpolation. Without them, spacings above the minimum measured
            spacing mark gaps in the interpolation range.
        displacement_sets: Nonnegative signed-axis shift amplitudes in mas for
            the separate one- and multi-NGS fits. Wide-shift captures default to
            the same sets as HO PSF-Driven. Local-shift captures use the
            single-response recipe when no sets are supplied.
        dtype: Calculation precision, either float32 or float64.

    Returns:
        A gain and variance provider with retained noise samples for simulation.

    Raises:
        ValueError: If measurements conflict or leave required grid points unmeasured.
    """
    dtype = validate_psf_dtype(dtype)
    rows = []
    noise_samples = {}
    spot_metrics = {}
    first = None
    coordinate_precision = dtype
    selections = ()
    noise_group_sizes = ()
    selected_sets = None
    for item in measurements:
        if not isinstance(item, SensingCalibrationMeasurements):
            raise TypeError("typed sensing measurements required")
        coordinate_precision = coarsest_precision(coordinate_precision, item.dtype)
        item = replace(
            item,
            dtype=dtype,
            samples=replace(item.samples, dtype=dtype),
            controller=replace(item.controller, dtype=dtype),
            photometry=replace(item.photometry, dtype=dtype),
        )
        if first is None:
            first = item
            if not item.displacement.isscalar or displacement_sets is not None:
                sets = displacement_sets if displacement_sets is not None else (
                    ONE_NGS_DISPLACEMENTS, MULTI_NGS_DISPLACEMENTS,
                )
                if len(sets) != 2:
                    raise ValueError("supply one- and multi-NGS displacement sets")
                selections = _displacement_indices(np.atleast_1d(item.displacement.value), sets)
                selected_sets = tuple(
                    tuple(map(float, np.asarray(radii, dtype=dtype))) for radii in sets
                )
                noise_group_sizes = tuple(
                    (item.sampling.zero_draws,) * include_zero
                    + (item.sampling.gain_draws,) * len(rows)
                    for rows, _, include_zero in selections
                )
        if (
            item.controller.gain != first.controller.gain
            or item.controller.delay != first.controller.delay
            or item.controller.frame_rate != first.controller.frame_rate
            or item.photometry.photons_per_frame_zeropoint
            != first.photometry.photons_per_frame_zeropoint
            or not np.array_equal(item.displacement, first.displacement)
            or any(
                getattr(item.sampling, key) != getattr(first.sampling, key)
                for key in ("zero_draws", "gain_draws", "block_draws")
            )
        ):
            raise ValueError("incompatible sensing sampling, photometry or controller")
        point = (
            float(item.zenith_angle.value),
            *map(float, item.position.value),
            float(item.magnitude.value),
        )
        if point in noise_samples:
            raise ValueError("duplicate sensing calibration point")
        if item.ee is not None:
            metrics = float(item.ee.value), float(item.fwhm.value)
            if spot_metrics.setdefault(point[:3], metrics) != metrics:
                raise ValueError(
                    "Spot metrics must match across magnitudes at a direction."
                )
        if selections:
            fits = [_response_over_displacements(item, *selection) for selection in selections]
            gain, variance, white = zip(*fits, strict=True)
        else:
            stats = item.statistics()
            gain, variance = stats.gain, stats.variance.value
            white = stats.white.value.copy()
            white -= white.mean(0)
            white = np.linalg.solve(
                np.linalg.cholesky(white.T @ white / len(white)), white.T
            ).T
            white = _immutable_array(white, dtype)
        gain = np.asarray(gain, dtype=dtype)
        variance = np.asarray(variance, dtype=dtype)
        if not np.isfinite(gain).all() or not np.isfinite(variance).all() or np.any(gain <= 0) or np.any(variance <= 0):
            raise ValueError("positive measured sensing gains/variances required")
        noise_samples[point] = white
        rows.append((point, gain, np.log(variance)))
    if not rows:
        raise ValueError("no sensing calibration measurements")
    values = np.asarray([point for point, _, _ in rows], dtype=dtype)
    angles = np.unique(values[:, 0])
    x = np.unique(values[:, 1])
    y = np.unique(values[:, 2])
    mag = np.unique(values[:, 3])
    shape = (len(angles), len(x), len(y), len(mag))
    table_shape = (*shape, 2) if selections else shape
    gain = np.zeros(table_shape, dtype=dtype)
    variance = np.zeros(table_shape, dtype=dtype)
    measured_mask = np.zeros(shape, bool)
    for point, gains, log_variances in rows:
        index = tuple(
            int(np.searchsorted(axis, value))
            for axis, value in zip((angles, x, y, mag), point, strict=True)
        )
        gain[index] = gains
        variance[index] = log_variances
        measured_mask[index] = True
    declared = (
        None
        if magnitude_intervals is None
        else _quantity(magnitude_intervals, u.mag, "magnitude_intervals", 2).value
    )
    model = SensingResponseModel._from_arrays(
        {
            "airmass": 1 / np.cos(np.deg2rad(angles)),
            "zenith_deg": angles,
            "x_arcsec": x,
            "y_arcsec": y,
            "magnitude": mag,
            "gain": gain,
            "log_variance_mas2": variance,
            "measured_mask": measured_mask,
        },
        first.controller,
        first.photometry,
        field_radius,
        declared,
        producer_dtype=dtype,
        grid_precision=coordinate_precision,
    )
    result = object.__new__(SensingResponseResult)
    object.__setattr__(result, "_model", model)
    object.__setattr__(result, "_noise_samples", MappingProxyType(noise_samples))
    object.__setattr__(result, "_spot_metrics", MappingProxyType(spot_metrics))
    object.__setattr__(result, "_sampling", first.sampling)
    object.__setattr__(result, "_displacement", first.displacement)
    object.__setattr__(result, "_noise_group_sizes", noise_group_sizes)
    object.__setattr__(result, "_displacement_sets", selected_sets)
    return result
