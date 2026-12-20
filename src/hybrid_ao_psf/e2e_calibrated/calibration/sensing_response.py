"""Measured gain/variance interpolation and reusable paired noise samples."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy as np
from astropy import units as u
from numpy.typing import DTypeLike

from ..._sensing_offsets import MULTI_NGS_DISPLACEMENTS, ONE_NGS_DISPLACEMENTS
from ..._units import _angle, _quantity
from ..._validation import coarsest_precision, snap_coordinate_range, validate_psf_dtype
from ...fitted.contracts import _count
from ...fitted.sensing_grid import (
    rectangular_neighbors,
)
from ...fitted.sensing_response import (
    SensingResponseModel,
    _immutable_array,
)
from .sensing_measurements import SensingCalibrationMeasurements


@dataclass(frozen=True, init=False, eq=False)
class SensingResponseResult:
    """Prepared response model with optional paired noise samples for offline simulation.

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
        return int(np.count_nonzero(self.model._arrays["measured_mask"]))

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
    """Find the signed sample rows for each set of requested amplitudes."""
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


def _gain_over_displacements(item, rows, offsets):
    """Fit a through-zero response to the mean measured shifts."""
    means = item.samples.shifted.value[rows].mean(axis=1)
    return np.sum(offsets * means) / np.sum(offsets**2)


def _noise_over_displacements(item, rows, include_zero, *, retain_noise_samples=True):
    """Remove each offset's mean and optionally whiten the paired draws."""
    shifted = item.samples.shifted.value[rows]
    centred = shifted - shifted.mean(axis=1, keepdims=True)
    blocks = tuple(centred)
    if include_zero:
        zero = item.samples.zero.value
        blocks = (zero - zero.mean(0), *blocks)
    covariance = sum(block.T @ block / len(block) for block in blocks) / len(blocks)
    variance = np.trace(covariance) / 2
    if not retain_noise_samples:
        return variance, None
    pooled = np.concatenate(blocks)
    white = np.linalg.solve(np.linalg.cholesky(covariance), pooled.T).T
    return variance, _immutable_array(white, item.dtype)


def _response_over_displacements(item, rows, offsets, include_zero, *, retain_noise_samples=True):
    """Fit gain and variance over the same shifts in the legacy recipe."""
    gain = _gain_over_displacements(item, rows, offsets)
    variance, white = _noise_over_displacements(
        item, rows, include_zero, retain_noise_samples=retain_noise_samples,
    )
    return gain, variance, white


def build_sensing_response(
    measurements: Iterable[SensingCalibrationMeasurements],
    *,
    field_radius: u.Quantity,
    magnitude_intervals: u.Quantity | None = None,
    displacement_sets: tuple[tuple[float, ...], tuple[float, ...]] | None = None,
    gain_displacement_mas: float | None = None,
    variance_displacement_mas: float | None = None,
    dtype: DTypeLike = np.float32,
    retain_noise_samples: bool = True,
) -> SensingResponseResult:
    """Build scalar gain/log-variance tables and noise samples without native access.

    Stream captured points, requiring unique coordinates and compatible numerical
    sampling, photometry and controller settings. Preserve gaps unless explicit
    intervals declare calibrated nonuniform magnitude spacing.

    Args:
        measurements: Compatible raw WFS measurements over field and magnitude.
        field_radius: Positive angular radius enclosing the sampled directions.
        magnitude_intervals: Optional measured magnitude intervals used to
            bound interpolation. Without them, spacings above the minimum measured
            spacing mark gaps in the interpolation range.
        displacement_sets: Nonnegative signed-axis shift amplitudes in mas for
            the separate one- and multi-NGS fits. Wide-shift captures default to
            the same sets as Analytical. Local-shift captures use the
            single-response recipe when no sets are supplied.
        gain_displacement_mas: Positive amplitude for the shared gain fit.
        variance_displacement_mas: Positive amplitude for the shared variance
            fit and optional offline noise samples. Supply both amplitudes in
            place of the legacy displacement sets.
        dtype: Calculation precision, either float32 or float64.
        retain_noise_samples: Keep the paired draws for offline noise simulation.

    Returns:
        A gain and variance provider with paired samples when requested.

    Raises:
        ValueError: If measurements conflict or leave required grid points unmeasured.
    """
    dtype = validate_psf_dtype(dtype)
    shared_amplitudes = (gain_displacement_mas, variance_displacement_mas)
    shared_recipe = any(value is not None for value in shared_amplitudes)
    if shared_recipe and (
        displacement_sets is not None
        or any(value is None or not np.isfinite(value) or value <= 0 for value in shared_amplitudes)
    ):
        raise ValueError("Supply both shared displacements without separate NGS sets.")
    rows = {}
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
            if shared_recipe:
                gain_selection, variance_selection = _displacement_indices(
                    np.atleast_1d(item.displacement.value),
                    ((gain_displacement_mas,), (variance_displacement_mas,)),
                )
            elif not item.displacement.isscalar or displacement_sets is not None:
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
        if point in rows:
            raise ValueError("duplicate sensing calibration point")
        if item.ee is not None:
            metrics = float(item.ee.value), float(item.fwhm.value)
            if spot_metrics.setdefault(point[:3], metrics) != metrics:
                raise ValueError(
                    "Spot metrics must match across magnitudes at a direction."
                )
        if shared_recipe:
            gain_rows, offsets, _ = gain_selection
            variance_rows, _, include_zero = variance_selection
            gain = _gain_over_displacements(item, gain_rows, offsets)
            variance, white = _noise_over_displacements(
                item, variance_rows, include_zero, retain_noise_samples=retain_noise_samples,
            )
        elif selections:
            fits = [
                _response_over_displacements(
                    item, *selection, retain_noise_samples=retain_noise_samples
                )
                for selection in selections
            ]
            gain, variance, white = zip(*fits, strict=True)
        else:
            stats = item.statistics()
            gain, variance = stats.gain, stats.variance.value
            if retain_noise_samples:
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
        if retain_noise_samples:
            noise_samples[point] = white
        rows[point] = gain, variance
    if not rows:
        raise ValueError("no sensing calibration measurements")
    values = np.asarray(tuple(rows), dtype=dtype)
    angles = np.unique(values[:, 0])
    x = np.unique(values[:, 1])
    y = np.unique(values[:, 2])
    mag = np.unique(values[:, 3])
    shape = (len(angles), len(x), len(y), len(mag))
    table_shape = (*shape, 2) if selections else shape
    gain = np.zeros(table_shape, dtype=dtype)
    variance = np.zeros(table_shape, dtype=dtype)
    measured_mask = np.zeros(shape, bool)
    for point, (gains, variances) in rows.items():
        index = tuple(
            int(np.searchsorted(axis, value))
            for axis, value in zip((angles, x, y, mag), point, strict=True)
        )
        gain[index] = gains
        variance[index] = variances
        measured_mask[index] = True
    declared = (
        None
        if magnitude_intervals is None
        else _quantity(magnitude_intervals, u.mag, "magnitude_intervals", 2).value
    )
    model = SensingResponseModel.from_samples(
        zenith=angles, x=x, y=y, magnitude=mag,
        gain=gain, variance=variance, measured_mask=measured_mask,
        controller=first.controller, photometry=first.photometry,
        field_radius=field_radius, intervals=declared,
        producer_dtype=dtype, grid_precision=coordinate_precision,
    )
    result = object.__new__(SensingResponseResult)
    object.__setattr__(result, "_model", model)
    object.__setattr__(result, "_noise_samples", MappingProxyType(noise_samples))
    object.__setattr__(result, "_spot_metrics", MappingProxyType(spot_metrics))
    object.__setattr__(result, "_sampling", first.sampling)
    object.__setattr__(
        result, "_displacement",
        variance_displacement_mas * u.mas if shared_recipe else first.displacement,
    )
    object.__setattr__(result, "_noise_group_sizes", noise_group_sizes)
    object.__setattr__(result, "_displacement_sets", selected_sets)
    return result
