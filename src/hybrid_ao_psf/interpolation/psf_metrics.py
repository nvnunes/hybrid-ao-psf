"""Measure NGS HO PSF metrics and interpolate them over field position and airmass."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, ClassVar, Literal, Self

import h5py
import numpy as np
from ao_core.stats import (
    DEFAULT_EE_CENTER,
    DEFAULT_FWHM_METHOD,
    DEFAULT_FWHM_REFINEMENT_FACTOR,
    EE_GEOMETRY_ENCIRCLED,
    PsfMetadata,
    compute_psf_ee,
    compute_psf_fwhm,
    compute_psf_sr,
)
from astropy import units as u
from numpy.typing import DTypeLike
from scipy.spatial import Delaunay, QhullError

from .._io import atomic_output_path
from .._units import _PhysicalRecord, quantity_value, require_quantity
from .._validation import (
    coarsest_precision,
    coordinate_precision,
    require_positive_scalar,
    snap_coordinate_range,
    validate_psf_dtype,
)
from ..contracts import PsfMetricPrediction
from ._core import (
    _ReadOnlyRbfInterpolator,
    field_coordinates,
    interpolator_views,
    make_read_only,
    require_finite_vector,
    require_positive_vector,
    require_pupil,
    validate_psf_array,
    zenith_angle_to_airmass,
)
from ._spatial import (
    fit_spatial_spline,
    read_spatial_spline,
    spatial_weights,
    validate_spatial_spline,
    write_spatial_spline,
)
from .psf import PsfSamples

PSF_METRIC_FILE_KIND = "hybrid_ao_psf_ngs_ho_metric_interpolator"
_METRIC_UNITS = {"ee": u.one, "fwhm": u.mas, "sr": u.one}
REQUIRED_PSF_METRICS = tuple(_METRIC_UNITS)
_FIELD_ATOL = 1e-10
_AXES = {
    "zenith_angle_axis": u.deg,
    "airmass_axis": u.one,
    "x": u.arcsec,
    "y": u.arcsec,
}


@dataclass(frozen=True, kw_only=True)
class PsfMetricSamples:
    """Measured PSF metric samples for interpolation.

    Each metric accepts a vector of field points for one zenith angle or
    a two-dimensional array with one row per zenith angle.
    Multiple unique zenith angles activate the airmass axis. A single angle
    is stored as fixed-coordinate metadata.

    Attributes:
        x: Field x-coordinates compatible with arcseconds.
        y: Field y-coordinates compatible with arcseconds.
        ee: Dimensionless enclosed-energy quantities.
        fwhm: FWHM quantities compatible with milliarcseconds.
        sr: Dimensionless Strehl-ratio quantities.
        zenith_angle: Optional scalar angle or one angle per row,
            compatible with degrees.
    """

    x: u.Quantity
    y: u.Quantity
    ee: u.Quantity
    fwhm: u.Quantity
    sr: u.Quantity
    zenith_angle: u.Quantity | None = None


@dataclass(frozen=True)
class PsfMetricComparisonSummary:
    """Errors from comparing predicted metrics with supplied reference measurements.

    Encircled energy and Strehl residuals are dimensionless. FWHM residuals
    are in milliarcseconds.

    Attributes:
        metric_rms_error: Root-mean-square reference-sample residual by metric name.
        metric_max_abs_error: Maximum absolute reference-sample residual by metric name.
        num_planes: Number of compared sampled zenith-angle rows.
        num_points: Number of field points per sampled zenith angle.
    """

    metric_rms_error: dict[str, u.Quantity]
    metric_max_abs_error: dict[str, u.Quantity]
    num_planes: int
    num_points: int


@dataclass(frozen=True)
class BasePsfMetricInterpolator(_PhysicalRecord, ABC):
    """Own the sampled metric table and its versioned HDF5 layout.

    Each table has a zenith-angle row and a column for each field point.
    The subclass provides its evaluation method and any persisted fit data.
    """

    method: ClassVar[str]
    hdf5_version: ClassVar[int] = 1
    zenith_angle_axis: u.Quantity
    airmass_axis: u.Quantity
    x: u.Quantity
    y: u.Quantity
    metric_grid: Mapping[str, u.Quantity] = field(repr=False)
    grid_precision: DTypeLike | None = field(default=None, kw_only=True)
    dtype: DTypeLike = field(default=np.float32, kw_only=True)

    def __post_init__(self) -> None:
        dtype = validate_psf_dtype(self.dtype)
        object.__setattr__(self, "dtype", dtype)
        object.__setattr__(
            self, "grid_precision", coarsest_precision(dtype, self.grid_precision)
        )
        for name in _AXES:
            object.__setattr__(self, name, make_read_only(getattr(self, name)))
        object.__setattr__(
            self,
            "metric_grid",
            make_read_only(
                {name: value.astype(dtype) for name, value in self.metric_grid.items()}
            ),
        )

    def __getattribute__(self, name: str) -> Any:
        value = super().__getattribute__(name)
        return interpolator_views(value) if name == "metric_grid" else value

    def _with_dtype(self, dtype: DTypeLike) -> Self:
        """Return a provider with the requested metric precision."""
        return replace(self, dtype=dtype)

    @property
    def metric_names(self) -> tuple[str, ...]:
        return REQUIRED_PSF_METRICS

    @abstractmethod
    def evaluate(
        self,
        *,
        zenith_angle: u.Quantity | None = None,
        x: u.Quantity,
        y: u.Quantity,
    ) -> PsfMetricPrediction:
        """Return metric predictions in request order for paired field positions."""

    @abstractmethod
    def _validate_fit(self) -> None:
        """Check method-specific fit data before using or storing it."""

    @classmethod
    @abstractmethod
    def _read_fit(cls, group: h5py.Group) -> dict[str, Any]:
        """Read method-specific data as constructor keywords."""

    @abstractmethod
    def _write_fit(self, group: h5py.Group) -> None:
        """Write method-specific data into the interpolation group."""

    def _validate(self) -> None:
        nodes = field_coordinates(self.x, self.y)
        if not len(nodes):
            raise ValueError("PSF metric field samples must not be empty.")
        if not np.array_equal(
            self.airmass_axis, zenith_angle_to_airmass(self.zenith_angle_axis)
        ):
            raise ValueError(
                "PSF metric airmass axis does not match the zenith angles."
            )
        if np.any(np.diff(self.zenith_angle_axis) <= 0):
            raise ValueError("PSF metric zenith angles must be ordered and unique.")
        if set(self.metric_grid) != set(self.metric_names):
            raise ValueError("PSF metric tables must contain EE, FWHM and SR.")
        shape = (max(1, self.zenith_angle_axis.size), len(nodes))
        for name, unit in _METRIC_UNITS.items():
            _validate_and_convert_metric_array(
                self.metric_grid[name],
                unit=unit,
                label=name,
                expected_shape=shape,
                dtype=self.dtype,
            )
        self._validate_fit()

    @classmethod
    def load(cls, path: Path, *, dtype: DTypeLike | None = None) -> Self:
        """Restore the sampled metric tables and fitted state from HDF5."""
        path = Path(path).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        try:
            with h5py.File(path, "r") as file:
                if (
                    file.attrs.get("kind") != PSF_METRIC_FILE_KIND
                    or file.attrs.get("version") != cls.hdf5_version
                ):
                    raise ValueError("Unsupported PSF metric kind or version.")
                group = file["interpolation"]
                if group.attrs.get("method") != cls.method:
                    raise ValueError(f"Expected the {cls.method!r} PSF metric method.")
                tables = file["metrics"]
                if set(tables) != set(REQUIRED_PSF_METRICS):
                    raise ValueError(
                        "Stored PSF metric tables must contain EE, FWHM and SR."
                    )
                result = cls(
                    **{
                        name: u.Quantity(group[name][...], unit, dtype=None)
                        for name, unit in _AXES.items()
                    },
                    metric_grid={
                        name: u.Quantity(
                            tables[name][...],
                            u.Unit(tables[name].attrs["unit"]),
                            dtype=None,
                        )
                        for name in REQUIRED_PSF_METRICS
                    },
                    dtype=group.attrs["precision"],
                    grid_precision=group.attrs["grid_precision"],
                    **cls._read_fit(group),
                )
            result._validate()
        except (KeyError, TypeError, ValueError, OSError) as error:
            raise ValueError(
                f"{path}: invalid PSF metric interpolation layout ({error})."
            ) from error
        if dtype is not None and validate_psf_dtype(dtype) != result.dtype:
            return result._with_dtype(dtype)
        return result

    def save(self, path: Path, *, overwrite: bool = False) -> None:
        """Atomically save sampled metrics, the field and airmass axes, and the fit."""
        if Path(path).exists() and not overwrite:
            raise FileExistsError(f"Refusing to overwrite existing file: {path}")
        self._validate()
        with atomic_output_path(path) as temporary, h5py.File(temporary, "w") as file:
            file.attrs.update(kind=PSF_METRIC_FILE_KIND, version=self.hdf5_version)
            group = file.create_group("interpolation")
            group.attrs.update(
                method=self.method,
                precision=self.dtype.name,
                grid_precision=self.grid_precision.name,
            )
            for name, unit in _AXES.items():
                group.create_dataset(name, data=getattr(self, name).to_value(unit))
            tables = file.create_group("metrics")
            for name, unit in _METRIC_UNITS.items():
                table = tables.create_dataset(
                    name, data=self.metric_grid[name].to_value(unit)
                )
                table.attrs["unit"] = unit.to_string()
            self._write_fit(group)


@dataclass(frozen=True)
class NgsHoPsfMetricInterpolator(BasePsfMetricInterpolator):
    """Interpolate NGS HO metrics with a spatial spline and linear airmass."""

    method = "hybrid_ngs_ho_metrics"
    _spline: _ReadOnlyRbfInterpolator | None = field(kw_only=True, repr=False)

    @property
    def coordinate_order(self) -> tuple[str, ...]:
        return ("airmass", "field") if self.airmass_axis.size > 1 else ("field",)

    def _validate_fit(self) -> None:
        validate_spatial_spline(field_coordinates(self.x, self.y), self._spline)

    @classmethod
    def _read_fit(cls, group: h5py.Group) -> dict[str, Any]:
        return {"_spline": read_spatial_spline(group)}

    def _write_fit(self, group: h5py.Group) -> None:
        write_spatial_spline(group, self._spline)

    def _matches_fit(self, other: object) -> bool:
        """Compare the stored predictions' inputs before reusing calibration caches."""
        if type(other) is not type(self):
            return False
        if other.dtype != self.dtype:
            other = other._with_dtype(self.dtype)
        if self.grid_precision != other.grid_precision:
            return False
        if any(
            not np.array_equal(getattr(self, name), getattr(other, name))
            for name in _AXES
        ):
            return False
        if any(
            not np.array_equal(self.metric_grid[name], other.metric_grid[name])
            for name in self.metric_names
        ):
            return False
        if self._spline is None or other._spline is None:
            return self._spline is other._spline
        return self._spline._matches_fit(other._spline)

    def evaluate(
        self,
        *,
        zenith_angle: u.Quantity | None = None,
        x: u.Quantity,
        y: u.Quantity,
    ) -> PsfMetricPrediction:
        """Interpolate the field metrics at the enclosing airmass planes and blend."""
        values = _requested_coordinate_values(self, zenith_angle, x, y)
        positions = np.column_stack((values["x"], values["y"]))
        nodes = field_coordinates(self.x, self.y)
        _validate_sampled_field_region(nodes, positions)
        weights = spatial_weights(nodes, self._spline, positions, tolerance=_FIELD_ATOL)
        metrics = np.stack(
            [
                self.metric_grid[name].to_value(unit).T
                for name, unit in _METRIC_UNITS.items()
            ],
            axis=-1,
        )
        if self.airmass_axis.size <= 1:
            predicted = weights @ metrics[:, 0]
        else:
            axis = self.airmass_axis.value
            airmass = values["airmass"]
            upper = np.clip(np.searchsorted(axis, airmass), 1, len(axis) - 1)
            lower = upper - 1
            fraction = ((airmass - axis[lower]) / (axis[upper] - axis[lower]))[:, None]
            low = np.einsum("pn,npm->pm", weights, metrics[:, lower, :])
            high = np.einsum("pn,npm->pm", weights, metrics[:, upper, :])
            predicted = (1 - fraction) * low + fraction * high
        result = dict(zip(self.metric_names, predicted.T, strict=True))
        _validate_predicted_metrics(result)
        return PsfMetricPrediction(
            **{name: result[name] * unit for name, unit in _METRIC_UNITS.items()},
            dtype=self.dtype,
        )


def _validate_and_convert_zenith_angles(
    value: Any, *, label: str, length: int, dtype=np.float64
) -> u.Quantity | None:
    if value is None:
        return None
    array = quantity_value(value, u.deg, label=label, dtype=dtype)
    if array.ndim == 0:
        vector = np.full(int(length), float(array), dtype=dtype)
    else:
        vector = array.reshape(-1)
        if vector.size != int(length):
            raise ValueError(
                f"{label} must be scalar or have {length} values; got {vector.size}."
            )
    return require_finite_vector(vector, label=label, length=length) * u.deg


def _expand_psf_metadata(
    value: Any, shape: tuple[int, int], *, unit: u.UnitBase, label: str
) -> float | np.ndarray:
    """Flatten metadata in cube order, followed by field-point order."""
    num_cubes, num_points = shape
    array = quantity_value(value, unit, label=label, dtype=float)
    if array.ndim == 0:
        scalar = require_positive_scalar(array, label=label)
        return scalar
    if array.shape == (num_cubes,):
        vector = require_positive_vector(array, label=label, length=num_cubes)
        return np.repeat(vector, num_points)
    if array.shape == shape:
        flat = require_positive_vector(
            array.reshape(-1), label=label, length=num_cubes * num_points
        )
        return flat
    flat = np.asarray(array, dtype=float).reshape(-1)
    if flat.size == num_cubes * num_points:
        return require_positive_vector(flat, label=label, length=num_cubes * num_points)
    raise ValueError(
        f"{label} must be scalar, per-cube, or per-PSF; got shape {array.shape}."
    )


def _measurement_metadata(samples: PsfSamples) -> PsfMetadata:
    """Expand cube metadata to match the flattened PSF array."""
    sample_shape = samples.psfs.shape[:2]
    return PsfMetadata(
        wavelength=_expand_psf_metadata(
            samples.wavelength, sample_shape, unit=u.um, label="wavelength"
        )
        * u.um,
        pixel_scale=_expand_psf_metadata(
            samples.pixel_scale, sample_shape, unit=u.mas, label="pixel_scale"
        )
        * u.mas,
        tel_diameter=samples.tel_diameter,
        tel_pupil=samples.tel_pupil,
    )


def _validate_and_convert_measurement_samples(
    samples: PsfSamples, *, dtype: DTypeLike = np.float32
) -> PsfSamples:
    if not isinstance(samples, PsfSamples):
        raise TypeError("samples must be a PsfSamples instance.")
    coordinates = field_coordinates(samples.x, samples.y)
    psfs = np.asarray(samples.psfs, dtype=dtype)
    if psfs.ndim == 3:
        psfs = psfs[np.newaxis, ...]
    psfs = validate_psf_array(psfs, label="psfs", ndim=4, dtype=dtype)
    if psfs.shape[1] != coordinates.shape[0]:
        raise ValueError(
            "psfs point dimension must match field coordinates; "
            f"got {psfs.shape} for {coordinates.shape[0]} points."
        )
    zenith_angle = _validate_and_convert_zenith_angles(
        samples.zenith_angle, label="zenith_angle", length=psfs.shape[0], dtype=dtype
    )
    _expand_psf_metadata(
        samples.wavelength, psfs.shape[:2], unit=u.um, label="wavelength"
    )
    _expand_psf_metadata(
        samples.pixel_scale, psfs.shape[:2], unit=u.mas, label="pixel_scale"
    )
    return PsfSamples(
        zenith_angle=zenith_angle,
        x=quantity_value(samples.x, u.arcsec, label="x", dtype=dtype).reshape(-1)
        * u.arcsec,
        y=quantity_value(samples.y, u.arcsec, label="y", dtype=dtype).reshape(-1)
        * u.arcsec,
        psfs=psfs,
        wavelength=require_quantity(samples.wavelength, u.um, label="wavelength"),
        pixel_scale=require_quantity(samples.pixel_scale, u.mas, label="pixel_scale"),
        tel_diameter=require_positive_scalar(
            quantity_value(samples.tel_diameter, u.m, label="tel_diameter"),
            label="tel_diameter",
        )
        * u.m,
        tel_pupil=require_pupil(
            quantity_value(
                samples.tel_pupil, u.dimensionless_unscaled, label="tel_pupil"
            ),
            dtype=dtype,
        )
        * u.dimensionless_unscaled,
    )


def _infer_zenith_sample_count(samples: PsfMetricSamples, n_points: int) -> int:
    """Resolve zenith sample counts across metric arrays and zenith angles."""
    counts: list[int] = []
    for name in REQUIRED_PSF_METRICS:
        metric = quantity_value(
            getattr(samples, name), _METRIC_UNITS[name], label=name, dtype=float
        )
        if metric.ndim == 1:
            if metric.shape[0] != n_points:
                raise ValueError(
                    f"{name} must have length {n_points}; got shape {metric.shape}."
                )
            counts.append(1)
        elif metric.ndim == 2:
            if metric.shape[1] != n_points:
                raise ValueError(
                    f"{name} second dimension must be {n_points}; got shape {metric.shape}."
                )
            counts.append(int(metric.shape[0]))
        else:
            raise ValueError(
                f"{name} must have shape (points,) or (zenith samples, points); got {metric.shape}."
            )
    if samples.zenith_angle is not None:
        zenith = quantity_value(
            samples.zenith_angle, u.deg, label="zenith_angle", dtype=float
        )
        if zenith.ndim != 0:
            counts.append(int(zenith.reshape(-1).size))
    num_zenith_samples = max(counts) if counts else 1
    if any(count not in {1, num_zenith_samples} for count in counts):
        raise ValueError(
            "PSF metric zenith sample counts must match across metrics and zenith_angle."
        )
    return int(num_zenith_samples)


def _validate_and_convert_metric_array(
    value: Any,
    *,
    unit: u.UnitBase,
    label: str,
    expected_shape: tuple[int, int],
    dtype=np.float64,
) -> u.Quantity:
    if value is None:
        raise ValueError(f"{label} is required.")
    metric = quantity_value(value, unit, label=label, dtype=dtype)
    if metric.ndim == 1 and expected_shape[0] == 1:
        metric = metric[np.newaxis, :]
    if metric.shape != expected_shape:
        raise ValueError(
            f"{label} must have shape {expected_shape}, got {metric.shape}."
        )
    if not np.all(np.isfinite(metric)):
        raise ValueError(f"{label} must contain only finite values.")
    if np.any(metric <= 0.0):
        raise ValueError(f"{label} must contain only values > 0.")
    if label == "ee" and np.any(metric > 1.0):
        raise ValueError("ee must not contain values > 1.")
    return metric * unit


def _validate_and_convert_metric_samples(
    samples: PsfMetricSamples, *, dtype: DTypeLike = np.float32
) -> PsfMetricSamples:
    """Validate metric units and resolve a common zenith-by-field layout."""
    if not isinstance(samples, PsfMetricSamples):
        raise TypeError("samples must be a PsfMetricSamples instance.")
    coordinates = field_coordinates(samples.x, samples.y)
    num_zenith_samples = _infer_zenith_sample_count(samples, coordinates.shape[0])
    zenith_angle = _validate_and_convert_zenith_angles(
        samples.zenith_angle,
        label="zenith_angle",
        length=num_zenith_samples,
        dtype=dtype,
    )
    if zenith_angle is None and num_zenith_samples != 1:
        raise ValueError("Multiple PSF metric rows require zenith_angle.")
    expected_shape = (num_zenith_samples, coordinates.shape[0])
    metrics = {
        name: _validate_and_convert_metric_array(
            getattr(samples, name),
            unit=unit,
            label=name,
            expected_shape=expected_shape,
            dtype=dtype,
        )
        for name, unit in _METRIC_UNITS.items()
    }
    return PsfMetricSamples(
        zenith_angle=zenith_angle,
        x=quantity_value(samples.x, u.arcsec, label="x", dtype=dtype).reshape(-1)
        * u.arcsec,
        y=quantity_value(samples.y, u.arcsec, label="y", dtype=dtype).reshape(-1)
        * u.arcsec,
        **metrics,
    )


def _validate_point_or_line_region(
    source: np.ndarray, requested_coordinates: np.ndarray
) -> None:
    """Check distance to the fitted line and bounds along its sampled segment."""
    if source.shape[0] == 1:
        if not np.all(
            np.isclose(requested_coordinates, source[0], rtol=0.0, atol=_FIELD_ATOL)
        ):
            raise ValueError(
                "Requested field coordinates are outside the single-point source field region."
            )
        return

    center = np.mean(source, axis=0)
    _, singular_values, vh = np.linalg.svd(source - center, full_matrices=False)
    if singular_values[0] <= _FIELD_ATOL:
        raise ValueError("PSF metric source field region is degenerate.")
    direction = vh[0]
    source_projection = (source - center) @ direction
    requested_centered = requested_coordinates - center
    requested_projection = requested_centered @ direction
    perpendicular = requested_centered - np.outer(requested_projection, direction)
    if np.any(np.linalg.norm(perpendicular, axis=1) > _FIELD_ATOL):
        raise ValueError(
            "Requested field coordinates are outside the line source field region."
        )
    if np.any(requested_projection < np.min(source_projection) - _FIELD_ATOL) or np.any(
        requested_projection > np.max(source_projection) + _FIELD_ATOL
    ):
        raise ValueError(
            "Requested field coordinates are outside the line source field region."
        )


def _validate_sampled_field_region(
    source: np.ndarray, requested_coordinates: np.ndarray
) -> None:
    """Check the sampled field region and handle line or point regions separately."""
    if (
        source.shape[0] < 3
        or np.linalg.matrix_rank(source - np.mean(source, axis=0), tol=_FIELD_ATOL) < 2
    ):
        _validate_point_or_line_region(source, requested_coordinates)
        return
    try:
        simplex = Delaunay(source).find_simplex(requested_coordinates, tol=_FIELD_ATOL)
    except QhullError:
        _validate_point_or_line_region(source, requested_coordinates)
        return
    if np.any(simplex < 0):
        raise ValueError(
            "Requested field coordinates are outside the source field region."
        )


def _requested_coordinate_values(
    interpolator: NgsHoPsfMetricInterpolator, zenith_angle: Any, x: Any, y: Any
) -> dict[str, np.ndarray]:
    x = require_finite_vector(quantity_value(x, u.arcsec, label="x"), label="x")
    if x.size == 0:
        raise ValueError("At least one requested field coordinate is required.")
    y = require_finite_vector(
        quantity_value(y, u.arcsec, label="y"), label="y", length=x.size
    )
    precision = interpolator.grid_precision
    x = snap_coordinate_range(
        x,
        np.unique(interpolator.x.to_value(u.arcsec)),
        dtype=precision,
        label="field x",
    )
    y = snap_coordinate_range(
        y,
        np.unique(interpolator.y.to_value(u.arcsec)),
        dtype=precision,
        label="field y",
    )
    coordinate_values: dict[str, np.ndarray] = {"x": x, "y": y}
    if interpolator.airmass_axis.size > 1:
        if zenith_angle is None:
            raise ValueError("zenith_angle is required by this PSF metric file.")
        zenith = require_finite_vector(
            quantity_value(zenith_angle, u.deg, label="zenith_angle"),
            label="zenith_angle",
        )
        if zenith.size == 1 and x.size != 1:
            zenith = np.full(x.shape, float(zenith[0]), dtype=float)
        if zenith.size != x.size:
            raise ValueError(
                "zenith_angle, x, and y must have matching lengths; "
                f"got {zenith.size}, {x.size}, {y.size}."
            )
        airmass = zenith_angle_to_airmass(zenith * u.deg).to_value(
            u.dimensionless_unscaled
        )
        axis = interpolator.airmass_axis.value
        try:
            airmass = snap_coordinate_range(
                airmass, axis, dtype=precision, label="zenith_angle"
            )
        except ValueError as error:
            endpoints = axis[[0, -1]]
            tolerance = 2 * np.finfo(precision).eps * np.maximum(1.0, np.abs(endpoints))
            outside = (airmass < endpoints[0] - tolerance[0]) | (
                airmass > endpoints[-1] + tolerance[1]
            )
            requested = zenith[np.flatnonzero(outside)[0]]
            low, high = interpolator.zenith_angle_axis.value[[0, -1]]
            raise ValueError(
                f"zenith_angle={requested} deg is outside this interpolator's zenith_angle range [{low}, {high}] deg."
            ) from error
        coordinate_values["airmass"] = airmass
    elif zenith_angle is not None and interpolator.zenith_angle_axis.size == 1:
        zenith = require_finite_vector(
            quantity_value(zenith_angle, u.deg, label="zenith_angle"),
            label="zenith_angle",
        )
        fixed_zenith = float(interpolator.zenith_angle_axis[0].to_value(u.deg))
        if not np.all(
            np.isclose(
                zenith,
                fixed_zenith,
                rtol=2 * np.finfo(precision).eps,
                atol=_FIELD_ATOL,
            )
        ):
            raise ValueError(
                "requested zenith_angle does not match this interpolator's "
                f"fixed zenith_angle={fixed_zenith}."
            )
    return coordinate_values


def _validate_predicted_metrics(metrics: Mapping[str, np.ndarray]) -> None:
    for name, values in metrics.items():
        values = np.asarray(values, dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError(f"Interpolator produced non-finite {name} values.")
        if np.any(values <= 0.0):
            raise ValueError(f"Interpolator produced non-positive {name} values.")
        if name == "ee" and np.any(values > 1.0):
            raise ValueError("Interpolator produced ee values > 1.")


def measure_psf_metrics(
    samples: PsfSamples,
    *,
    dtype: DTypeLike = np.float32,
    preserve_normalization: bool = False,
    fwhm_method: str = DEFAULT_FWHM_METHOD,
    fwhm_refinement_factor: int = DEFAULT_FWHM_REFINEMENT_FACTOR,
    ee_center: Literal["peak", "image"] = DEFAULT_EE_CENTER,
) -> PsfMetricSamples:
    """Measure FWHM, encircled energy and Strehl ratio from sampled PSF images.

    Encircled energy uses a circular aperture with radius equal to the
    measured FWHM.

    Args:
        samples: Source PSFs with their wavelength, scale and aperture metadata.
        dtype: Measurement and output precision, either float32 or float64.
        preserve_normalization: Measure the images as supplied when true.
            By default, AO Core clips negative pixels and normalizes each
            crop to unit sum.
        fwhm_method: Width-estimation method passed to AO Core.
        fwhm_refinement_factor: Subpixel sampling refinement passed to AO Core.
        ee_center: Centre the energy aperture on the peak or image midpoint.

    Returns:
        Metric quantities with one row per input cube and one column per
        field point. FWHM is in milliarcseconds. Encircled energy and Strehl
        are dimensionless.

    Raises:
        TypeError: If the samples or physical metadata use unsupported types.
        ValueError: If the images, measurement options, units or precision
            are invalid.
    """

    dtype = validate_psf_dtype(dtype)
    samples = _validate_and_convert_measurement_samples(samples, dtype=dtype)
    sample_shape = samples.psfs.shape[:2]
    psfs = samples.psfs.reshape((-1, *samples.psfs.shape[2:]))
    metadata = _measurement_metadata(samples)
    preprocess = None if preserve_normalization else "default"

    sr = np.asarray(
        compute_psf_sr(psfs, metadata, preprocess=preprocess, dtype=dtype), dtype=dtype
    )
    fwhm = np.asarray(
        compute_psf_fwhm(
            psfs,
            metadata,
            fwhm_method=fwhm_method,
            fwhm_refinement_factor=fwhm_refinement_factor,
            preprocess=preprocess,
            dtype=dtype,
        ),
        dtype=dtype,
    )
    # Encircled energy uses a radius of one measured FWHM.
    ee_aperture_diameters = np.asarray(2.0 * fwhm, dtype=dtype).reshape(-1, 1) * u.mas
    ee = np.asarray(
        compute_psf_ee(
            psfs,
            metadata,
            ee_apertures=ee_aperture_diameters,
            ee_geometry=EE_GEOMETRY_ENCIRCLED,
            ee_center=ee_center,
            preprocess=preprocess,
            dtype=dtype,
        ),
        dtype=dtype,
    )
    return PsfMetricSamples(
        zenith_angle=samples.zenith_angle,
        x=samples.x,
        y=samples.y,
        ee=ee.reshape(sample_shape) * u.dimensionless_unscaled,
        fwhm=fwhm.reshape(sample_shape) * u.mas,
        sr=sr.reshape(sample_shape) * u.dimensionless_unscaled,
    )


def build_psf_metric_interpolator(
    samples: PsfMetricSamples,
    *,
    dtype: DTypeLike = np.float32,
) -> NgsHoPsfMetricInterpolator:
    """Fit a zero-smoothing field spline and linear airmass interpolation."""
    dtype = validate_psf_dtype(dtype)
    source = samples
    samples = _validate_and_convert_metric_samples(samples, dtype=dtype)
    zenith = samples.zenith_angle
    if zenith is None:
        axis = np.empty(0) * u.deg
        order = np.array([0])
    else:
        order = np.argsort(zenith)
        axis = zenith[order].astype(np.float64)
    interpolator = NgsHoPsfMetricInterpolator(
        zenith_angle_axis=axis,
        airmass_axis=zenith_angle_to_airmass(axis),
        x=samples.x,
        y=samples.y,
        metric_grid={
            name: getattr(samples, name)[order] for name in REQUIRED_PSF_METRICS
        },
        grid_precision=coordinate_precision(
            dtype, source.x, source.y, source.zenith_angle
        ),
        dtype=dtype,
        _spline=fit_spatial_spline(field_coordinates(samples.x, samples.y)),
    )
    interpolator._validate()
    return interpolator


def build_psf_metric_interpolator_from_psfs(
    samples: PsfSamples,
    *,
    dtype: DTypeLike = np.float32,
    preserve_normalization: bool = False,
) -> NgsHoPsfMetricInterpolator:
    """Measure source images and fit the NGS HO metric interpolator.

    Args:
        samples: Source PSFs with their field, wavelength and aperture metadata.
        dtype: Measurement and evaluation precision, either float32 or float64.
        preserve_normalization: Use the images as supplied when true. The
            default clips negative pixels and normalizes each crop to unit sum.

    Returns:
        A fitted metric provider for encircled energy, FWHM and Strehl.

    Raises:
        TypeError: If samples or quantities have unsupported types.
        ValueError: If measurement or fitting rejects the samples or precision.
    """

    metrics = measure_psf_metrics(
        samples, dtype=dtype, preserve_normalization=preserve_normalization
    )
    return build_psf_metric_interpolator(
        metrics,
        dtype=dtype,
    )


def compare_psf_metric_interpolator(
    interpolator: BasePsfMetricInterpolator,
    samples: PsfMetricSamples,
) -> PsfMetricComparisonSummary:
    """Evaluate at the supplied sample coordinates and compare metric values.

    Args:
        interpolator: Built or loaded PSF metric interpolator.
        samples: Reference metric values and coordinates for comparison.

    Returns:
        RMS and maximum absolute residual for each metric in its measurement
        units, together with the number of sampled zenith angles and field points.

    Raises:
        TypeError: If samples or quantities have invalid types.
        ValueError: If samples are invalid, lie outside the fitted coordinate ranges,
            or produce invalid metric predictions.
    """

    samples = _validate_and_convert_metric_samples(samples, dtype=interpolator.dtype)
    num_zenith_samples, num_points = samples.ee.shape
    zenith_angles = None
    if samples.zenith_angle is not None:
        zenith_angles = (
            np.repeat(samples.zenith_angle.to_value(u.deg), num_points) * u.deg
        )
    prediction = interpolator.evaluate(
        zenith_angle=zenith_angles,
        x=np.tile(samples.x.to_value(u.arcsec), num_zenith_samples) * u.arcsec,
        y=np.tile(samples.y.to_value(u.arcsec), num_zenith_samples) * u.arcsec,
    )
    residuals = {
        name: getattr(prediction, name).to_value(unit)
        - getattr(samples, name).to_value(unit).reshape(-1)
        for name, unit in _METRIC_UNITS.items()
    }
    return PsfMetricComparisonSummary(
        metric_rms_error={
            name: float(np.sqrt(np.mean(residual**2))) * _METRIC_UNITS[name]
            for name, residual in residuals.items()
        },
        metric_max_abs_error={
            name: float(np.max(np.abs(residual))) * _METRIC_UNITS[name]
            for name, residual in residuals.items()
        },
        num_planes=num_zenith_samples,
        num_points=num_points,
    )


def save_psf_metric_interpolator(
    interpolator: BasePsfMetricInterpolator,
    path: Path,
    *,
    overwrite: bool = False,
) -> None:
    """Write the NGS metric tables and fit to a versioned HDF5 file."""
    if not isinstance(interpolator, BasePsfMetricInterpolator):
        raise TypeError("interpolator must be a BasePsfMetricInterpolator instance.")
    interpolator.save(path, overwrite=overwrite)


def load_psf_metric_interpolator(
    path: Path,
    *,
    dtype: DTypeLike | None = None,
) -> NgsHoPsfMetricInterpolator:
    """Load the fitted NGS HO metric provider."""
    return NgsHoPsfMetricInterpolator.load(path, dtype=dtype)
