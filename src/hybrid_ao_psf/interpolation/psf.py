"""Science high-order PSF interpolation over field position, airmass and wavelength."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from ao_core.stats import (
    EE_GEOMETRY_ENCIRCLED,
    PsfMetadata,
    compute_psf_ee,
    compute_psf_fwhm,
)
from astropy import units as u
from numpy.typing import DTypeLike

from .._units import quantity_value, require_quantity
from .._validation import (
    coordinate_precision,
    require_positive_scalar,
    snap_coordinate_range,
    validate_psf_dtype,
)
from ..contracts import PsfPrediction
from ._core import (
    _ReadOnlyRbfInterpolator,
    axis_index,
    field_coordinates,
    interpolation_axis_weights,
    require_finite_vector,
    require_positive_vector,
    require_pupil,
    unique_sorted,
    validate_rectangular_field_coordinates,
    zenith_angle_to_airmass,
)
from ._psf_base import BasePsfInterpolator
from ._spatial import (
    fit_spatial_spline,
    read_spatial_spline,
    spatial_weights,
    validate_spatial_spline,
    write_spatial_spline,
)
from ._wavelength import blend_log_otf, project_positive_flux

COORD_AIRMASS = "airmass"
COORD_WAVELENGTH = "wavelength"
_AXIS_ATOL = 1.0e-10
_FIELD_TOL_ARCSEC = 1e-6


@dataclass(frozen=True, kw_only=True)
class PsfSamples:
    """PSF samples used to build an interpolation file.

    Each PSF cube contains the images at all field points for one wavelength
    and zenith angle. Image interpolation accepts a shared wavelength and
    pixel scale or one value of each per cube. Metric measurement also
    accepts one value per PSF.

    Attributes:
        x: Field x-coordinates in arcseconds.
        y: Field y-coordinates in arcseconds.
        psfs: One PSF cube with shape ``(field_points, rows, columns)`` or
            a stack with shape ``(cubes, field_points, rows, columns)``. Use
            the same field points in the same order in every cube. Image
            columns increase toward ``+x`` and rows toward ``+y``.
        wavelength: PSF wavelength compatible with micrometres.
        pixel_scale: Angular pixel scale compatible with milliarcseconds.
        tel_diameter: Telescope diameter in metres.
        tel_pupil: Shared, dimensionless two-dimensional telescope pupil.
        zenith_angle: Optional scalar fixed zenith angle or one value per
            cube. Multiple unique values activate airmass interpolation.
    """

    x: u.Quantity
    y: u.Quantity
    psfs: np.ndarray
    wavelength: u.Quantity
    pixel_scale: u.Quantity
    tel_diameter: u.Quantity
    tel_pupil: u.Quantity
    zenith_angle: u.Quantity | None = None


@dataclass(frozen=True)
class PsfComparisonSummary:
    """Residuals from comparing predicted images with supplied reference samples.

    Attributes:
        psf_nrms_mean: Mean over images of the pixel residual RMS divided by
            the corresponding source image's pixel RMS.
        psf_nrms_max: Maximum of those normalized image residuals.
        pixel_scale_max_abs_error: Largest absolute pixel scale error in milliarcseconds.
        metric_rms_error: RMS residual by metric. FWHM is in milliarcseconds and
            encircled energy is dimensionless.
        metric_max_abs_error: Maximum absolute residual in the same metric units.
        num_cubes: Number of PSF cubes compared.
        num_points: Number of field points per cube.
    """

    psf_nrms_mean: float
    psf_nrms_max: float
    pixel_scale_max_abs_error: u.Quantity
    metric_rms_error: dict[str, u.Quantity]
    metric_max_abs_error: dict[str, u.Quantity]
    num_cubes: int
    num_points: int


@dataclass(frozen=True)
class ScienceHoPsfInterpolator(BasePsfInterpolator):
    """Predict science HO PSFs on a common diffraction-sampled image grid.

    Evaluate a zero-smoothing spline across the field first. Interpolate
    the resulting images in airmass and then interpolate their OTFs in
    wavelength. The pixel scale is interpolated linearly in wavelength.
    """

    method = "hybrid_sci_ho"
    _spline: _ReadOnlyRbfInterpolator | None = field(kw_only=True, repr=False)

    @classmethod
    def _read_interpolation_data(cls, group: h5py.Group) -> dict[str, Any]:
        return {
            **super()._read_interpolation_data(group),
            "_spline": read_spatial_spline(group),
        }

    def _write_interpolation_data(self, group: h5py.Group) -> None:
        write_spatial_spline(group, self._spline)

    def _validate_interpolation(self) -> None:
        nodes = field_coordinates(self.x, self.y)
        validate_spatial_spline(nodes, self._spline)
        if self.coordinate_order != _coordinate_order_for_axes(
            self.zenith_angle_axis, self.wavelength_axis
        ):
            raise ValueError("Science PSF axes do not match the sampled grid.")
        if not np.array_equal(
            self.airmass_axis, zenith_angle_to_airmass(self.zenith_angle_axis)
        ):
            raise ValueError(
                "Science PSF airmass axis does not match the zenith angles."
            )
        if (
            self.wavelength_axis.size == 0
            or np.any(self.wavelength_axis.value <= 0)
            or np.any(np.diff(self.zenith_angle_axis) <= 0)
            or np.any(np.diff(self.wavelength_axis) <= 0)
        ):
            raise ValueError(
                "Science PSF wavelength and zenith-angle axes must be ordered."
            )
        shape = _varying_physical_shape(
            self.coordinate_order,
            self.zenith_angle_axis,
            self.wavelength_axis,
        )
        if self.psf_grid.shape != (*shape, len(nodes), *self.psf_shape):
            raise ValueError("Science PSF pixels do not match the declared grid.")
        scale = self.pixel_scale_grid.to_value(u.mas)
        if scale.shape != shape or not np.all(np.isfinite(scale) & (scale > 0)):
            raise ValueError(
                "Science PSF pixel scales must be positive on the sampled grid."
            )
        if not np.all(np.isfinite(self.psf_grid)):
            raise ValueError("Science PSF pixels must be finite.")
        _validate_psf_flux(self.psf_grid, label="psf_grid")

    def evaluate(
        self,
        *,
        zenith_angle: u.Quantity | None = None,
        wavelength: u.Quantity | None = None,
        x: u.Quantity,
        y: u.Quantity,
    ) -> PsfPrediction:
        """Evaluate paired field positions for one wavelength and zenith angle."""
        nodes = field_coordinates(self.x, self.y)
        positions = field_coordinates(x, y)
        lower, upper = nodes.min(axis=0), nodes.max(axis=0)
        validate_rectangular_field_coordinates(
            [lower[0], upper[0]],
            [lower[1], upper[1]],
            positions,
            label="PSF",
            atol=_FIELD_TOL_ARCSEC,
        )
        positions = np.clip(positions, lower, upper)
        physical = _physical_coordinate_values(
            self, zenith_angle=zenith_angle, wavelength=wavelength
        )
        wave = physical[COORD_WAVELENGTH]
        spline_weights = spatial_weights(
            nodes, self._spline, positions, tolerance=_FIELD_TOL_ARCSEC
        )
        mass_weights = _axis_bracket(
            self.airmass_axis.value, physical.get(COORD_AIRMASS)
        )
        wave_weights = _axis_bracket(self.wavelength_axis.to_value(u.um), wave)
        images, scales = [], []
        for wave_index, _ in wave_weights:
            image = np.zeros((len(positions), *self.psf_shape), dtype=np.float64)
            scale = 0.0
            for mass_index, weight in mass_weights:
                index = (*mass_index, *wave_index)
                plane = self.psf_grid[index].reshape(len(nodes), -1)
                image += weight * (spline_weights @ plane).reshape(image.shape)
                scale += weight * self.pixel_scale_grid[index].to_value(u.mas)
            images.append(image)
            scales.append(scale)
        psfs = images[0]
        pixel_scale = scales[0]
        if len(images) == 2:
            lower_wave, upper_wave = (
                self.wavelength_axis.value[index[0]] for index, _ in wave_weights
            )
            otf_weight = (wave**-2 - lower_wave**-2) / (upper_wave**-2 - lower_wave**-2)
            psfs = blend_log_otf(*images, otf_weight)
            pixel_scale = sum(
                weight * scale
                for (_, weight), scale in zip(wave_weights, scales, strict=True)
            )
        project_positive_flux(psfs)
        _validate_psf_flux(psfs, label="predicted PSFs")
        pixel_scale = pixel_scale * u.mas
        return PsfPrediction(
            psfs=psfs,
            dtype=self.dtype,
            pixel_scale=pixel_scale,
            full_flux=self.full_flux,
            metadata=PsfMetadata(
                wavelength=wave * u.um,
                pixel_scale=pixel_scale,
                tel_diameter=self.tel_diameter,
                tel_pupil=self.tel_pupil,
            ),
        )


def _axis_bracket(
    axis: np.ndarray, coordinate: float | None
) -> list[tuple[tuple[int, ...], float]]:
    if axis.size <= 1:
        return [((), 1.0)]
    return [
        ((index,), weight)
        for index, weight in interpolation_axis_weights(axis, coordinate, label="PSF")
    ]


def _coordinate_order_for_axes(
    zenith: u.Quantity, wavelength: u.Quantity
) -> tuple[str, ...]:
    physical = tuple(
        name
        for name, axis in (
            (COORD_AIRMASS, zenith),
            (COORD_WAVELENGTH, wavelength),
        )
        if axis.size > 1
    )
    return (*physical, "field")


def _validate_psf_flux(psfs: np.ndarray, *, label: str) -> None:
    flux = np.sum(psfs, axis=(-2, -1), dtype=np.float64)
    if not np.all(np.isfinite(flux)):
        raise ValueError(f"{label} must have finite per-PSF total flux.")
    if np.any(flux <= 0.0):
        raise ValueError(f"{label} must have strictly positive per-PSF total flux.")


def _validate_source_psfs(
    psfs: Any, *, label: str, num_points: int, dtype: np.dtype
) -> np.ndarray:
    array = np.asarray(psfs, dtype=dtype)
    if array.ndim == 3:
        array = array[np.newaxis, ...]
    if array.ndim != 4:
        raise ValueError(
            f"{label} must have ndim=3 or ndim=4, got shape {array.shape}."
        )
    if array.shape[1] != int(num_points):
        raise ValueError(
            f"{label} point dimension must match {int(num_points)} field coordinates; got shape {array.shape}."
        )
    if not np.all(np.isfinite(array)):
        raise ValueError(f"{label} must contain only finite values.")
    _validate_psf_flux(array, label=label)
    return array


def _validate_and_convert_cube_values(
    value: Any,
    *,
    unit: u.UnitBase,
    label: str,
    length: int,
    positive: bool,
    dtype=np.float64,
) -> u.Quantity:
    array = quantity_value(value, unit, label=label, dtype=dtype)
    if array.ndim == 0:
        vector = np.full(int(length), float(array), dtype=dtype)
    else:
        vector = array.reshape(-1)
        if vector.size != int(length):
            raise ValueError(
                f"{label} must be scalar or have one value per cube; got length {vector.size}."
            )
    if positive:
        vector = require_positive_vector(
            vector, label=label, length=length, dtype=dtype
        )
    else:
        vector = require_finite_vector(vector, label=label, length=length, dtype=dtype)
    return vector * unit


def _validate_and_convert_zenith_angles(
    value: Any, *, label: str, length: int, dtype=np.float64
) -> u.Quantity | None:
    if value is None:
        return None
    return _validate_and_convert_cube_values(
        value, unit=u.deg, label=label, length=length, positive=False
    )


def _validate_and_convert_psf_samples(
    samples: PsfSamples, *, dtype: np.dtype
) -> PsfSamples:
    """Validate image samples and express their physical metadata per cube."""
    if not isinstance(samples, PsfSamples):
        raise TypeError("samples must be a PsfSamples instance.")
    coordinates = field_coordinates(samples.x, samples.y)
    psfs = _validate_source_psfs(
        samples.psfs, label="psfs", num_points=coordinates.shape[0], dtype=dtype
    )
    num_cubes = psfs.shape[0]
    wavelength = _validate_and_convert_cube_values(
        samples.wavelength,
        unit=u.um,
        label="wavelength",
        length=num_cubes,
        positive=True,
    )
    pixel_scale = _validate_and_convert_cube_values(
        samples.pixel_scale,
        unit=u.mas,
        label="pixel_scale",
        length=num_cubes,
        positive=True,
    )
    zenith_angle = _validate_and_convert_zenith_angles(
        samples.zenith_angle,
        label="zenith_angle",
        length=num_cubes,
    )
    return PsfSamples(
        x=coordinates[:, 0] * u.arcsec,
        y=coordinates[:, 1] * u.arcsec,
        psfs=psfs,
        wavelength=wavelength,
        pixel_scale=pixel_scale,
        tel_diameter=require_positive_scalar(
            quantity_value(samples.tel_diameter, u.m, label="tel_diameter"),
            label="tel_diameter",
        )
        * u.m,
        tel_pupil=require_pupil(
            quantity_value(
                samples.tel_pupil, u.dimensionless_unscaled, label="tel_pupil"
            ),
            dtype=np.float64,
        )
        * u.dimensionless_unscaled,
        zenith_angle=zenith_angle,
    )


def _varying_physical_shape(
    coordinate_order: tuple[str, ...],
    zenith_axis: np.ndarray,
    wavelength_axis: np.ndarray,
) -> tuple[int, ...]:
    """Return the shape of the varying airmass and wavelength axes."""
    shape: list[int] = []
    if COORD_AIRMASS in coordinate_order:
        shape.append(int(zenith_axis.size))
    if COORD_WAVELENGTH in coordinate_order:
        shape.append(int(wavelength_axis.size))
    return tuple(shape)


def _physical_grid_index(
    coordinate_order: tuple[str, ...],
    zenith_axis: np.ndarray,
    wavelength_axis: np.ndarray,
    zenith_angle: float | None,
    wavelength: float,
) -> tuple[int, ...]:
    index: list[int] = []
    if COORD_AIRMASS in coordinate_order:
        if zenith_angle is None:
            raise ValueError(
                "zenith_angle is required for varying airmass interpolation."
            )
        index.append(axis_index(zenith_axis, float(zenith_angle), label="zenith_angle"))
    if COORD_WAVELENGTH in coordinate_order:
        index.append(axis_index(wavelength_axis, float(wavelength), label="wavelength"))
    return tuple(index)


def _validate_fixed_value(
    value: float, fixed: float, *, label: str, dtype=np.float64
) -> None:
    if not np.isclose(
        np.dtype(dtype).type(value),
        np.dtype(dtype).type(fixed),
        rtol=2 * np.finfo(dtype).eps if np.dtype(dtype).itemsize == 4 else 0.0,
        atol=_AXIS_ATOL,
    ):
        raise ValueError(
            f"{label}={value} does not match this interpolator's fixed {label}={fixed}."
        )


def _physical_coordinate_values(
    interpolator: ScienceHoPsfInterpolator,
    *,
    zenith_angle: u.Quantity | None,
    wavelength: u.Quantity | None,
) -> dict[str, float]:
    """Resolve physical coordinates and snap rounding-level endpoint offsets."""
    values: dict[str, float] = {}
    if COORD_AIRMASS in interpolator.coordinate_order:
        if zenith_angle is None:
            raise ValueError("zenith_angle is required by this PSF file.")
        values[COORD_AIRMASS] = float(
            zenith_angle_to_airmass(
                require_quantity(zenith_angle, u.deg, label="zenith_angle")
            ).value
        )
    elif zenith_angle is not None and interpolator.zenith_angle_axis.size == 1:
        _validate_fixed_value(
            float(
                require_quantity(zenith_angle, u.deg, label="zenith_angle").to_value(
                    u.deg
                )
            ),
            float(interpolator.zenith_angle_axis[0].to_value(u.deg)),
            label="zenith_angle",
            dtype=interpolator.grid_precision,
        )

    if COORD_WAVELENGTH in interpolator.coordinate_order:
        if wavelength is None:
            raise ValueError("wavelength is required by this PSF file.")
        values[COORD_WAVELENGTH] = require_positive_scalar(
            quantity_value(wavelength, u.um, label="wavelength"), label="wavelength"
        )
    else:
        fixed_wavelength = float(interpolator.wavelength_axis[0].to_value(u.um))
        if wavelength is not None:
            _validate_fixed_value(
                require_positive_scalar(
                    quantity_value(wavelength, u.um, label="wavelength"),
                    label="wavelength",
                ),
                fixed_wavelength,
                label="wavelength",
                dtype=interpolator.grid_precision,
            )
        values[COORD_WAVELENGTH] = fixed_wavelength
    for name, axis in (
        (COORD_AIRMASS, interpolator.airmass_axis),
        (COORD_WAVELENGTH, interpolator.wavelength_axis),
    ):
        if name in interpolator.coordinate_order:
            values[name] = float(
                snap_coordinate_range(
                    values[name],
                    axis.value,
                    dtype=interpolator.grid_precision,
                    label=name,
                )
            )
    return values


def build_psf_interpolator(
    samples: PsfSamples,
    *,
    dtype: DTypeLike = np.float32,
    full_flux: float = 1.0,
) -> ScienceHoPsfInterpolator:
    """Fit the science HO interpolator to a complete grid of observing planes.

    Each wavelength and zenith-angle combination shares the same field
    positions and diffraction sampling. Output pixels use the selected dtype.
    """
    dtype = validate_psf_dtype(dtype)
    grid_precision = (
        coordinate_precision(
            dtype, samples.x, samples.y, samples.zenith_angle, samples.wavelength
        )
        if isinstance(samples, PsfSamples)
        else dtype
    )
    samples = _validate_and_convert_psf_samples(samples, dtype=dtype)
    wavelength = unique_sorted(samples.wavelength.to_value(u.um), label="wavelength")
    zenith = (
        unique_sorted(samples.zenith_angle.to_value(u.deg), label="zenith_angle")
        if samples.zenith_angle is not None
        else np.empty(0)
    )
    order = _coordinate_order_for_axes(zenith, wavelength)
    shape = _varying_physical_shape(order, zenith, wavelength)
    cube_indices = np.full(shape, -1, dtype=int)
    for i, wave in enumerate(samples.wavelength.to_value(u.um)):
        angle = None if samples.zenith_angle is None else samples.zenith_angle[i].value
        index = _physical_grid_index(order, zenith, wavelength, angle, wave)
        if cube_indices[index] != -1:
            raise ValueError("Duplicate PSF cube for varying physical coordinates.")
        cube_indices[index] = i
    if np.any(cube_indices < 0):
        raise ValueError(
            "PSF samples must form a complete varying physical-coordinate grid."
        )
    interpolator = ScienceHoPsfInterpolator(
        coordinate_order=order,
        zenith_angle_axis=zenith * u.deg,
        airmass_axis=zenith_angle_to_airmass(zenith * u.deg),
        wavelength_axis=wavelength * u.um,
        x=samples.x,
        y=samples.y,
        psf_shape=samples.psfs.shape[-2:],
        pixel_scale_grid=samples.pixel_scale[cube_indices],
        tel_diameter=samples.tel_diameter,
        tel_pupil=samples.tel_pupil,
        psf_grid=samples.psfs[cube_indices],
        full_flux=full_flux,
        _spline=fit_spatial_spline(field_coordinates(samples.x, samples.y)),
        grid_precision=grid_precision,
        dtype=dtype,
    )
    interpolator._validate_interpolation()
    return interpolator


def _psf_nrms(reference: np.ndarray, measured: np.ndarray) -> np.ndarray:
    numerator = np.sqrt(
        np.mean((np.asarray(measured) - np.asarray(reference)) ** 2, axis=(-2, -1))
    )
    denominator = np.sqrt(np.mean(np.asarray(reference) ** 2, axis=(-2, -1)))
    return numerator / denominator


def _metric_errors(
    reference_psfs: np.ndarray,
    measured_psfs: np.ndarray,
    *,
    wavelength: u.Quantity,
    reference_pixel_scale: float,
    prediction_metadata: PsfMetadata,
    tel_diameter: float,
    tel_pupil: u.Quantity,
) -> dict[str, np.ndarray]:
    dtype = reference_psfs.dtype
    reference_metadata = PsfMetadata(
        wavelength=wavelength.to(u.um),
        pixel_scale=float(reference_pixel_scale) * u.mas,
        tel_diameter=float(tel_diameter) * u.m,
        tel_pupil=tel_pupil.to(u.dimensionless_unscaled),
    )
    reference_fwhm = np.asarray(
        compute_psf_fwhm(
            reference_psfs, reference_metadata, preprocess="default", dtype=dtype
        ),
        dtype=dtype,
    ).reshape(-1)
    measured_fwhm = np.asarray(
        compute_psf_fwhm(
            measured_psfs, prediction_metadata, preprocess="default", dtype=dtype
        ),
        dtype=dtype,
    ).reshape(-1)
    if not np.all(np.isfinite(reference_fwhm)) or not np.all(
        np.isfinite(measured_fwhm)
    ):
        raise ValueError("PSF comparison could not compute finite fwhm metrics.")

    ee_aperture_diameters = (
        np.asarray(2.0 * reference_fwhm, dtype=dtype).reshape(-1, 1) * u.mas
    )
    reference_ee = np.asarray(
        compute_psf_ee(
            reference_psfs,
            reference_metadata,
            ee_apertures=ee_aperture_diameters,
            ee_geometry=EE_GEOMETRY_ENCIRCLED,
            preprocess="default",
            dtype=dtype,
        ),
        dtype=dtype,
    ).reshape(-1)
    measured_ee = np.asarray(
        compute_psf_ee(
            measured_psfs,
            prediction_metadata,
            ee_apertures=ee_aperture_diameters,
            ee_geometry=EE_GEOMETRY_ENCIRCLED,
            preprocess="default",
            dtype=dtype,
        ),
        dtype=dtype,
    ).reshape(-1)
    if not np.all(np.isfinite(reference_ee)) or not np.all(np.isfinite(measured_ee)):
        raise ValueError("PSF comparison could not compute finite ee metrics.")
    return {
        "fwhm": measured_fwhm - reference_fwhm,
        "ee": measured_ee - reference_ee,
    }


def compare_psf_interpolator(
    interpolator: BasePsfInterpolator,
    samples: PsfSamples,
) -> PsfComparisonSummary:
    """Evaluate reference coordinates and compare the predicted and supplied PSFs.

    For each pair, use the source image's FWHM as the encircled-energy
    aperture radius for both images.

    Args:
        interpolator: Built or loaded PSF interpolator.
        samples: Reference images and coordinates for comparison.

    Returns:
        Image residual statistics and pixel-scale, FWHM and encircled-energy
        errors across the compared samples.

    Raises:
        TypeError: If the samples or physical metadata use unsupported types.
        ValueError: If samples are invalid, requested coordinates lie outside the coordinate ranges,
            or comparison cannot yield finite metrics.
    """

    samples = _validate_and_convert_psf_samples(samples, dtype=interpolator.dtype)
    residuals: list[np.ndarray] = []
    pixel_scale_errors: list[float] = []
    metric_errors: dict[str, list[np.ndarray]] = {"fwhm": [], "ee": []}
    for index in range(samples.psfs.shape[0]):
        wavelength = samples.wavelength[index]
        prediction = interpolator.evaluate(
            zenith_angle=None
            if samples.zenith_angle is None
            else samples.zenith_angle[index],
            wavelength=wavelength,
            x=samples.x,
            y=samples.y,
        )
        reference = samples.psfs[index]
        residuals.append(_psf_nrms(reference, prediction.psfs))
        pixel_scale_errors.append(
            abs(
                float(samples.pixel_scale[index].to_value(u.mas))
                - prediction.pixel_scale.to_value(u.mas)
            )
        )
        cube_metric_errors = _metric_errors(
            reference,
            prediction.psfs,
            wavelength=wavelength,
            reference_pixel_scale=float(samples.pixel_scale[index].to_value(u.mas)),
            prediction_metadata=prediction.metadata,
            tel_diameter=float(samples.tel_diameter.to_value(u.m)),
            tel_pupil=samples.tel_pupil,
        )
        for name, values in cube_metric_errors.items():
            metric_errors[name].append(values)
    residual = np.concatenate(residuals)
    metric_units = {"fwhm": u.mas, "ee": u.one}
    metric_error_arrays = {
        name: np.concatenate(values) for name, values in metric_errors.items()
    }
    return PsfComparisonSummary(
        psf_nrms_mean=float(np.mean(residual)),
        psf_nrms_max=float(np.max(residual)),
        pixel_scale_max_abs_error=float(np.max(pixel_scale_errors)) * u.mas,
        metric_rms_error={
            name: float(np.sqrt(np.mean(values**2))) * metric_units[name]
            for name, values in metric_error_arrays.items()
        },
        metric_max_abs_error={
            name: float(np.max(np.abs(values))) * metric_units[name]
            for name, values in metric_error_arrays.items()
        },
        num_cubes=int(samples.psfs.shape[0]),
        num_points=int(samples.psfs.shape[1]),
    )


def save_psf_interpolator(
    interpolator: BasePsfInterpolator,
    path: Path,
    *,
    overwrite: bool = False,
) -> None:
    """Write a versioned HDF5 PSF library with fitted interpolation metadata.

    Create missing parent directories and save the file atomically.

    Args:
        interpolator: Fitted image provider to save.
        path: Destination HDF5 path.
        overwrite: Whether an existing file may be replaced.

    Raises:
        FileExistsError: If the destination exists and overwrite is false.
        TypeError: If the file type or metadata types are invalid.
        ValueError: If the file fails validation.
    """
    if not isinstance(interpolator, BasePsfInterpolator):
        raise TypeError("interpolator must be a BasePsfInterpolator instance.")
    interpolator.save(path, overwrite=overwrite)


def load_psf_interpolator(
    path: Path,
    *,
    dtype: DTypeLike | None = None,
) -> ScienceHoPsfInterpolator:
    """Load a science HO interpolator and its stored spatial spline from HDF5."""
    return ScienceHoPsfInterpolator.load(path, dtype=dtype)
