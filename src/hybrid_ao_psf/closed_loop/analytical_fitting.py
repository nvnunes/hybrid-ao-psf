"""Sample Analytical LO inputs and fit the shared Precomputed products."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from astropy import units as u
from numpy.typing import ArrayLike

from ..contracts import LowOrderModel
from ..fitted._atmosphere import _atmosphere_from_header, _atmosphere_header
from ..fitted.coma import GriddedComaResponse, save_coma_calibration
from ..fitted.contracts import CalibrationPhotometry
from ..fitted.covariance import CovarianceFunctions, save_covariance_calibration
from ..fitted.files import _read_calibration_manifest
from ..fitted.products import (
    controller_header,
    load_product,
    photometry_header,
    read_controller_header,
    read_photometry_header,
    save_product,
)
from ..fitted.reconstructor import (
    ReconstructorNoiseModel,
    save_reconstructor_calibration,
)
from ..fitted.sensing import SensingModel, save_sensing_calibration
from ..fitted.sensing_response import SensingResponseModel
from .analytical import AnalyticalInputs

if TYPE_CHECKING:
    from ..config import HybridConfiguration

_SAMPLE_KIND = "hybrid-ao-psf-analytical-samples"
_PRECISION = "float64"
_ABSOLUTE_BLOCKS = ("C_Tc_Tc", "C_t_Tc", "C_Tt_Tc")
_SEPARATION_BLOCKS = ("C_t_t", "C_t_Tt", "C_Tt_Tt")


def _sampling_axis(values, name):
    axis = np.asarray(values, dtype=np.float64)
    if axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all() or np.any(np.diff(axis) <= 0):
        raise ValueError(f"{name} must be a finite, increasing sampling axis")
    return axis


def _field_points(axis):
    return np.stack(np.meshgrid(axis, axis, indexing="ij"), axis=-1).reshape(-1, 2)


def _sample_covariances(state, field, separation, strengths):
    positions = _field_points(field)
    count, channels = len(positions), len(strengths)
    coma, science_coma, tilt_coma = state.coma.filtered_covariances(positions, positions, strengths)
    absolute = {
        "C_Tc_Tc": coma.reshape(count, channels, 6, count, channels, 6)
        .transpose(0, 3, 1, 4, 2, 5),
        "C_t_Tc": science_coma.reshape(count, 2, count, channels, 6).transpose(0, 2, 3, 1, 4),
        "C_Tt_Tc": tilt_coma.reshape(count, channels, 2, count, channels, 6)
        .transpose(0, 3, 1, 4, 2, 5),
    }
    points = _field_points(separation)
    channels += 1
    groups = []
    for start in range(0, len(points), 20):
        batch = points[start : start + 20]
        joint = state.tilt.joint_tilt(np.vstack([[0.0, 0.0], batch]), strengths)
        block = joint.reshape(1 + len(batch), channels, 2, 1 + len(batch), channels, 2)
        groups.append(block[1:, :, :, 0, :, :].copy())
    samples = np.concatenate(groups)
    shape = (len(separation), len(separation))
    b = len(strengths)
    return absolute | {
        "C_t_t": samples[:, 0, :, 0, :].reshape(*shape, 2, 2),
        "C_t_Tt": samples[:, 0, :, 1:, :].transpose(0, 2, 1, 3).reshape(*shape, b, 2, 2),
        "C_Tt_Tt": samples[:, 1:, :, 1:, :].transpose(0, 1, 3, 2, 4)
        .reshape(*shape, b, b, 2, 2),
    }


def _sample_reconstructor(inputs, signals, widths, bounds=None):
    if bounds is not None:
        signal_range, fwhm_range = (np.asarray(values, dtype=float) for values in bounds)
        for axis in (signal_range, fwhm_range):
            if axis.shape != (2,) or not 0 < axis[0] < axis[1] < np.inf:
                raise ValueError("Reconstructor bounds must be positive increasing pairs")
        signal_knots = np.geomspace(*signal_range, len(signals))
        width_knots = np.linspace(*fwhm_range, len(widths))
        outside_signal = (signal_knots < signals[0]) | (signal_knots > signals[-1])
        outside_width = (width_knots < widths[0]) | (width_knots > widths[-1])
        signals = np.sort(np.r_[signals, signal_knots[outside_signal]])
        widths = np.sort(np.r_[widths, width_knots[outside_width]])

    signal_grid, width_grid = np.meshgrid(signals, widths, indexing="ij")
    signal, width = signal_grid.ravel(), width_grid.ravel()
    prior = np.empty(signal.size)
    # AO Core returns a square covariance matrix. Bound its temporary size.
    for start in range(0, signal.size, 256):
        batch = slice(start, start + 256)
        prior[batch] = inputs._sensing.reconstructor_noise_prior(
            signal[batch], width[batch], np.ones(len(signal[batch]))
        ).diagonal()[::2]
    return {
        "prior_signal": signals,
        "prior_fwhm_mas": widths,
        "prior_variance_mas2": prior.reshape(signal_grid.shape) * inputs.configuration.reconstructor_noise_variance_multiplier,
    }


def _measure_sensing_grid(inputs, zenith, field, magnitudes):
    positions = _field_points(field)
    spots = inputs._read_ngs_psfs(positions * u.arcsec, zenith)
    pixels = np.full(len(positions), spots.pixel_scale.to_value(u.mas))
    sensing = inputs._sensing
    widths, energies = sensing.spot_metrics(spots.psfs, pixels)
    counts = inputs._photons_per_frame(magnitudes * u.mag)
    sensing_values = np.empty((len(positions), len(magnitudes), 2, 2))
    coma_responses = np.empty((len(positions), len(magnitudes), 3))
    for index, count in enumerate(counts):
        table = sensing.prepare_centroid_table(float(count))
        single = [
            sensing.measure((image,), (pixel,), (count,), centroid_tables=(table,))[0]
            for image, pixel in zip(spots.psfs, pixels, strict=True)
        ]
        multi = sensing.measure(
            spots.psfs, pixels, np.full(len(pixels), count),
            centroid_tables=(table,) * len(pixels),
        )
        for family, measurements in enumerate((single, multi)):
            sensing_values[:, index, family] = [
                (row.gain, row.variance) for row in measurements
            ]
        coma_responses[:, index] = [row.coma_response for row in single]
    shape = (len(field), len(field), len(magnitudes))
    return (
        sensing_values.reshape(*shape, 2, 2),
        coma_responses.reshape(*shape, 3),
        widths,
        energies,
        counts,
    )


def _sample_sensing(
    inputs, zenith, field, magnitudes, reconstructor_bounds,
    reconstructor_magnitudes=None, reconstructor_grid=None,
):
    sensing, coma, widths, energies, counts = _measure_sensing_grid(
        inputs, zenith, field, magnitudes,
    )
    if reconstructor_grid is None:
        if reconstructor_magnitudes is not None:
            counts = inputs._photons_per_frame(reconstructor_magnitudes * u.mag)
        signals = np.geomspace(counts.min() * energies.min() * .85, counts.max() * energies.max() * 1.15, 33)
        fwhm = np.linspace(widths.min() * .85, widths.max() * 1.15, 33)
    else:
        signals, fwhm = reconstructor_grid
    return {
        "sensing": sensing,
        "coma_response": coma,
        **_sample_reconstructor(inputs, signals, fwhm, reconstructor_bounds),
    }


def sample_analytical_inputs(
    configuration: HybridConfiguration,
    output: str | Path,
    *,
    zenith_angle: u.Quantity,
    covariance_field: ArrayLike,
    separation: ArrayLike,
    feedback: ArrayLike,
    sensing_field: ArrayLike,
    magnitudes: ArrayLike,
    cache_dir: str | Path | None = None,
    reconstructor_bounds: tuple[tuple[float, float], tuple[float, float]] | None = None,
    sensing_response_grid: tuple[ArrayLike, ArrayLike] | None = None,
    reconstructor_magnitudes: ArrayLike | None = None,
    reconstructor_grid: tuple[ArrayLike, ArrayLike] | None = None,
) -> None:
    """Write a single-plane Analytical sampling manifest and its numerical arrays.

    Each grid axis needs at least two finite, strictly increasing values.
    The same coordinate axis is used for x and y within each grid.

    Args:
        configuration: Loaded Analytical configuration using the desired NGS
            HO PSFs and atmosphere.
        output: Directory for the sample manifest and companion NPZ.
        zenith_angle: Scalar angular quantity for the sampled plane.
        covariance_field: Absolute field coordinates in arcseconds for coma
            covariance and its cross-covariances with tilt.
        separation: Cartesian separations in arcseconds for stationary tilt
            covariance blocks.
        feedback: Dimensionless scalar feedback strengths.
        sensing_field: Absolute field coordinates in arcseconds for WFS gain,
            noise variance and coma response.
        magnitudes: Guide-star magnitudes at which to sample the WFS response
            using the configured magnitude zeropoint.
        cache_dir: Optional Analytical cache directory for the zenith state.
        reconstructor_bounds: Optional additional (min, max) ranges for
            detected photons per frame and FWHM in mas. Retains the sampled
            knots and extends the prior to cover the requested ranges.
        sensing_response_grid: Optional (field in arcseconds, magnitude) axes
            for gain and noise variance. The original sampling axes supply
            the coma response and reconstructor prior.
        reconstructor_magnitudes: Optional magnitudes defining the photon-count
            range for the prior. Defaults to the coma sampling magnitudes.
        reconstructor_grid: Explicit (detected photons per frame, FWHM in mas)
            axes for the prior, replacing automatic axis selection.
    """
    if configuration.lo_model is not LowOrderModel.ANALYTICAL:
        raise ValueError("Analytical sampling requires an analytical configuration")
    zenith = float(zenith_angle.to_value(u.deg))
    if not 0 <= zenith < 90:
        raise ValueError("Analytical sample zenith angle must be in [0, 90) degrees")
    zenith_angle = zenith * u.deg
    axes = {
        key: _sampling_axis(values, key)
        for key, values in {
            "covariance_field": covariance_field,
            "separation": separation,
            "feedback": feedback,
            "sensing_field": sensing_field,
            "magnitudes": magnitudes,
        }.items()
    }
    if sensing_response_grid is not None:
        field, magnitude = sensing_response_grid
        response_field = _sampling_axis(field, "sensing response field")
        response_magnitudes = _sampling_axis(magnitude, "sensing response magnitudes")
    if reconstructor_magnitudes is not None:
        reconstructor_magnitudes = _sampling_axis(reconstructor_magnitudes, "reconstructor magnitude")
    if reconstructor_grid is not None:
        if reconstructor_bounds is not None or reconstructor_magnitudes is not None:
            raise ValueError("Explicit reconstructor grid replaces bounds and magnitudes")
        signal, width = reconstructor_grid
        reconstructor_grid = (
            _sampling_axis(signal, "reconstructor signal"),
            _sampling_axis(width, "reconstructor FWHM"),
        )
    inputs = AnalyticalInputs(configuration, dtype=np.float64, cache_dir=cache_dir)
    state = inputs._at_zenith(zenith_angle)
    photometry = CalibrationPhotometry(
        photons_per_frame_zeropoint=inputs._photons_per_frame(np.zeros(1) * u.mag)[0] * u.photon,
        dtype=np.float64,
    )
    header = {
        "precision": _PRECISION,
        "producer_precision": _PRECISION,
        "zenith_deg": zenith,
        "controller": controller_header(inputs._controller),
        "photometry": photometry_header(photometry),
        "atmosphere": _atmosphere_header(configuration.atmosphere),
        "source_ini": str(configuration.source),
        "ngs_psfs": str(configuration.ngs_psf_file),
    }
    arrays = axes | _sample_covariances(state, axes["covariance_field"], axes["separation"], axes["feedback"])
    arrays.update(_sample_sensing(
        inputs, zenith_angle, axes["sensing_field"], axes["magnitudes"],
        reconstructor_bounds, reconstructor_magnitudes, reconstructor_grid,
    ))
    if sensing_response_grid is not None:
        response, _, _, _, _ = _measure_sensing_grid(
            inputs, zenith_angle, response_field, response_magnitudes,
        )
        arrays.update(
            sensing=response,
            sensing_field=response_field,
            magnitudes=response_magnitudes,
            coma_field=axes["sensing_field"],
            coma_magnitudes=axes["magnitudes"],
        )
    save_product(
        Path(output) / "samples.json",
        _SAMPLE_KIND,
        header,
        arrays,
        version=3,
    )


def fit_analytical_inputs(
    inputs: str | Path | Iterable[str | Path],
    output: str | Path,
    *,
    reconstructor_zenith: float | None = None,
) -> None:
    """Fit four Precomputed products from compatible saved Analytical samples.

    Args:
        inputs: One sample directory, or the directories for distinct zenith
            planes with common sampling grids, atmosphere and controller.
        output: Directory for the fitted model manifests and companion arrays.
        reconstructor_zenith: Zenith in degrees whose prior covers the expected
            signal and FWHM range. Required when fitting more than one plane.
    """
    directories = [inputs] if isinstance(inputs, (str, Path)) else inputs
    paths_by_zenith = {}
    metadata = []
    for directory in directories:
        path = Path(directory) / "samples.json"
        header, _ = _read_calibration_manifest(path)
        angle = header["zenith_deg"]
        if angle in paths_by_zenith:
            raise ValueError(f"Duplicate Analytical samples at ZA{angle:g}")
        paths_by_zenith[angle] = path
        metadata.append({key: header[key] for key in ("controller", "photometry", "atmosphere", "ngs_psfs")})
    if not metadata or any(item != metadata[0] for item in metadata[1:]):
        raise ValueError("Analytical samples must share the controller, photometry, atmosphere and NGS PSF source")
    zenith = np.array(sorted(paths_by_zenith), dtype=np.float64)
    if reconstructor_zenith is None and len(zenith) == 1:
        reconstructor_zenith = zenith[0]
    if reconstructor_zenith not in paths_by_zenith:
        raise ValueError("Select a sampled zenith for the reconstructor noise prior")

    controller = read_controller_header(metadata[0]["controller"], dtype=np.float64)
    photometry = read_photometry_header(metadata[0]["photometry"], dtype=np.float64)
    atmosphere = _atmosphere_from_header(metadata[0]["atmosphere"])
    axis_names = ("covariance_field", "separation", "feedback", "sensing_field", "magnitudes")
    _, first = load_product(paths_by_zenith[zenith[0]], _SAMPLE_KIND)
    axes = {key: first[key] for key in axis_names}
    sensor_field = axes["sensing_field"]
    magnitudes = axes["magnitudes"]
    coma_field = first.get("coma_field", sensor_field)
    coma_magnitudes = first.get("coma_magnitudes", magnitudes)
    feedback = axes["feedback"]
    separation = axes["separation"]

    sensing_planes = []
    coma_planes = []
    prior = {}

    def covariance_planes():
        for index, angle in enumerate(zenith):
            if index == 0:
                samples = first
            else:
                _, samples = load_product(paths_by_zenith[angle], _SAMPLE_KIND)
                for name, axis in axes.items():
                    if not np.array_equal(samples[name], axis):
                        raise ValueError(f"Analytical sampling axis {name} differs at ZA{angle:g}")
                if not (
                    np.array_equal(samples.get("coma_field", sensor_field), coma_field)
                    and np.array_equal(samples.get("coma_magnitudes", magnitudes), coma_magnitudes)
                ):
                    raise ValueError(f"Analytical coma grid differs at ZA{angle:g}")
            sensing_planes.append(samples.pop("sensing"))
            coma_planes.append(samples.pop("coma_response"))
            if angle == reconstructor_zenith:
                prior.update({name: samples[name] for name in ("prior_signal", "prior_fwhm_mas", "prior_variance_mas2")})
            yield {name: samples.pop(name) for name in (*_ABSOLUTE_BLOCKS, *_SEPARATION_BLOCKS)}

    output = Path(output)
    covariance = CovarianceFunctions.from_samples(
        zenith=zenith, positions=_field_points(axes["covariance_field"]),
        feedback=feedback, planes=covariance_planes(),
        controller=controller, discard=0, atmosphere=atmosphere,
        separation=(separation, separation),
    )
    save_covariance_calibration(covariance, output / "covariance.json")
    grid = {"zenith": zenith, "x": sensor_field, "y": sensor_field, "magnitude": magnitudes}
    sensing = np.stack(sensing_planes)
    response = SensingResponseModel.from_samples(
        **grid,
        gain=sensing[..., 0],
        variance=sensing[..., 1],
        measured_mask=np.ones(sensing.shape[:4], dtype=bool),
        controller=controller,
        photometry=photometry,
        field_radius=min(-sensor_field[0], sensor_field[-1]) * u.arcsec,
        intervals=[[magnitudes[0], magnitudes[-1]]],
    )
    save_sensing_calibration(SensingModel(response=response), output / "sensing.json")
    save_coma_calibration(
        GriddedComaResponse.from_samples(
            zenith=zenith, x=coma_field, y=coma_field, magnitude=coma_magnitudes,
            response=np.stack(coma_planes), photometry=photometry,
        ),
        output / "coma.json",
    )
    save_reconstructor_calibration(
        ReconstructorNoiseModel(
            photons_per_frame=prior["prior_signal"] * u.photon,
            fwhm=prior["prior_fwhm_mas"] * u.mas,
            variance=prior["prior_variance_mas2"] * u.mas**2,
            dtype=np.float64,
        ),
        output / "reconstructor.json",
    )
