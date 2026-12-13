"""Stateless execution of one science field.

Evaluate the shared science PSF provider, use the selected low-order
model and apply its displacement distribution with finite-field blur.
The public entry points follow the execution and numerical helpers.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from configparser import ConfigParser
from dataclasses import replace
from io import StringIO
from typing import get_args

import numpy as np
from ao_core.models import (
    FullPsfCase,
    FullPsfInputs,
    FullPsfModel,
    FullPsfOutput,
    FullPsfRequest,
)
from ao_core.models.ho import HoPsfPrediction
from ao_core.models.lo import LowOrderDistribution
from ao_core.models.optics import apply_finite_fov_otfs, image_plane_gaussian_otf
from astropy import units as u
from numpy.typing import DTypeLike

from ._units import quantity_value
from ._validation import validate_psf_dtype
from .ao_core.model import AOCorePsfModel
from .contracts import (
    CTOT_PSD_TOLERANCE_NM2,
    CovarianceDiagnostics,
    DiagnosticsLevel,
    HybridCtotContext,
    HybridCtotCorrection,
    HybridDiagnostics,
    HybridOutput,
    HybridRequest,
    HybridResult,
    MastselDiagnostics,
    NonPsdPolicy,
    PsfMetricPrediction,
    PsfPrediction,
    PsfProvider,
    _displacement_psd_mask,
    _jitter_from_ctot,
    _psd_valid_mask,
)
from .mastsel.model import (
    MastselPsfModel,
    _capture_mastsel,
    _collect_mastsel_statistics,
    _compute_mastsel_ctot,
    _mastsel_angle_to_wavefront_scale,
    _mastsel_loop_settings,
    _MastselPrediction,
    _open_mastsel,
)

# Shared simulation setup


def _validate_simulation_inputs(
    request: HybridRequest,
    lo_model: MastselPsfModel | AOCorePsfModel,
) -> None:
    """Check the observation against the selected model before evaluation."""
    if not isinstance(request, HybridRequest):
        raise TypeError("request must be a HybridRequest.")
    if not isinstance(lo_model, (MastselPsfModel, AOCorePsfModel)):
        raise TypeError(
            "lo_model must be a MastselPsfModel or AOCorePsfModel."
        )
    if request.atmosphere is not None and not lo_model.accepts_observation_atmosphere:
        raise ValueError(f"{type(lo_model).__name__} does not accept a per-observation atmosphere.")
    if request.ngs_photons_per_frame is not None:
        if not isinstance(lo_model, AOCorePsfModel) or not lo_model.inputs.accepts_photon_counts:
            raise ValueError("Only the analytical model accepts ngs_photons_per_frame.")
        return
    if isinstance(lo_model, MastselPsfModel):
        if request.ngs_magnitude is not None and lo_model.ngs_magnitude_zeropoint is None:
            raise ValueError("MASTSEL magnitudes require ngs_magnitude_zeropoint in the model configuration.")
    elif request.ngs_magnitude is None:
        raise ValueError(f"{lo_model.kind.value} prediction requires ngs_magnitude.")



def _prepare_observation(request, model):
    """Prepare physical observations at the model's calculation precision.

    Use the provider's precision for physical coordinates. Analytical
    calculations use float64 independently of image/output precision.
    """
    if isinstance(model, AOCorePsfModel):
        dtype = model.inputs.calculation_dtype
    else:
        dtype = model.dtype
    values = {}
    for name, unit in (
        ("science_positions", u.arcsec),
        ("ngs_positions", u.arcsec),
        ("ngs_flux", u.photon / u.s),
        ("ngs_magnitude", u.mag),
        ("ngs_photons_per_frame", u.photon),
        ("wavelength", u.um),
        ("zenith_angle", u.deg),
    ):
        value = getattr(request, name)
        values[name] = None if value is None else value.astype(dtype).to(unit)
    return replace(request, **values)


# MASTSEL simulation


def _simulate_mastsel(
    request: HybridRequest,
    science: PsfPrediction,
    model: MastselPsfModel,
    diagnostics_level: DiagnosticsLevel,
    requested_outputs: frozenset[HybridOutput],
) -> HybridResult:
    """Evaluate the MASTSEL covariance and apply its conditioned Gaussian blur."""
    prediction = _predict_mastsel(request, model)
    active = psd_valid_mask(prediction.ctot_wavefront)
    covariance = prediction.ctot.copy()
    covariance[~active] = 0
    distribution = LowOrderDistribution(
        weights=np.ones(1, dtype=model.dtype),
        covariances=covariance[:, None],
        dtype=model.dtype,
    )
    psfs = FullPsfModel.apply_blur(
        ho_psfs=science.psfs,
        pixel_scale=science.pixel_scale,
        displacement_distribution=distribution,
    )
    # Retain the input pixels exactly where MASTSEL skips blur.
    np.copyto(psfs, science.psfs, where=~active[:, None, None])
    diagnostics = None
    if diagnostics_level is not DiagnosticsLevel.NONE:
        debug = diagnostics_level is DiagnosticsLevel.DEBUG
        diagnostics = HybridDiagnostics(
            covariance=CovarianceDiagnostics(
                ctot=prediction.ctot,
                psd_valid_mask=active,
                psd_clipped=prediction.psd_clipped,
            ),
            mastsel=MastselDiagnostics(
                ngs_metrics=prediction.ngs_metrics,
                ngs_flux=prediction.ngs_flux,
                frame_rate=prediction.frame_rate,
                angle_to_wavefront_scale=prediction.angle_to_wavefront_scale,
                effective_ini=prediction.effective_ini if debug else None,
            ),
            psfs_ho=science.psfs if debug else None,
        )
    return HybridResult(
        positions=request.science_positions,
        psfs=psfs,
        jitter=_jitter_from_ctot(prediction.ctot),
        metadata=science.metadata,
        full_flux=science.full_flux,
        diagnostics=diagnostics,
        psfs_ho=science.psfs if "psfs_ho" in requested_outputs else None,
        displacement_distribution=distribution if "displacement_distribution" in requested_outputs else None,
    )


def _predict_mastsel(request: HybridRequest, model: MastselPsfModel) -> _MastselPrediction:
    """Evaluate and condition MASTSEL covariance at the requested precision."""
    metrics = model._evaluate_ngs_metrics(request)
    parser = model._observation_ini(request)
    lo_frame_rate, ngs_flux, zeropoint = model._observation_photometry(request, parser)
    stream = StringIO()
    parser.write(stream)
    effective_ini = stream.getvalue()
    ctot_raw, angle_to_wavefront_scale = _predict_mastsel_ctot(
        request,
        metrics,
        parser,
        effective_ini,
        lo_frame_rate,
        ngs_flux,
        zeropoint,
        model.ctot_correction,
        dtype=model.dtype,
    )
    ctot_wavefront, psd_clipped = condition_ctot(
        ctot_raw,
        policy=model.non_psd_policy,
        dtype=model.dtype,
    )
    angle_to_wavefront_scale = u.Quantity(angle_to_wavefront_scale, dtype=model.dtype)
    ctot_angle = ctot_wavefront / angle_to_wavefront_scale**2
    return _MastselPrediction(
        ctot=ctot_angle,
        ctot_wavefront=ctot_wavefront,
        angle_to_wavefront_scale=angle_to_wavefront_scale,
        psd_clipped=psd_clipped,
        ngs_metrics=metrics,
        ngs_flux=ngs_flux,
        frame_rate=lo_frame_rate,
        effective_ini=effective_ini,
    )


def _predict_mastsel_ctot(
    request: HybridRequest,
    metrics: PsfMetricPrediction,
    parser: ConfigParser,
    effective_ini: str,
    lo_frame_rate: u.Quantity,
    ngs_flux: u.Quantity,
    ngs_magnitude_zeropoint: u.Quantity | None,
    ctot_correction: HybridCtotCorrection | None,
    *,
    dtype: np.dtype,
) -> tuple[u.Quantity, u.Quantity]:
    """Use the live runtime for covariance prediction and the optional callback."""
    with _open_mastsel(parser, effective_ini) as model:
        angle_to_wavefront_scale = _mastsel_angle_to_wavefront_scale(model)
        if ctot_correction is None:
            ctot_raw = _compute_mastsel_ctot(
                model, request, metrics, lo_frame_rate, ngs_flux
            )
        else:
            with _capture_mastsel(model) as captured:
                ctot_raw = _compute_mastsel_ctot(
                    model, request, metrics, lo_frame_rate, ngs_flux
                )
            statistics = _collect_mastsel_statistics(
                model, captured, request, lo_frame_rate, angle_to_wavefront_scale
            )
        validate_ctot_shape(
            ctot_raw, expected_size=len(request.science_positions), label="MASTSEL Ctot"
        )
        ctot_raw = u.Quantity(ctot_raw, dtype=dtype)
        if ctot_correction is not None:
            loop_gain, loop_delay = _mastsel_loop_settings(parser)
            context = HybridCtotContext(
                request=request,
                ngs_metrics=metrics,
                mastsel_statistics=statistics,
                angle_to_wavefront_scale=angle_to_wavefront_scale,
                lo_frame_rate=lo_frame_rate,
                loop_gain=loop_gain,
                loop_delay=loop_delay,
                ngs_magnitude_zeropoint=ngs_magnitude_zeropoint,
            )
            ctot_raw.flags.writeable = False
            corrected = ctot_correction.apply(ctot_raw, context)
            if corrected is not None:
                validate_ctot_shape(
                    corrected,
                    expected_size=len(request.science_positions),
                    label="Corrected Ctot",
                )
                ctot_raw = corrected.to(u.nm**2)
    return ctot_raw, angle_to_wavefront_scale


# AO Core simulation


def _simulate_ao_core(
    request, science_psfs, model, diagnostics_level, requested_outputs, exposures
):
    """Bind the Hybrid providers and adapt the shared AO Core result."""
    debug = diagnostics_level is DiagnosticsLevel.DEBUG
    full_request, ngs_ho, fitted = model._bind_lo_inputs(
        ngs_positions=request.ngs_positions,
        ngs_magnitude=request.ngs_magnitude,
        ngs_photons_per_frame=request.ngs_photons_per_frame,
        science_positions=request.science_positions,
        zenith_angle=request.zenith_angle,
        wavelength=request.wavelength,
        exposures=exposures,
        debug=debug,
    )
    source = _bind_science_ho(request, science_psfs, model, full_request.config, fitted)
    full_outputs = _ao_core_outputs(debug, requested_outputs)
    full_psf = FullPsfModel(
        model="full", backend=model.backend, precision=model.precision, cache=model.cache,
    )
    prediction = full_psf.predict(
        full_request,
        inputs=FullPsfInputs(science_ho=source, ngs_ho=ngs_ho, lo=fitted),
        requested_outputs=tuple(full_outputs),
        include_uncertainty=exposures is not None,
    )
    return _ao_core_result(request, model, fitted, prediction, diagnostics_level, requested_outputs)


def _bind_science_ho(request, science_psfs, model, config, fitted):
    source = None
    if science_psfs is not None or model.science_psfs is not None:
        def source(*, wavelength, science_positions):
            science = model._evaluate_science_psfs(
                replace(request, wavelength=wavelength, science_positions=science_positions), science_psfs,
            )
            if fitted is None:
                model.inputs.validate_science_psfs(
                    science, diameter=config.telescope.diameter,
                )
            return HoPsfPrediction(
                positions=science_positions,
                psfs=science.psfs,
                metadata=science.metadata,
                full_flux=science.full_flux,
            )
    elif model.ho_configuration is None:
        raise ValueError("Supply science PSFs or a configuration for HoPsfModel.")

    return source


def _ao_core_outputs(debug, requested_outputs):
    full_outputs = [FullPsfOutput.LO_COVARIANCE]
    if debug or "psfs_ho" in requested_outputs:
        full_outputs.append(FullPsfOutput.SCIENCE_HO)
    if debug:
        full_outputs.append(FullPsfOutput.LO_DIAGNOSTICS)
    if "displacement_distribution" in requested_outputs:
        full_outputs.append(FullPsfOutput.DISPLACEMENT)
    if "error_breakdown" in requested_outputs:
        full_outputs.append(FullPsfOutput.ERROR_BREAKDOWN)
    return tuple(full_outputs)


def _ao_core_result(request, model, fitted, prediction, diagnostics_level, requested_outputs):
    debug = diagnostics_level is DiagnosticsLevel.DEBUG
    covariance = prediction.lo_covariance
    ho = prediction.science_ho
    psfs_ho = None if ho is None else ho.psfs
    diagnostics = None
    if diagnostics_level is not DiagnosticsLevel.NONE:
        lo = None
        if debug:
            blur = prediction.lo_diagnostics
            lo = model.inputs.prediction_type(
                displacement_distribution=blur.displacement_distribution,
                diagnostics=model._diagnostics(blur, fitted),
                error_breakdown=prediction.error_breakdown,
            )
        diagnostics = HybridDiagnostics(
            covariance=CovarianceDiagnostics(
                ctot=covariance, psd_valid_mask=_displacement_psd_mask(covariance)
            ),
            analytical=lo if fitted is None else None,
            e2e_calibrated=lo if fitted is not None else None,
            psfs_ho=psfs_ho if debug else None,
        )
    return HybridResult(
        positions=request.science_positions,
        psfs=prediction.psfs,
        jitter=_jitter_from_ctot(covariance),
        metadata=prediction.metadata,
        full_flux=prediction.full_flux,
        diagnostics=diagnostics,
        psfs_ho=psfs_ho if "psfs_ho" in requested_outputs else None,
        displacement_distribution=prediction.displacement_distribution,
        error_breakdown=prediction.error_breakdown,
        uncertainty=prediction.uncertainty,
    )


# Covariance conditioning


def condition_ctot(
    ctot_wavefront: u.Quantity,
    *,
    policy: NonPsdPolicy | str = NonPsdPolicy.ERROR,
    dtype: DTypeLike = np.float32,
) -> tuple[u.Quantity, np.ndarray]:
    """Symmetrize Ctot and apply the fixed numerical/non-PSD policy."""
    dtype = validate_psf_dtype(dtype)
    validate_ctot_shape(ctot_wavefront, label="Ctot")
    try:
        policy = NonPsdPolicy(policy)
    except ValueError as exc:
        raise ValueError("policy must be 'error' or 'clip'.") from exc
    values = quantity_value(
        ctot_wavefront, u.nm**2, label="ctot_wavefront", dtype=dtype
    )
    symmetric = 0.5 * (values + np.swapaxes(values, -1, -2))
    eigenvalues, eigenvectors = np.linalg.eigh(symmetric)
    materially_invalid = np.any(eigenvalues < -CTOT_PSD_TOLERANCE_NM2, axis=1)
    if policy is NonPsdPolicy.ERROR and np.any(materially_invalid):
        minimum = float(np.min(eigenvalues))
        raise ValueError(
            "Ctot is materially non-positive-semidefinite: "
            f"minimum eigenvalue {minimum:.6g} nm2 is below "
            f"-{CTOT_PSD_TOLERANCE_NM2:.6g} nm2."
        )
    clipped = np.any(eigenvalues < 0.0, axis=1)
    if np.any(clipped):
        clipped_eigenvalues = np.maximum(eigenvalues[clipped], 0.0)
        symmetric[clipped] = np.einsum(
            "...ik,...k,...jk->...ij",
            eigenvectors[clipped],
            clipped_eigenvalues,
            eigenvectors[clipped],
        )
    return symmetric * u.nm**2, clipped


# Finite-field convolution


def apply_ctot_blur(
    psfs: np.ndarray,
    ctot_wavefront: u.Quantity,
    *,
    pixel_scale: u.Quantity,
    angle_to_wavefront_scale: u.Quantity,
) -> None:
    """Blur ``(N, y, x)`` PSFs with ``(N, 2, 2)`` Ctot in place.

    Ctot axes are ``(x, y)``. Image columns and rows increase toward ``+x``
    and ``+y`` respectively.
    The finite-field result is not renormalized. If a blur fails partway
    through the cube, earlier images may already be updated.
    """
    validate_ctot_shape(
        ctot_wavefront,
        expected_size=np.asarray(psfs).shape[0],
        label="Ctot",
    )
    psfs_array = np.asarray(psfs)
    dtype = validate_psf_dtype(psfs_array.dtype)
    if psfs_array.ndim != 3:
        raise ValueError(f"psfs must have shape (N, y, x); got {psfs_array.shape}.")
    if not np.all(np.isfinite(psfs_array)):
        raise ValueError("psfs must contain only finite values.")
    pixel_scale_value = dtype.type(
        quantity_value(pixel_scale, u.mas, label="pixel_scale").item()
    )
    scale = dtype.type(
        quantity_value(
            angle_to_wavefront_scale,
            u.nm / u.mas,
            label="angle_to_wavefront_scale",
        ).item()
    )
    if not np.isfinite(pixel_scale_value) or pixel_scale_value <= 0.0:
        raise ValueError("pixel_scale must be positive and finite.")
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError("angle_to_wavefront_scale must be positive and finite.")
    input_flux = np.sum(psfs_array, axis=(-2, -1), dtype=psfs_array.dtype)
    if not np.all(np.isfinite(input_flux)) or np.any(input_flux <= 0.0):
        raise ValueError("psfs must have strictly positive finite total flux.")
    values = quantity_value(
        ctot_wavefront, u.nm**2, label="ctot_wavefront", dtype=dtype
    )
    active = np.flatnonzero(psd_valid_mask(ctot_wavefront))
    if active.size == 0:
        return
    covariance_pix2 = values / scale**2 / pixel_scale_value**2
    work_shape = tuple(2 * size for size in psfs_array.shape[-2:])
    for index in active:
        otf = image_plane_gaussian_otf(covariance_pix2[index], work_shape, dtype=dtype)
        apply_finite_fov_otfs(psfs_array[index : index + 1], otf[None])


def psd_valid_mask(ctot_wavefront: u.Quantity) -> np.ndarray:
    """Return the mask of nonzero Ctot matrices that satisfy the PSD tolerance."""
    validate_ctot_shape(ctot_wavefront, label="Ctot")
    return _psd_valid_mask(ctot_wavefront)


def validate_ctot_shape(
    ctot: u.Quantity,
    *,
    label: str,
    expected_size: int | None = None,
) -> None:
    """Validate a finite Ctot covariance cube."""
    if not isinstance(ctot, u.Quantity):
        raise TypeError(f"{label} must be an Astropy Quantity.")
    if ctot.ndim != 3 or ctot.shape[-2:] != (2, 2):
        raise ValueError(f"{label} must have shape (N, 2, 2); got {ctot.shape}.")
    if expected_size is not None and ctot.shape[0] != int(expected_size):
        raise ValueError(
            f"{label} field length {ctot.shape[0]} does not match expected {expected_size}."
        )
    if not np.all(np.isfinite(ctot.value)):
        raise ValueError(f"{label} contains non-finite values.")


# Public simulation and image operations


def blur_psfs_with_ctot(
    psfs: np.ndarray,
    ctot_wavefront: u.Quantity,
    *,
    pixel_scale: u.Quantity,
    angle_to_wavefront_scale: u.Quantity,
    dtype: DTypeLike = np.float32,
) -> np.ndarray:
    """Blur PSFs with supplied, already-conditioned wavefront covariance.

    Use a Gaussian kernel derived from the angular covariance and crop to
    the original image. The returned flux reflects any light lost in the crop.

    Args:
        psfs: Source image cube in ``(points, rows, columns)`` order.
        ctot_wavefront: Symmetric, positive semidefinite ``(points, 2, 2)``
            covariance in square nanometres, with both matrix axes in x/y order.
        pixel_scale: Angular pixel scale, compatible with milliarcseconds.
        angle_to_wavefront_scale: Scalar conversion from milliarcseconds
            to nanometres of wavefront tilt, in nanometres per milliarcsecond.
        dtype: Pixel calculation and output precision, float32 or float64.

    Returns:
        A new image cube with the same shape as the input.

    Raises:
        TypeError: If a physical input lacks an Astropy quantity.
        ValueError: If precision, shapes, units, covariance or flux are invalid.
    """
    dtype = validate_psf_dtype(dtype)
    source = np.asarray(psfs, dtype=dtype)
    if source.ndim != 3:
        raise ValueError(f"psfs must have shape (N, y, x); got {source.shape}.")
    validate_ctot_shape(ctot_wavefront, expected_size=source.shape[0], label="Ctot")
    values = quantity_value(
        ctot_wavefront, u.nm**2, label="ctot_wavefront", dtype=dtype
    )
    if not np.allclose(values, np.swapaxes(values, -1, -2)):
        raise ValueError("Ctot matrices must be symmetric.")
    if values.size and np.min(np.linalg.eigvalsh(values)) < -CTOT_PSD_TOLERANCE_NM2:
        raise ValueError(
            "Ctot must already be positive semidefinite within the fixed "
            f"{CTOT_PSD_TOLERANCE_NM2:.6g} nm2 tolerance."
        )
    result = source.copy()
    apply_ctot_blur(
        result,
        ctot_wavefront,
        pixel_scale=pixel_scale,
        angle_to_wavefront_scale=angle_to_wavefront_scale,
    )
    return result


def simulate(
    request: HybridRequest,
    science_psfs: PsfProvider | None = None,
    *,
    lo_model: MastselPsfModel | AOCorePsfModel,
    diagnostics: DiagnosticsLevel | str = DiagnosticsLevel.NONE,
    requested_outputs: Iterable[HybridOutput] = (),
    exposures: u.Quantity | None = None,
) -> HybridResult:
    """Run the selected low-order model and blur one field of science PSFs.

    The science provider or `HoPsfModel` determines image sampling and flux.
    AO Core applies the finite-field blur. The operation returns independent
    result arrays.

    Args:
        request: Science field and asterism for one observation. Supply
            effective photon rates or magnitudes for MASTSEL, and magnitudes
            in the saved convention for precomputed inputs. Analytical
            inputs accept magnitudes or incident photon counts per frame.
        science_psfs: Science PSF provider for this observation. When omitted,
            use the model's default science source.
        lo_model: Configured `MastselPsfModel` or `AOCorePsfModel`, including its NGS
            provider and photometry settings.
        diagnostics: Optional data to retain. Use "none", "validation" or "debug".
        requested_outputs: Additional in-memory result fields to return. Select any of
            "psfs_ho", "displacement_distribution" and "error_breakdown".
            The four-term error breakdown requires an `AOCorePsfModel`.
        exposures: Optional whole-frame durations for in-memory sampling
            uncertainty with analytical or precomputed LO inputs. Use a resolved
            physical AO configuration that matches any fitted products.

    Returns:
        Field positions, final science PSFs, jitter and requested outputs.
        Sampling metrics are available in `result.uncertainty` when requested.

    Raises:
        TypeError: If the request or required providers have incompatible types.
        ValueError: If inputs conflict with the selected model, are outside
            provider support or produce invalid scientific results.
    """
    diagnostics_level = DiagnosticsLevel(diagnostics)
    requested_outputs = _checked_outputs(requested_outputs)
    _validate_simulation_inputs(request, lo_model)
    if isinstance(lo_model, MastselPsfModel) and "error_breakdown" in requested_outputs:
        raise ValueError("error_breakdown requires an AOCorePsfModel.")
    request = _prepare_observation(request, lo_model)
    if isinstance(lo_model, MastselPsfModel):
        if exposures is not None:
            raise ValueError("MASTSEL does not support sampling uncertainty.")
        science = lo_model._evaluate_science_psfs(request, science_psfs)
        return _simulate_mastsel(
            request, science, lo_model, diagnostics_level, requested_outputs
        )
    return _simulate_ao_core(
        request, science_psfs, lo_model, diagnostics_level, requested_outputs, exposures,
    )


def _checked_outputs(requested_outputs):
    outputs = frozenset(requested_outputs)
    unknown = outputs.difference(get_args(HybridOutput))
    if unknown:
        raise ValueError(f"Unknown simulation outputs: {sorted(unknown)}.")
    return outputs


def simulate_batch(
    requests: Sequence[HybridRequest],
    science_psfs: PsfProvider | None = None,
    *,
    lo_model: AOCorePsfModel,
    diagnostics: DiagnosticsLevel | str = DiagnosticsLevel.NONE,
    requested_outputs: Iterable[HybridOutput] = (),
    exposures: Sequence[u.Quantity] | None = None,
    max_buffer_bytes: int | None = None,
) -> tuple[HybridResult, ...]:
    """Predict compatible observations in one AO Core call, in request order.

    Use one loaded model and the same zenith angle for all observations.
    Each Hybrid request supplies one wavelength, its science field and its
    guide stars. Optionally give one duration vector per observation for
    sampling uncertainty. Results retain request and position order. Science
    sources, diagnostics and optional outputs follow the single-observation
    contract. An explicit `science_psfs` applies to the whole batch.
    Supply a common detector grid, pupil and full-plane flux at
    each wavelength.
    Fitted debug output adds a diagnostic lookup per distinct asterism.
    Override the 4 GB buffer budget with a positive integer
    `max_buffer_bytes`. An oversized batch raises `MemoryError` before
    execution with the estimated bytes and limit.
    """
    if not isinstance(lo_model, AOCorePsfModel):
        raise TypeError("simulate_batch requires an AOCorePsfModel")
    requests = tuple(requests)
    if not requests:
        raise ValueError("Supply one or more Hybrid requests")
    diagnostics_level = DiagnosticsLevel(diagnostics)
    requested_outputs = _checked_outputs(requested_outputs)
    debug = diagnostics_level is DiagnosticsLevel.DEBUG
    for request in requests:
        _validate_simulation_inputs(request, lo_model)
    if any(request.zenith_angle != requests[0].zenith_angle for request in requests[1:]):
        raise ValueError("Batched Hybrid requests must share a zenith angle")
    requests = tuple(_prepare_observation(request, lo_model) for request in requests)
    durations = (None,) * len(requests) if exposures is None else tuple(exposures)
    if len(durations) != len(requests):
        raise ValueError("Supply one exposure vector per Hybrid request")
    geometry = lo_model._physical_configuration(durations[0])
    bound = [
        lo_model._bind_lo_inputs(
            ngs_positions=request.ngs_positions,
            ngs_magnitude=request.ngs_magnitude,
            ngs_photons_per_frame=request.ngs_photons_per_frame,
            science_positions=request.science_positions,
            zenith_angle=request.zenith_angle,
            wavelength=request.wavelength,
            exposures=times,
            debug=False,
            geometry=geometry,
        )
        for request, times in zip(requests, durations, strict=True)
    ]
    first, ngs_ho, fitted = bound[0]
    source = _bind_science_ho(requests[0], science_psfs, lo_model, first.config, fitted)
    provider = lo_model.science_psfs if science_psfs is None else science_psfs
    shape = getattr(provider, "psf_shape", None)
    cases = tuple(
        FullPsfCase(
            asterism=item.config.ngs if fitted is None else item.config.low_order_sources,
            science_positions=item.config.science_sources.directions,
            wavelengths=item.config.science_sources.wavelengths,
            exposures=item.exposures,
        )
        for item, _, _ in bound
    )
    full_request = FullPsfRequest(config=first.config, lo_settings=first.lo_settings, cases=cases)
    full_psf = FullPsfModel(
        model="full", backend=lo_model.backend, precision=lo_model.precision, cache=lo_model.cache,
    )
    predictions = full_psf.predict(
        full_request,
        inputs=FullPsfInputs(science_ho=source, science_ho_shape=shape, ngs_ho=ngs_ho, lo=fitted),
        requested_outputs=_ao_core_outputs(debug, requested_outputs),
        include_uncertainty=exposures is not None,
        max_buffer_bytes=max_buffer_bytes,
    )
    results = []
    debug_lookups = {}
    for request, (prediction,) in zip(requests, predictions, strict=True):
        lookup = fitted
        if debug and fitted is not None:
            key = tuple(zip(map(tuple, request.ngs_positions.value), request.ngs_magnitude.value, strict=True))
            if key not in debug_lookups:
                lookup = lo_model.inputs.bind(request.zenith_angle, debug=True)
                lookup.lookup_lo_inputs(
                    family="single" if len(request.ngs_positions) == 1 else "multi",
                    ngs_positions=request.ngs_positions,
                    ngs_magnitudes=request.ngs_magnitude,
                )
                debug_lookups[key] = lookup
            lookup = debug_lookups[key]
        results.append(
            _ao_core_result(request, lo_model, lookup, prediction, diagnostics_level, requested_outputs)
        )
    return tuple(results)


__all__ = [
    "apply_finite_fov_otfs",
    "blur_psfs_with_ctot",
    "image_plane_gaussian_otf",
    "simulate",
    "simulate_batch",
]
