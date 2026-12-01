"""Shared declarations and values for saving Hybrid diagnostics through AO Core."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np
from ao_core.models.control import ScalarFeedback
from ao_core.models.lo import FourierCentroidErrorDistribution
from ao_core.models.residual import TiltCommandCovariances
from astropy import units as u
from numpy.typing import DTypeLike

from ._lo_model import (
    _ControlSolution,
    _LowOrderCovariances,
)
from ._units import quantity_from_value
from ._validation import validate_psf_dtype
from .contracts import (
    CovarianceDiagnostics,
    DiagnosticsLevel,
    HybridDiagnostics,
    LowOrderDistribution,
    LowOrderModel,
    MastselDiagnostics,
    PsfMetricPrediction,
)
from .e2e_calibrated.prediction import (
    E2ELowOrderDiagnostics,
    E2ELowOrderPrediction,
    _check_saved_prediction,
    _NgsDiagnostics,
)
from .fitted.sensing_response import SensingPrediction
from .ho_psf_driven.diagnostic_io import (
    _ho_prediction_values,
    _read_ho_prediction,
)

_FEEDBACK_FIELDS = {
    "effective_feedback": "interpolation_feedback_matrix",
    "strengths": "interpolation_feedback_eigenvalues",
    "projectors": "interpolation_feedback_projectors",
    "symmetric_fallback": "used_symmetric_feedback_approximation",
    "approximation_relative_error": "feedback_approximation_relative_error",
    "eigenbasis_condition": "eigenbasis_condition_number",
}


_COMMAND_COVARIANCE_FIELDS = {
    "science_tilt": ("science_tilt_covariance", ("num_sci", 2, 2)),
    "atmospheric_command": ("atmospheric_command_covariance", (2, 2)),
    "ho_command": ("ho_command_covariance", (2, 2)),
    "atmospheric_ho_command": ("atmospheric_ho_command_covariance", (2, 2)),
    "science_atmospheric_command": (
        "science_atmospheric_command_covariance",
        ("num_sci", 2, 2),
    ),
    "science_ho_command": ("science_ho_command_covariance", ("num_sci", 2, 2)),
}


def _field(dtype: str, shape: tuple = (), unit: str | None = None) -> dict[str, Any]:
    spec = {"dtype": dtype, "shape": shape}
    if unit is not None:
        spec["unit"] = unit
    return spec


def _metric_fields(dtype: str, ngs_axis: int | str) -> dict[str, dict[str, Any]]:
    return {
        "ngs_metrics/ee": _field(dtype, (ngs_axis,), "1"),
        "ngs_metrics/fwhm": _field(dtype, (ngs_axis,), "mas"),
        "ngs_metrics/sr": _field(dtype, (ngs_axis,), "1"),
    }


def _mastsel_fields(
    dtype: str, ngs_axis: int | str, debug: bool
) -> dict[str, dict[str, Any]]:
    specs = {
        **_metric_fields(dtype, ngs_axis),
        "ngs_flux": _field(dtype, (ngs_axis,), "ph / s"),
        "frame_rate": _field(dtype, (), "Hz"),
        "angle_to_wavefront_scale": _field(dtype, (), "nm / mas"),
    }
    if debug:
        specs["effective_ini"] = _field("str")
    return specs


def _calibrated_fields(dtype: str, num_ngs: int | None, coma_orders: int = 1, blur_components: int = 2) -> dict[str, dict[str, Any]]:
    """Declare E2E diagnostics with known or batch-resolved NGS dimensions."""
    ngs_axis = "num_ngs" if num_ngs is None else num_ngs
    tilt_axes = ("num_ngs", 2) if num_ngs is None else (2 * num_ngs,)
    if coma_orders not in (1, 3):
        raise ValueError("E2E-Calibrated requires one or three coma orders")
    if blur_components not in (1, 2):
        raise ValueError("Precomputed Gaussian blur requires one or two components")
    coma_shape = (ngs_axis,) if coma_orders == 1 else (ngs_axis, coma_orders)
    return {
        **_metric_fields(dtype, ngs_axis),
        "photons_per_frame": _field(dtype, (ngs_axis,), "ph"),
        "coma_response_coefficients": _field(dtype, coma_shape, "mas / nm"),
        "sensing_gains": _field(dtype, (ngs_axis,), "1"),
        "wfs_noise_variances": _field(dtype, (ngs_axis,), "mas2"),
        "reconstructor_noise_covariance": _field(dtype, tilt_axes + tilt_axes, "mas2"),
        "reconstructor": _field(dtype, (2, *tilt_axes), "1"),
        "feedback_matrix": _field(dtype, (2, 2), "1"),
        "interpolation_feedback_matrix": _field(dtype, (2, 2), "1"),
        "interpolation_feedback_eigenvalues": _field(dtype, (2,), "1"),
        "interpolation_feedback_projectors": _field(dtype, (2, 2, 2), "1"),
        "used_symmetric_feedback_approximation": _field("bool"),
        "feedback_approximation_relative_error": _field("float64", (), "1"),
        "eigenbasis_condition_number": _field("float64", (), "1"),
        **{
            name: _field(dtype, shape, "mas2")
            for name, shape in _COMMAND_COVARIANCE_FIELDS.values()
        },
        "noise_command_covariance": _field(dtype, (2, 2), "mas2"),
        "atmospheric_residual_covariance": _field(dtype, ("num_sci", 2, 2), "mas2"),
        "ho_correction": _field(dtype, ("num_sci", 2, 2), "mas2"),
        "noiseless_covariance": _field(dtype, ("num_sci", 2, 2), "mas2"),
        "noise_covariance_scales": _field(dtype, (blur_components,), "1"),
        "displacement_distribution/weights": _field(dtype, (blur_components,), "1"),
        "displacement_distribution/covariances": _field(
            dtype, ("num_sci", blur_components, 2, 2), "mas2"
        ),
    }


def _ho_prediction_fields(dtype, num_ngs, ngs_psf_shape, noise_frames):
    """Declare physical diagnostics and the applied Gaussian or sampled blur."""
    if ngs_psf_shape is None or len(ngs_psf_shape) != 2 or min(ngs_psf_shape) <= 0:
        raise ValueError("HO debug diagnostics require a positive NGS PSF shape.")
    if num_ngs is not None and num_ngs <= 0:
        raise ValueError("HO debug diagnostics require a positive NGS count.")
    star = "num_ngs" if num_ngs is None else num_ngs
    tilt = ("num_ngs", 2) if num_ngs is None else (2 * num_ngs,)
    science = ("num_sci", 2, 2)
    physical = "float64"
    fields = {
        "optical/centroid_scale": _field(physical, (), "mas / pix"),
        "optical/reconstructor_noise_variance_multiplier": _field(physical, (), "1"),
        "ngs/pixel_scale": _field(physical, (star,), "mas"),
        "ngs/photons_per_frame": _field(physical, (star,), "ph"),
        "ngs/sensing_gains": _field(physical, (star,), "1"),
        "ngs/wfs_noise_variances": _field(physical, (star,), "mas2"),
        "ngs/coma_response_coefficients": _field(physical, (star, 3), "mas / nm"),
        "ngs/reconstructor_noise_covariance": _field(physical, tilt + tilt, "mas2"),
        "ngs/fwhm": _field(physical, (star,), "mas"),
        "ngs/ee": _field(physical, (star,), "1"),
        "ngs/psfs": _field(physical, (star, *ngs_psf_shape), "1"),
        "control/reconstructor": _field(physical, (2, *tilt), "1"),
        "control/feedback": _field(physical, (2, 2), "1"),
        "control/gain": _field(physical, (), "1"),
        "control/actuation_gain": _field(physical, (), "1"),
        "control/effective_gain": _field(physical, (), "1"),
        "control/frame_rate": _field(physical, (), "Hz"),
        "control/delay": _field("int64"),
        "control/scalar_feedback/effective_feedback": _field(physical, (2, 2), "1"),
        "control/scalar_feedback/strengths": _field(physical, (2,), "1"),
        "control/scalar_feedback/projectors": _field(physical, (2, 2, 2), "1"),
        "control/scalar_feedback/symmetric_fallback": _field("bool"),
        "control/scalar_feedback/approximation_relative_error": _field(physical, (), "1"),
        "control/scalar_feedback/eigenbasis_condition": _field(physical, (), "1"),
        **{
            f"covariances/terms/{name}": _field(physical, shape, "mas2")
            for name, (_, shape) in _COMMAND_COVARIANCE_FIELDS.items()
        },
        "covariances/atmospheric_residual": _field(physical, science, "mas2"),
        "covariances/ho_correction": _field(physical, science, "mas2"),
        "covariances/noiseless": _field(physical, science, "mas2"),
        "covariances/noise_command": _field(physical, (2, 2), "mas2"),
        "displacement_distribution/model": _field("str"),
    }
    if noise_frames is None:
        fields["displacement_distribution/weights"] = _field(dtype, (1,), "1")
        fields["displacement_distribution/covariances"] = _field(dtype, ("num_sci", 1, 2, 2), "mas2")
    else:
        if noise_frames <= 0:
            raise ValueError("The numerical noise history must contain at least one frame.")
        fields["displacement_distribution/noiseless_covariance"] = _field(physical, science, "mas2")
        fields["displacement_distribution/noise_covariance"] = _field(physical, (2, 2), "mas2")
        fields["displacement_distribution/noise_displacements"] = _field(physical, (noise_frames, 2), "mas")
    return fields


def _metric_values(metrics: PsfMetricPrediction) -> dict[str, u.Quantity]:
    return {
        "ngs_metrics/ee": metrics.ee,
        "ngs_metrics/fwhm": metrics.fwhm,
        "ngs_metrics/sr": metrics.sr,
    }


def _mastsel_values(mastsel: MastselDiagnostics) -> dict[str, Any]:
    values = {
        **_metric_values(mastsel.ngs_metrics),
        "ngs_flux": mastsel.ngs_flux,
        "frame_rate": mastsel.frame_rate,
        "angle_to_wavefront_scale": mastsel.angle_to_wavefront_scale,
    }
    if mastsel.effective_ini is not None:
        values["effective_ini"] = mastsel.effective_ini
    return values


def _calibrated_values(prediction: E2ELowOrderPrediction) -> dict[str, Any]:
    diagnostics = prediction.diagnostics
    ngs = diagnostics.ngs
    control = diagnostics.control
    covariances = diagnostics.covariances
    distribution = prediction.displacement_distribution
    if isinstance(distribution, FourierCentroidErrorDistribution):
        raise TypeError("Saved Fourier results support diagnostics=none or validation.")
    scalar_feedback = control.scalar_feedback

    values = {
        **_metric_values(ngs.metrics),
        "photons_per_frame": ngs.photons_per_frame,
        "coma_response_coefficients": ngs.coma_response_coefficients,
        "sensing_gains": ngs.sensing.gain,
        "wfs_noise_variances": ngs.sensing.variance,
        "reconstructor_noise_covariance": ngs.reconstructor_noise_covariance,
        "reconstructor": quantity_from_value(control.reconstructor, u.one),
        "feedback_matrix": quantity_from_value(control.feedback, u.one),
        "atmospheric_residual_covariance": covariances.atmospheric_residual,
        "ho_correction": covariances.ho_correction,
        "noiseless_covariance": covariances.noiseless,
        "noise_command_covariance": covariances.noise_command,
        "noise_covariance_scales": quantity_from_value(
            diagnostics.noise_covariance_scales, u.one
        ),
        "displacement_distribution/weights": quantity_from_value(
            distribution.weights, u.one
        ),
        "displacement_distribution/covariances": distribution.covariances,
    }
    for attribute, name in _FEEDBACK_FIELDS.items():
        value = getattr(scalar_feedback, attribute)
        values[name] = (
            value
            if attribute == "symmetric_fallback"
            else quantity_from_value(value, u.one)
        )
    for attribute, (name, _) in _COMMAND_COVARIANCE_FIELDS.items():
        values[name] = getattr(covariances.terms, attribute)
    return values


def _read_ngs_metrics(
    values: Mapping[str, Any], dtype: np.dtype
) -> PsfMetricPrediction:
    return PsfMetricPrediction(
        ee=values["ee"], fwhm=values["fwhm"], sr=values["sr"], dtype=dtype
    )


def _read_calibrated_prediction(
    values: Mapping[str, Any], dtype: np.dtype
) -> E2ELowOrderPrediction:
    mixture = values["displacement_distribution"]
    science_count = len(mixture["covariances"])
    num_ngs = len(values["ngs_metrics"]["ee"])
    coma = values["coma_response_coefficients"]
    coma_orders = coma.shape[1] if coma.ndim == 2 else 1
    for path, spec in _calibrated_fields(dtype.name, num_ngs, coma_orders, len(mixture["weights"])).items():
        value = values
        for name in path.split("/"):
            value = value[name]
        shape = tuple(
            science_count if axis == "num_sci" else axis for axis in spec["shape"]
        )
        if np.shape(value) != shape:
            raise ValueError(f"prediction {path} must have shape {shape}")

    distribution = LowOrderDistribution(
        weights=mixture["weights"].to_value(u.one),
        covariances=mixture["covariances"],
        dtype=dtype,
    )
    ngs = _NgsDiagnostics(
        photons_per_frame=values["photons_per_frame"],
        metrics=_read_ngs_metrics(values["ngs_metrics"], dtype),
        coma_response_coefficients=values["coma_response_coefficients"],
        sensing=SensingPrediction(
            gain=values["sensing_gains"],
            variance=values["wfs_noise_variances"],
            dtype=dtype,
        ),
        reconstructor_noise_covariance=values["reconstructor_noise_covariance"],
    )
    feedback = {
        attribute: values[name]
        if attribute == "symmetric_fallback"
        else values[name].to_value(u.one)
        for attribute, name in _FEEDBACK_FIELDS.items()
    }
    control = _ControlSolution(
        reconstructor=values["reconstructor"].to_value(u.one),
        feedback=values["feedback_matrix"].to_value(u.one),
        scalar_feedback=ScalarFeedback(**feedback),
    )
    terms = TiltCommandCovariances(
        **{
            attribute: values[name]
            for attribute, (name, _) in _COMMAND_COVARIANCE_FIELDS.items()
        }
    )
    covariances = _LowOrderCovariances(
        terms=terms,
        atmospheric_residual=values["atmospheric_residual_covariance"],
        ho_correction=values["ho_correction"],
        noiseless=values["noiseless_covariance"],
        noise_command=values["noise_command_covariance"],
    )
    prediction = E2ELowOrderPrediction(
        displacement_distribution=distribution,
        diagnostics=E2ELowOrderDiagnostics(
            ngs=ngs,
            control=control,
            covariances=covariances,
            noise_covariance_scales=values["noise_covariance_scales"].to_value(u.one),
        ),
    )
    _check_saved_prediction(prediction)
    return prediction


def _restore_diagnostics(
    values: Mapping[str, Any], dtype: np.dtype
) -> HybridDiagnostics:
    """Reconstruct typed scientific diagnostics from AO Core's nested values."""
    covariance = values["covariance"]
    mastsel = None
    if "mastsel" in values:
        model = dict(values["mastsel"])
        mastsel = MastselDiagnostics(
            ngs_metrics=_read_ngs_metrics(model.pop("ngs_metrics"), dtype), **model
        )
    prediction = None
    if "e2e_calibrated" in values:
        prediction = _read_calibrated_prediction(values["e2e_calibrated"], dtype)
    return HybridDiagnostics(
        covariance=CovarianceDiagnostics(**covariance),
        mastsel=mastsel,
        e2e_calibrated=prediction,
        ho_psf_driven=_read_ho_prediction(values["ho_psf_driven"], dtype)
        if "ho_psf_driven" in values
        else None,
        psfs_ho=values["psfs_ho"].to_value(u.one) if "psfs_ho" in values else None,
    )


def diagnostic_fields(
    lo_model: LowOrderModel | str,
    level: DiagnosticsLevel | str,
    *,
    dtype: DTypeLike = np.float32,
    psf_shape: tuple[int, int] | None = None,
    num_ngs: int | None = None,
    ngs_psf_shape: tuple[int, int] | None = None,
    noise_frames: int | None = None,
    coma_orders: int = 1,
    blur_components: int = 2,
) -> dict[str, dict[str, Any]]:
    """Declare the diagnostics a Hybrid simulation saves for a model and level.

    Args:
        lo_model: Selected low-order implementation.
        level: Requested diagnostic level.
        dtype: Floating-point result precision.
        psf_shape: Rows and columns of a science PSF. Required for debug.
        num_ngs: Active NGS count. Omit it for batches that use the AO Core
            ``num_ngs`` slot axis. E2E matrix fields then express each
            combined NGS-tilt axis as ``(num_ngs, 2)``.
        ngs_psf_shape: NGS image dimensions for HO PSF-Driven debug output.
        noise_frames: Retained numerical displacement frames for HO debug.
            Omit for Gaussian blur. A mixed batch uses its maximum history length.
        coma_orders: Number of fitted E2E-Calibrated coma orders for debug.
        blur_components: One for Single Gaussian or two for Dual Gaussian in Precomputed debug.

    Returns:
        AO Core field declarations keyed by paths relative to /diagnostics.
        Each shape describes one observation.

    Raises:
        ValueError: If the selected model, level or dimensions are invalid.
    """
    model = LowOrderModel(lo_model)
    level = DiagnosticsLevel(level)
    precision = validate_psf_dtype(dtype).name
    if level is DiagnosticsLevel.NONE:
        return {}
    specs = {
        "covariance/ctot": _field(precision, ("num_sci", 2, 2), "mas2"),
        "covariance/psd_valid_mask": _field("bool", ("num_sci",)),
    }
    debug = level is DiagnosticsLevel.DEBUG
    if model is LowOrderModel.MASTSEL:
        specs["covariance/psd_clipped"] = _field("bool", ("num_sci",))
        specs.update(
            {
                f"mastsel/{name}": spec
                for name, spec in _mastsel_fields(
                    precision, "num_ngs" if num_ngs is None else num_ngs, debug
                ).items()
            }
        )
    elif model is LowOrderModel.ANALYTICAL and debug:
        specs.update(
            {
                f"ho_psf_driven/{name}": spec
                for name, spec in _ho_prediction_fields(precision, num_ngs, ngs_psf_shape, noise_frames).items()
            }
        )
    elif debug:
        if num_ngs is not None and num_ngs <= 0:
            raise ValueError("E2E-Calibrated diagnostics require a positive NGS count.")
        specs.update(
            {
                f"e2e_calibrated/{name}": spec
                for name, spec in _calibrated_fields(precision, num_ngs, coma_orders, blur_components).items()
            }
        )
    if debug:
        if (
            psf_shape is None
            or len(psf_shape) != 2
            or any(size <= 0 for size in psf_shape)
        ):
            raise ValueError("Debug diagnostics require a positive science PSF shape.")
        specs["psfs_ho"] = _field(precision, ("num_sci", *psf_shape), "1")
    return specs


def diagnostic_values(
    diagnostics: HybridDiagnostics | None, *, fields: Mapping[str, Mapping[str, Any]] | None = None
) -> dict[str, Any]:
    """Map a result's retained diagnostics to the declared AO Core paths.

    Args:
        diagnostics: Diagnostics from a Hybrid result, or None for level none.
        fields: Batch declarations, when saving rows. Shorter numerical
            displacement histories receive trailing NaNs up to the declared length.

    Returns:
        Values in one observation's science and active NGS order. Floating
        values are quantities with scientific units or unit one.
    """
    if diagnostics is None:
        return {}
    covariance = diagnostics.covariance
    values = {
        "covariance/ctot": covariance.ctot,
        "covariance/psd_valid_mask": covariance.psd_valid_mask,
    }
    if covariance.psd_clipped is not None:
        values["covariance/psd_clipped"] = covariance.psd_clipped
    if diagnostics.mastsel is not None:
        values.update(
            {
                f"mastsel/{name}": value
                for name, value in _mastsel_values(diagnostics.mastsel).items()
            }
        )
    if diagnostics.e2e_calibrated is not None:
        values.update(
            {
                f"e2e_calibrated/{name}": value
                for name, value in _calibrated_values(
                    diagnostics.e2e_calibrated
                ).items()
            }
        )
    if diagnostics.psfs_ho is not None:
        values["psfs_ho"] = u.Quantity(diagnostics.psfs_ho, u.one, copy=False)
    if diagnostics.ho_psf_driven is not None:
        values.update(
            {
                f"ho_psf_driven/{name}": value
                for name, value in _ho_prediction_values(
                    diagnostics.ho_psf_driven
                ).items()
            }
        )
        history = "ho_psf_driven/displacement_distribution/noise_displacements"
        if fields is not None and history in values:
            samples = values[history]
            frames = fields[history]["shape"][0]
            if frames < len(samples):
                raise ValueError("The numerical noise history exceeds its declared length.")
            if frames > len(samples):
                padded = np.full((frames, 2), np.nan, dtype=samples.dtype)
                padded[:len(samples)] = samples.value
                values[history] = u.Quantity(padded, samples.unit, copy=False)
    return values
