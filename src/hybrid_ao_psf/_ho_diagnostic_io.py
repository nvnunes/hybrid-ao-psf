"""AO Core declarations and physical values for HO PSF-Driven debug records."""

from __future__ import annotations

import numpy as np
from ao_core.models.control import ScalarFeedback, tip_tilt_feedback
from ao_core.models.residual import (
    TiltCommandCovariances,
    assemble_tilt_residual_covariances,
)
from astropy import units as u

from ._ho_prediction import (
    HoPsfDrivenDiagnostics,
    HoPsfDrivenPrediction,
    NumericalLowOrderDistribution,
    _HoControlDiagnostics,
    _HoNgsDiagnostics,
    _HoOpticalDiagnostics,
)
from ._lo_model import _LowOrderCovariances
from .contracts import LowOrderDistribution

_COMMAND_TERMS = (
    "science_tilt",
    "atmospheric_command",
    "ho_command",
    "atmospheric_ho_command",
    "science_atmospheric_command",
    "science_ho_command",
)
_SCIENCE_TERMS = ("science_tilt", "science_atmospheric_command", "science_ho_command")
_SCALAR_FIELDS = (
    "effective_feedback",
    "strengths",
    "projectors",
    "symmetric_fallback",
    "approximation_relative_error",
    "eigenbasis_condition",
)


def _check_ho_prediction(prediction):
    """Check saved covariances, control and the applied Gaussian distribution."""
    diagnostic = prediction.diagnostics
    if diagnostic is None:
        raise ValueError("HO PSF-Driven debug output requires diagnostics")
    dtype = prediction.displacement_distribution.dtype
    tolerance = max(1e-10, 32 * np.finfo(dtype).eps)
    control, ngs, cov = diagnostic.control, diagnostic.ngs, diagnostic.covariances
    count = len(ngs.sensing_gains)
    if (
        ngs.psfs.shape[0] != count
        or ngs.psfs.shape[-2] != ngs.psfs.shape[-1]
        or ngs.coma_response_coefficients.shape != (count, 3)
        or ngs.reconstructor_noise_covariance.shape != (2 * count, 2 * count)
    ):
        raise ValueError("HO PSF-Driven NGS diagnostics have inconsistent dimensions")
    for value in (
        ngs.pixel_scale,
        ngs.photons_per_frame,
        ngs.wfs_noise_variances,
        ngs.fwhm,
        ngs.ee,
    ):
        if value.shape != (count,) or np.any(value.value <= 0):
            raise ValueError(
                "HO PSF-Driven NGS diagnostics require positive per-star quantities"
            )
    for value in (
        ngs.psfs,
        ngs.sensing_gains,
        ngs.coma_response_coefficients,
        control.reconstructor,
        diagnostic.optical.centroid_scale,
        cov.noiseless,
    ):
        if value.dtype != np.dtype(np.float64):
            raise ValueError(
                "HO PSF-Driven diagnostics must retain float64 calculation precision"
            )
    if not np.allclose(
        control.feedback,
        tip_tilt_feedback(control.reconstructor, ngs.sensing_gains.value),
        rtol=tolerance,
        atol=1e-8,
    ):
        raise ValueError(
            "HO PSF-Driven feedback disagrees with its reconstructor and gains"
        )
    control.scalar_feedback.validate(control.feedback)
    if not np.isclose(
        control.effective_gain, control.gain * control.actuation_gain, rtol=tolerance
    ):
        raise ValueError("HO PSF-Driven effective gain disagrees with its gain factors")
    residual = assemble_tilt_residual_covariances(
        cov.terms, command_noise=cov.noise_command
    )
    distribution = prediction.displacement_distribution
    if isinstance(distribution, NumericalLowOrderDistribution) and (
        not np.allclose(
            distribution.noiseless_covariance.value,
            cov.noiseless.value,
            rtol=1e-10,
            atol=1e-8,
        )
        or not np.allclose(
            distribution.noise_covariance.value,
            cov.noise_command.value,
            rtol=1e-10,
            atol=1e-8,
        )
    ):
        raise ValueError(
            "Numerical blur components disagree with physical covariance diagnostics"
        )
    for value, expected in (
        (cov.atmospheric_residual, residual.atmospheric_residual),
        (cov.ho_correction, residual.ho_contribution),
        (cov.noiseless, residual.noiseless),
        (prediction.displacement_distribution.covariance, residual.total),
    ):
        if not np.allclose(value.value, expected.value, rtol=tolerance, atol=1e-8):
            raise ValueError(
                "HO PSF-Driven saved covariance composition is inconsistent"
            )


def _ho_prediction_values(prediction):
    """Flatten typed debug groups without copying configuration or native inputs."""
    _check_ho_prediction(prediction)
    d = prediction.diagnostics
    dtype = np.dtype(np.float64)
    values = {
        "optical/centroid_scale": d.optical.centroid_scale,
        "optical/reconstructor_noise_variance_multiplier": u.Quantity(
            d.optical.reconstructor_noise_variance_multiplier, u.one, dtype=dtype
        ),
    }
    for name in (
        "pixel_scale",
        "photons_per_frame",
        "sensing_gains",
        "wfs_noise_variances",
        "coma_response_coefficients",
        "reconstructor_noise_covariance",
        "fwhm",
        "ee",
    ):
        values[f"ngs/{name}"] = getattr(d.ngs, name)
    values["ngs/psfs"] = u.Quantity(d.ngs.psfs, u.one, copy=False)
    for name in ("reconstructor", "feedback"):
        values[f"control/{name}"] = u.Quantity(
            getattr(d.control, name), u.one, copy=False
        )
    for name in ("gain", "actuation_gain", "effective_gain"):
        values[f"control/{name}"] = u.Quantity(
            getattr(d.control, name), u.one, dtype=dtype
        )
    values["control/frame_rate"] = d.control.frame_rate
    values["control/delay"] = np.int64(d.control.delay)
    for name in _SCALAR_FIELDS:
        value = getattr(d.control.scalar_feedback, name)
        values[f"control/scalar_feedback/{name}"] = (
            bool(value) if name == "symmetric_fallback" else u.Quantity(value, u.one)
        )
    for name in _COMMAND_TERMS:
        values[f"covariances/terms/{name}"] = getattr(d.covariances.terms, name)
    for name in ("atmospheric_residual", "ho_correction", "noiseless", "noise_command"):
        values[f"covariances/{name}"] = getattr(d.covariances, name)
    distribution = prediction.displacement_distribution
    if isinstance(distribution, NumericalLowOrderDistribution):
        values["displacement_distribution/model"] = "numerical"
        for name in ("noiseless_covariance", "noise_covariance", "noise_displacements"):
            values[f"displacement_distribution/{name}"] = getattr(distribution, name)
    else:
        values["displacement_distribution/model"] = "gaussian"
        values["displacement_distribution/weights"] = u.Quantity(
            distribution.weights, u.one, copy=False
        )
        values["displacement_distribution/covariances"] = distribution.covariances
    return values


def _ho_prediction_fields(prediction, num_ngs):
    """Declare exact debug shapes from one calculated prediction.

    The prediction supplies image and distribution dimensions, avoiding new
    configuration for diagnostic-only array sizes. None num_ngs uses the shared
    AO Core batch NGS slot axis, as for the calibrated model.
    """
    values = _ho_prediction_values(prediction)
    specs = {}
    for path, value in values.items():
        array = np.asarray(value)
        shape = array.shape
        if path.startswith("ngs/"):
            if path.endswith("reconstructor_noise_covariance"):
                shape = shape if num_ngs is not None else ("num_ngs", 2, "num_ngs", 2)
            else:
                shape = ((shape[0] if num_ngs is not None else "num_ngs"), *shape[1:])
        if path == "control/reconstructor" and num_ngs is None:
            shape = (2, "num_ngs", 2)
        if (
            path.startswith("covariances/terms/")
            and path.rsplit("/", 1)[-1] in _SCIENCE_TERMS
        ) or path in (
            "covariances/atmospheric_residual",
            "covariances/ho_correction",
            "covariances/noiseless",
            "displacement_distribution/covariances",
            "displacement_distribution/noiseless_covariance",
        ):
            shape = ("num_sci", *shape[1:])
        spec = {
            "dtype": "str" if isinstance(value, str) else array.dtype.name,
            "shape": shape,
        }
        if isinstance(value, u.Quantity):
            spec["unit"] = str(value.unit)
        specs[path] = spec
    return specs


def _read_ho_prediction(values, dtype):
    """Restore a self-contained typed prediction and check its scientific terms."""
    if "reconstructor_noise_variance_multiplier" not in values["optical"]:
        raise ValueError(
            "HO PSF-Driven optical diagnostics require "
            "reconstructor_noise_variance_multiplier; regenerate the result "
            "with the current model."
        )
    controls = values["control"]
    scalar = controls["scalar_feedback"]
    feedback = ScalarFeedback(
        **{
            name: (
                bool(scalar[name])
                if name == "symmetric_fallback"
                else np.asarray(scalar[name].value)
            )
            for name in _SCALAR_FIELDS
        }
    )
    control = _HoControlDiagnostics(
        reconstructor=controls["reconstructor"].value,
        feedback=controls["feedback"].value,
        scalar_feedback=feedback,
        gain=float(controls["gain"].value),
        actuation_gain=float(controls["actuation_gain"].value),
        effective_gain=float(controls["effective_gain"].value),
        frame_rate=controls["frame_rate"],
        delay=int(controls["delay"]),
    )
    ngs = dict(values["ngs"])
    ngs["psfs"] = ngs["psfs"].value
    cov = values["covariances"]
    terms = TiltCommandCovariances(**cov["terms"])
    distribution = values["displacement_distribution"]
    if distribution["model"] == "numerical":
        displacement = NumericalLowOrderDistribution(
            noiseless_covariance=distribution["noiseless_covariance"],
            noise_covariance=distribution["noise_covariance"],
            noise_displacements=distribution["noise_displacements"],
            dtype=dtype,
        )
    elif distribution["model"] == "gaussian":
        displacement = LowOrderDistribution(
            weights=distribution["weights"].value,
            covariances=distribution["covariances"],
            dtype=dtype,
        )
    else:
        raise ValueError("Unrecognized HO PSF-Driven displacement distribution")
    prediction = HoPsfDrivenPrediction(
        displacement_distribution=displacement,
        diagnostics=HoPsfDrivenDiagnostics(
            optical=_HoOpticalDiagnostics(**values["optical"]),
            ngs=_HoNgsDiagnostics(**ngs),
            control=control,
            covariances=_LowOrderCovariances(
                terms=terms,
                **{
                    name: cov[name]
                    for name in (
                        "atmospheric_residual",
                        "ho_correction",
                        "noiseless",
                        "noise_command",
                    )
                },
            ),
        ),
    )
    _check_ho_prediction(prediction)
    return prediction
