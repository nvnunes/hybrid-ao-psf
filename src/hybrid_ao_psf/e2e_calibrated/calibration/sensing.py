"""Complete calibrated sensing response and covariance-preserving noise shape."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from numpy.typing import DTypeLike

from ..._validation import validate_psf_dtype
from ...fitted.products import (
    immutable_metadata,
)
from ...fitted.sensing import (
    SensingModel,
)
from ...fitted.sensing import (
    save_sensing_calibration as save_sensing_calibration_product,
)
from .sensing_noise import SensingNoiseMeasurements
from .sensing_response import (
    SensingResponseResult,
)
from .sensing_statistics import (
    PROJECTION_EDGES,
    RADIAL_EDGES,
    NoiseDisplacementCase,
    assess_noise_blur,
    fit_noise_blur,
    noise_displacement_statistics,
)

_KIND = "hybrid-ao-psf-sensing-calibration"
_UNITS = {
    "position": "arcsec",
    "magnitude": "mag",
    "zenith": "deg",
    "variance": "mas2",
    "gain": "",
}


@dataclass(frozen=True, kw_only=True)
class SensingCalibrationResult:
    """Complete model plus immutable interpolation/shape/width-fit diagnostics.

    Attributes:
        model: Saveable sensing provider; sensor tables alone are insufficient.
        diagnostics: Case-balanced optimizer evidence, full radial/projection
            statistics and per-case in-sample distribution/width checks.
    """

    model: SensingModel
    diagnostics: Mapping

    def __post_init__(self):
        if not isinstance(self.model, SensingModel):
            raise TypeError("model must be complete SensingModel")
        object.__setattr__(self, "diagnostics", immutable_metadata(self.diagnostics))


def build_sensing_calibration(
    response: SensingResponseResult,
    noise_measurements: Iterable[SensingNoiseMeasurements],
    *,
    dtype: DTypeLike = np.float32,
) -> SensingCalibrationResult:
    """Fit the complete noise-displacement shape from reusable pooled histories.

    Use every supplied case/frame/realization and retain equal total weight for
    single- and multiple-NGS families. Reject duplicate cases, incompatible
    controllers or missing measured ZA coverage. Shape fitting whitens with the
    pooled empirical covariance; runtime width remains the analytical covariance.
    No source files, detector, wavefronts, native imports or subclass are needed.

    Args:
        response: Response calibration used to simulate the noise histories.
        noise_measurements: Retained cases covering all measured zenith planes.
        dtype: Precision of the final fitted model, either float32 or float64.
            Compatibility is checked at each history's captured precision.

    Returns:
        The complete sensing product and displacement-shape fit diagnostics.

    Raises:
        TypeError: If response or measurement records have unsupported types.
        ValueError: If measurement grid is incomplete, histories conflict with
            the response, or the fit is invalid.
    """
    if not isinstance(response, SensingResponseResult):
        raise TypeError("prepared sensing response/interpolators required")
    dtype = validate_psf_dtype(dtype)
    validation_models = {response.model.dtype: response.model}
    cases = []
    widths = []
    angles = set()
    identities = set()
    for measurement in noise_measurements:
        if not isinstance(measurement, SensingNoiseMeasurements):
            raise TypeError("typed sensing noise_measurements required")
        # Validate against the response as evaluated when this history was captured.
        if measurement.dtype not in validation_models:
            validation_models[measurement.dtype] = response.model.prepare(
                dtype=measurement.dtype
            )
        validation_model = validation_models[measurement.dtype]
        controller = validation_model.controller
        if (
            measurement.controller.gain != controller.gain
            or measurement.controller.delay != controller.delay
            or measurement.controller.frame_rate != controller.frame_rate
        ):
            raise ValueError("measurement controller differs from response calibration")
        if measurement.displacement_sets != response._displacement_sets:
            raise ValueError("measurement displacement sets differ from response calibration")
        if any(
            getattr(measurement.settings, key) != getattr(response._sampling, key)
            for key in ("zero_draws", "gain_draws", "block_draws")
        ) or not np.array_equal(
            measurement.settings.displacement.astype(measurement.dtype),
            response._displacement.astype(measurement.dtype),
        ):
            raise ValueError(
                "measurement WFS sampling differs from response calibration"
            )
        request = measurement.request
        predicted = validation_model.predict(
            positions=request.positions,
            magnitudes=request.magnitudes,
            zenith_angle=request.zenith_angle,
        )
        if not np.allclose(
            predicted.gain.value, measurement.gains.value, rtol=1e-10, atol=1e-10
        ) or not np.allclose(
            predicted.variance.value,
            measurement.variances.value,
            rtol=1e-10,
            atol=1e-10,
        ):
            raise ValueError(
                "measurement gains/variances differ from response calibration"
            )
        angle = float(request.zenith_angle.value)
        zenith_plane = validation_model._measured_zenith_index(request.zenith_angle)
        identity = (zenith_plane, request.key)
        if identity in identities:
            raise ValueError("duplicate case in sensing shape fit")
        identities.add(identity)
        angles.add(zenith_plane)
        statistics = noise_displacement_statistics(
            measurement.displacements.value.transpose(2, 0, 1), dtype=dtype
        )
        case = NoiseDisplacementCase(
            f"{angle:g}:{request.key}",
            len(request.positions),
            request.population,
            statistics,
        )
        cases.append(case)
        analytical = measurement.analytical_covariance.value
        widths.append(
            {
                "case": case.key,
                "trace_relative_difference": float(
                    np.trace(measurement.measured_covariance.value)
                    / np.trace(analytical)
                    - 1
                ),
                "realizations": measurement.settings.noise_realizations,
                "frames": measurement.settings.noise_frames,
            }
        )
    if angles != set(range(len(response.model.zenith_angles))):
        raise ValueError(
            "noise-shape measurement must cover every measured response zenith plane"
        )
    blur, fit = fit_noise_blur(cases, dtype=dtype)
    model = SensingModel(response=response.model.prepare(dtype=dtype), blur=blur)
    diagnostic = {
        "final_fit": fit,
        "distribution_checks": [assess_noise_blur(blur, case) for case in cases],
        "width_checks": widths,
        "displacement_shape_statistics": {
            "case_names": [case.key for case in cases],
            "radial_edges": RADIAL_EDGES[:-1].tolist(),
            "radial_infinite_tail": True,
            "projection_edges": PROJECTION_EDGES.tolist(),
            "radial_probabilities": [
                case.statistics.radial_probability.tolist() for case in cases
            ],
            "projection_cdf": [
                case.statistics.projection_cdf.tolist() for case in cases
            ],
        },
        "measured_inputs": response.measured_point_count,
        "asterisms": len(cases),
        "paired_displacement_samples": sum(
            case.statistics.sample_count for case in cases
        ),
        "centring": "pooled",
        "validation": "in-sample fit diagnostics; independent scientific validation remains separate",
    }
    return SensingCalibrationResult(model=model, diagnostics=diagnostic)



def save_sensing_calibration(model: SensingModel | SensingCalibrationResult, path: str | Path) -> None:
    """Save the fitted model and, when supplied, its calibration diagnostics."""
    if isinstance(model, SensingCalibrationResult):
        save_sensing_calibration_product(model.model, path, diagnostics=model.diagnostics)
    else:
        save_sensing_calibration_product(model, path)
