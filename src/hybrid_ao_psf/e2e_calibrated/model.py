"""Standalone calibrated LO covariance and image-displacement composition.

This module consumes fitted products only. Native acquisition, calibration
workflows, MASTSEL and final science-PSF convolution are separate operations.
"""

from __future__ import annotations

import hashlib
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from ao_core.io.ini import read_ini
from ao_core.models.config import AtmosphereConfig
from ao_core.models.control import TipTiltControl
from ao_core.models.residual import (
    TiltCommandCovariances,
    TiltResidualCovariances,
    assemble_tilt_residual_covariances,
)
from astropy import units as u
from numpy.typing import DTypeLike, NDArray

from .._base_model import BaseModel
from .._lo_model import (
    _check_prediction_covariances,
    _check_psd_covariance,
    _ControlSolution,
    _LowOrderCovariances,
    _ReconstructorCovariances,
    _solve_control,
)
from .._units import _angle, _quantity, quantity_from_value
from .._validation import validate_psf_dtype
from ..config import HybridConfiguration
from ..contracts import (
    DiagnosticsLevel,
    LowOrderDistribution,
    LowOrderModel,
    PsfProvider,
    _freeze_input_files,
)
from ..interpolation import PsfMetricInterpolator, load_psf_metric_interpolator
from .calibration._atmosphere import _check_atmosphere
from .calibration.coma import ComaResponseModel, load_coma_calibration
from .calibration.config import _read_e2e_calibration_configuration
from .calibration.covariance import CovarianceFunctions, load_covariance_calibration
from .calibration.io import CalibrationFile, read_calibration_model_files
from .calibration.reconstructor import (
    ReconstructorNoiseModel,
    _evaluate_reconstructor_covariances,
    load_reconstructor_calibration,
)
from .calibration.sensing import SensingModel, load_sensing_calibration
from .prediction import (
    E2ELowOrderDiagnostics,
    E2ELowOrderPrediction,
    _check_noise_scales,
    _NgsDiagnostics,
)


@dataclass(frozen=True, kw_only=True, eq=False)
class E2ECalibratedModel(BaseModel):
    """Prepared fitted products for standalone LO displacement prediction.

    Construct from loaded shared products, or use load_e2e_calibrated_model for
    a configured, content-bound model. Construction prepares immutable providers
    once at dtype, including nested state, and rejects controller/photometry
    conflicts. Prediction uses the four fitted calibration products and the
    prepared NGS HO metric provider.

    Attributes:
        covariance: Six calibrated covariance functions and fixed controller.
        coma: Primary-coma response h and saved photometry convention.
        sensing: Scalar gains, per-axis variances and noise-mixture shape.
        reconstructor: Separate calibrated pre-filter noise prior.
        ngs_metrics: Immutable NGS HO EE/FWHM/Strehl interpolator.
        dtype: Runtime arithmetic, default float32 or explicit float64.
    """

    kind = LowOrderModel.E2E_CALIBRATED

    covariance: CovarianceFunctions
    coma: ComaResponseModel
    sensing: SensingModel
    reconstructor: ReconstructorNoiseModel
    ngs_metrics: PsfMetricInterpolator
    dtype: DTypeLike = np.float32
    _input_files: Mapping[str, str] = field(default_factory=dict, repr=False)

    @classmethod
    def from_configuration(cls, configuration: HybridConfiguration, *, dtype: DTypeLike) -> E2ECalibratedModel:
        """Open the four fitted products and their NGS metrics at the requested precision."""
        if configuration.calibrated_inputs is None:
            raise ValueError("E2E-Calibrated requires fitted model inputs.")
        return _load_calibrated_products(
            configuration.calibrated_inputs,
            dtype,
            cls._configured_science_psfs(configuration, dtype),
            configuration.atmosphere,
        )

    def __post_init__(self):
        super().__post_init__()
        dtype = validate_psf_dtype(self.dtype)
        object.__setattr__(self, "dtype", dtype)
        for name, cls in (
            ("covariance", CovarianceFunctions),
            ("coma", ComaResponseModel),
            ("sensing", SensingModel),
            ("reconstructor", ReconstructorNoiseModel),
            ("ngs_metrics", PsfMetricInterpolator),
        ):
            value = getattr(self, name)
            if not isinstance(value, cls):
                raise TypeError(f"{name} must be {cls.__name__}")
            object.__setattr__(
                self,
                name,
                value._with_dtype(dtype)
                if isinstance(value, PsfMetricInterpolator)
                else value.prepare(dtype=dtype),
            )
        covariance_controller = self.covariance.controller
        sensing_controller = self.sensing.controller
        if (
            covariance_controller.delay != sensing_controller.delay
            or covariance_controller.gain != sensing_controller.gain
            or covariance_controller.frame_rate != sensing_controller.frame_rate
        ):
            raise ValueError("covariance and sensing controller settings differ")
        coma_photometry = self.coma.photometry
        sensing_photometry = self.sensing.response.photometry
        if (
            coma_photometry.magnitude_band != sensing_photometry.magnitude_band
            or coma_photometry.photons_per_frame_zeropoint
            != sensing_photometry.photons_per_frame_zeropoint
        ):
            raise ValueError("coma and sensing photometry conventions differ")
        object.__setattr__(self, "_input_files", _freeze_input_files(self._input_files))

    @property
    def nominal_atmosphere(self) -> AtmosphereConfig | None:
        """Return the zenith atmosphere recorded with the covariance calibration."""
        return self.covariance.atmosphere

    def prepare(self, *, dtype: DTypeLike) -> E2ECalibratedModel:
        """Return immutable runtime state at dtype without altering saved products.

        Args:
            dtype: Numerical precision, either float32 or float64.

        Returns:
            A separate prepared model with the same model files at the requested precision.

        Raises:
            ValueError: If the precision is unsupported or conversion invalidates the calibrated range.
        """
        dtype = validate_psf_dtype(dtype)
        return self if dtype == self.dtype else replace(self, dtype=dtype)

    def predict(
        self,
        *,
        ngs_positions: u.Quantity,
        ngs_magnitude: u.Quantity,
        science_positions: u.Quantity,
        zenith_angle: u.Quantity,
        diagnostics_level: DiagnosticsLevel | str = DiagnosticsLevel.NONE,
    ) -> E2ELowOrderPrediction:
        """Compose atmospheric, HO and noise covariances at physical field points.

        NGS and science positions have shape (N,2) and (S,2), in angular units;
        ngs_magnitude is a length-N vector in the saved photometry convention.
        zenith_angle is scalar. Empty/duplicate NGS, nonphysical inputs,
        unsupported interpolation, unstable/defective feedback and non-PSD
        noiseless results raise. No spatial, magnitude, ZA or feedback
        extrapolation or fallback to another physical model is performed.

        Args:
            ngs_positions: Cartesian angular NGS coordinates of shape ``(NGS, 2)``.
            ngs_magnitude: One magnitude per NGS in the calibrated convention.
            science_positions: Cartesian angular query coordinates of shape
                ``(science, 2)``.
            zenith_angle: Common scalar observing angle.
            diagnostics_level: Debug retains the NGS inputs, control solution
                and intermediate covariance terms. None and validation return
                the displacement distribution alone.

        Returns:
            The applied Gaussian mixture for each science position and the
            requested debug details.

        Raises:
            TypeError: If required inputs are not physical quantities.
            ValueError: If geometry, photometry, calibrated ranges or low-order
                covariance and feedback are invalid.
        """
        dtype = self.dtype
        diagnostics_level = DiagnosticsLevel(diagnostics_level)
        ngs_positions = _quantity(
            ngs_positions, u.arcsec, "ngs_positions", 2, dtype=dtype
        )
        science_positions = _quantity(
            science_positions, u.arcsec, "science_positions", 2, dtype=dtype
        )
        ngs_magnitude = _quantity(ngs_magnitude, u.mag, "ngs_magnitude", 1, dtype=dtype)
        zenith_angle = _angle(zenith_angle, dtype=dtype)
        if (
            ngs_positions.shape != (len(ngs_magnitude), 2)
            or not len(ngs_positions)
            or len(np.unique(ngs_positions.value, axis=0)) != len(ngs_positions)
        ):
            raise ValueError("distinct NGS positions must align with magnitudes")
        if science_positions.shape[1:] != (2,) or not len(science_positions):
            raise ValueError("science_positions must be nonempty (S,2)")

        # Evaluate the fitted inputs for sensing, coma, and reconstruction.
        sensing = self.sensing.predict(
            positions=ngs_positions,
            magnitudes=ngs_magnitude,
            zenith_angle=zenith_angle,
        )
        coma_responses = self.coma.predict(
            magnitude=ngs_magnitude, zenith_angle=zenith_angle
        )
        metrics = self.ngs_metrics.evaluate(
            zenith_angle=zenith_angle, x=ngs_positions[:, 0], y=ngs_positions[:, 1]
        )
        photons_per_frame = self.coma.photometry.magnitude_to_photons_per_frame(
            ngs_magnitude
        )
        reconstructor_noise_prior = (
            self.reconstructor.build_measurement_noise_covariance(
                photons_per_frame=photons_per_frame, ee=metrics.ee, fwhm=metrics.fwhm
            )
        )
        if np.any(photons_per_frame.value <= 0) or np.any(coma_responses.value <= 0):
            raise ValueError("positive photon counts and coma response required")
        _check_psd_covariance(
            reconstructor_noise_prior.value, "reconstructor_noise_covariance"
        )
        reconstruction_covariances = None
        if len(ngs_positions) > 1:
            ngs_covariance, centre_ngs_covariance = _evaluate_reconstructor_covariances(
                self.covariance, ngs_positions, zenith_angle
            )
            reconstruction_covariances = _ReconstructorCovariances(
                ngs_covariance=ngs_covariance,
                centre_ngs_covariance=centre_ngs_covariance,
                noise_prior=reconstructor_noise_prior,
            )

        controller = self.covariance.controller
        control = _solve_control(
            reconstruction_covariances=reconstruction_covariances,
            sensing_gains=sensing.gain,
            controller=controller,
            dtype=dtype,
        )
        command_covariances = _compute_calibrated_command_covariances(
            self.covariance,
            ngs_positions,
            science_positions,
            sensing.gain.value,
            coma_responses.value,
            zenith_angle,
            control,
        )
        residual = assemble_tilt_residual_covariances(
            command_covariances,
            command_noise=control.command_noise_covariance(sensing.variance),
        )
        _check_prediction_covariances(command_covariances, residual)

        noise_covariance_scales = np.asarray(
            self.sensing.blur.compute_covariance_scales(len(ngs_positions)), dtype=dtype
        )
        distribution = self._build_displacement_distribution(
            residual, noise_covariance_scales
        )
        diagnostics = None
        if diagnostics_level is DiagnosticsLevel.DEBUG:
            diagnostics = E2ELowOrderDiagnostics(
                ngs=_NgsDiagnostics(
                    photons_per_frame=photons_per_frame,
                    metrics=metrics,
                    coma_response_coefficients=coma_responses,
                    sensing=sensing,
                    reconstructor_noise_covariance=reconstructor_noise_prior,
                ),
                control=_ControlSolution(
                    reconstructor=control.reconstructor.value,
                    feedback=control.feedback,
                    scalar_feedback=control.scalar_feedback,
                ),
                covariances=_LowOrderCovariances(
                    terms=command_covariances,
                    atmospheric_residual=residual.atmospheric_residual,
                    ho_correction=residual.ho_contribution,
                    noiseless=residual.noiseless,
                    noise_command=residual.command_noise,
                ),
                noise_covariance_scales=noise_covariance_scales,
            )
        return E2ELowOrderPrediction(
            displacement_distribution=distribution,
            diagnostics=diagnostics,
        )

    def _build_displacement_distribution(
        self, residual: TiltResidualCovariances, noise_covariance_scales: NDArray
    ) -> LowOrderDistribution:
        """Add the scaled noise covariance to each Gaussian component."""
        weight = self.sensing.blur.mixture_weight
        weights = np.array([weight, 1 - weight], dtype=self.dtype)
        _check_noise_scales(weights, noise_covariance_scales)
        mixture = (
            residual.noiseless.value[:, None]
            + noise_covariance_scales[None, :, None, None]
            * residual.command_noise.value
        )
        return LowOrderDistribution(
            weights=weights,
            covariances=quantity_from_value(mixture, u.mas**2),
            dtype=self.dtype,
        )


def _compute_calibrated_command_covariances(
    covariance: CovarianceFunctions,
    ngs_positions: u.Quantity,
    science_positions: u.Quantity,
    sensing_gains: NDArray,
    coma_responses: NDArray,
    zenith_angle: u.Quantity,
    control: TipTiltControl,
) -> TiltCommandCovariances:
    """Contract the six calibrated functions with the scalar closed-loop response.

    Borrow the fitted interpolator, physical field coordinates, and numerical WFS
    responses for one asterism. Use the solved reconstructor and scalar
    feedback projectors to return science and command covariances in mas².

    Preserve the order of the two projector sums. Each P_p multiplies its
    reconstructor block from the left. The mixed command term has atmosphere
    on the left and HO on the right.
    """
    dtype = control.reconstructor.dtype
    scalar_feedback = control.scalar_feedback
    strengths = scalar_feedback.strengths
    projected_reconstructors = np.einsum(
        "pab,gbc->gpac", scalar_feedback.projectors, control.reconstructor_blocks
    )
    atmospheric_command = np.zeros((2, 2), dtype=dtype)
    ho_command = np.zeros_like(atmospheric_command)
    atmospheric_ho_command = np.zeros_like(atmospheric_command)
    science_atmospheric_command = np.zeros((len(science_positions), 2, 2), dtype=dtype)
    science_ho_command = np.zeros_like(science_atmospheric_command)
    science_x, science_y = science_positions.T
    for i, (xi, yi) in enumerate(ngs_positions):
        for p, b1 in enumerate(strengths):
            left = projected_reconstructors[i, p]
            science_query = (science_x, science_y, xi, yi, b1)
            science_atmospheric_command += (
                sensing_gains[i]
                * covariance.C_t_Tt(*science_query, zenith_angle=zenith_angle).value
                @ left.T
            )
            science_ho_command += (
                coma_responses[i]
                * covariance.C_t_Tc(*science_query, zenith_angle=zenith_angle).value
                @ left.T
            )
            for g, (xg, yg) in enumerate(ngs_positions):
                for q, b2 in enumerate(strengths):
                    right = projected_reconstructors[g, q].T
                    ngs_pair_query = (xi, yi, xg, yg, b1, b2)
                    atmospheric_command += (
                        sensing_gains[i]
                        * sensing_gains[g]
                        * left
                        @ covariance.C_Tt_Tt(
                            *ngs_pair_query, zenith_angle=zenith_angle
                        ).value
                        @ right
                    )
                    ho_command += (
                        coma_responses[i]
                        * coma_responses[g]
                        * left
                        @ covariance.C_Tc_Tc(
                            *ngs_pair_query, zenith_angle=zenith_angle
                        ).value
                        @ right
                    )
                    atmospheric_ho_command += (
                        sensing_gains[i]
                        * coma_responses[g]
                        * left
                        @ covariance.C_Tt_Tc(
                            *ngs_pair_query, zenith_angle=zenith_angle
                        ).value
                        @ right
                    )
    science_tilt = covariance.C_t_t(
        science_x, science_y, science_x, science_y, zenith_angle=zenith_angle
    ).value
    return TiltCommandCovariances(
        science_tilt=quantity_from_value(science_tilt, u.mas**2),
        atmospheric_command=quantity_from_value(atmospheric_command, u.mas**2),
        ho_command=quantity_from_value(ho_command, u.mas**2),
        atmospheric_ho_command=quantity_from_value(atmospheric_ho_command, u.mas**2),
        science_atmospheric_command=quantity_from_value(
            science_atmospheric_command, u.mas**2
        ),
        science_ho_command=quantity_from_value(science_ho_command, u.mas**2),
    )


def load_e2e_calibrated_model(
    path: str | Path, *, dtype: DTypeLike | None = None, science_psfs: PsfProvider | None = None
) -> E2ECalibratedModel:
    """Load and prepare complete calibrated LO state from a shared E2E INI.

    Resolve defaults then INI precision then explicit dtype. Open only the four
    model.json products and the NGS metric interpolator; native sections,
    acquisition sources, science PSFs and NGS spot PSFs are not opened.
    Each fitted loader validates its schema, ranges and conventions. The result
    records the model manifests and NGS metric file as input paths.
    Missing/incompatible products raise; no native calibration is started.

    Args:
        science_psfs: Optional science HO image source for simulation.
        path: Shared INI locating the four products and the NGS metric provider.
        dtype: Optional float32 or float64 override of the configured precision.

    Returns:
        A prepared low-order model with checked input files.

    Raises:
        FileNotFoundError: If the configuration or a provider file is missing.
        ValueError: If products conflict or their data fail validation.
    """
    source, parser = read_ini(path)
    config = _read_e2e_calibration_configuration(parser, source, prediction=True)
    return _load_calibrated_products(
        config, config.dtype if dtype is None else dtype, science_psfs, AtmosphereConfig.from_ini(parser)
    )


def _load_calibrated_products(config, dtype, science_psfs, atmosphere) -> E2ECalibratedModel:
    """Construct the calibrated model from resolved paths and verify its fitted files."""
    ngs_metrics_path = config.ngs_metrics
    if ngs_metrics_path is None:
        raise ValueError("[inputs] requires NGSMetricsPath for calibrated prediction.")
    paths = {
        name: getattr(config, name + "_model")
        for name in ("covariance", "coma", "sensing", "reconstructor")
    }
    model_files = {
        name: read_calibration_model_files(value) for name, value in paths.items()
    }
    model_files["ngs_metrics"] = CalibrationFile(
        ngs_metrics_path, hashlib.sha256(ngs_metrics_path.read_bytes()).hexdigest()
    )
    covariance = load_covariance_calibration(paths["covariance"])
    calibrated_atmosphere = covariance.atmosphere
    if atmosphere is not None and calibrated_atmosphere is not None:
        _check_atmosphere(atmosphere, calibrated_atmosphere)
    model = E2ECalibratedModel(
        science_psfs=science_psfs,
        covariance=covariance,
        coma=load_coma_calibration(paths["coma"]),
        sensing=load_sensing_calibration(paths["sensing"]),
        reconstructor=load_reconstructor_calibration(paths["reconstructor"]),
        ngs_metrics=load_psf_metric_interpolator(ngs_metrics_path),
        dtype=dtype,
        _input_files={
            **{f"{name}_model": str(path) for name, path in paths.items()},
            "ngs_metrics": str(ngs_metrics_path),
        },
    )
    for model_file in model_files.values():
        model_file.verify()
    return model
