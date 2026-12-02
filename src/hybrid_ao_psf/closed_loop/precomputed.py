"""Precomputed low-order inputs evaluated from fitted products."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from functools import partial

import numpy as np
from ao_core.models.config import AtmosphereConfig
from ao_core.models.lo import (
    FourierCentroidErrorBlurModel,
    GaussianBlurModel,
    LoBlurModel,
)
from astropy import units as u
from numpy.typing import DTypeLike, NDArray

from .._lo_model import (
    _ControlSolution,
    _LowOrderCovariances,
)
from .._units import _angle, _quantity
from .._validation import validate_psf_dtype
from ..config import HybridConfiguration
from ..contracts import (
    HybridRequest,
    LowOrderModel,
    _freeze_input_files,
)
from ..e2e_calibrated.prediction import (
    E2ELowOrderDiagnostics,
    E2ELowOrderPrediction,
    _NgsDiagnostics,
)
from ..fitted._atmosphere import _check_atmosphere
from ..fitted.coma import ComaResponseModel, GriddedComaResponse, load_coma_calibration
from ..fitted.covariance import (
    CovarianceFunctions,
    load_covariance_calibration,
)
from ..fitted.files import CalibrationFile
from ..fitted.fourier import FittedFourierTables
from ..fitted.reconstructor import (
    ReconstructorNoiseModel,
    _evaluate_reconstructor_covariances,
    load_reconstructor_calibration,
)
from ..fitted.sensing import SensingModel, load_sensing_calibration
from ..interpolation import PsfMetricInterpolator, load_psf_metric_interpolator
from .model import _AsterismInputs


@dataclass(frozen=True, kw_only=True, eq=False)
class PrecomputedInputs:
    """Evaluate fitted covariance, sensing, coma and reconstructor inputs."""

    kind = LowOrderModel.PRECOMPUTED
    prediction_type = E2ELowOrderPrediction
    accepts_photon_counts = False
    fixed_ngs_magnitude_zeropoint = None
    ngs_collecting_area = None

    dtype: DTypeLike = np.float32
    covariance: CovarianceFunctions
    coma: ComaResponseModel | GriddedComaResponse
    sensing: SensingModel
    reconstructor: ReconstructorNoiseModel
    ngs_metrics: PsfMetricInterpolator
    noise_model: str | None = None
    fourier_tables: FittedFourierTables | None = None
    _input_files: Mapping[str, str] = field(default_factory=dict, repr=False)

    @classmethod
    def from_configuration(
        cls, configuration: HybridConfiguration, *, dtype: DTypeLike, eager: bool = False
    ) -> PrecomputedInputs:
        """Open the fitted products and optionally preload their Fourier coefficients."""
        if configuration.calibrated_inputs is None:
            raise ValueError("Precomputed prediction requires fitted model inputs.")
        return _load_fitted_products(
            configuration.calibrated_inputs,
            dtype,
            configuration.atmosphere,
            configuration.noise_model,
            eager=eager,
        )

    def __post_init__(self):
        dtype = validate_psf_dtype(self.dtype)
        object.__setattr__(self, "dtype", dtype)
        if self.noise_model not in (None, "gaussian", "fourier"):
            raise ValueError("Precomputed NoiseModel must be gaussian or fourier.")
        if self.noise_model is None:
            default = "fourier" if self.fourier_tables is not None else "gaussian"
            object.__setattr__(self, "noise_model", default)
        if self.noise_model == "fourier" and self.fourier_tables is None:
            raise ValueError("Precomputed Fourier blur requires fitted Fourier tables.")
        for name, cls in (
            ("covariance", CovarianceFunctions),
            ("coma", (ComaResponseModel, GriddedComaResponse)),
            ("sensing", SensingModel),
            ("reconstructor", ReconstructorNoiseModel),
            ("ngs_metrics", PsfMetricInterpolator),
        ):
            value = getattr(self, name)
            if not isinstance(value, cls):
                raise TypeError(f"invalid fitted {name} product")
            if isinstance(value, CovarianceFunctions) and value.dtype == dtype:
                continue
            object.__setattr__(
                self,
                name,
                value._with_dtype(dtype)
                if isinstance(value, PsfMetricInterpolator)
                else value.prepare(dtype=dtype),
            )
        covariance_controller = self.covariance.controller
        sensing_controller = self.sensing.controller
        if self.covariance.coma_components != 2 * self.coma.num_orders:
            raise ValueError("covariance and WFS response coma orders differ")
        if (
            covariance_controller.delay != sensing_controller.delay
            or covariance_controller.gain != sensing_controller.gain
            or covariance_controller.frame_rate != sensing_controller.frame_rate
        ):
            raise ValueError("covariance and sensing controller settings differ")
        coma_photometry = self.coma.photometry
        sensing_photometry = self.sensing.response.photometry
        if (
            coma_photometry.photons_per_frame_zeropoint
            != sensing_photometry.photons_per_frame_zeropoint
        ):
            raise ValueError("coma and sensing photometry zeropoints differ")
        object.__setattr__(self, "_input_files", _freeze_input_files(self._input_files))

    @property
    def nominal_atmosphere(self) -> AtmosphereConfig | None:
        """Return the zenith atmosphere recorded with the covariance calibration."""
        return self.covariance.atmosphere

    def prepare(self, *, dtype: DTypeLike) -> PrecomputedInputs:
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

    @property
    def calculation_dtype(self) -> DTypeLike:
        """Use the fitted providers' evaluation precision for the loop solve."""
        return self.dtype

    def prepare_requests(self, requests: Sequence[HybridRequest]) -> None:
        """The fitted products are prepared when the provider loads."""

    def validate_science_psfs(self, science) -> None:
        """Fitted inputs use the science grid supplied to the common model."""

    def asterism_inputs(
        self,
        *,
        ngs_positions: u.Quantity,
        ngs_magnitude: u.Quantity | None,
        science_positions: u.Quantity,
        zenith_angle: u.Quantity,
        ngs_photons_per_frame: u.Quantity | None,
        reconstructor_noise_covariance: u.Quantity | None,
        debug: bool,
        error_breakdown: bool = False,
    ) -> _AsterismInputs:
        """Evaluate the fitted inputs and bind the post-feedback queries."""
        if ngs_photons_per_frame is not None or reconstructor_noise_covariance is not None:
            raise ValueError("Precomputed inputs require magnitudes and use the fitted noise prior.")
        dtype = self.dtype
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
            magnitude=ngs_magnitude, zenith_angle=zenith_angle, positions=ngs_positions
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
        if np.any(photons_per_frame.value <= 0):
            raise ValueError("positive photon counts required")
        LoBlurModel.validate_covariance(
            reconstructor_noise_prior.value, "reconstructor_noise_covariance"
        )
        reconstruction_covariances = None
        if len(ngs_positions) > 1:
            ngs_covariance, centre_ngs_covariance = _evaluate_reconstructor_covariances(
                self.covariance, ngs_positions, zenith_angle
            )
            reconstruction_covariances = LoBlurModel.ReconstructorCovariances(
                ngs_covariance=ngs_covariance,
                centre_ngs_covariance=centre_ngs_covariance,
                noise_prior=reconstructor_noise_prior,
            )

        if self.noise_model == "fourier":
            tables = self.fourier_tables.predict(
                ngs_positions, ngs_magnitude, zenith_angle, sensing.variance
            )
            noise_covariance_scales = None
            blur_model = FourierCentroidErrorBlurModel(tables=tables, dtype=dtype)
        else:
            noise_covariance_scales = np.ones(1, dtype=dtype)
            blur_model = GaussianBlurModel(dtype=dtype)
        ngs = None
        if debug:
            ngs = _NgsDiagnostics(
                photons_per_frame=photons_per_frame,
                metrics=metrics,
                coma_response_coefficients=coma_responses,
                sensing=sensing,
                reconstructor_noise_covariance=reconstructor_noise_prior,
            )
        return _AsterismInputs(
            reconstruction_covariances=reconstruction_covariances,
            sensing_gains=sensing.gain,
            sensing_variances=sensing.variance,
            coma_responses=coma_responses.value.reshape(len(ngs_positions), -1),
            controller=self.covariance.controller,
            covariance_blocks=partial(
                _evaluate_filtered_covariances,
                self.covariance,
                ngs_positions,
                science_positions,
                zenith_angle,
                error_breakdown=error_breakdown,
                ngs_covariance=(
                    reconstruction_covariances.ngs_covariance
                    if reconstruction_covariances is not None else None
                ),
            ),
            blur_model=blur_model,
            diagnostics=(
                partial(self._build_diagnostics, ngs, noise_covariance_scales)
                if ngs is not None else None
            ),
        )

    @staticmethod
    def _build_diagnostics(ngs, noise_covariance_scales, control, terms, residual):
        return E2ELowOrderDiagnostics(
            ngs=ngs,
            control=_ControlSolution(
                reconstructor=control.reconstructor.value,
                feedback=control.feedback,
                scalar_feedback=control.scalar_feedback,
            ),
            covariances=_LowOrderCovariances(
                terms=terms,
                atmospheric_residual=residual.atmospheric_residual,
                ho_correction=residual.ho_contribution,
                noiseless=residual.noiseless,
                noise_command=residual.command_noise,
            ),
            noise_covariance_scales=noise_covariance_scales,
        )


def _evaluate_filtered_covariances(
    covariance: CovarianceFunctions,
    ngs_positions: u.Quantity,
    science_positions: u.Quantity,
    zenith_angle: u.Quantity,
    strengths: NDArray,
    *,
    error_breakdown: bool = False,
    ngs_covariance: u.Quantity | None = None,
) -> LoBlurModel.CovarianceBlocks:
    """Evaluate the six fitted blocks in star, feedback strength, then axis order."""
    ngs_x, ngs_y = np.repeat(ngs_positions, len(strengths), axis=0).T
    feedback = np.tile(strengths, len(ngs_positions))
    science_x, science_y = science_positions.T
    ngs_pairs = (
        ngs_x[:, None], ngs_y[:, None],
        ngs_x[None, :], ngs_y[None, :],
        feedback[:, None], feedback[None, :],
    )
    science_ngs_pairs = (
        science_x[:, None], science_y[:, None],
        ngs_x[None, :], ngs_y[None, :], feedback[None, :],
    )

    def flatten(block: u.Quantity) -> NDArray:
        # Keep each direction and its physical axes together on both sides.
        left, right, left_axes, right_axes = block.shape
        return block.value.transpose(0, 2, 1, 3).reshape(
            left * left_axes, right * right_axes
        )

    blocks = LoBlurModel.CovarianceBlocks(
        science_tilt=covariance.C_t_t(
            science_x, science_y, science_x, science_y, zenith_angle=zenith_angle
        ).value,
        filtered_tilt=flatten(covariance.C_Tt_Tt(*ngs_pairs, zenith_angle=zenith_angle)),
        science_filtered_tilt=flatten(
            covariance.C_t_Tt(*science_ngs_pairs, zenith_angle=zenith_angle)
        ),
        filtered_coma=flatten(covariance.C_Tc_Tc(*ngs_pairs, zenith_angle=zenith_angle)),
        filtered_tilt_coma=flatten(
            covariance.C_Tt_Tc(*ngs_pairs, zenith_angle=zenith_angle)
        ),
        science_filtered_coma=flatten(
            covariance.C_t_Tc(*science_ngs_pairs, zenith_angle=zenith_angle)
        ),
    )
    if not error_breakdown:
        return blocks

    x, y = ngs_positions.T
    if ngs_covariance is None:
        ngs_tilt = covariance.C_t_t(
            x[0], y[0], x[0], y[0], zenith_angle=zenith_angle,
        ).value
    else:
        ngs_tilt = ngs_covariance.to_value(u.mas**2)
    science_ngs_tilt = covariance.C_t_t(
        science_x[:, None], science_y[:, None], x[None, :], y[None, :],
        zenith_angle=zenith_angle,
    )
    return replace(
        blocks,
        unfiltered_tilt=(ngs_tilt, flatten(science_ngs_tilt).reshape(len(science_positions), 2, -1)),
    )


def _load_fitted_products(config, dtype, atmosphere, noise_model, *, eager: bool) -> PrecomputedInputs:
    """Construct the provider from resolved paths and verify its fitted files."""
    ngs_metrics_path = config.ngs_metrics
    if ngs_metrics_path is None:
        raise ValueError("Precomputed prediction requires NGSMetricsPath.")
    paths = {
        name: getattr(config, name + "_model")
        for name in ("covariance", "coma", "sensing", "reconstructor")
    }
    ngs_metrics_file = CalibrationFile(
        ngs_metrics_path, hashlib.sha256(ngs_metrics_path.read_bytes()).hexdigest()
    )
    fourier_tables = (
        FittedFourierTables.load(config.fourier_tables, eager=eager) if noise_model == "fourier" else None
    )
    covariance = load_covariance_calibration(paths["covariance"])
    calibrated_atmosphere = covariance.atmosphere
    if atmosphere is not None and calibrated_atmosphere is not None:
        _check_atmosphere(atmosphere, calibrated_atmosphere)
    inputs = PrecomputedInputs(
        covariance=covariance,
        coma=load_coma_calibration(paths["coma"]),
        sensing=load_sensing_calibration(paths["sensing"]),
        reconstructor=load_reconstructor_calibration(paths["reconstructor"]),
        ngs_metrics=load_psf_metric_interpolator(ngs_metrics_path),
        dtype=dtype,
        noise_model=noise_model,
        fourier_tables=fourier_tables,
        _input_files={
            **{f"{name}_model": str(path) for name, path in paths.items()},
            "ngs_metrics": str(ngs_metrics_path),
            **({"fourier_tables": str(fourier_tables.path)} if fourier_tables is not None else {}),
        },
    )
    ngs_metrics_file.verify()
    return inputs
