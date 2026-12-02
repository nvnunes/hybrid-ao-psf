"""Solve the low-order loop from analytical or fitted inputs."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from ao_core.models.control import FixedGainIntegrator, TipTiltControl
from ao_core.models.lo import LoBlurModel
from ao_core.models.residual import TiltCommandCovariances, TiltResidualCovariances
from astropy import units as u
from numpy.typing import DTypeLike, NDArray

from .._base_model import BaseModel
from .._validation import validate_psf_dtype
from ..analytical.prediction import AnalyticalDiagnostics, AnalyticalPrediction
from ..contracts import DiagnosticsLevel, HybridRequest, LowOrderModel
from ..e2e_calibrated.prediction import E2ELowOrderDiagnostics, E2ELowOrderPrediction

if TYPE_CHECKING:
    from ao_core.models.config import AtmosphereConfig

    from .analytical import AnalyticalInputs
    from .precomputed import PrecomputedInputs


@dataclass(frozen=True, kw_only=True)
class _AsterismInputs:
    """Inputs for the loop solve and the queries that depend on its feedback."""

    reconstruction_covariances: LoBlurModel.ReconstructorCovariances | None
    sensing_gains: u.Quantity
    sensing_variances: u.Quantity
    coma_responses: NDArray
    controller: FixedGainIntegrator
    covariance_blocks: Callable[[NDArray], LoBlurModel.CovarianceBlocks]
    blur_model: LoBlurModel
    diagnostics: Callable[
        [TipTiltControl, TiltCommandCovariances, TiltResidualCovariances],
        E2ELowOrderDiagnostics | AnalyticalDiagnostics,
    ] | None = None
    save_solution: Callable[[TipTiltControl, TiltResidualCovariances], None] | None = None


@dataclass(frozen=True, kw_only=True)
class _CachedAsterism:
    """A solved loop restored by the analytical input provider."""

    control: TipTiltControl
    noiseless: u.Quantity
    command_noise: u.Quantity
    blur_model: LoBlurModel


@dataclass(frozen=True, kw_only=True, eq=False)
class ClosedLoopModel(BaseModel):
    """Predict residual low-order displacement from a prepared input provider.

    Use the public model loader to construct a configured instance. The
    provider supplies the physical inputs and evaluates the covariance
    blocks at the feedback strengths returned by AO Core. This model
    coordinates the AO Core control solve and blur calculation and
    assembles Hybrid's prediction and diagnostics.

    Attributes:
        inputs: Analytical calculations or fitted inputs for the loop solve.
        dtype: Prediction output precision. Defaults to float64.
    """

    inputs: AnalyticalInputs | PrecomputedInputs

    def __post_init__(self) -> None:
        super().__post_init__()
        object.__setattr__(self, "inputs", self.inputs.prepare(dtype=self.dtype))

    @property
    def kind(self) -> LowOrderModel:
        """Return the configured prediction selector."""
        return self.inputs.kind

    @property
    def nominal_atmosphere(self) -> AtmosphereConfig | None:
        """Return the nominal atmosphere recorded with the fitted inputs."""
        return self.inputs.nominal_atmosphere

    @property
    def fixed_ngs_magnitude_zeropoint(self) -> u.Quantity | None:
        """Return the provider's prescribed flux per area and second, if available."""
        return self.inputs.fixed_ngs_magnitude_zeropoint

    @property
    def ngs_collecting_area(self) -> u.Quantity | None:
        """Return the provider's prescribed collecting area, if available."""
        return self.inputs.ngs_collecting_area

    def prepare(self, *, dtype: DTypeLike) -> ClosedLoopModel:
        """Return the model at the requested output precision."""
        dtype = validate_psf_dtype(dtype)
        if self.dtype == dtype:
            return self
        return replace(self, dtype=dtype)

    def prepare_requests(
        self,
        *,
        science_positions: Sequence[u.Quantity],
        ngs_positions: Sequence[u.Quantity],
        wavelength: Sequence[u.Quantity],
        zenith_angle: Sequence[u.Quantity],
        atmosphere: Sequence[AtmosphereConfig | None],
        ngs_magnitude: Sequence[u.Quantity | None] | None = None,
        ngs_photons_per_frame: Sequence[u.Quantity | None] | None = None,
    ) -> list[HybridRequest]:
        """Build the requests and let the input provider prepare reusable state."""
        requests = super().prepare_requests(
            science_positions=science_positions,
            ngs_positions=ngs_positions,
            ngs_magnitude=ngs_magnitude,
            ngs_photons_per_frame=ngs_photons_per_frame,
            wavelength=wavelength,
            zenith_angle=zenith_angle,
            atmosphere=atmosphere,
        )
        self.inputs.prepare_requests(requests)
        return requests

    def predict(
        self,
        *,
        ngs_positions: u.Quantity,
        ngs_magnitude: u.Quantity | None = None,
        science_positions: u.Quantity,
        zenith_angle: u.Quantity,
        ngs_photons_per_frame: u.Quantity | None = None,
        diagnostics_level: DiagnosticsLevel | str = DiagnosticsLevel.NONE,
        error_breakdown: bool = False,
        reconstructor_noise_covariance: u.Quantity | None = None,
    ) -> E2ELowOrderPrediction | AnalyticalPrediction:
        """Solve one asterism and return its displacement distribution.

        Args:
            ngs_positions: Cartesian NGS positions with shape (NGS, 2).
            ngs_magnitude: One magnitude per NGS in the provider's convention.
            science_positions: Cartesian science positions with shape (science, 2).
            zenith_angle: Scalar observing angle.
            ngs_photons_per_frame: Incident photon counts for analytical inputs.
            diagnostics_level: Debug includes the inputs and solved covariance terms.
            error_breakdown: Include the four radial variance terms in the prediction.
            reconstructor_noise_covariance: Optional angular-squared design prior
                for analytical inputs, in interleaved NGS x/y order.
        """
        asterism = self.inputs.asterism_inputs(
            ngs_positions=ngs_positions,
            ngs_magnitude=ngs_magnitude,
            ngs_photons_per_frame=ngs_photons_per_frame,
            science_positions=science_positions,
            zenith_angle=zenith_angle,
            reconstructor_noise_covariance=reconstructor_noise_covariance,
            debug=DiagnosticsLevel(diagnostics_level) is DiagnosticsLevel.DEBUG,
            error_breakdown=error_breakdown,
        )
        diagnostics = None
        breakdown = None
        blur_model = asterism.blur_model
        if isinstance(asterism, _CachedAsterism):
            distribution = blur_model.displacement_distribution(
                asterism.control, asterism.noiseless, asterism.command_noise
            )
        else:
            control = blur_model.solve_control(
                controller=asterism.controller,
                reconstructor_covariances=asterism.reconstruction_covariances,
                sensing_gains=asterism.sensing_gains,
            )
            covariance_blocks = asterism.covariance_blocks(control.scalar_feedback.strengths)
            lo_blur = blur_model.compute_blur(
                control=control,
                covariance_blocks=covariance_blocks,
                sensing_variances=asterism.sensing_variances,
                coma_responses=asterism.coma_responses,
            )
            residual = lo_blur.residual_covariance
            distribution = lo_blur.displacement_distribution
            if error_breakdown:
                breakdown = lo_blur.error_breakdown
            if asterism.save_solution is not None:
                asterism.save_solution(control, residual)
            if asterism.diagnostics is not None:
                diagnostics = asterism.diagnostics(control, lo_blur.terms, residual)
        return self.inputs.prediction_type(
            displacement_distribution=distribution, diagnostics=diagnostics,
            error_breakdown=breakdown,
        )
