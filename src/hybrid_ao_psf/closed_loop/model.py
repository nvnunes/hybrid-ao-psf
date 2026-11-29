"""Solve the low-order loop from analytical or fitted inputs."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

from ao_core.models.control import FixedGainIntegrator, TipTiltControl
from ao_core.models.residual import TiltCommandCovariances, TiltResidualCovariances
from astropy import units as u
from numpy.typing import ArrayLike, DTypeLike, NDArray

from .._base_model import BaseModel
from .._lo_model import (
    _build_gaussian_blur,
    _build_numerical_blur,
    _FilteredCovariances,
    _ReconstructorCovariances,
    _solve_low_order,
)
from .._validation import validate_psf_dtype
from ..contracts import DiagnosticsLevel, HybridRequest, LowOrderModel
from ..e2e_calibrated.prediction import E2ELowOrderDiagnostics, E2ELowOrderPrediction
from ..ho_psf_driven.prediction import HoPsfDrivenDiagnostics, HoPsfDrivenPrediction

if TYPE_CHECKING:
    from ao_core.models.config import AtmosphereConfig

    from .analytical import AnalyticalInputs
    from .precomputed import PrecomputedInputs


@dataclass(frozen=True)
class _GaussianBlur:
    """Weights and noise covariance scales of the Gaussian components."""

    weights: ArrayLike = (1.0,)
    scales: ArrayLike = (1.0,)


@dataclass(frozen=True)
class _NumericalBlur:
    """Centroid-noise sampler and number of retained frames."""

    sample_noise: Callable[[int], Iterable[NDArray]]
    frames: int


@dataclass(frozen=True, kw_only=True)
class _AsterismInputs:
    """Inputs for the loop solve and the queries that depend on its feedback."""

    reconstruction_covariances: _ReconstructorCovariances | None
    sensing_gains: u.Quantity
    sensing_variances: u.Quantity
    coma_responses: NDArray
    controller: FixedGainIntegrator
    filtered_covariances: Callable[[NDArray], _FilteredCovariances]
    blur: _GaussianBlur | _NumericalBlur
    diagnostics: Callable[
        [TipTiltControl, TiltCommandCovariances, TiltResidualCovariances],
        E2ELowOrderDiagnostics | HoPsfDrivenDiagnostics,
    ] | None = None
    save_solution: Callable[[TipTiltControl, TiltResidualCovariances], None] | None = None


@dataclass(frozen=True, kw_only=True)
class _CachedAsterism:
    """A solved loop restored by the analytical input provider."""

    control: TipTiltControl
    noiseless: u.Quantity
    command_noise: u.Quantity
    blur: _GaussianBlur | _NumericalBlur


@dataclass(frozen=True, kw_only=True, eq=False)
class ClosedLoopModel(BaseModel):
    """Predict residual low-order displacement from a prepared input provider.

    Use the public model loader to construct a configured instance. The
    provider supplies physical inputs, including the covariance functions.
    This model solves the reconstructor and feedback, assembles the residual
    covariance and applies the chosen displacement model.

    Attributes:
        inputs: Analytical calculations or fitted inputs for the loop solve.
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
        reconstructor_noise_covariance: u.Quantity | None = None,
    ) -> E2ELowOrderPrediction | HoPsfDrivenPrediction:
        """Solve one asterism and return its displacement distribution.

        Args:
            ngs_positions: Cartesian NGS positions with shape (NGS, 2).
            ngs_magnitude: One magnitude per NGS in the provider's convention.
            science_positions: Cartesian science positions with shape (science, 2).
            zenith_angle: Scalar observing angle.
            ngs_photons_per_frame: Incident photon counts for analytical inputs.
            diagnostics_level: Debug includes the inputs and solved covariance terms.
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
        )
        diagnostics = None
        if isinstance(asterism, _CachedAsterism):
            control = asterism.control
            noiseless = asterism.noiseless
            command_noise = asterism.command_noise
        else:
            control, terms, residual = _solve_low_order(
                reconstruction_covariances=asterism.reconstruction_covariances,
                sensing_gains=asterism.sensing_gains,
                sensing_variances=asterism.sensing_variances,
                coma_responses=asterism.coma_responses,
                controller=asterism.controller,
                evaluate_covariances=asterism.filtered_covariances,
                dtype=self.inputs.calculation_dtype,
            )
            noiseless = residual.noiseless
            command_noise = residual.command_noise
            if asterism.save_solution is not None:
                asterism.save_solution(control, residual)
            if asterism.diagnostics is not None:
                diagnostics = asterism.diagnostics(control, terms, residual)
        blur = asterism.blur
        if isinstance(blur, _NumericalBlur):
            distribution = _build_numerical_blur(
                noiseless, command_noise, control, blur.sample_noise,
                frames=blur.frames, dtype=self.dtype,
            )
        else:
            distribution = _build_gaussian_blur(
                noiseless, command_noise, dtype=self.dtype,
                weights=blur.weights, noise_scales=blur.scales,
            )
        return self.inputs.prediction_type(
            displacement_distribution=distribution, diagnostics=diagnostics,
        )
