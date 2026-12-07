"""Solve the low-order loop from analytical or fitted inputs."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, replace
from typing import TYPE_CHECKING, Literal

from ao_core.models import FullPsfModel, FullPsfRequest, RamCache
from ao_core.models.config import Configuration, NaturalGuideStar, SourceConfig
from ao_core.models.ho import HoPsfConfiguration
from ao_core.models.lo import (
    LoBlurModel,
    LoBlurRequest,
    LoSensingSettings,
    solve_supplied_lo,
)
from astropy import units as u
from numpy.typing import DTypeLike

from .._base_model import BaseModel
from .._units import _quantity
from .._validation import validate_psf_dtype
from ..analytical.prediction import AnalyticalPrediction
from ..config import _uncertainty_ho_configuration
from ..contracts import DiagnosticsLevel, LowOrderModel
from ..e2e_calibrated.prediction import E2ELowOrderPrediction
from ..fitted._atmosphere import _check_atmosphere
from .analytical import _validate_physical_configuration

if TYPE_CHECKING:
    from ao_core.models.config import AtmosphereConfig

    from ..config import HybridConfiguration
    from .analytical import AnalyticalInputs
    from .precomputed import PrecomputedInputs


@dataclass(frozen=True, kw_only=True, eq=False)
class AOCorePsfModel(BaseModel):
    """Configure Hybrid PSF predictions with AO Core low-order inputs.

    Use the public model loader to construct a configured instance. The
    provider supplies the physical configuration or looks up fitted values.
    AO Core runs the control and blur calculation. Hybrid adapts its results
    to the existing prediction and diagnostic contracts.

    Attributes:
        inputs: Analytical calculations or fitted inputs for the loop solve.
        dtype: Prediction output precision. Defaults to float64 on CPU
            and float32 on MPS.
        backend: AO Core execution backend.
        cache: Optional caller-owned AO Core preparation cache.
        ho_configuration: Optional resolved AO configuration. Supplies the
            physical inputs and lets `HoPsfModel` calculate missing images.
    """

    inputs: AnalyticalInputs | PrecomputedInputs
    ho_configuration: HoPsfConfiguration | None = None
    backend: Literal["cpu", "mps"] = "cpu"
    dtype: DTypeLike = None
    cache: RamCache | None = field(default=None, repr=False)
    _configuration: HybridConfiguration | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        precision = None if self.dtype is None else validate_psf_dtype(self.dtype).name
        full_psf = FullPsfModel(
            model="full", backend=self.backend, precision=precision, cache=self.cache,
        )
        object.__setattr__(self, "dtype", full_psf.precision)
        super().__post_init__()
        if self.ho_configuration is not None:
            if not isinstance(self.ho_configuration, HoPsfConfiguration):
                raise TypeError("ho_configuration must be a HoPsfConfiguration.")
            if self.kind is LowOrderModel.ANALYTICAL:
                _validate_physical_configuration(self.ho_configuration)
        object.__setattr__(self, "inputs", self.inputs.prepare(dtype=self.dtype))

    @property
    def precision(self) -> Literal["float64", "float32"]:
        """Return the precision name used by AO Core."""
        return self.dtype.name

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
        if self.ho_configuration is not None and self.kind is LowOrderModel.ANALYTICAL:
            return self.ho_configuration.pupil.collecting_area.copy()
        return self.inputs.ngs_collecting_area

    def prepare(self, *, dtype: DTypeLike) -> AOCorePsfModel:
        """Return the model at the requested output precision."""
        dtype = validate_psf_dtype(dtype)
        if self.dtype == dtype:
            return self
        return replace(self, dtype=dtype)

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
        debug = DiagnosticsLevel(diagnostics_level) is DiagnosticsLevel.DEBUG
        full_request, ngs_ho, fitted = self._bind_lo_inputs(
            ngs_positions=ngs_positions,
            ngs_magnitude=ngs_magnitude,
            ngs_photons_per_frame=ngs_photons_per_frame,
            science_positions=science_positions,
            zenith_angle=zenith_angle,
            debug=debug,
            reconstructor_noise_covariance=reconstructor_noise_covariance,
        )
        if fitted is None:
            blur = LoBlurModel(
                backend=self.backend, precision=self.precision, cache=self.cache
            ).predict(
                LoBlurRequest(
                    config=full_request.config,
                    settings=full_request.lo_settings,
                    ngs_ho=ngs_ho,
                    error_breakdown=error_breakdown,
                    sensing_diagnostics=debug,
                )
            )
        else:
            guide = full_request.config.low_order_sources
            blur = solve_supplied_lo(
                fitted,
                ngs_positions=guide.directions,
                ngs_magnitudes=guide.magnitudes,
                science_positions=full_request.config.science_sources.directions,
                dtype=self.dtype,
                error_breakdown=error_breakdown,
            )
        return self.inputs.prediction_type(
            displacement_distribution=blur.displacement_distribution,
            diagnostics=self._diagnostics(
                blur, fitted, supplied_prior=reconstructor_noise_covariance is not None
            )
            if debug
            else None,
            error_breakdown=blur.error_breakdown,
        )

    def _bind_lo_inputs(
        self,
        *,
        ngs_positions,
        ngs_magnitude,
        ngs_photons_per_frame,
        science_positions,
        zenith_angle,
        debug,
        wavelength=None,
        exposures=None,
        reconstructor_noise_covariance=None,
        geometry=None,
    ):
        """Translate Hybrid's observation into the AO Core request and lookups."""
        analytical = self.kind is LowOrderModel.ANALYTICAL
        if not analytical:
            if (
                ngs_magnitude is None
                or ngs_photons_per_frame is not None
                or reconstructor_noise_covariance is not None
            ):
                raise ValueError(
                    "Precomputed prediction requires magnitudes and uses the fitted noise prior."
                )
            ngs_positions = _quantity(
                ngs_positions, u.arcsec, "ngs_positions", 2, dtype=self.dtype
            )
            ngs_magnitude = _quantity(
                ngs_magnitude, u.mag, "ngs_magnitude", 1, dtype=self.dtype
            )
            science_positions = _quantity(
                science_positions,
                u.arcsec,
                "science_positions",
                2,
                dtype=self.dtype,
            )
        config = self._physical_configuration(exposures) if geometry is None else geometry
        science = replace(
            config.science_sources or SourceConfig(),
            directions=science_positions,
            wavelengths=[wavelength.to_value(u.m)] * u.m
            if wavelength is not None
            else (
                config.science_sources.wavelengths
                if config.science_sources is not None
                else None
            ),
            zenith=None,
            azimuth=None,
            magnitudes=None,
        )
        guide = replace(
            config.low_order_sources or SourceConfig(),
            directions=ngs_positions,
            magnitudes=ngs_magnitude,
            zenith=None,
            azimuth=None,
        )
        config = replace(
            config.with_updates(zenith_angle=zenith_angle),
            science_sources=science,
            low_order_sources=guide,
        )
        if not analytical:
            if exposures is not None and self.ho_configuration is not None:
                nominal = self.nominal_atmosphere
                if config.atmosphere is not None and nominal is not None:
                    _check_atmosphere(config.atmosphere, nominal)
            return (
                FullPsfRequest(config=config, exposures=exposures),
                None,
                self.inputs.bind(zenith_angle, debug=debug),
            )

        positions, photons = self.inputs.resolve_guide_stars(
            ngs_positions,
            ngs_magnitude,
            ngs_photons_per_frame,
            physical=self.ho_configuration,
        )
        prior = self.inputs._validate_noise_prior(
            reconstructor_noise_covariance, positions
        )
        settings = self.inputs.configuration
        loop = config.low_order_loop
        config = replace(
            config,
            low_order_loop=replace(loop, gain=loop.gain * settings.lo_actuation_gain),
            ngs=tuple(
                NaturalGuideStar(
                    position=position, flux=count * u.photon * loop.frame_rate
                )
                for position, count in zip(positions, photons, strict=True)
            ),
        )
        lo_settings = LoSensingSettings(
            one_ngs_displacements=settings.one_ngs_displacements,
            multi_ngs_displacements=settings.multi_ngs_displacements,
            reconstructor_noise_variance_multiplier=settings.reconstructor_noise_variance_multiplier,
            reconstructor_noise_covariance=None if prior is None else prior * u.mas**2,
            noise_model=settings.noise_model,
            fourier_frequency_band=settings.fourier_frequency_band,
        )
        return (
            FullPsfRequest(
                config=config, exposures=exposures, lo_settings=lo_settings
            ),
            self.inputs.bind_ngs_ho(zenith_angle, diameter=config.telescope.diameter),
            None,
        )

    def _physical_configuration(self, exposures):
        """Resolve the shared physical geometry used by the observation."""
        config = self.ho_configuration
        if config is None and self.kind is LowOrderModel.ANALYTICAL:
            physical = self.inputs.configuration
            config = HoPsfConfiguration(
                **{
                    item.name: getattr(physical, item.name)
                    for item in fields(Configuration)
                },
                inversion_floor=physical.inversion_floor,
                estimator_regularization=physical.estimator_regularization,
                tilt_removal="pupil_fit",
                detector_origin="geometric",
            )
        if config is None and exposures is not None:
            if self._configuration is None:
                raise ValueError(
                    "Precomputed sampling uncertainty requires a physical INI or ho_configuration"
                )
            config = _uncertainty_ho_configuration(self._configuration)
        if config is None:
            config = HoPsfConfiguration(
                inversion_floor=0,
                estimator_regularization=0,
                tilt_removal="pupil_fit",
                detector_origin="geometric",
            )
        return config

    def _diagnostics(self, blur, fitted, *, supplied_prior=False):
        if fitted is not None:
            return fitted.diagnostics(blur)
        physical = self.ho_configuration or self.inputs.configuration
        return self.inputs.diagnostics(
            blur,
            supplied_prior=supplied_prior,
            nominal_loop=physical.low_order_loop,
        )
