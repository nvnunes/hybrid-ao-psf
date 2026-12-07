"""Analytical low-order inputs calculated from atmosphere and NGS images."""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from hashlib import file_digest

import h5py
import numpy as np
from ao_core.models.atmosphere import project_atmosphere
from ao_core.models.control import FixedGainIntegrator
from ao_core.models.ho import HoPsfPrediction
from ao_core.models.lo import (
    AtmosphericTiltCovarianceModel,
    NgsSensingModel,
    ResidualComaCovarianceModel,
    prepare_pupil_modes,
)
from ao_core.photometry import WFSPhotometryConfig, magnitudes_to_photons_per_frame
from astropy import units as u
from numpy.typing import DTypeLike

from .. import _revisions
from .._lo_model import _LowOrderCovariances
from .._units import _angle, _quantity
from .._validation import validate_psf_dtype
from ..analytical.prediction import (
    AnalyticalDiagnostics,
    AnalyticalPrediction,
    _HoControlDiagnostics,
    _HoNgsDiagnostics,
    _HoOpticalDiagnostics,
)
from ..config import HybridConfiguration
from ..contracts import (
    LowOrderModel,
    PsfPrediction,
)
from ..interpolation import load_psf_interpolator
from ..psf_library import PsfLibrary, _file_identity


@dataclass(frozen=True)
class _ZenithState:
    """Reference covariance responses for analytical artifact generation."""

    tilt: AtmosphericTiltCovarianceModel
    coma: ResidualComaCovarianceModel


def _require(record, name, *fields):
    if record is None or any(getattr(record, field) is None for field in fields):
        raise ValueError(f"Analytical requires {name}: {', '.join(fields)}")
    return record


def _validate_physical_configuration(configuration):
    """Reject incomplete or unsupported physical inputs before optical preparation."""
    _require(configuration.telescope, "telescope", "diameter")
    atmosphere = _require(
        configuration.atmosphere,
        "atmosphere",
        "reference_wavelength",
        "outer_scale",
        "layer_heights",
        "layer_weights",
        "wind_speeds",
        "wind_directions",
    )
    project_atmosphere(atmosphere, 0 * u.deg)
    if np.any(atmosphere.wind_speeds.value <= 0):
        raise ValueError("Analytical requires positive layer wind speeds")
    sources = _require(
        configuration.high_order_sources,
        "LGS sources",
        "directions",
        "height",
        "wavelengths",
    )
    if not len(sources.directions) or sources.height.value <= 0:
        raise ValueError(
            "Analytical requires LGS directions and a positive beacon height"
        )
    _require(configuration.high_order_lenslets, "HO lenslets", "pitches")
    if not configuration.mirrors:
        raise ValueError("Analytical requires a common HO mirror")
    _require(
        configuration.mirrors[0],
        "common HO mirror",
        "pitch",
        "actuator_count",
        "influence_coupling",
    )
    for name in ("inversion_floor", "estimator_regularization"):
        value = getattr(configuration, name)
        if not np.isfinite(value) or value < 0:
            raise ValueError(f"{name} must be finite and nonnegative")
    _require(configuration.low_order_sources, "NGS sources", "wavelengths")
    wavelengths = configuration.low_order_sources.wavelengths
    if wavelengths.size != 1 or wavelengths.value[0] <= 0:
        raise ValueError("Analytical requires one positive NGS sensing wavelength")
    fitting = _require(configuration.fitting, "fitting field", "directions")
    if not len(fitting.directions):
        raise ValueError("Analytical requires nonempty fitting directions")
    for name, loop in (
        ("HO", configuration.high_order_loop),
        ("LO", configuration.low_order_loop),
    ):
        _require(loop, f"{name} loop", "gain", "frame_rate", "delay_frames")
        if loop.gain.value <= 0 or loop.delay_frames % 1:
            raise ValueError(
                f"{name} loop requires positive gain and a whole-frame delay"
            )
    detector = _require(
        configuration.low_order_detector,
        "LO detector",
        "pixel_scale",
        "field_of_view",
        "read_noise",
        "threshold",
        "lenslet_counts",
    )
    if detector.read_noise.value <= 0:
        raise ValueError(
            "Analytical requires positive read noise; SigmaRON=0 is unsupported"
        )
    if detector.threshold.value < 0:
        raise ValueError("Analytical requires a nonnegative detector threshold")
    if not np.all(detector.lenslet_counts.value == 1):
        raise ValueError("Analytical requires one full-aperture centroid per NGS")
    if configuration.pupil is None:
        raise ValueError("Analytical requires the configured sampled pupil")


def _validate_configuration(configuration):
    _validate_physical_configuration(configuration)
    if configuration.ngs_magnitude_zeropoint is None:
        raise ValueError("Analytical requires a magnitude zeropoint")
    if configuration.noise_model not in ("gaussian", "sampled", "fourier"):
        raise ValueError("noise_model must be gaussian, sampled or fourier")
    if (
        not np.isfinite(configuration.lo_actuation_gain)
        or configuration.lo_actuation_gain <= 0
    ):
        raise ValueError("LOActuationGain must be positive and finite")
    if (
        np.ndim(configuration.reconstructor_noise_variance_multiplier) != 0
        or not np.isfinite(configuration.reconstructor_noise_variance_multiplier)
        or configuration.reconstructor_noise_variance_multiplier <= 0
    ):
        raise ValueError(
            "ReconstructorNoiseVarianceMultiplier must be positive and finite"
        )
    for name, values in (
        ("OneNGSDisplacements", configuration.one_ngs_displacements),
        ("MultiNGSDisplacements", configuration.multi_ngs_displacements),
    ):
        array = np.asarray(values)
        if (
            array.ndim != 1
            or not array.size
            or not np.isfinite(array).all()
            or np.any(array < 0)
            or not np.any(array > 0)
        ):
            raise ValueError(
                f"{name} requires nonnegative magnitudes including a nonzero displacement"
            )


@dataclass(frozen=True, init=False, eq=False)
class AnalyticalInputs:
    """Prepare fixed optics and calculate inputs to the closed-loop solve."""

    kind = LowOrderModel.ANALYTICAL
    prediction_type = AnalyticalPrediction
    accepts_photon_counts = True
    nominal_atmosphere = None
    calculation_dtype = np.dtype(np.float64)

    configuration: HybridConfiguration
    dtype: DTypeLike

    def __init__(
        self,
        configuration: HybridConfiguration,
        *,
        dtype: DTypeLike,
    ):
        if not isinstance(configuration, HybridConfiguration):
            raise TypeError("configuration must be a HybridConfiguration")
        _validate_configuration(configuration)
        object.__setattr__(self, "configuration", configuration)
        object.__setattr__(self, "dtype", validate_psf_dtype(dtype))
        loop = configuration.low_order_loop
        controller = FixedGainIntegrator(
            gain=float(loop.gain.value) * configuration.lo_actuation_gain,
            delay=int(loop.delay_frames),
            frame_rate=loop.frame_rate,
            dtype=np.float64,
        )
        photometry = WFSPhotometryConfig(
            collecting_area=configuration.pupil.collecting_area,
            n_channels=float(configuration.low_order_detector.lenslet_counts[0].value),
            frame_rate=loop.frame_rate,
            zeropoint=configuration.ngs_magnitude_zeropoint.copy(),
        )
        object.__setattr__(self, "_controller", controller)
        object.__setattr__(self, "_photometry", photometry)
        ngs_path = configuration.ngs_psf_file
        ngs_psfs = None
        fingerprint = None
        if ngs_path is not None:
            ngs_path = ngs_path.resolve()
            identity = _file_identity(ngs_path)
            ngs_psfs = (
                PsfLibrary(ngs_path, dtype=np.float64)
                if h5py.is_hdf5(ngs_path)
                else load_psf_interpolator(ngs_path, dtype=np.float64)
            )
            with ngs_path.open("rb") as stream:
                digest = file_digest(stream, "sha256").hexdigest()
            fingerprint = f"{_revisions.NGS_HO_LOOKUP_REVISION}:{digest}"
            if _file_identity(ngs_path) != identity:
                raise ValueError(f"{ngs_path}: NGS PSF source changed while opening it.")
        object.__setattr__(self, "_ngs_psfs", ngs_psfs)
        object.__setattr__(self, "_ngs_psf_fingerprint", fingerprint)

    @property
    def _pupil(self):
        config = self.configuration
        return prepare_pupil_modes(
            config.pupil,
            config.telescope.diameter,
            config.atmosphere.reference_wavelength,
        )

    @property
    def _sensing(self):
        """Prepare the detector model for precomputation of fitted products."""
        config = self.configuration
        return NgsSensingModel(
            self._pupil,
            config.low_order_sources.wavelengths[0],
            config.low_order_detector,
            config.one_ngs_displacements,
            config.multi_ngs_displacements,
        )

    @property
    def fixed_ngs_magnitude_zeropoint(self) -> u.Quantity:
        """Return a copy of the configured pre-aperture flux used for NGS photon counts."""
        return self._photometry.zeropoint.copy()

    @property
    def ngs_collecting_area(self) -> u.Quantity:
        """Return a copy of the sampled pupil area used for NGS photon counts."""
        return self._photometry.collecting_area.copy()

    def prepare(self, *, dtype: DTypeLike) -> AnalyticalInputs:
        """Share the prepared float64 physical state across output precisions."""
        if self.dtype == dtype:
            return self
        prepared = copy(self)
        object.__setattr__(prepared, "dtype", dtype)
        return prepared

    def _at_zenith(self, zenith_angle: u.Quantity) -> _ZenithState:
        """Prepare reference covariance models for one fitted plane."""
        config = self.configuration.with_updates(zenith_angle=zenith_angle)
        atmosphere, _ = project_atmosphere(config.atmosphere, zenith_angle)
        pupil = self._pupil
        return _ZenithState(
            tilt=AtmosphericTiltCovarianceModel(
                atmosphere,
                self._controller,
                AtmosphericTiltCovarianceModel.prepare_response(pupil, fft_size=config.tilt_fft_size),
            ),
            coma=ResidualComaCovarianceModel(
                pupil,
                atmosphere,
                config,
                self._controller,
                ResidualComaCovarianceModel.prepare_response(pupil, config),
                inversion_floor=config.inversion_floor,
                estimator_regularization=config.estimator_regularization,
            ),
        )

    def _photons_per_frame(
        self, magnitudes: u.Quantity, *, physical=None
    ) -> np.ndarray:
        """Convert magnitudes to the exact photon counts used by the detector."""
        photometry = (
            self._photometry
            if physical is None
            else WFSPhotometryConfig(
                collecting_area=physical.pupil.collecting_area,
                n_channels=float(physical.low_order_detector.lenslet_counts[0].value),
                frame_rate=physical.low_order_loop.frame_rate,
                zeropoint=self._photometry.zeropoint,
            )
        )
        return (
            magnitudes_to_photons_per_frame(magnitudes, photometry)
            .to_value(u.photon)
            .astype(np.float64)
        )

    def _resolve_photons_per_frame(
        self, ngs_magnitude, ngs_photons_per_frame, *, physical=None
    ):
        """Use supplied incident photon counts or convert the NGS magnitudes."""
        if (ngs_magnitude is None) == (ngs_photons_per_frame is None):
            raise ValueError("Supply either ngs_magnitude or ngs_photons_per_frame.")
        if ngs_photons_per_frame is None:
            magnitude = _quantity(ngs_magnitude, u.mag, "ngs_magnitude", 1)
            return self._photons_per_frame(magnitude, physical=physical)
        photons = _quantity(
            ngs_photons_per_frame, u.photon, "ngs_photons_per_frame", 1
        ).value
        if np.any(photons <= 0):
            raise ValueError("ngs_photons_per_frame must be positive.")
        return photons

    @staticmethod
    def _validate_noise_prior(prior, positions):
        if prior is not None:
            prior = _quantity(
                prior, u.mas**2, "reconstructor_noise_covariance", 2, dtype=np.float64
            ).value
            if prior.shape != (2 * len(positions),) * 2:
                raise ValueError("Reconstructor prior must have shape (2N,2N)")
            if not np.allclose(prior, prior.T, rtol=0, atol=1e-10):
                raise ValueError("Reconstructor noise covariance must be symmetric")
            if np.linalg.eigvalsh(prior).min() < -1e-10:
                raise ValueError(
                    "Reconstructor noise covariance must be positive semidefinite"
                )
        return prior

    def _read_ngs_psfs(
        self, positions, zenith_angle, *, wavelength=None, diameter=None
    ):
        if wavelength is None:
            wavelength = self.configuration.low_order_sources.wavelengths[0]
        if diameter is None:
            diameter = self.configuration.telescope.diameter
        images = self._ngs_psfs.evaluate(
            zenith_angle=zenith_angle,
            wavelength=wavelength,
            x=positions[:, 0],
            y=positions[:, 1],
        )
        if not np.isclose(
            images.metadata.tel_diameter.to_value(u.m),
            diameter.to_value(u.m),
            rtol=1e-6,
        ):
            raise ValueError(
                "NGS PSF telescope diameter differs from model configuration"
            )
        cube = images.psfs
        if (
            len(cube) != len(positions)
            or cube.shape[1] != cube.shape[2]
            or cube.shape[1] < 3
        ):
            raise ValueError(
                "Analytical requires one square NGS PSF of at least three pixels per axis per star"
            )
        if np.any(
            cube.sum(axis=(-2, -1)) > 1 + max(1e-6, 8 * np.finfo(self.dtype).eps)
        ):
            raise ValueError(
                "NGS PSFs must contain incident-photon fractions, including lost flux"
            )
        return images

    def resolve_guide_stars(
        self, positions, magnitude, photons_per_frame, *, physical=None
    ):
        positions = _quantity(positions, u.arcsec, "ngs_positions", 2)
        photons = self._resolve_photons_per_frame(
            magnitude, photons_per_frame, physical=physical
        )
        if positions.shape != (len(photons), 2):
            raise ValueError("NGS positions must align with photometry")
        if len(np.unique(positions.value, axis=0)) != len(positions):
            raise ValueError("NGS positions must be distinct")
        return positions, photons

    def bind_ngs_ho(self, zenith_angle, *, diameter):
        if self._ngs_psfs is None:
            return None
        if isinstance(self._ngs_psfs, PsfLibrary):
            self._ngs_psfs._check_current_file()
        zenith = _angle(zenith_angle)

        def lookup(*, wavelength, ngs_positions):
            images = self._read_ngs_psfs(
                ngs_positions, zenith, wavelength=wavelength, diameter=diameter
            )
            return HoPsfPrediction(
                positions=ngs_positions,
                psfs=images.psfs,
                metadata=images.metadata,
                full_flux=1.0,
            )

        lookup.cache_identity = self._ngs_psf_fingerprint
        return lookup

    def validate_science_psfs(self, science: PsfPrediction, *, diameter) -> None:
        """Ensure that the science image grid and diameter match this calculation."""
        if science.psfs.shape[-2] != science.psfs.shape[-1]:
            raise ValueError("Analytical requires square science PSFs")
        if not np.isclose(
            science.metadata.tel_diameter.to_value(u.m),
            diameter.to_value(u.m),
            rtol=1e-6,
        ):
            raise ValueError(
                "Science PSF telescope diameter differs from model configuration"
            )

    def diagnostics(self, blur, *, nominal_loop, supplied_prior=False):
        """Map AO Core observations and solved state to Hybrid diagnostics."""
        sensing, control, residual = (
            blur.sensing,
            blur.control,
            blur.residual_covariance,
        )
        config = self.configuration
        return AnalyticalDiagnostics(
            optical=_HoOpticalDiagnostics(
                centroid_scale=sensing.centroid_scale,
                reconstructor_noise_variance_multiplier=(
                    1.0
                    if supplied_prior
                    else config.reconstructor_noise_variance_multiplier
                ),
            ),
            ngs=_HoNgsDiagnostics(
                psfs=np.stack(sensing.psfs),
                pixel_scale=sensing.pixel_scale,
                photons_per_frame=sensing.photons_per_frame,
                sensing_gains=sensing.gains,
                wfs_noise_variances=sensing.variances,
                coma_response_coefficients=sensing.coma_responses,
                reconstructor_noise_covariance=sensing.noise_prior,
                fwhm=sensing.fwhm,
                ee=sensing.ee,
            ),
            control=_HoControlDiagnostics(
                reconstructor=control.reconstructor.value,
                feedback=control.feedback,
                scalar_feedback=control.scalar_feedback,
                gain=float(nominal_loop.gain.value),
                actuation_gain=config.lo_actuation_gain,
                effective_gain=control.controller.gain,
                frame_rate=control.controller.frame_rate,
                delay=control.controller.delay,
            ),
            covariances=_LowOrderCovariances(
                terms=blur.terms,
                atmospheric_residual=residual.atmospheric_residual,
                ho_correction=residual.ho_contribution,
                noiseless=residual.noiseless,
                noise_command=residual.command_noise,
            ),
        )
