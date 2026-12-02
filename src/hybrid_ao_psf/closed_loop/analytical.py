"""Analytical low-order inputs calculated from atmosphere and NGS images."""

from __future__ import annotations

from collections.abc import Sequence
from copy import copy
from dataclasses import dataclass, fields, replace
from functools import partial
from pathlib import Path

import h5py
import numpy as np
from ao_core.models.atmosphere import project_atmosphere
from ao_core.models.control import FixedGainIntegrator, TipTiltControl
from ao_core.models.lo import (
    AtmosphericTiltCovarianceModel,
    CentroidErrorFourierTable,
    FourierCentroidErrorBlurModel,
    GaussianBlurModel,
    LoBlurModel,
    NgsSensingModel,
    ResidualComaCovarianceModel,
    SampledCentroidErrorBlurModel,
    prepare_pupil_modes,
)
from ao_core.models.sensing import DirectCentroid
from ao_core.photometry import WFSPhotometryConfig, magnitudes_to_photons_per_frame
from astropy import units as u
from numpy.typing import DTypeLike

from .._lo_model import _LowOrderCovariances
from .._units import _angle, _quantity
from .._validation import validate_psf_dtype
from ..analytical._disk_cache import _cache_key, _read_cache, _write_cache
from ..analytical._preparation_cache import _PreparationCache
from ..analytical.noise import _noise_frames, _sample_centroid_noise
from ..analytical.prediction import (
    AnalyticalDiagnostics,
    AnalyticalPrediction,
    _HoControlDiagnostics,
    _HoNgsDiagnostics,
    _HoOpticalDiagnostics,
)
from ..config import HybridConfiguration
from ..contracts import (
    HybridRequest,
    LowOrderModel,
    PsfPrediction,
)
from ..interpolation import load_psf_interpolator
from ..psf_library import PsfLibrary
from .model import _AsterismInputs, _CachedAsterism

_ZENITH_CACHE_CAPACITY = 4
_CENTROID_CACHE_CAPACITY = 64 * 2**20
_SENSOR_CACHE_FIELDS = (
    "photons", "gain", "variance", "coma_response", "fractions", "means", "coordinates",
)


@dataclass(frozen=True)
class _ZenithState:
    """Analytical inputs prepared for one zenith angle."""

    tilt: AtmosphericTiltCovarianceModel
    coma: ResidualComaCovarianceModel

    def filtered_covariances(self, stars, science, strengths, *, error_breakdown=False):
        """Return tilt and coma covariance blocks at the solved feedback strengths."""
        points = np.vstack([science, stars])
        joint = self.tilt.joint_tilt(points, strengths)
        ids = np.arange(len(joint)).reshape(len(points), 1 + len(strengths), 2)
        science_ids = ids[: len(science), 0]
        filtered_ids = ids[len(science) :, 1:].ravel()
        coma, science_coma, tilt_coma = self.coma.filtered_covariances(
            stars, science, strengths
        )
        blocks = LoBlurModel.CovarianceBlocks(
            science_tilt=joint[science_ids[:, :, None], science_ids[:, None, :]],
            filtered_tilt=joint[np.ix_(filtered_ids, filtered_ids)],
            science_filtered_tilt=joint[np.ix_(science_ids.ravel(), filtered_ids)],
            filtered_coma=coma,
            filtered_tilt_coma=tilt_coma,
            science_filtered_coma=science_coma,
        )
        if not error_breakdown:
            return blocks
        ngs_ids = ids[len(science) :, 0].ravel()
        return replace(
            blocks,
            unfiltered_tilt=(
                joint[np.ix_(ngs_ids, ngs_ids)], joint[science_ids[:, :, None], ngs_ids],
            ),
        )


@dataclass(frozen=True)
class _MeasuredNgs:
    """One asterism's images, detector statistics and independent design prior."""

    images: PsfPrediction
    pixels: np.ndarray
    photons: np.ndarray
    states: tuple[NgsSensingModel.Measurement, ...]
    gains: np.ndarray
    variances: np.ndarray
    responses: np.ndarray
    prior: np.ndarray
    prior_multiplier: float
    widths: np.ndarray | None
    energies: np.ndarray | None


@dataclass(frozen=True)
class _LowOrderSolution:
    """Residual covariance and the solved loop used for either blur."""

    noiseless: u.Quantity
    command_noise: u.Quantity
    control: TipTiltControl
    sensors: tuple[NgsSensingModel.Measurement, ...]

    def save(self, path):
        sensor_arrays = {
            name: np.stack([getattr(sensor, name) for sensor in self.sensors])
            for name in _SENSOR_CACHE_FIELDS
        }
        _write_cache(
            path,
            noiseless=self.noiseless.to_value(u.mas**2),
            command_noise=self.command_noise.to_value(u.mas**2),
            reconstructor=self.control.reconstructor.value,
            gains=self.control.sensing_gains.value,
            **sensor_arrays,
        )

    @classmethod
    def restore(cls, arrays, controller):
        sensor_rows = zip(*(arrays[name] for name in _SENSOR_CACHE_FIELDS), strict=True)
        sensors = tuple(
            NgsSensingModel.Measurement(**dict(zip(_SENSOR_CACHE_FIELDS, values, strict=True)))
            for values in sensor_rows
        )
        return cls(
            noiseless=arrays["noiseless"] * u.mas**2,
            command_noise=arrays["command_noise"] * u.mas**2,
            control=TipTiltControl(
                reconstructor=arrays["reconstructor"] * u.one,
                sensing_gains=arrays["gains"] * u.one,
                controller=controller,
            ),
            sensors=sensors,
        )


def _zenith_configuration_key(configuration):
    atmosphere = configuration.atmosphere
    lgs = configuration.high_order_sources
    lenslets = configuration.high_order_lenslets
    mirror = configuration.mirrors[0]
    fitting = configuration.fitting
    loop = configuration.high_order_loop
    return _cache_key(
        "finite-common-ho-correction",
        *(getattr(atmosphere, field.name) for field in fields(atmosphere)),
        configuration.telescope.diameter,
        configuration.pupil.amplitude,
        configuration.pupil.pitch,
        lgs.directions,
        lgs.height,
        lgs.wavelengths,
        *(getattr(lenslets, field.name) for field in fields(lenslets)),
        *(getattr(mirror, field.name) for field in fields(mirror)),
        configuration.inversion_floor,
        configuration.estimator_regularization,
        fitting.directions,
        fitting.weights,
        loop.gain,
        loop.frame_rate,
        loop.delay_frames,
    )


def _low_order_configuration_key(configuration):
    loop = configuration.low_order_loop
    detector = configuration.low_order_detector
    return _cache_key(
        loop.gain,
        loop.frame_rate,
        loop.delay_frames,
        configuration.lo_actuation_gain,
        configuration.low_order_sources.wavelengths[0],
        detector.pixel_scale,
        detector.field_of_view,
        detector.read_noise,
        detector.threshold,
        configuration.one_ngs_displacements,
        configuration.multi_ngs_displacements,
        configuration.reconstructor_noise_variance_multiplier,
    )


def _require(record, name, *fields):
    if record is None or any(getattr(record, field) is None for field in fields):
        raise ValueError(f"Analytical requires {name}: {', '.join(fields)}")
    return record


def _validate_configuration(configuration):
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
        configuration.high_order_sources, "LGS sources", "directions", "height", "wavelengths"
    )
    if not len(sources.directions) or sources.height.value <= 0:
        raise ValueError(
            "Analytical requires LGS directions and a positive beacon height"
        )
    _require(configuration.high_order_lenslets, "HO lenslets", "pitches")
    if not configuration.mirrors:
        raise ValueError("Analytical requires a common HO mirror")
    _require(
        configuration.mirrors[0], "common HO mirror",
        "pitch", "actuator_count", "influence_coupling",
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
    if configuration.ngs_psf_file is None:
        raise ValueError("Analytical requires NGSHOPSFPath")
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
        self, configuration: HybridConfiguration, *, dtype: DTypeLike,
        cache_dir: str | Path | None = None,
    ):
        if not isinstance(configuration, HybridConfiguration):
            raise TypeError("configuration must be a HybridConfiguration")
        _validate_configuration(configuration)
        object.__setattr__(self, "configuration", configuration)
        object.__setattr__(self, "dtype", validate_psf_dtype(dtype))
        if cache_dir is not None:
            cache_dir = Path(cache_dir).resolve()
            object.__setattr__(
                self, "_zenith_configuration_key", _zenith_configuration_key(configuration)
            )
            object.__setattr__(
                self, "_low_order_configuration_key", _low_order_configuration_key(configuration)
            )
        object.__setattr__(self, "_cache_dir", cache_dir)
        phase_wavelength = configuration.atmosphere.reference_wavelength
        pupil = prepare_pupil_modes(
            configuration.pupil, configuration.telescope.diameter, phase_wavelength
        )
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
        object.__setattr__(self, "_pupil", pupil)
        object.__setattr__(self, "_controller", controller)
        object.__setattr__(self, "_photometry", photometry)
        ngs_path = configuration.ngs_psf_file
        ngs_psfs = (
            PsfLibrary(ngs_path, dtype=np.float64)
            if h5py.is_hdf5(ngs_path)
            else load_psf_interpolator(ngs_path, dtype=np.float64)
        )
        object.__setattr__(self, "_ngs_psfs", ngs_psfs)
        object.__setattr__(
            self,
            "_sensing",
            NgsSensingModel(
                pupil,
                configuration.low_order_sources.wavelengths[0],
                configuration.low_order_detector,
                configuration.one_ngs_displacements,
                configuration.multi_ngs_displacements,
            ),
        )
        object.__setattr__(
            self, "_centroid_tables", _PreparationCache[DirectCentroid](_CENTROID_CACHE_CAPACITY)
        )
        object.__setattr__(
            self, "_tilt_response", AtmosphericTiltCovarianceModel.prepare_response(pupil)
        )
        object.__setattr__(
            self, "_coma_fourier", ResidualComaCovarianceModel.prepare_response(pupil, configuration)
        )
        object.__setattr__(
            self, "_zenith_states", _PreparationCache[_ZenithState](_ZENITH_CACHE_CAPACITY)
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

    def prepare_requests(self, requests: Sequence[HybridRequest]) -> None:
        """Prepare reusable zenith and centroid state for the supplied requests."""
        zenith_degrees = (
            float(_angle(request.zenith_angle, dtype=np.float64).value)
            for request in requests
        )
        self._zenith_states.prepare(zenith_degrees, self._build_zenith_state)

        photons = (
            float(count)
            for request in requests
            for count in self._resolve_photons_per_frame(
                request.ngs_magnitude, request.ngs_photons_per_frame
            )
        )
        self._centroid_tables.prepare(
            photons, self._sensing.prepare_centroid_table, size=self._sensing.centroid_table_bytes,
        )

    def _at_zenith(self, zenith_angle: u.Quantity) -> _ZenithState:
        """Use prepared zenith state or calculate it for this prediction."""
        key = float(zenith_angle.to_value(u.deg))
        state = self._zenith_states.get(key)
        return self._build_zenith_state(key) if state is None else state

    def _zenith_key(self, degrees):
        return _cache_key(self._zenith_configuration_key, degrees)

    def _build_zenith_state(self, degrees: float) -> _ZenithState:
        zenith = degrees * u.deg
        configuration = replace(
            self.configuration,
            telescope=replace(self.configuration.telescope, zenith_angle=zenith),
        )
        nominal = configuration.atmosphere
        cache_path = None
        arrays = None
        if self._cache_dir is not None:
            cache_path = self._cache_dir / f"zenith-{self._zenith_key(degrees)}.npz"
            arrays = _read_cache(cache_path)
        if arrays is None:
            atmosphere, _ = project_atmosphere(nominal, zenith)
            prepared = {}
        else:
            atmosphere = replace(
                nominal,
                fried_parameter=arrays["fried_parameter"] * u.m,
                layer_heights=arrays["layer_heights"] * u.m,
            )
            prepared = {"weights": arrays["weights"], "corrections": arrays["corrections"]}
        tilt = AtmosphericTiltCovarianceModel(atmosphere, self._controller, self._tilt_response)
        coma = ResidualComaCovarianceModel(
            self._pupil, atmosphere, configuration,
            self._controller, self._coma_fourier,
            inversion_floor=configuration.inversion_floor,
            estimator_regularization=configuration.estimator_regularization,
            **prepared,
        )
        if cache_path is not None and arrays is None:
            _write_cache(
                cache_path,
                fried_parameter=atmosphere.fried_parameter.to_value(u.m),
                layer_heights=atmosphere.layer_heights.to_value(u.m),
                weights=np.stack([layer.weight for layer in coma.layers]),
                corrections=np.stack([layer.correction for layer in coma.layers]),
            )
        return _ZenithState(tilt=tilt, coma=coma)

    def _photons_per_frame(self, magnitudes: u.Quantity) -> np.ndarray:
        """Convert magnitudes to the exact photon counts used by the detector."""
        return (
            magnitudes_to_photons_per_frame(magnitudes, self._photometry)
            .to_value(u.photon)
            .astype(np.float64)
        )

    def _resolve_photons_per_frame(self, ngs_magnitude, ngs_photons_per_frame):
        """Use supplied incident photon counts or convert the NGS magnitudes."""
        if (ngs_magnitude is None) == (ngs_photons_per_frame is None):
            raise ValueError("Supply either ngs_magnitude or ngs_photons_per_frame.")
        if ngs_photons_per_frame is None:
            magnitude = _quantity(ngs_magnitude, u.mag, "ngs_magnitude", 1)
            return self._photons_per_frame(magnitude)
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

    def _read_ngs_psfs(self, positions, zenith_angle):
        images = self._ngs_psfs.evaluate(
            zenith_angle=zenith_angle,
            wavelength=self.configuration.low_order_sources.wavelengths[0],
            x=positions[:, 0],
            y=positions[:, 1],
        )
        if not np.isclose(
            images.metadata.tel_diameter.to_value(u.m),
            self.configuration.telescope.diameter.to_value(u.m),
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

    def _measure_ngs(self, images, positions, photons, prior, debug):
        cube = images.psfs
        pixels = np.broadcast_to(images.pixel_scale.to_value(u.mas), (len(cube),))
        states = self._sensing.measure(
            cube, pixels, photons,
            centroid_tables=[self._centroid_tables.get(count) for count in photons],
        )
        widths = energies = None
        if debug or (prior is None and len(positions) > 1):
            widths, energies = self._sensing.spot_metrics(cube, pixels)
        prior_multiplier = 1.0
        if prior is None:
            prior_multiplier = (
                self.configuration.reconstructor_noise_variance_multiplier
            )
            prior = (
                np.zeros((2, 2))
                if len(positions) == 1
                else self._sensing.reconstructor_noise_prior(photons, widths, energies)
            )
            prior = prior * prior_multiplier
        gains = np.array([state.gain for state in states], dtype=np.float64)
        if np.any(gains <= 0):
            raise ValueError("Supplied NGS spots must give positive sensing gains")
        return _MeasuredNgs(
            images,
            pixels,
            photons,
            states,
            gains,
            np.array([state.variance for state in states], dtype=np.float64),
            np.array([state.coma_response for state in states], dtype=np.float64),
            prior.astype(np.float64),
            prior_multiplier,
            widths,
            energies,
        )

    def _reconstructor_covariances(self, state, positions, prior):
        if len(positions) == 1:
            return None
        design = state.tilt.joint_tilt(np.vstack([[0.0, 0.0], positions]), [])
        return LoBlurModel.ReconstructorCovariances(
            ngs_covariance=design[2:, 2:] * u.mas**2,
            centre_ngs_covariance=design[:2, 2:] * u.mas**2,
            noise_prior=prior * u.mas**2,
        )

    def validate_science_psfs(self, science: PsfPrediction) -> None:
        """Ensure that the science image grid and diameter match this calculation."""
        if science.psfs.shape[-2] != science.psfs.shape[-1]:
            raise ValueError("Analytical requires square science PSFs")
        if not np.isclose(
            science.metadata.tel_diameter.to_value(u.m),
            self.configuration.telescope.diameter.to_value(u.m),
            rtol=1e-6,
        ):
            raise ValueError("Science PSF telescope diameter differs from model configuration")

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
    ) -> _AsterismInputs | _CachedAsterism:
        """Calculate asterism inputs or restore the solved state from cache."""
        positions = _quantity(
            ngs_positions, u.arcsec, "ngs_positions", 2, dtype=np.float64
        )
        science = _quantity(
            science_positions, u.arcsec, "science_positions", 2, dtype=np.float64
        )
        photons = self._resolve_photons_per_frame(ngs_magnitude, ngs_photons_per_frame)
        zenith = _angle(zenith_angle, dtype=np.float64)
        if (
            positions.shape != (len(photons), 2)
            or not len(positions)
            or science.shape[1:] != (2,)
            or not len(science)
        ):
            raise ValueError(
                "Positions must be nonempty angular (points,2) arrays matching NGS photometry"
            )
        if len(np.unique(positions.value, axis=0)) != len(positions):
            raise ValueError("NGS positions must be distinct")

        prior = self._validate_noise_prior(reconstructor_noise_covariance, positions)
        images = self._read_ngs_psfs(positions, zenith)
        cache_path = None
        if self._cache_dir is not None and not (debug or error_breakdown):
            key = _cache_key(
                self._zenith_key(float(zenith.to_value(u.deg))),
                self._low_order_configuration_key,
                positions.value, photons, science.value, prior,
                images.pixel_scale.to_value(u.mas), images.psfs,
            )
            cache_path = self._cache_dir / f"low-order-{key}.npz"
            arrays = _read_cache(cache_path)
            if arrays is not None:
                solution = _LowOrderSolution.restore(arrays, self._controller)
                return _CachedAsterism(
                    control=solution.control,
                    noiseless=solution.noiseless,
                    command_noise=solution.command_noise,
                    blur_model=self._blur_model(solution.sensors),
                )

        ngs = self._measure_ngs(images, positions, photons, prior, debug)
        state = self._at_zenith(zenith)
        return _AsterismInputs(
            reconstruction_covariances=self._reconstructor_covariances(
                state, positions.value, ngs.prior
            ),
            sensing_gains=ngs.gains * u.one,
            sensing_variances=ngs.variances * u.mas**2,
            coma_responses=ngs.responses,
            controller=self._controller,
            covariance_blocks=partial(
                state.filtered_covariances, positions.value, science.value,
                error_breakdown=error_breakdown,
            ),
            blur_model=self._blur_model(ngs.states),
            diagnostics=partial(self._build_diagnostics, ngs) if debug else None,
            save_solution=(
                partial(self._save_solution, cache_path, ngs.states)
                if cache_path is not None else None
            ),
        )

    def _blur_model(self, sensors: tuple[NgsSensingModel.Measurement, ...]) -> LoBlurModel:
        if self.configuration.noise_model == "gaussian":
            return GaussianBlurModel(dtype=self.dtype)
        sample_noise = partial(_sample_centroid_noise, sensors, self._sensing)
        frames = _noise_frames(len(sensors))
        if self.configuration.noise_model == "fourier":
            tables = tuple(
                CentroidErrorFourierTable.from_samples(
                    history * u.mas, fft_side=2048, frequency_band=0.025 / u.mas
                )
                for history in sample_noise(frames)
            )
            return FourierCentroidErrorBlurModel(tables=tables, dtype=self.dtype)
        return SampledCentroidErrorBlurModel(dtype=self.dtype, sample_noise=sample_noise, frames=frames)

    @staticmethod
    def _save_solution(path, sensors, control, residual):
        _LowOrderSolution(residual.noiseless, residual.command_noise, control, sensors).save(path)

    def _build_diagnostics(self, ngs, control, terms, residual):
        def q(values, unit):
            return u.Quantity(values, unit, dtype=np.float64)

        return AnalyticalDiagnostics(
            optical=_HoOpticalDiagnostics(
                centroid_scale=q(self._sensing.centroid_scale, u.mas / u.pix),
                reconstructor_noise_variance_multiplier=ngs.prior_multiplier,
            ),
            ngs=_HoNgsDiagnostics(
                psfs=ngs.images.psfs,
                pixel_scale=q(ngs.pixels, u.mas),
                photons_per_frame=q(ngs.photons, u.photon),
                sensing_gains=q(ngs.gains, u.one),
                wfs_noise_variances=q(ngs.variances, u.mas**2),
                coma_response_coefficients=q(ngs.responses, u.mas / u.nm),
                reconstructor_noise_covariance=q(ngs.prior, u.mas**2),
                fwhm=q(ngs.widths, u.mas),
                ee=q(ngs.energies, u.one),
            ),
            control=_HoControlDiagnostics(
                reconstructor=control.reconstructor.value,
                feedback=control.feedback,
                scalar_feedback=control.scalar_feedback,
                gain=float(self.configuration.low_order_loop.gain.value),
                actuation_gain=self.configuration.lo_actuation_gain,
                effective_gain=self._controller.gain,
                frame_rate=self._controller.frame_rate,
                delay=self._controller.delay,
            ),
            covariances=_LowOrderCovariances(
                terms=terms,
                atmospheric_residual=q(residual.atmospheric_residual, u.mas**2),
                ho_correction=q(residual.ho_contribution, u.mas**2),
                noiseless=q(residual.noiseless, u.mas**2),
                noise_command=q(residual.command_noise, u.mas**2),
            ),
        )
