"""HO PSF-Driven prediction from physical configuration and supplied NGS spots.

The constructor prepares fixed pupil/optical state. Request preparation can
retain the projected atmosphere and common-HO response at repeated angles.
Prediction measures the supplied spots, solves the asterism's LO loop, and
assembles the residual covariance.
MASTSEL and fitted E2E products are not used on this path.
"""

from __future__ import annotations

from collections.abc import Sequence
from copy import copy
from dataclasses import dataclass, fields, replace
from pathlib import Path
from types import MappingProxyType
from typing import TYPE_CHECKING

import h5py
import numpy as np
from ao_core.models.atmosphere import project_atmosphere
from ao_core.models.control import FixedGainIntegrator, TipTiltControl
from ao_core.models.reconstruction import solve_lo_reconstructor
from ao_core.models.residual import assemble_tilt_residual_covariances
from ao_core.photometry import WFSPhotometryConfig, magnitudes_to_photons_per_frame
from astropy import units as u
from numpy.typing import DTypeLike

from .._base_model import BaseModel
from .._lo_model import (
    _check_prediction_covariances,
    _LowOrderCovariances,
)
from .._units import _angle, _quantity
from .._validation import validate_psf_dtype
from ..config import HybridConfiguration, _load_ho_model_configuration
from ..contracts import (
    DiagnosticsLevel,
    HybridRequest,
    LowOrderDistribution,
    LowOrderModel,
    PsfPrediction,
    PsfProvider,
)
from ..interpolation import load_psf_interpolator
from ..psf_library import PsfLibrary
from ._disk_cache import _cache_key, _read_cache, _write_cache
from ._preparation_cache import _PreparationCache
from .covariance import (
    _AtmosphericCovariances,
    _ComaLayer,
    _prepare_coma_fourier_response,
    _tilt_pupil_response,
)
from .noise import _sample_noise_displacements
from .optics import _prepare_optical_calibration, _prepare_pupil_modes
from .prediction import (
    HoPsfDrivenDiagnostics,
    HoPsfDrivenPrediction,
    NumericalLowOrderDistribution,
    _HoControlDiagnostics,
    _HoNgsDiagnostics,
    _HoOpticalDiagnostics,
)
from .sensing import (
    _calculate_noise_prior,
    _SensingCalculator,
    _SensorState,
    _spot_metrics,
)

if TYPE_CHECKING:
    from ao_core.models.config import AtmosphereConfig


_ZENITH_CACHE_CAPACITY = 4


@dataclass(frozen=True)
class _MeasuredNgs:
    """One asterism's images, detector statistics and independent design prior."""

    images: PsfPrediction
    pixels: np.ndarray
    photons: np.ndarray
    states: tuple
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
    sensors: tuple[_SensorState, ...]

    def save(self, path):
        sensor_arrays = {
            field.name: np.stack([getattr(sensor, field.name) for sensor in self.sensors])
            for field in fields(_SensorState)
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
        sensors = tuple(
            _SensorState(*values)
            for values in zip(*(arrays[field.name] for field in fields(_SensorState)), strict=True)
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
    fitting = configuration.fitting
    loop = configuration.high_order_loop
    return _cache_key(
        *(getattr(atmosphere, field.name) for field in fields(atmosphere)),
        configuration.telescope.diameter,
        configuration.pupil.amplitude,
        configuration.pupil.pitch,
        lgs.directions,
        lgs.height,
        None if lenslets is None else lenslets.grid_offsets,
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
        raise ValueError(f"HO PSF-Driven requires {name}: {', '.join(fields)}")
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
        raise ValueError("HO PSF-Driven requires positive layer wind speeds")
    sources = _require(
        configuration.high_order_sources, "LGS sources", "directions", "height"
    )
    if not len(sources.directions) or sources.height.value <= 0:
        raise ValueError(
            "HO PSF-Driven requires LGS directions and a positive beacon height"
        )
    _require(configuration.low_order_sources, "NGS sources", "wavelengths")
    wavelengths = configuration.low_order_sources.wavelengths
    if wavelengths.size != 1 or wavelengths.value[0] <= 0:
        raise ValueError("HO PSF-Driven requires one positive NGS sensing wavelength")
    fitting = _require(configuration.fitting, "fitting field", "directions")
    if not len(fitting.directions):
        raise ValueError("HO PSF-Driven requires nonempty fitting directions")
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
            "HO PSF-Driven requires positive read noise; SigmaRON=0 is unsupported"
        )
    if detector.threshold.value < 0:
        raise ValueError("HO PSF-Driven requires a nonnegative detector threshold")
    if not np.all(detector.lenslet_counts.value == 1):
        raise ValueError("HO PSF-Driven requires one full-aperture centroid per NGS")
    if configuration.pupil is None:
        raise ValueError("HO PSF-Driven requires the configured sampled pupil")
    if configuration.ngs_psf_file is None:
        raise ValueError("HO PSF-Driven requires NGSHOPSFPath")
    if configuration.ngs_magnitude_zeropoint is None:
        raise ValueError("HO PSF-Driven requires a magnitude zeropoint")
    if configuration.noise_model not in ("gaussian", "numerical"):
        raise ValueError("noise_model must be gaussian or numerical")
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
class HoPsfDrivenModel(BaseModel):
    """Prepared calculated low-order model using NGS high-order PSF images.

    Args:
        configuration: Hybrid extension of AO Core physical configuration.
            It supplies a centred binary pupil, nominal zenith atmosphere,
            LGS/fitting geometry, separate HO/LO loop timing, LO detector,
            NGS sensing wavelength and photometry, and NGSHOPSFPath. Standalone
            observation, science PSF and output fields may be absent. Paths
            identify HDF5 PSF libraries or trusted PSF interpolation files. The default noise mode
            is Gaussian. This version requires square NGS/science images,
            positive read noise and a full-aperture centroid for each NGS.
        science_psfs: Optional science HO image source for simulation.
        dtype: Optional float32/float64 output precision override. None uses
            configuration precision. The physical calculation remains float64.
        cache_dir: Optional directory for prepared zenith and solved low-order state.

    Attributes:
        configuration: Physical settings and resolved model options.
        dtype: Selected prediction/output precision.

    Fixed pupil/optical state is prepared once. Request preparation can
    retain common-HO state and centroid quadrature for repeated inputs.
    Physical calculations and reusable state retain float64/complex128.
    Completed displacement covariances convert to output precision; debug
    diagnostics retain the physical calculation precision.
    Construction loads the NGS PSF source but runs no calibration or native
    simulation. Invalid inputs fail explicitly; no model fallback is used.
    """

    kind = LowOrderModel.HO_PSF_DRIVEN

    configuration: HybridConfiguration

    def __init__(
        self, configuration: HybridConfiguration, *, dtype: DTypeLike | None = None,
        science_psfs: PsfProvider | None = None,
        cache_dir: str | Path | None = None,
    ):
        if not isinstance(configuration, HybridConfiguration):
            raise TypeError("configuration must be a HybridConfiguration")
        _validate_configuration(configuration)
        super().__init__(science_psfs=science_psfs, dtype=configuration.dtype if dtype is None else dtype)
        object.__setattr__(self, "configuration", configuration)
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
        pupil = _prepare_pupil_modes(
            configuration.pupil, configuration.telescope.diameter, phase_wavelength
        )
        optical = _prepare_optical_calibration(
            pupil,
            configuration.low_order_sources.wavelengths[0],
            configuration.low_order_detector.pixel_scale,
            int(configuration.low_order_detector.field_of_view.value),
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
        object.__setattr__(self, "_optical", optical)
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
            _SensingCalculator(
                optical,
                configuration.low_order_detector,
                configuration.one_ngs_displacements,
                configuration.multi_ngs_displacements,
            ),
        )
        object.__setattr__(self, "_tilt_response", _tilt_pupil_response(pupil))
        object.__setattr__(
            self, "_coma_fourier", _prepare_coma_fourier_response(pupil, configuration)
        )
        object.__setattr__(
            self, "_zenith_states", _PreparationCache[_AtmosphericCovariances](_ZENITH_CACHE_CAPACITY)
        )
        object.__setattr__(
            self,
            "_input_files",
            MappingProxyType({"ngs_psfs": str(configuration.ngs_psf_file)}),
        )

    @classmethod
    def from_configuration(
        cls, configuration: HybridConfiguration, *, dtype: DTypeLike,
        cache_dir: str | Path | None = None,
    ) -> HoPsfDrivenModel:
        """Prepare the optical model and bind the optional science PSF library."""
        return cls(
            configuration,
            dtype=dtype,
            science_psfs=cls._configured_science_psfs(configuration, dtype),
            cache_dir=cache_dir,
        )

    @property
    def fixed_ngs_magnitude_zeropoint(self) -> u.Quantity:
        """Return a copy of the configured pre-aperture flux used for NGS photon counts."""
        return self._photometry.zeropoint.copy()

    @property
    def ngs_collecting_area(self) -> u.Quantity:
        """Return a copy of the sampled pupil area used for NGS photon counts."""
        return self._photometry.collecting_area.copy()

    def prepare(self, *, dtype: DTypeLike) -> HoPsfDrivenModel:
        """Return prepared state at the requested precision, preserving this model.

        Reuse this instance when precision agrees. Otherwise share the loaded
        physical state and inputs without reopening files; only completed
        outputs change precision. Physical calculations remain float64.
        """
        dtype = validate_psf_dtype(dtype)
        if dtype == self.dtype:
            return self
        prepared = copy(self)
        object.__setattr__(prepared, "dtype", dtype)
        return prepared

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
        """Build requests in observation order and prepare reusable physical state.

        Zenith angles and incident photon counts qualify for retention when
        repeated in these requests or seen recently during preparation.
        Prediction uses retained calculations and evaluates misses on demand.
        """
        requests = super().prepare_requests(
            science_positions=science_positions,
            ngs_positions=ngs_positions,
            ngs_magnitude=ngs_magnitude,
            wavelength=wavelength,
            zenith_angle=zenith_angle,
            atmosphere=atmosphere,
            ngs_photons_per_frame=ngs_photons_per_frame,
        )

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
        self._sensing.prepare_centroid_tables(photons)

        return requests

    def _at_zenith(self, zenith_angle: u.Quantity) -> _AtmosphericCovariances:
        """Use prepared zenith state or calculate it for this prediction."""
        key = float(zenith_angle.to_value(u.deg))
        state = self._zenith_states.get(key)
        return self._build_zenith_state(key) if state is None else state

    def _zenith_key(self, degrees):
        return _cache_key(self._zenith_configuration_key, degrees)

    def _build_zenith_state(self, degrees: float) -> _AtmosphericCovariances:
        nominal = self.configuration.atmosphere
        cache_path = None
        layers = None
        if self._cache_dir is not None:
            cache_path = self._cache_dir / f"zenith-{self._zenith_key(degrees)}.npz"
            arrays = _read_cache(cache_path)
            if arrays is not None:
                atmosphere = replace(
                    nominal,
                    fried_parameter=arrays["fried_parameter"] * u.m,
                    layer_heights=arrays["layer_heights"] * u.m,
                )
                layers = tuple(
                    _ComaLayer(float(height), frequency, weight, correction)
                    for height, (frequency, _), weight, correction in zip(
                        arrays["layer_heights"], self._coma_fourier.wind_response,
                        arrays["weights"], arrays["corrections"], strict=True,
                    )
                )
        if layers is None:
            atmosphere, airmass = project_atmosphere(nominal, degrees * u.deg)
        else:
            airmass = None
        state = _AtmosphericCovariances(
            self._pupil,
            atmosphere,
            self.configuration,
            airmass,
            self._controller,
            self._tilt_response,
            self._coma_fourier,
            prepared_layers=layers,
        )
        if cache_path is not None and layers is None:
            _write_cache(
                cache_path,
                fried_parameter=atmosphere.fried_parameter.to_value(u.m),
                layer_heights=atmosphere.layer_heights.to_value(u.m),
                weights=np.stack([layer.weight for layer in state.coma.layers]),
                corrections=np.stack([layer.correction for layer in state.coma.layers]),
            )
        return state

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
                "HO PSF-Driven requires one square NGS PSF of at least three pixels per axis per star"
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
        states = self._sensing.measure(cube, pixels, photons)
        widths = energies = None
        if debug or (prior is None and len(positions) > 1):
            widths, energies = _spot_metrics(cube, pixels)
        prior_multiplier = 1.0
        if prior is None:
            prior_multiplier = (
                self.configuration.reconstructor_noise_variance_multiplier
            )
            prior = (
                np.zeros((2, 2))
                if len(positions) == 1
                else _calculate_noise_prior(
                    photons,
                    widths,
                    energies,
                    self._optical,
                    self.configuration.low_order_detector,
                )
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

    def _solve_control(self, state, positions, ngs):
        if len(positions) == 1:
            return TipTiltControl(
                reconstructor=np.eye(2, dtype=np.float64) * u.one,
                sensing_gains=ngs.gains * u.one,
                controller=self._controller,
            )
        design = state.joint_tilt(np.vstack([[0.0, 0.0], positions]), [])
        reconstructor = solve_lo_reconstructor(
            design[2:, 2:] * u.mas**2,
            design[:2, 2:] * u.mas**2,
            ngs.prior * u.mas**2,
            dtype=np.float64,
        )
        return TipTiltControl(
            reconstructor=reconstructor,
            sensing_gains=ngs.gains * u.one,
            controller=self._controller,
        )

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
    ) -> HoPsfDrivenPrediction:
        """Calculate the LO displacement distribution for one physical asterism.

        Args:
            ngs_positions: Cartesian angular coordinates, shape (NGS,2).
            ngs_magnitude: One magnitude per NGS in the configured convention.
            ngs_photons_per_frame: One positive incident photon count per NGS.
                Supply either counts or magnitudes.
            science_positions: Cartesian angular query coordinates, (science,2).
            zenith_angle: Scalar observing angle in [0,90) degrees. The configured
                atmosphere is nominal zenith input and is projected once.
            diagnostics_level: Debug retains inputs and covariance composition;
                none/validation return the distribution without debug state.
            reconstructor_noise_covariance: Optional explicit angular-squared
                symmetric positive-semidefinite (2N,2N) design prior, with
                interleaved x/y axes for each NGS. Symmetry uses absolute
                tolerance 1e-10 mas squared and eigenvalues below -1e-10 mas
                squared are rejected. Overrides the Gaussian spot prescription;
                it does not replace the measured WFS-noise variance.

        Returns:
            A physical displacement distribution, with optional debug groups.

        Raises:
            TypeError: If required inputs lack physical quantities.
            ValueError: If geometry, PSF support, physical inputs or feedback
                stability/covariance checks fail. There is no extrapolation.
        """
        positions = _quantity(
            ngs_positions, u.arcsec, "ngs_positions", 2, dtype=np.float64
        )
        science = _quantity(
            science_positions, u.arcsec, "science_positions", 2, dtype=np.float64
        )
        photons = self._resolve_photons_per_frame(ngs_magnitude, ngs_photons_per_frame)
        zenith = _angle(zenith_angle, dtype=np.float64)
        level = DiagnosticsLevel(diagnostics_level)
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
        solution, diagnostics = self._low_order_solution(
            images, positions, photons, science, zenith, prior,
            debug=level is DiagnosticsLevel.DEBUG,
        )
        if self.configuration.noise_model == "gaussian":
            distribution = LowOrderDistribution(
                weights=np.ones(1, dtype=self.dtype),
                covariances=(solution.noiseless + solution.command_noise)[:, None],
                dtype=self.dtype,
            )
        else:
            displacements = _sample_noise_displacements(
                solution.sensors,
                solution.control,
                self._optical,
                self.configuration.low_order_detector,
            )
            distribution = NumericalLowOrderDistribution(
                noiseless_covariance=solution.noiseless,
                noise_displacements=displacements * u.mas,
                noise_covariance=solution.command_noise,
                dtype=self.dtype,
            )
        return HoPsfDrivenPrediction(
            displacement_distribution=distribution, diagnostics=diagnostics
        )

    def _low_order_solution(self, images, positions, photons, science, zenith, prior, *, debug):
        cache_path = None
        if self._cache_dir is not None and not debug:
            key = _cache_key(
                self._zenith_key(float(zenith.to_value(u.deg))),
                self._low_order_configuration_key,
                positions.value, photons, science.value, prior,
                images.pixel_scale.to_value(u.mas), images.psfs,
            )
            cache_path = self._cache_dir / f"low-order-{key}.npz"
            arrays = _read_cache(cache_path)
            if arrays is not None:
                return _LowOrderSolution.restore(arrays, self._controller), None
        solution, diagnostics = self._solve_low_order(
            images, positions, photons, science, zenith, prior, debug=debug
        )
        if cache_path is not None:
            solution.save(cache_path)
        return solution, diagnostics

    def _solve_low_order(self, images, positions, photons, science, zenith, prior, *, debug):
        ngs = self._measure_ngs(images, positions, photons, prior, debug)
        state = self._at_zenith(zenith)
        control = self._solve_control(state, positions.value, ngs)
        terms = state.command_covariances(
            positions.value, science.value, control, ngs.responses
        )
        residual = assemble_tilt_residual_covariances(
            terms,
            command_noise=control.command_noise_covariance(ngs.variances * u.mas**2),
        )
        _check_prediction_covariances(terms, residual)
        noiseless = residual.noiseless
        if np.linalg.eigvalsh(noiseless.value).min() <= 0:
            raise ValueError("Nonpositive noiseless covariance")
        solution = _LowOrderSolution(noiseless, residual.command_noise, control, ngs.states)
        diagnostics = self._build_diagnostics(ngs, control, terms, residual) if debug else None
        return solution, diagnostics

    def _build_diagnostics(self, ngs, control, terms, residual):
        def q(values, unit):
            return u.Quantity(values, unit, dtype=np.float64)

        return HoPsfDrivenDiagnostics(
            optical=_HoOpticalDiagnostics(
                centroid_scale=q(self._optical.centroid_scale, u.mas / u.pix),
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


def load_ho_psf_driven_model(
    path: str | Path,
    *,
    dtype: DTypeLike | None = None,
    science_psfs: PsfProvider | None = None,
) -> HoPsfDrivenModel:
    """Load and prepare HO PSF-Driven state independently of an observation.

    Read the shared AO system sections and [hybrid] model settings. Resolve
    relative paths against the INI directory, load the sampled pupil and NGS
    image interpolator, and prepare fixed optical state once. Atmosphere/HO
    state is prepared on first prediction at each zenith angle and reused.
    No native simulation, calibration or prediction is performed by loading.

    Args:
        science_psfs: Optional science image provider to bind for simulation.
        path: INI with the physical system, NGSHOPSFPath and
            [sources_LO] MagnitudeZeropoint.
            Observation coordinates, magnitudes, science wavelength, science
            PSF file and output destination are not required or loaded.
        dtype: Output precision, float32 by default or float64. Physical
            calculation and cached state use float64 and complex128.

    Returns:
        A reusable model, ready for predict() or simulate() with supplied
        observation inputs. Its configuration has no standalone request,
        science PSF path or output path.

    Raises:
        FileNotFoundError: If the INI, pupil or NGS interpolation file is missing.
        ValueError: If model selection, settings or physical inputs are invalid.
    """
    configuration = _load_ho_model_configuration(path, dtype=dtype)
    return HoPsfDrivenModel(configuration, science_psfs=science_psfs)
