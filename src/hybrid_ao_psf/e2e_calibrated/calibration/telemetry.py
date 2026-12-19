"""Calibrate from files in the Hybrid HDF5 telemetry schema."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from dataclasses import dataclass, replace
from itertools import combinations, product
from math import pi
from pathlib import Path

import h5py
import numpy as np
from ao_core.io.ini import read_ini, read_ini_scalar
from ao_core.models.config import LoopConfig, SourceConfig, TelescopeConfig
from ao_core.models.control import FixedGainIntegrator
from astropy import units as u
from numpy.typing import ArrayLike, DTypeLike

from ..._units import _angle, _quantity
from ...fitted.coma import GriddedComaResponse
from ...fitted.contracts import CalibrationPhotometry, _count
from .coma import (
    ComaCalibrationMeasurements,
    ComaCalibrationResult,
    _reduce_coma_measurements,
)
from .config import (
    _SENSING_ASTERISM_COUNT_KEYS,
    E2ECalibrationConfiguration,
    SensingCalibrationSettings,
    _read_e2e_calibration_configuration,
)
from .contracts import (
    ComaResponseMeasurements,
    ComaWavefronts,
    ComaWfsMeasurements,
    ComaWfsSampling,
    CovarianceTelemetry,
    ReconstructorNoiseInputs,
    SensingWfsMeasurements,
    SensingWfsSampling,
)
from .covariance import (
    CovarianceCalibrationMeasurements,
    CovarianceCalibrationResult,
    measure_covariance_calibration,
)
from .reconstructor import (
    ReconstructorCalibrationMeasurements,
)
from .sensing_measurements import SensingCalibrationMeasurements
from .sensing_noise import SensingNoiseRequest
from .sensing_response import (
    SensingResponseResult,
    build_sensing_response,
)
from .workflow import _CalibrationWorkflow

_REDUCED_COMA_SCHEMA = "hybrid-ao-psf-coma-telemetry-reduced/1"
_SIGNED_AXES = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])


@dataclass(frozen=True, kw_only=True, eq=False)
class ZenithTelemetry:
    """The three HDF5 telemetry files captured at one zenith angle.

    Attributes:
        zenith_angle: Scalar observing angle from the zenith.
        covariance_path: Tilt and residual-coma histories in the covariance schema.
        coma_path: Full on-axis or reduced field-resolved coma telemetry.
        sensing_path: Fixed-spot WFS draws and spot metrics in the sensing schema.
    """

    zenith_angle: u.Quantity
    covariance_path: Path
    coma_path: Path
    sensing_path: Path

    def __post_init__(self):
        object.__setattr__(
            self, "zenith_angle", _angle(self.zenith_angle, dtype=np.float64)
        )
        for name in ("covariance_path", "coma_path", "sensing_path"):
            object.__setattr__(
                self, name, Path(getattr(self, name)).expanduser().resolve()
            )


class TelemetryCalibration(_CalibrationWorkflow):
    """Read saved HDF5 telemetry and build the four calibration models.

    Read and measure methods return the same reusable records as live calibration.
    Build methods return fitted products and diagnostics. Save each result
    explicitly to the configured destination. Paths identify files in the
    documented HDF5 telemetry schema and are opened by the relevant read step.

    Args:
        configuration: Common calibration controls and model destinations.
        reconstructor_path: HDF5 centroid-noise grid and validation cases.
        planes: Telemetry files with distinct zenith angles, in processing order.
        controller: Fixed integrator used for filtering and noise simulation.
        photometry: Incident photons per WFS frame at magnitude zero.
        sensing_wavelength: WFS wavelength as a physical length.
        field_radius: Angular radius of the sensing model's calibrated field.
        obscuration_ratio: Central obscuration diameter divided by pupil diameter.
        pupil_mask_path: Optional HDF5 file containing the shared boolean `pupil`
            dataset on the coma wavefront grid. Read only during coma measurement.
        asterism_counts: Numbers of one-, two-, and three-NGS asterisms per
            zenith angle. Required for sensing-noise simulation.
    """

    def __init__(
        self,
        configuration: E2ECalibrationConfiguration,
        *,
        reconstructor_path: str | Path,
        planes: Iterable[ZenithTelemetry],
        controller: FixedGainIntegrator,
        photometry: CalibrationPhotometry,
        sensing_wavelength: u.Quantity,
        field_radius: u.Quantity,
        obscuration_ratio: float,
        pupil_mask_path: str | Path | None = None,
        asterism_counts: tuple[int, int, int] | None = None,
    ):
        super().__init__(configuration)
        dtype = configuration.dtype
        self._reconstructor_path = Path(reconstructor_path).expanduser().resolve()
        self._planes = {}
        for plane in planes:
            if not isinstance(plane, ZenithTelemetry):
                raise TypeError("planes must contain ZenithTelemetry records")
            angle = float(_angle(plane.zenith_angle, dtype=dtype).value)
            if angle in self._planes:
                raise ValueError("Telemetry zenith angles must be distinct.")
            self._planes[angle] = plane

        for family in ("covariance", "coma", "sensing"):
            paths = {
                getattr(plane, f"{family}_path") for plane in self._planes.values()
            }
            if len(paths) != len(self._planes):
                raise ValueError(
                    f"Each zenith angle needs a different {family} telemetry file."
                )

        if not isinstance(controller, FixedGainIntegrator):
            raise TypeError("controller must be a FixedGainIntegrator")
        if not isinstance(photometry, CalibrationPhotometry):
            raise TypeError("photometry must be CalibrationPhotometry")
        self._controller = controller
        self._photometry = photometry
        self._sensing_wavelength = _quantity(
            sensing_wavelength, u.m, "sensing_wavelength", 0, dtype=dtype
        )
        self._field_radius = _quantity(
            field_radius, u.arcsec, "field_radius", 0, dtype=dtype
        )
        if self._sensing_wavelength.value <= 0 or self._field_radius.value <= 0:
            raise ValueError("Sensing wavelength and field radius must be positive.")
        if not 0 <= obscuration_ratio < 1:
            raise ValueError("Obscuration ratio must be in [0, 1).")
        self._obscuration_ratio = obscuration_ratio
        self._pupil_mask_path = (
            None
            if pupil_mask_path is None
            else Path(pupil_mask_path).expanduser().resolve()
        )
        self._asterism_counts = None
        if asterism_counts is not None:
            if len(asterism_counts) != 3:
                raise ValueError(
                    "Supply counts for one-, two-, and three-NGS asterisms."
                )
            for count in asterism_counts:
                _count(count, "asterism count", 0)
            one_ngs, two_ngs, three_ngs = asterism_counts
            if one_ngs == 0 or two_ngs + three_ngs == 0:
                raise ValueError(
                    "The blur fit requires single- and multi-NGS asterisms."
                )
            self._asterism_counts = (one_ngs, two_ngs, three_ngs)

    def read_reconstructor_measurements(self) -> ReconstructorCalibrationMeasurements:
        """Read the ordered grid and check cases, including their measured covariances."""
        with h5py.File(self._reconstructor_path, "r") as telemetry:
            grid = telemetry["grid"]
            checks = telemetry["checks"]
            if "signal" in grid:
                if "flux" in grid or "ee" in grid:
                    raise ValueError(
                        "Use either a signal axis or separate flux and EE axes."
                    )
                signal_axis, ee_axis = grid["signal"][:], None
            else:
                signal_axis, ee_axis = grid["flux"][:], grid["ee"][:]
            fwhm_axis = grid["fwhm"][:]

            check_flux = checks["flux"][:]
            check_ee = checks["ee"][:]
            check_fwhm = checks["fwhm"][:]
            grid_dtypes = [signal_axis.dtype, fwhm_axis.dtype]
            if ee_axis is not None:
                grid_dtypes.append(ee_axis.dtype)
            grid_precision = (
                np.float32
                if any(
                    dtype.kind == "f" and dtype.itemsize <= 4 for dtype in grid_dtypes
                )
                else np.float64
            )
            grid_covariance = grid["covariance"][:]
            check_covariance = checks["covariance"][:]
            dtype = np.result_type(
                np.float32,
                *grid_dtypes,
                check_flux.dtype,
                check_ee.dtype,
                check_fwhm.dtype,
                grid_covariance.dtype,
                check_covariance.dtype,
            )

            # Flatten the grid in the order used by Hybrid's measurement records.
            if ee_axis is None:
                flux, fwhm = np.meshgrid(signal_axis, fwhm_axis, indexing="ij")
                ee = np.ones_like(flux)
            else:
                flux, ee, fwhm = np.meshgrid(
                    signal_axis, ee_axis, fwhm_axis, indexing="ij"
                )
            if grid_covariance.shape != (*flux.shape, 2, 2):
                raise ValueError(
                    "Reconstructor grid covariance does not match its axes."
                )
            inputs = ReconstructorNoiseInputs(
                photons_per_frame=np.r_[flux.ravel(), check_flux] * u.photon,
                ee=np.r_[ee.ravel(), check_ee] * u.one,
                fwhm=np.r_[fwhm.ravel(), check_fwhm] * u.mas,
                dtype=dtype,
            )
            covariance = (
                np.concatenate((grid_covariance.reshape(-1, 2, 2), check_covariance))
                * u.mas**2
            )

        return ReconstructorCalibrationMeasurements(
            photons_per_frame=signal_axis * u.photon,
            fwhm=fwhm_axis * u.mas,
            ee=None if ee_axis is None else ee_axis * u.one,
            inputs=inputs,
            covariance=covariance,
            seed=None,
            grid_precision=grid_precision,
            dtype=dtype,
        )

    def fit_covariance(
        self,
        *,
        checkpoints: str | Path,
        field: ArrayLike | None = None,
        separation: ArrayLike | None = None,
        feedback: ArrayLike | None = None,
        discard: int | None = None,
    ) -> CovarianceCalibrationResult:
        """Fit jointly positive semidefinite blocks from saved telemetry.

        Read the configured covariance telemetry one realization at a time.
        The pooled tilt variances at zero separation remain fixed. Each
        zenith plane resumes its latest matching checkpoint when present.
        The solver controls and omitted fit arguments come from the loaded
        covariance configuration.

        Args:
            field: Uniform Cartesian field knots in arcseconds for both axes.
            separation: Signed Cartesian separation knots in arcseconds, including
                each field-knot difference and zero.
            feedback: Dimensionless feedback knots in optical tilt units.
            discard: Initial saved frames omitted after resetting the filter.
            checkpoints: Directory for the per-zenith resumable solver state.

        Returns:
            A float64 covariance model on the common grid and fit diagnostics.
        """
        from .covariance_joint_fit import fit_covariance_planes

        settings = self.configuration.covariance
        field = settings.field_arcsec if field is None else field
        separation = settings.separation_arcsec if separation is None else separation
        discard = settings.discard_frames if discard is None else discard
        if field is None or separation is None or discard is None:
            raise ValueError(
                "Supply field, separation and discard or configure "
                "FieldArcsec, SeparationArcsec and DiscardFrames in [covariance]."
            )

        return fit_covariance_planes(
            {angle: plane.covariance_path for angle, plane in self._planes.items()},
            replace(self._controller, dtype=np.float64),
            atmosphere=self.configuration.atmosphere,
            field=field,
            separation=separation,
            feedback=settings.feedback if feedback is None else feedback,
            discard=discard,
            checkpoints=checkpoints,
            solver=settings,
            field_pairs=self.configuration.covariance_field_pairs,
        )

    def measure_covariance(self) -> Iterator[CovarianceCalibrationMeasurements]:
        """Yield filtered covariance measurements for the configured zenith angles.

        Apply the fixed controller, configured feedback grid and settling checks
        to the aligned tilt and coma histories. Preserve realization boundaries
        and pool one mean over the retained frames.
        """
        for telemetry in self.read_covariance_telemetry():
            yield measure_covariance_calibration(
                telemetry,
                self._controller,
                settings=self.configuration.covariance,
                dtype=self.configuration.dtype,
            )

    def coma_positions(self) -> np.ndarray:
        """Return the common Cartesian field positions in arcseconds for coma fitting."""
        positions = None
        for plane in self._planes.values():
            with h5py.File(plane.coma_path, "r") as telemetry:
                current = _coma_positions(telemetry)
            if positions is not None and not np.array_equal(positions, current):
                raise ValueError("Coma telemetry field positions must match across zeniths.")
            positions = current
        if positions is None:
            raise ValueError("No coma telemetry planes supplied.")
        return positions

    def measure_coma(
        self, *, position: tuple[float, float] = (0.0, 0.0)
    ) -> Iterator[ComaCalibrationMeasurements]:
        """Read a Cartesian field position in arcseconds at every configured zenith.

        Full telemetry supplies on-axis wavefronts and WFS draws. Reduced
        telemetry supplies the paired OPD coefficients and detector-batch means
        for the requested position. Both yield the same regression inputs.
        """
        dtype = self.configuration.dtype
        pupil = None
        for plane in self._planes.values():
            with h5py.File(plane.coma_path, "r") as telemetry:
                if _is_reduced_coma(telemetry):
                    reduced = self._read_reduced_coma(telemetry, plane, position)
                else:
                    reduced = None
                    if position != (0.0, 0.0):
                        raise ValueError("Full coma telemetry supplies the on-axis position.")
                    if self._pupil_mask_path is not None and pupil is None:
                        with h5py.File(self._pupil_mask_path, "r") as file:
                            pupil = file["pupil"][:]
                    wavefront = telemetry["wavefront"][:]
                    coma = telemetry["coma"][:]
                    magnitudes = telemetry["magnitudes"][:] * u.mag
                    measured = ComaWfsMeasurements(
                        measured=telemetry["tilt"][:] * u.mas,
                        noiseless=telemetry["tilt_noiseless"][:] * u.mas,
                        dtype=dtype,
                    )
            if reduced is not None:
                yield reduced
                continue
            if wavefront.ndim != 3 or wavefront.shape[1] != wavefront.shape[2]:
                raise ValueError("Coma telemetry requires square wavefront arrays.")

            if pupil is None:
                coords = np.linspace(-1, 1, wavefront.shape[-1])
                radius_squared = coords[:, None] ** 2 + coords**2
                sampled_pupil = (radius_squared <= 1) & (
                    radius_squared >= self._obscuration_ratio**2
                )
            else:
                sampled_pupil = pupil
            wavefronts = ComaWavefronts(
                wavefront=wavefront * u.nm,
                coma=coma * u.nm,
                pupil=sampled_pupil,
                dtype=dtype,
            )
            settings = replace(
                self.configuration.coma,
                samples=len(wavefronts.coma),
                noise_draws=measured.measured.shape[2],
            )
            sampling = ComaWfsSampling(
                magnitudes=magnitudes,
                noise_draws=settings.noise_draws,
                seed=settings.noise_seed,
                dtype=dtype,
            )
            yield _reduce_coma_measurements(
                _angle(plane.zenith_angle, dtype=dtype),
                sensing_wavelength=self._sensing_wavelength,
                photometry=self._photometry,
                wavefronts=wavefronts,
                measured=measured,
                sampling=sampling,
                settings=settings,
            )

    def _read_reduced_coma(self, telemetry, plane, position):
        """Restore one paired response from a reduced telemetry plane."""
        positions = _coma_positions(telemetry)
        if telemetry.attrs["zenith_deg"] != plane.zenith_angle.to_value(u.deg):
            raise ValueError(f"Reduced coma telemetry zenith differs from {plane.coma_path}.")
        index = np.flatnonzero(np.all(positions == position, axis=1))
        if len(index) != 1:
            raise ValueError(f"Coma field position {position} is absent in {plane.coma_path}.")
        index = int(index[0])
        noise_draws = telemetry.attrs["noise_draws"]
        if not isinstance(noise_draws, np.integer):
            raise TypeError(f"Invalid reduced coma detector draw count in {plane.coma_path}.")
        phase_numbers = telemetry["phase_numbers"][:]
        magnitudes = telemetry["magnitudes"][:]
        samples = len(phase_numbers)
        shape = (len(positions), samples)
        if (
            not np.array_equal(phase_numbers, np.arange(1, samples + 1))
            or telemetry["coma"].shape != (*shape, 6)
            or telemetry["tilt_batches"].shape != (*shape, len(magnitudes), 4, 2)
            or telemetry["tilt_noiseless"].shape != (*shape, len(magnitudes), 2)
        ):
            raise ValueError(f"Invalid reduced coma measurement axes in {plane.coma_path}.")
        dtype = self.configuration.dtype
        batches = np.asarray(telemetry["tilt_batches"][index], dtype=dtype)
        return ComaCalibrationMeasurements(
            dtype=dtype,
            zenith_angle=plane.zenith_angle,
            sensing_wavelength=self._sensing_wavelength,
            photometry=self._photometry,
            response=ComaResponseMeasurements(
                dtype=dtype,
                coma=telemetry["coma"][index] * u.nm,
                magnitudes=magnitudes * u.mag,
                tilt_mean=batches.mean(axis=2) * u.mas,
                tilt_batches=batches * u.mas,
                tilt_noiseless=telemetry["tilt_noiseless"][index] * u.mas,
            ),
            settings=replace(
                self.configuration.coma,
                samples=samples,
                noise_draws=int(noise_draws),
            ),
        )

    def fit_coma(self, *, magnitude_grid: u.Quantity | None = None) -> ComaCalibrationResult:
        """Fit the coma law at each field knot and combine the fitted responses.

        The field axes must form a complete Cartesian grid across all zeniths.
        On-axis records continue to produce the ordinary field-independent fit.
        """
        positions = self.coma_positions()
        if np.array_equal(positions, [[0.0, 0.0]]):
            return self.build_coma(self.measure_coma(), magnitude_grid=magnitude_grid)
        x, y = (np.unique(axis) for axis in positions.T)
        if len(x) * len(y) != len(positions):
            raise ValueError("Coma field calibration requires a complete Cartesian grid.")
        fits = {}
        for px, py in product(x, y):
            fits[px, py] = self.build_coma(
                self.measure_coma(position=(px, py)), magnitude_grid=magnitude_grid
            )
        first = fits[x[0], y[0]].model
        if not isinstance(first, GriddedComaResponse):
            raise TypeError("Coma field calibration requires three coma orders.")
        arrays = first.arrays
        response = np.stack([
            np.stack([
                fits[px, py].model.arrays["response_mas_per_nm"][:, 0, 0, :, :]
                for py in y
            ], axis=1)
            for px in x
        ], axis=1)
        return ComaCalibrationResult(
            model=GriddedComaResponse.from_samples(
                zenith=arrays["zenith_deg"],
                x=x,
                y=y,
                magnitude=arrays["magnitude"],
                response=response,
                photometry=first.photometry,
                grid_precision=first.grid_precision,
            ),
            diagnostics={
                f"{px:.17g},{py:.17g}": fit.diagnostics for (px, py), fit in fits.items()
            },
        )

    def read_sensing(self) -> Iterator[SensingCalibrationMeasurements]:
        """Yield fixed-spot WFS draws and spot metrics at each measured grid point.

        Infer the two draw counts and the single complete set of signed shifts
        from each file. Preserve draw pairing while ordering shifts +x, -x,
        +y, -y for gain estimation.
        """
        for plane in self._planes.values():
            yield from self._read_sensing_measurements(plane)

    def build_sensing_response(
        self,
        measurements: Iterable[SensingCalibrationMeasurements],
        *,
        retain_noise_samples: bool = True,
    ) -> SensingResponseResult:
        """Fit gain and variance at the configured field radius and precision.

        The measurements supply the common photometry, controller and sampling.
        Retain paired draws when the result will be used for offline noise simulation.
        """
        return build_sensing_response(
            measurements,
            field_radius=self._field_radius,
            dtype=self.configuration.dtype,
            retain_noise_samples=retain_noise_samples,
        )

    def sensing_noise_requests(
        self, response: SensingResponseResult
    ) -> Iterator[SensingNoiseRequest]:
        """Select the configured number of noise simulation cases at each measured zenith.

        Prefer centre and edge stars, close and wide pairs, and spread-out triples,
        with bright, middle and faint magnitudes where measured. Use the EE and
        FWHM captured with the sensing response. Each request has a deterministic
        simulation seed derived from the configured sensing seed.
        """
        if not isinstance(response, SensingResponseResult):
            raise TypeError("response must be a SensingResponseResult")
        if self._asterism_counts is None:
            raise ValueError("Configure asterism counts to select sensing-noise cases.")

        configuration = self.configuration
        next_seed = configuration.sensing.seed
        for zenith_angle in response.model.zenith_angles:
            angle = float(zenith_angle.to_value(u.deg))
            rows = [point[1:] for point in response._noise_samples if point[0] == angle]
            metrics = {
                point[1:]: value
                for point, value in response._spot_metrics.items()
                if point[0] == angle
            }
            if not all(point[:2] in metrics for point in rows):
                raise ValueError(
                    f"Each sensing direction needs spot metrics at ZA {angle:g}."
                )
            for key, positions, magnitudes in _noise_asterisms(
                rows, response.model.field_radius, self._asterism_counts
            ):
                ee, fwhm = np.asarray([metrics[tuple(xy)] for xy in positions.value]).T
                yield SensingNoiseRequest(
                    key=key,
                    population="telemetry",
                    zenith_angle=zenith_angle,
                    positions=positions,
                    magnitudes=magnitudes,
                    ee=ee * u.one,
                    fwhm=fwhm * u.mas,
                    seed=next_seed,
                    dtype=configuration.dtype,
                )
                next_seed += 1

    def read_covariance_telemetry(self) -> Iterator[CovarianceTelemetry]:
        """Read one aligned, uncentred tilt and coma history per configured zenith."""
        for plane in self._planes.values():
            with h5py.File(plane.covariance_path, "r") as telemetry:
                histories = CovarianceTelemetry(
                    zenith_angle=plane.zenith_angle,
                    frame_rate=self._controller.frame_rate,
                    positions=telemetry["positions"][:] * u.arcsec,
                    tilt=telemetry["tilt"][:] * u.mas,
                    coma=telemetry["coma"][:] * u.nm,
                    dtype=self.configuration.dtype,
                )
            yield histories

    def _sensing_simulation_settings(
        self, response: SensingResponseResult
    ) -> SensingCalibrationSettings:
        """Use captured draw counts and displacement with the configured simulation lengths."""
        if not isinstance(response, SensingResponseResult):
            raise TypeError("response must be a SensingResponseResult")
        return replace(
            self.configuration.sensing,
            zero_draws=response._sampling.zero_draws,
            gain_draws=response._sampling.gain_draws,
            block_draws=response._sampling.block_draws,
            displacement=response._displacement,
        )

    def _read_sensing_measurements(self, plane: ZenithTelemetry):
        """Yield one calibration measurement per position and magnitude in the file.

        Retain raw paired draws. Order the signed rows by increasing amplitude
        and then +x, −x, +y, −y.
        """
        settings = self.configuration.sensing
        dtype = self.configuration.dtype
        with h5py.File(plane.sensing_path, "r") as telemetry:
            positions = telemetry["positions"][:] * u.arcsec
            magnitudes = telemetry["magnitudes"][:] * u.mag
            ee = telemetry["ee"][:]
            fwhm = telemetry["fwhm"][:]
            if ee.shape != (len(positions),) or fwhm.shape != (len(positions),):
                raise ValueError(
                    "Sensing telemetry needs one EE and FWHM per direction."
                )

            shifts = telemetry["shifts"][:]
            unshifted = telemetry["tilt_unshifted"]
            shifted = telemetry["tilt_shifted"]
            grid_shape = (len(positions), len(magnitudes))
            displacement, shift_rows = _sensing_displacements(shifts)
            if (
                unshifted.ndim != 4
                or shifted.ndim != 5
                or unshifted.shape[:2] != grid_shape
                or shifted.shape[:2] != grid_shape
                or shifted.shape[2] != len(shifts)
                or unshifted.shape[-1] != 2
                or shifted.shape[-1] != 2
            ):
                raise ValueError(
                    "Sensing tilt arrays do not match the field and shift grids."
                )

            sampling = SensingWfsSampling(
                zero_draws=unshifted.shape[2],
                gain_draws=shifted.shape[3],
                block_draws=settings.block_draws,
            )
            for direction, magnitude in np.ndindex(grid_shape):
                samples = SensingWfsMeasurements(
                    zero=unshifted[direction, magnitude] * u.mas,
                    shifted=shifted[direction, magnitude][shift_rows] * u.mas,
                    dtype=dtype,
                )
                yield SensingCalibrationMeasurements(
                    zenith_angle=plane.zenith_angle,
                    position=positions[direction],
                    magnitude=magnitudes[magnitude],
                    samples=samples,
                    ee=ee[direction] * u.one,
                    fwhm=fwhm[direction] * u.mas,
                    displacement=displacement,
                    sampling=sampling,
                    controller=self._controller,
                    photometry=self._photometry,
                    dtype=dtype,
                )


def _signed_shift_matches(shifts, amplitude):
    """Match the four signed axes to the saved shift rows."""
    offsets = amplitude * _SIGNED_AXES
    return np.isclose(offsets[:, None, :], shifts[None, :, :], rtol=1e-7, atol=0).all(
        axis=2
    )


def _sensing_displacements(shifts):
    """Require complete signed shifts for each amplitude and return canonical rows."""
    if shifts.ndim != 2 or shifts.shape[1] != 2:
        raise ValueError("Sensing telemetry shifts must have shape (shift, 2).")
    positive_x = shifts[(shifts[:, 0] > 0) & (shifts[:, 1] == 0), 0]
    amplitudes = np.unique(positive_x)
    if not len(amplitudes) or not np.isfinite(shifts).all():
        raise ValueError("Sensing telemetry needs finite signed shifts.")
    matches = np.stack([_signed_shift_matches(shifts, value) for value in amplitudes])
    complete = np.all(matches.sum(axis=2) == 1, axis=1)
    amplitudes = amplitudes[complete]
    rows = matches[complete].reshape(-1, len(shifts))
    if not len(amplitudes) or (len(amplitudes) > 1 and not np.all(rows.sum(axis=0) == 1)):
        raise ValueError("Sensing telemetry must contain complete sets of signed shifts.")
    displacement = amplitudes[0] if len(amplitudes) == 1 else amplitudes
    return displacement * u.mas, np.argmax(rows, axis=1)


def _select_grid_cases(preferred, count, ngs_count, position_count, magnitude_count):
    """Choose cases from the preferred set, then other distinct grid combinations."""
    if count <= len(preferred):
        indices = np.linspace(0, len(preferred) - 1, count, dtype=int)
        return [preferred[index] for index in indices]

    selected = list(preferred)
    used = {tuple(sorted(zip(*case))) for case in preferred}
    for brightness in product(range(magnitude_count), repeat=ngs_count):
        for geometry in combinations(range(position_count), ngs_count):
            if tuple(zip(geometry, brightness)) not in used:
                selected.append((geometry, brightness))
            if len(selected) == count:
                return selected
    raise ValueError(f"The sensing grid has fewer than {count} {ngs_count}-NGS cases.")


def _noise_asterisms(rows, field_radius, counts):
    """Choose blur-fit asterisms from the measured directions and magnitudes."""
    values = np.asarray(rows, dtype=field_radius.dtype)
    measured_positions = np.unique(values[:, :2], axis=0)
    radii = np.linalg.norm(measured_positions, axis=1)
    in_field = radii <= field_radius.to_value(u.arcsec)
    positions, radii = measured_positions[in_field], radii[in_field]
    magnitudes = np.unique(values[:, 2])
    largest_asterism = max(
        index for index, count in enumerate(counts, start=1) if count
    )
    if len(positions) < largest_asterism:
        raise ValueError(
            f"The blur fit needs {largest_asterism} measured in-field positions."
        )
    # An HDF5 zenith plane has a common magnitude grid across all of its directions.
    if len(rows) != len(measured_positions) * len(magnitudes):
        raise ValueError(
            "Blur-fit cases need the same measured magnitudes at each direction."
        )

    centre = np.argmin(radii)
    edge = np.argmax(np.where(np.arange(len(radii)) == centre, -np.inf, radii))
    separations = np.linalg.norm(positions[:, None] - positions[None, :], axis=2)
    pairs = np.column_stack(np.triu_indices(len(positions), k=1))
    pair_separations = separations[pairs[:, 0], pairs[:, 1]]
    closest = pairs[np.argmin(pair_separations)]
    widest = pairs[np.argmax(pair_separations)]
    # Start with the widest pair and maximize the distance to its nearer star.
    third = np.argmax(separations[:, widest].min(axis=1))
    triple = (*widest, third)

    bright, middle, faint = 0, len(magnitudes) // 2, len(magnitudes) - 1
    positions = positions * u.arcsec
    magnitudes = magnitudes * u.mag
    preferred_cases = (
        (
            ((centre,), (bright,)),
            ((centre,), (faint,)),
            ((edge,), (bright,)),
            ((edge,), (faint,)),
        ),
        (
            (tuple(closest), (faint, faint)),
            (tuple(widest), (bright, faint)),
        ),
        (
            (triple, (middle, middle, middle)),
            (triple, (bright, middle, faint)),
        ),
    )
    for ngs_count, (count, preferred) in enumerate(
        zip(counts, preferred_cases, strict=True), start=1
    ):
        if not count:
            continue
        preferred = tuple(dict.fromkeys(preferred))
        cases = _select_grid_cases(
            preferred, count, ngs_count, len(positions), len(magnitudes)
        )
        for index, (geometry, brightness) in enumerate(cases, start=1):
            yield (
                f"{ngs_count}-ngs-{index}",
                positions[list(geometry)],
                magnitudes[list(brightness)],
            )


def _is_reduced_coma(telemetry: h5py.File) -> bool:
    schema = telemetry.attrs.get("schema")
    if schema is not None and schema != _REDUCED_COMA_SCHEMA:
        raise ValueError(f"Unsupported coma telemetry schema {schema!r} in {telemetry.filename}.")
    return schema == _REDUCED_COMA_SCHEMA


def _coma_positions(telemetry: h5py.File) -> np.ndarray:
    if not _is_reduced_coma(telemetry):
        return np.zeros((1, 2))
    positions = telemetry["positions"][:]
    if (
        positions.ndim != 2
        or positions.shape[1] != 2
        or not len(positions)
        or not np.isfinite(positions).all()
        or len(np.unique(positions, axis=0)) != len(positions)
    ):
        raise ValueError(f"Invalid coma field positions in {telemetry.filename}.")
    return positions


def _telemetry_planes(directory: Path) -> list[ZenithTelemetry]:
    """Match the three zenith-dependent telemetry files by angle."""
    covariance, coma, sensing = (
        {
            path.stem.removeprefix(f"{family}-za"): path
            for path in directory.glob(f"{family}-za*.h5")
            if path.is_file()
        }
        for family in ("covariance", "coma", "sensing")
    )
    if not covariance:
        raise ValueError(f"No covariance telemetry files in {directory}.")
    if not covariance.keys() == coma.keys() == sensing.keys():
        raise ValueError(
            f"Covariance, coma and sensing zenith angles must match in {directory}."
        )
    return [
        ZenithTelemetry(
            zenith_angle=float(angle) * u.deg,
            covariance_path=covariance[angle],
            coma_path=coma[angle],
            sensing_path=sensing[angle],
        )
        for angle in sorted(covariance, key=float)
    ]


def load_telemetry_calibration(
    ini: str | Path,
    telemetry_directory: str | Path,
    *,
    dtype: DTypeLike | None = None,
) -> TelemetryCalibration:
    """Prepare calibration from an AO configuration INI and an HDF5 directory.

    The directory contains ``reconstructor.h5`` and one ``covariance-za{angle}.h5``,
    ``coma-za{angle}.h5`` and ``sensing-za{angle}.h5`` triplet per zenith angle
    in degrees. An optional ``coma-pupil.h5`` supplies the sampled pupil.
    The INI supplies the telescope, LO wavelength, magnitude zeropoint,
    controller and fit settings. The sensing radius is half ``TechnicalFoV``.

    Args:
        ini: AO system configuration and calibration settings.
        telemetry_directory: Directory containing the HDF5 files.
        dtype: Optional float32 or float64 override of the configured precision.

    Returns:
        Calibration ready to read the discovered telemetry files.

    Raises:
        FileNotFoundError: If the INI, telemetry directory or reconstructor file
            is missing.
        NotADirectoryError: If the telemetry directory is a file.
        ValueError: If the zenith files or physical settings are inconsistent.
    """
    source, sections = read_ini(ini)
    config = _read_e2e_calibration_configuration(sections, source)
    if dtype is not None:
        config = config.with_overrides(dtype=dtype)

    directory = Path(telemetry_directory).expanduser().resolve(strict=True)
    if not directory.is_dir():
        raise NotADirectoryError(directory)
    planes = _telemetry_planes(directory)
    reconstructor_path = directory / "reconstructor.h5"
    if not reconstructor_path.is_file():
        raise FileNotFoundError(reconstructor_path)

    telescope = TelescopeConfig.from_ini(sections)
    if (
        telescope is None
        or telescope.diameter is None
        or telescope.obscuration_ratio is None
    ):
        raise ValueError("Set [telescope] TelescopeDiameter and ObscurationRatio.")
    field_radius = (
        read_ini_scalar(sections["telescope"], "TechnicalFoV", label="telescope.TechnicalFoV")
        * u.arcsec
        / 2
    )
    ngs = SourceConfig.from_ini(sections, "sources_LO")
    if ngs is None or ngs.wavelengths is None or ngs.wavelengths.size != 1:
        raise ValueError("[sources_LO] Wavelength requires one sensing wavelength.")
    if ngs.magnitude_zeropoint is None:
        raise ValueError("Set [sources_LO] MagnitudeZeropoint.")
    loop = LoopConfig.from_ini(sections, stage="LO")
    if loop is None or any(
        value is None for value in (loop.gain, loop.delay_frames, loop.frame_rate)
    ):
        raise ValueError(
            "Telemetry calibration requires [RTC] LoopGain_LO, LoopDelaySteps_LO "
            "and SensorFrameRate_LO."
        )
    if not float(loop.delay_frames).is_integer():
        raise ValueError("[RTC] LoopDelaySteps_LO must be a whole number of frames.")
    controller = FixedGainIntegrator(
        gain=loop.gain.to_value(u.one),
        delay=int(loop.delay_frames),
        frame_rate=loop.frame_rate,
        dtype=config.dtype,
    )
    clear_pupil_area = (
        pi * (telescope.diameter / 2) ** 2 * (1 - telescope.obscuration_ratio**2)
    )
    photometry = CalibrationPhotometry(
        photons_per_frame_zeropoint=(
            ngs.magnitude_zeropoint * clear_pupil_area / loop.frame_rate
        ).to(u.photon),
        dtype=config.dtype,
    )
    counts = None
    if "sensing" in sections:
        sensing = sections["sensing"]
        keys = _SENSING_ASTERISM_COUNT_KEYS
        if any(key in sensing for key in keys):
            if not all(key in sensing for key in keys):
                raise ValueError(
                    "[sensing] requires all three NGS asterism counts when any is set."
                )
            counts = tuple(sensing.getint(key) for key in keys)

    pupil_mask_path = directory / "coma-pupil.h5"
    return TelemetryCalibration(
        config,
        reconstructor_path=reconstructor_path,
        planes=planes,
        controller=controller,
        photometry=photometry,
        sensing_wavelength=ngs.wavelengths[0],
        field_radius=field_radius,
        obscuration_ratio=telescope.obscuration_ratio.to_value(u.one),
        pupil_mask_path=pupil_mask_path if pupil_mask_path.exists() else None,
        asterism_counts=counts,
    )
