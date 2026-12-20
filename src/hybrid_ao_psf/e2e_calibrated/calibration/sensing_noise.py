"""Simulate noise-driven LO commands using retained paired WFS draws."""

from __future__ import annotations

import json
from collections.abc import Iterable, Iterator
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from ao_core.models.control import (
    FixedGainIntegrator,
    filter_input,
    reconstructed_noise_covariance,
    tip_tilt_feedback,
)
from astropy import units as u
from numpy.typing import DTypeLike

from ..._io import atomic_output_path
from ..._units import _angle, _quantity
from ..._validation import validate_psf_dtype
from ...fitted.contracts import _controller_at_precision, _count
from ...fitted.covariance import CovarianceFunctions
from ...fitted.products import controller_header, read_controller_header
from ...fitted.reconstructor import ReconstructorNoiseModel, build_lo_reconstructor
from .config import SensingCalibrationSettings, _sensing_amplitudes
from .contracts import SensingWfsSampling, _PhysicalRecord
from .io import validate_calibration_data_precision
from .sensing_response import SensingResponseResult, _displacement_indices
from .sensing_statistics import pooled_displacement_moments

_KIND = "hybrid-ao-psf-sensing-noise"
_ARRAY_UNITS = {
    "positions": "arcsec",
    "magnitudes": "mag",
    "ee": "",
    "fwhm": "mas",
    "displacements": "mas",
    "reconstructor": "",
    "feedback": "",
    "gains": "",
    "variances": "mas2",
    "noise_prior": "mas2",
    "analytical_covariance": "mas2",
    "measured_covariance": "mas2",
    "pooled_mean": "mas",
    "realization_means": "mas",
}


@dataclass(frozen=True, kw_only=True, eq=False)
class SensingNoiseRequest(_PhysicalRecord):
    """One synthetic asterism and its noise-simulation inputs, without native state.

    Attributes:
        dtype: Real calculation/state precision, float32 by default or float64.
        key: Nonempty case label, unique with zenith angle within a fit.
        population: Caller-defined sampling label retained in diagnostics.
        zenith_angle: Scalar physical viewing angle of the captured noise samples.
        positions: Cartesian NGS directions, shape (N,2), angular.
        magnitudes: Per-NGS magnitudes in the measured photometric convention.
        ee: Per-NGS dimensionless HO encircled-energy fractions in (0,1].
        fwhm: Per-NGS positive angular HO full widths at half maximum.
        seed: Nonnegative explicit NumPy generator seed for this case.

    Photon counts come from the captured photometric conversion, never MASTSEL
    or a native setup. A recipe may resolve EE/FWHM from its configured provider
    before exporting these reusable inputs.
    """

    key: str
    population: str
    zenith_angle: u.Quantity
    positions: u.Quantity
    magnitudes: u.Quantity
    ee: u.Quantity
    fwhm: u.Quantity
    seed: int

    dtype: DTypeLike = field(default=np.float32, kw_only=True)

    def __post_init__(self):
        object.__setattr__(self, "dtype", validate_psf_dtype(self.dtype))
        if any(
            not isinstance(value, str) or not value.strip()
            for value in (self.key, self.population)
        ):
            raise ValueError("nonempty measurement key and population required")
        _count(self.seed, "seed", 0)
        values = {
            "zenith_angle": _angle(self.zenith_angle, dtype=self.dtype),
            "positions": _quantity(
                self.positions, u.arcsec, "positions", 2, dtype=self.dtype
            ),
            "magnitudes": _quantity(
                self.magnitudes, u.mag, "magnitudes", 1, dtype=self.dtype
            ),
            "ee": _quantity(self.ee, u.one, "ee", 1, dtype=self.dtype),
            "fwhm": _quantity(self.fwhm, u.mas, "fwhm", 1, dtype=self.dtype),
        }
        n = len(values["positions"])
        if (
            values["positions"].shape != (n, 2)
            or any(values[key].shape != (n,) for key in ("magnitudes", "ee", "fwhm"))
            or np.any(values["ee"].value <= 0)
            or np.any(values["ee"].value > 1)
            or np.any(values["fwhm"].value <= 0)
        ):
            raise ValueError(
                "aligned physical NGS positions/magnitudes/EE/FWHM required"
            )
        for key, value in values.items():
            object.__setattr__(self, key, value)


@dataclass(frozen=True, kw_only=True, eq=False)
class SensingNoiseMeasurements(_PhysicalRecord):
    """One retained command-displacement history with reproducible numeric inputs.

    Attributes:
        dtype: Real calculation/state precision, float32 by default or float64.
        request: Case inputs and explicit generator seed.
        controller: Fixed numerical delayed integrator used for this case.
        settings: Realization, retained-frame and settling-discard controls.
        sampling: Draw counts and batch size recorded in the source samples.
        displacement: Imposed shift amplitudes of the source noise samples.
        displacements: Pooled-centred (realizations,frames,2) angular samples,
            at their captured real precision (including older float32 histories).
        reconstructor: Dimensionless absolute LO weights, shape (2,2*N).
        feedback: Actual reconstructed sensing response, shape (2,2).
        gains: Dimensionless scalar local gains, shape (N,).
        variances: Per-NGS measured angular-squared noise variances.
        noise_prior: Separate pre-filter prior for reconstruction, shape (2*N,2*N).
        analytical_covariance: Lyapunov command covariance, shape (2,2), angular squared.
        measured_covariance: Population covariance measured before history serialization.
        pooled_mean: Two-component mean removed across retained frames/realizations.
        realization_means: Per-realization angular means before pooled centring.
        displacement_sets: Actual one- and multi-NGS amplitudes in mas when
            two separate sensing responses supply the history.

    Between-realization offsets remain in the distribution. These histories
    calibrate shape; the analytical covariance supplies runtime width. Retained
    histories must agree with their pre-storage covariance and means within
    captured-history quantization and configured reduction bounds.
    """

    request: SensingNoiseRequest
    controller: FixedGainIntegrator
    settings: SensingCalibrationSettings
    sampling: SensingWfsSampling
    displacement: u.Quantity
    displacements: u.Quantity
    reconstructor: u.Quantity
    feedback: u.Quantity
    gains: u.Quantity
    variances: u.Quantity
    noise_prior: u.Quantity
    analytical_covariance: u.Quantity
    measured_covariance: u.Quantity
    pooled_mean: u.Quantity
    realization_means: u.Quantity
    displacement_sets: tuple[tuple[float, ...], tuple[float, ...]] | None = None

    dtype: DTypeLike = field(default=np.float32, kw_only=True)

    def __post_init__(self):
        object.__setattr__(self, "dtype", validate_psf_dtype(self.dtype))
        if (
            not isinstance(self.request, SensingNoiseRequest)
            or not isinstance(self.controller, FixedGainIntegrator)
            or not isinstance(self.settings, SensingCalibrationSettings)
            or not isinstance(self.sampling, SensingWfsSampling)
        ):
            raise TypeError("typed measurement request/controller/settings required")
        object.__setattr__(
            self, "controller", _controller_at_precision(self.controller, self.dtype)
        )
        displacement = _sensing_amplitudes(self.displacement, dtype=self.dtype)
        object.__setattr__(self, "displacement", displacement)
        if self.displacement_sets is None:
            if not displacement.isscalar:
                raise ValueError("wide sensing histories require their fitted displacement sets")
        else:
            if len(self.displacement_sets) != 2:
                raise ValueError("sensing histories require one- and multi-NGS sets")
            _displacement_indices(
                np.atleast_1d(displacement.value),
                self.displacement_sets,
            )
            sets = tuple(tuple(map(float, radii)) for radii in self.displacement_sets)
            object.__setattr__(self, "displacement_sets", sets)
        n = len(self.request.positions)
        r = self.settings.noise_realizations
        f = self.settings.noise_frames
        specs = {
            "displacements": (u.mas, (r, f, 2)),
            "reconstructor": (u.one, (2, 2 * n)),
            "feedback": (u.one, (2, 2)),
            "gains": (u.one, (n,)),
            "variances": (u.mas**2, (n,)),
            "noise_prior": (u.mas**2, (2 * n, 2 * n)),
            "analytical_covariance": (u.mas**2, (2, 2)),
            "measured_covariance": (u.mas**2, (2, 2)),
            "pooled_mean": (u.mas, (2,)),
            "realization_means": (u.mas, (r, 2)),
        }
        for name, (unit, shape) in specs.items():
            value = _quantity(
                getattr(self, name),
                unit,
                name,
                len(shape),
                dtype=(
                    getattr(self, name).dtype if name == "displacements" else self.dtype
                ),
            )
            if value.shape != shape:
                raise ValueError(f"incorrect measurement {name} shape")
            object.__setattr__(self, name, value)
        if np.any(self.gains.value <= 0) or np.any(self.variances.value <= 0):
            raise ValueError("positive measurement gains/variances required")
        for name in ("noise_prior", "analytical_covariance", "measured_covariance"):
            covariance = getattr(self, name).value
            if not np.allclose(
                covariance, covariance.T, rtol=1e-12, atol=1e-12
            ) or np.linalg.eigvalsh(
                (covariance + covariance.T) / 2
            ).min() < -1e-12 * max(1.0, np.linalg.norm(covariance)):
                raise ValueError(
                    f"measurement {name} must be symmetric positive semidefinite"
                )
        reconstructor = self.reconstructor.value
        feedback = tip_tilt_feedback(reconstructor, self.gains.value)
        if not np.allclose(feedback, self.feedback.value, rtol=1e-12, atol=1e-12):
            raise ValueError("measurement feedback differs from declared weights/gains")
        noise = reconstructed_noise_covariance(reconstructor, self.variances.value)
        covariance = self.controller.noise_covariance(feedback, noise * u.mas**2)
        if not np.allclose(
            covariance.value, self.analytical_covariance.value, rtol=1e-10, atol=1e-10
        ):
            raise ValueError(
                "measurement analytical covariance differs from declared controller/noise"
            )

        _validate_history_moments(self)


def _validate_history_moments(record: SensingNoiseMeasurements) -> None:
    """Check pre-storage moments against pooled-centred captured histories.

    Quantization bounds use half an ulp at the actual history dtype for each retained
    component, including subnormals. Configured reduction/centring roundoff is
    bounded separately. This does not compare empirical and stationary widths
    or require individual realization means to vanish.
    """
    samples = record.displacements.value
    count = samples.shape[0] * samples.shape[1]
    flat = np.asarray(samples.transpose(2, 0, 1).reshape(2, -1), dtype=record.dtype)
    second = flat @ flat.T / count
    rms = np.sqrt(np.diag(second))
    unit_roundoff = np.finfo(samples.dtype).eps / 2
    relative_error = unit_roundoff / (1 - unit_roundoff)
    absolute_error = float(np.finfo(samples.dtype).smallest_subnormal)
    error_rms = relative_error * rms + absolute_error
    reduction_error = (count + 2) * np.finfo(record.dtype).eps
    covariance_bound = (
        np.outer(rms, error_rms)
        + np.outer(error_rms, rms)
        + np.outer(error_rms, error_rms)
        + reduction_error * np.outer(rms, rms)
    )
    if np.any(np.abs(second - record.measured_covariance.value) > covariance_bound):
        raise ValueError("measurement history moments differ from measured covariance")
    original_means = record.realization_means.value
    pooled = record.pooled_mean.value
    mean_scale = np.maximum(np.max(np.abs(original_means), axis=0), np.abs(pooled))
    numerical_bound = (
        reduction_error * np.maximum(mean_scale, rms) + np.finfo(float).tiny
    )
    if np.any(np.abs(original_means.mean(0) - pooled) > numerical_bound):
        raise ValueError(
            "measurement history moments have inconsistent pooled/realization means"
        )
    quantization_bound = relative_error * np.abs(samples).mean(axis=1) + absolute_error
    if np.any(
        np.abs(samples.mean(axis=1) - (original_means - pooled))
        > quantization_bound + numerical_bound
    ):
        raise ValueError(
            "measurement history moments differ from recorded realization means"
        )


def simulate_sensing_noise(
    response: SensingResponseResult,
    requests: Iterable[SensingNoiseRequest],
    covariances: CovarianceFunctions,
    noise_prior: ReconstructorNoiseModel,
    *,
    settings: SensingCalibrationSettings | None = None,
    dtype: DTypeLike = np.float32,
) -> Iterator[SensingNoiseMeasurements]:
    """Simulate noise-driven commands for each asterism using retained WFS draws.

    Use zero command prehistory, discard the declared settling interval, then
    remove one pooled mean across retained frames and realizations. Preserve
    the original star/draw order, rectangular mixing of noise samples and selected-precision retained
    histories. No E2E modules/files or calibration object are needed.

    Args:
        response: Numerical sensing calibration with captured noise samples.
        requests: Asterisms and seeds defining the independent measurement cases.
        covariances: Covariance interpolators used for atmospheric reconstruction geometry.
        noise_prior: Separate pre-filter noise prior used in reconstruction.
        settings: Noise-history and settling controls. Sampling and offsets are
            taken from the fitted response.
        dtype: Noise simulation arithmetic precision, either float32 or float64.

    Yields:
        Command-displacement histories in request order with their pooled
        mean removed, alongside analytical and measured covariance.

    Raises:
        TypeError: If any provider or request is the wrong type.
        ValueError: If the inputs conflict, a loop is unstable or the calibrated range is exceeded.
    """
    if (
        not isinstance(response, SensingResponseResult)
        or not isinstance(covariances, CovarianceFunctions)
        or not isinstance(noise_prior, ReconstructorNoiseModel)
    ):
        raise TypeError("prepared sensing response/covariance/noise models required")
    dtype = validate_psf_dtype(dtype)
    if response.model.dtype != dtype:
        response = response.prepare(dtype=dtype)
    if covariances.dtype != dtype:
        covariances = covariances.prepare(dtype=dtype)
    noise_prior = noise_prior.prepare(dtype=dtype)
    settings = SensingCalibrationSettings() if settings is None else settings
    if not isinstance(settings, SensingCalibrationSettings):
        raise TypeError("typed sensing settings required")
    controller = response.model.controller
    if (
        controller.gain != covariances.controller.gain
        or controller.delay != covariances.controller.delay
        or controller.frame_rate != covariances.controller.frame_rate
    ):
        raise ValueError("sensing and covariance controllers differ")
    seen = set()
    for request in requests:
        if not isinstance(request, SensingNoiseRequest):
            raise TypeError("typed measurement requests required")
        request = replace(request, dtype=dtype)
        identity = (float(request.zenith_angle.value), request.key)
        if identity in seen:
            raise ValueError("duplicate measurement case")
        seen.add(identity)
        values = response.model.predict(
            positions=request.positions,
            magnitudes=request.magnitudes,
            zenith_angle=request.zenith_angle,
        )
        photons = response.model.photometry.magnitude_to_photons_per_frame(
            request.magnitudes
        )
        prior = noise_prior.build_measurement_noise_covariance(
            photons_per_frame=photons, ee=request.ee, fwhm=request.fwhm
        )
        weights = build_lo_reconstructor(
            covariances,
            noise_prior,
            ngs_positions=request.positions,
            zenith_angle=request.zenith_angle,
            photons_per_frame=photons,
            ee=request.ee,
            fwhm=request.fwhm,
            dtype=dtype,
        )
        n = len(request.positions)
        blocks = weights.reshape(2, n, 2).transpose(1, 0, 2)
        gains, variance = values.gain.value, values.variance.value
        feedback = tip_tilt_feedback(weights, gains)
        noise = reconstructed_noise_covariance(weights, variance)
        expected = controller.noise_covariance(feedback, noise * u.mas**2)
        frames = settings.noise_frames + settings.discard_frames
        realizations = settings.noise_realizations
        x = np.zeros((2, realizations, frames), dtype=dtype)
        rng = np.random.default_rng(request.seed)
        for g in range(n):
            samples = response._draw_noise(
                ngs_count=n,
                position=request.positions[g],
                magnitude=request.magnitudes[g],
                zenith_angle=request.zenith_angle,
                rng=rng,
                count=realizations * frames,
            )
            samples *= np.sqrt(variance[g])
            values = samples.T.reshape(2, realizations, frames)
            x += np.einsum("ab,brt->art", blocks[g], values)
        displacements = -filter_input(
            x, feedback, controller.gain, controller.delay, dtype=dtype
        )[..., settings.discard_frames :]
        realization_means = displacements.mean(-1)
        displacements, mean, covariance = pooled_displacement_moments(displacements)
        yield SensingNoiseMeasurements(
            dtype=dtype,
            request=request,
            controller=controller,
            settings=settings,
            sampling=response._sampling,
            displacement=response._displacement,
            displacements=displacements.astype(dtype).transpose(1, 2, 0) * u.mas,
            reconstructor=weights * u.one,
            feedback=feedback * u.one,
            gains=gains * u.one,
            variances=variance * u.mas**2,
            noise_prior=prior,
            analytical_covariance=expected,
            measured_covariance=covariance * u.mas**2,
            displacement_sets=response._displacement_sets,
            pooled_mean=mean * u.mas,
            realization_means=realization_means.T * u.mas,
        )


def _settings_header(measurement):
    settings = measurement.settings
    sampling = measurement.sampling
    return {
        "seed": settings.seed,
        "noise_realizations": settings.noise_realizations,
        "noise_frames": settings.noise_frames,
        "discard_frames": settings.discard_frames,
        "zero_draws": sampling.zero_draws,
        "gain_draws": sampling.gain_draws,
        "block_draws": sampling.block_draws,
        "displacement_mas": measurement.displacement.value.tolist(),
    }


def save_sensing_noise(measurement: SensingNoiseMeasurements, path: str | Path) -> None:
    """Save noise histories and their physical reconstruction inputs atomically.

    Args:
        measurement: A retained case history and its numerical simulation inputs.
        path: Destination NPZ file. Create its parent directories if
            needed. Atomically replace any existing destination.

    Raises:
        TypeError: If the input is not the expected calibration record.
    """
    if not isinstance(measurement, SensingNoiseMeasurements):
        raise TypeError("unsupported sensing measurement type")
    request = measurement.request
    header = {
        "schema": _KIND,
        "version": 2 if measurement.displacement_sets is None else 3,
        "precision": measurement.dtype.name,
        "units": _ARRAY_UNITS,
        "centring": "pooled",
        "key": request.key,
        "population": request.population,
        "zenith_angle_deg": float(request.zenith_angle.value),
        "seed": request.seed,
        "controller": controller_header(measurement.controller),
        "settings": _settings_header(measurement),
    }
    if measurement.displacement_sets is not None:
        header["displacement_sets"] = measurement.displacement_sets
    arrays = {
        name: getattr(request, name).value
        if name in ("positions", "magnitudes", "ee", "fwhm")
        else getattr(measurement, name).value
        for name in _ARRAY_UNITS
    }
    with atomic_output_path(Path(path)) as temporary, temporary.open("wb") as stream:
        np.savez_compressed(
            stream, __header__=json.dumps(header, allow_nan=False), **arrays
        )


def load_sensing_noise(path: str | Path) -> SensingNoiseMeasurements:
    """Load a noise-history file and its physical inputs.

    Args:
        path: Path to the saved NPZ file.

    Returns:
        A retained case history and its numerical inputs at stored precision.

    Raises:
        FileNotFoundError: If a required file is missing.
        ValueError: If its schema or numerical contents are invalid.
    """
    with np.load(Path(path), allow_pickle=False) as saved:
        header = json.loads(str(saved["__header__"]))
        validate_calibration_data_precision(
            header, saved, history_fields=("displacements",)
        )
        if (
            (set(header) - {"precision"} - ({"displacement_sets"} if header.get("version") == 3 else set()))
            != {
                "schema",
                "version",
                "units",
                "centring",
                "key",
                "population",
                "zenith_angle_deg",
                "seed",
                "controller",
                "settings",
            }
            or header["schema"] != _KIND
            or type(header["version"]) is not int
            or header["version"] not in (2, 3)
            or header["units"] != _ARRAY_UNITS
            or header["centring"] != "pooled"
            or set(saved.files) != {"__header__", *_ARRAY_UNITS}
        ):
            raise ValueError(
                "invalid sensing measurement schema, units, centring or fields"
            )
        dtype = header["precision"]
        settings = dict(header["settings"])
        displacement = settings.pop("displacement_mas")
        sets = header.get("displacement_sets")
        if (header["version"] == 3) != isinstance(sets, list):
            raise ValueError("sensing noise version and displacement layout disagree")
        sampling = SensingWfsSampling(
            zero_draws=settings.pop("zero_draws"),
            gain_draws=settings.pop("gain_draws"),
            block_draws=settings.pop("block_draws"),
            seed=settings["seed"],
        )
        request = SensingNoiseRequest(
            dtype=dtype,
            key=header["key"],
            population=header["population"],
            zenith_angle=header["zenith_angle_deg"] * u.deg,
            seed=header["seed"],
            **{
                name: saved[name] * u.Unit(_ARRAY_UNITS[name])
                for name in ("positions", "magnitudes", "ee", "fwhm")
            },
        )
        return SensingNoiseMeasurements(
            dtype=dtype,
            request=request,
            controller=read_controller_header(header["controller"], dtype=dtype),
            settings=SensingCalibrationSettings(**settings),
            sampling=sampling,
            displacement=u.Quantity(displacement, u.mas),
            displacement_sets=sets,
            **{
                name: saved[name] * u.Unit(unit)
                for name, unit in _ARRAY_UNITS.items()
                if name not in ("positions", "magnitudes", "ee", "fwhm")
            },
        )
