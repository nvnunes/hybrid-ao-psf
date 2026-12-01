"""Calibrate WFS coma responses in the supplied sampled pupil basis."""

from __future__ import annotations

import itertools
import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
from astropy import units as u
from numpy.typing import DTypeLike

from ..._io import atomic_output_path
from ..._units import _angle, _quantity
from ..._validation import coarsest_precision, validate_psf_dtype
from ...fitted.coma import ComaResponseModel, GriddedComaResponse
from ...fitted.coma import save_coma_calibration as save_coma_calibration_product
from ...fitted.contracts import CalibrationPhotometry, _count
from ...fitted.products import (
    immutable_metadata,
    photometry_header,
    read_photometry_header,
)
from .coma_fitting import (
    _ResponseArrays,
    fit_airmass,
    fit_order_resolved_response,
    fit_response,
)
from .config import ComaCalibrationSettings
from .contracts import (
    ComaResponseMeasurements,
    ComaWavefronts,
    ComaWfsMeasurements,
    ComaWfsSampling,
    _PhysicalRecord,
)
from .io import validate_calibration_data_precision

_KIND = "hybrid-ao-psf-coma-response"
_MEASUREMENTS = "hybrid-ao-psf-coma-measurements"
_BOOTSTRAP_SEED = 901732
_PRIMARY_COMA_MAGNITUDE_STEP = 0.02
_FIELDS = ("coma", "magnitudes", "tilt_mean", "tilt_batches", "tilt_noiseless")
_UNITS = {
    "coma": "nm",
    "magnitudes": "mag",
    "tilt_mean": "mas",
    "tilt_batches": "mas",
    "tilt_noiseless": "mas",
}


@dataclass(frozen=True, kw_only=True, eq=False)
class ComaCalibrationMeasurements(_PhysicalRecord):
    """Reusable paired response measurements and their effective fit controls.

    Attributes:
        dtype: Real calculation/state precision, float32 by default or float64.
        zenith_angle: Physical viewing angle of these independent wavefronts.
        response: Coma OPD and uncentred mean/batch/noiseless WFS tilt.
        sensing_wavelength: Positive WFS reference wavelength. It preserves the
            retained optimizer's phase-to-OPD numerical conditioning only;
            fitted response and prediction always use mas/nm OPD.
        photometry: Incident photon-count zeropoint used for the measurements.
        settings: Wavefront and detector-noise sampling settings.
        bootstrap_seed: Recorded resampling seed for imported measurements.
            Defaults to the fixed seed used for new measurements.

    No native setup, provenance dictionary or acquisition file is required by
    the standalone estimator. Means remain intact until paired regression.
    """

    zenith_angle: u.Quantity
    response: ComaResponseMeasurements
    sensing_wavelength: u.Quantity
    photometry: CalibrationPhotometry
    settings: ComaCalibrationSettings
    bootstrap_seed: int = _BOOTSTRAP_SEED

    dtype: DTypeLike = field(default=np.float32, kw_only=True)

    def __post_init__(self):
        object.__setattr__(self, "dtype", validate_psf_dtype(self.dtype))
        angle = _angle(self.zenith_angle, dtype=self.dtype)
        wavelength = _quantity(
            self.sensing_wavelength, u.m, "sensing_wavelength", 0, dtype=self.dtype
        )
        if wavelength.value <= 0:
            raise ValueError("sensing_wavelength must be positive")
        if (
            not isinstance(self.response, ComaResponseMeasurements)
            or not isinstance(self.photometry, CalibrationPhotometry)
            or not isinstance(self.settings, ComaCalibrationSettings)
        ):
            raise TypeError("typed response, photometry and coma settings required")
        if self.response.dtype != self.dtype:
            raise ValueError("response precision must match measurement dtype")
        _count(self.bootstrap_seed, "bootstrap_seed", 0)
        if self.bootstrap_seed >= 2**32:
            raise ValueError("bootstrap_seed must fit uint32")
        batches = self.response.tilt_batches.shape[2]
        if (
            len(self.response.coma) != self.settings.samples
            or self.settings.noise_draws % batches
        ):
            raise ValueError(
                "response sample/batch axes differ from effective controls"
            )
        object.__setattr__(self, "zenith_angle", angle)
        object.__setattr__(self, "sensing_wavelength", wavelength)


def _diagnostics(value):
    """Represent undefined matrix/half uncertainties as explicit JSON nulls."""
    if isinstance(value, np.ndarray):
        return _diagnostics(value.tolist())
    if isinstance(value, np.generic):
        return _diagnostics(value.item())
    if isinstance(value, dict):
        return {key: _diagnostics(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_diagnostics(item) for item in value]
    if isinstance(value, float) and np.isnan(value):
        return None
    return value


@dataclass(frozen=True, kw_only=True)
class ComaCalibrationResult:
    """Fitted coma response and immutable regression diagnostics.

    Attributes:
        model: Fitted response law for primary coma or a table for three orders.
        diagnostics: Per-plane scalar/matrix/bootstrap estimates and joint-law
            checks. Array dimensions are retained as tuples; undefined optional
            matrix/half uncertainties are None, never invented finite values.
    """

    model: ComaResponseModel | GriddedComaResponse
    diagnostics: Mapping

    def __post_init__(self):
        if not isinstance(self.model, (ComaResponseModel, GriddedComaResponse)):
            raise TypeError("model must be a fitted coma response")
        object.__setattr__(
            self, "diagnostics", immutable_metadata(_diagnostics(self.diagnostics))
        )


def _reduce_coma_measurements(
    zenith_angle: u.Quantity,
    *,
    sensing_wavelength: u.Quantity,
    photometry: CalibrationPhotometry,
    wavefronts: ComaWavefronts,
    measured: ComaWfsMeasurements,
    sampling: ComaWfsSampling,
    settings: ComaCalibrationSettings,
) -> ComaCalibrationMeasurements:
    """Group paired coma draws into four batch means for fitting."""
    expected = (settings.samples, len(sampling.magnitudes), settings.noise_draws, 2)
    if measured.measured.shape != expected:
        raise ValueError("coma WFS returned different sample/magnitude/draw axes")
    batches = measured.measured.reshape(
        settings.samples, len(sampling.magnitudes), 4, settings.noise_draws // 4, 2
    ).mean(axis=3)
    response = ComaResponseMeasurements(
        coma=wavefronts.coma,
        magnitudes=sampling.magnitudes,
        tilt_mean=batches.mean(axis=2),
        tilt_batches=batches,
        tilt_noiseless=measured.noiseless,
        dtype=sampling.dtype,
    )
    return ComaCalibrationMeasurements(
        zenith_angle=zenith_angle,
        response=response,
        sensing_wavelength=sensing_wavelength,
        photometry=photometry,
        settings=settings,
        dtype=sampling.dtype,
    )


def _grid_coma_response(
    model: ComaResponseModel, magnitude_grid: u.Quantity | None
) -> GriddedComaResponse:
    """Tabulate the three fitted responses at the requested magnitude knots."""
    zeniths = model.response_zeniths.to_value(u.deg)
    if magnitude_grid is None:
        measured = model.response_magnitudes.to_value(u.mag)
        # Sample the primary law finely and keep the measured higher-order knots.
        intervals = [
            np.linspace(
                lower, upper, int(np.ceil((upper - lower) / _PRIMARY_COMA_MAGNITUDE_STEP)),
                endpoint=False, dtype=model.dtype,
            )
            for lower, upper in itertools.pairwise(measured)
        ]
        magnitudes = np.concatenate([*intervals, measured[-1:]])
    else:
        magnitudes = _quantity(magnitude_grid, u.mag, "coma magnitude grid", 1, dtype=model.dtype).value
    response = model.predict(
        magnitude=magnitudes[None, :] * u.mag,
        zenith_angle=zeniths[:, None] * u.deg,
    ).to_value(u.mas / u.nm)
    return GriddedComaResponse.from_samples(
        zenith=zeniths, x=[0.0], y=[0.0], magnitude=magnitudes,
        response=response[:, None, None, :, :],
        photometry=replace(model.photometry, dtype=model.dtype),
        grid_precision=model.grid_precision,
    )


def build_coma_calibration(
    measurements: Iterable[ComaCalibrationMeasurements],
    *,
    dtype: DTypeLike = np.float32,
    magnitude_grid: u.Quantity | None = None,
) -> ComaCalibrationResult:
    """Fit coma response from paired wavefront coefficients and measured WFS tilt.

    The primary-only fit estimates scalar and matrix responses and uses
    wavefront and detector-batch diagnostics. The three-order fit estimates
    one scalar per order jointly and reports wavefront bootstrap and split-half
    results. Both fit the primary magnitude–airmass law. The three-order
    model tabulates this law alongside the higher-order measurements.
    With three other planes available, the fits also check the 30-degree
    primary response.
    That coefficient check is diagnostic for the three-order fit.

    Supply at least three zenith planes with common magnitude values,
    photometry and sensing wavelength. Each plane supplies its resampling seed.

    Args:
        measurements: Compatible paired WFS measurements by zenith plane.
        dtype: Numerical precision, either float32 or float64.
        magnitude_grid: Optional output knots in magnitudes within the measured
            range, for the three-order response. Defaults to fine sampling of
            the primary law with all measured knots retained.

    Returns:
        The fitted response and its fit and resampling diagnostics.

    Raises:
        ValueError: If the inputs conflict or do not span the response fit.
    """
    measurements = list(measurements)
    if len(measurements) < 3 or any(
        not isinstance(item, ComaCalibrationMeasurements) for item in measurements
    ):
        raise ValueError("at least three typed coma measurement planes required")
    dtype = validate_psf_dtype(dtype)
    coordinate_precision = coarsest_precision(
        dtype, *(item.dtype for item in measurements)
    )
    measurements = [
        replace(
            item,
            dtype=dtype,
            response=replace(item.response, dtype=dtype),
            photometry=replace(item.photometry, dtype=dtype),
        )
        for item in measurements
    ]
    measurements.sort(key=lambda item: float(item.zenith_angle.value))
    first = measurements[0]
    angles = np.array([item.zenith_angle.value for item in measurements], dtype=dtype)
    magnitudes = first.response.magnitudes.value
    order_resolved = first.response.coma.shape[1] == 6
    if magnitude_grid is not None and not order_resolved:
        raise ValueError("A coma magnitude grid requires three-order measurements")
    if len(np.unique(angles)) != len(angles):
        raise ValueError("duplicate coma zenith planes")
    fits = []
    for item in measurements:
        if (
            not np.array_equal(item.response.magnitudes.value, magnitudes)
            or item.response.coma.shape[1] != first.response.coma.shape[1]
            or item.sensing_wavelength != first.sensing_wavelength
            or item.photometry.photons_per_frame_zeropoint
            != first.photometry.photons_per_frame_zeropoint
        ):
            raise ValueError(
                "incompatible coma magnitude, photometry or conditioning conventions"
            )
        response = _ResponseArrays(
            **{name: getattr(item.response, name).value for name in _FIELDS}
        )
        if order_resolved:
            fit = fit_order_resolved_response(response, bootstrap_seed=item.bootstrap_seed)
        else:
            fit = fit_response(
                response,
                sensing_wavelength=float(item.sensing_wavelength.value),
                bootstrap_seed=item.bootstrap_seed,
                noise_draws=item.settings.noise_draws,
            )
            if not fit["accepted"]:
                raise ValueError(
                    f"rejected coma response estimate at zenith {item.zenith_angle}"
                )
        fits.append(fit)
    responses = np.stack([fit["h"] for fit in fits])
    errors = np.stack([fit["standardError"] for fit in fits])
    joint = fit_airmass(
        angles,
        magnitudes,
        responses[..., 0] if order_resolved else responses,
        errors[..., 0] if order_resolved else errors,
        sensing_wavelength=float(first.sensing_wavelength.value),
    )
    # The legacy law's coefficient-only threshold governs single-order fits.
    # Joint fits retain the law's held-out residuals for response validation.
    if not joint["converged" if order_resolved else "accepted"]:
        raise ValueError("joint coma response law failed acceptance")
    if order_resolved:
        joint["primary_coefficient_check_passed"] = joint.pop("accepted")
    a0, b, half = joint["parameters"]
    model = ComaResponseModel(
        dtype=dtype,
        producer_dtype=dtype,
        grid_precision=coordinate_precision,
        a0=a0 * u.mas / u.nm,
        b=b * u.mas / u.nm,
        m_half=half * u.mag,
        magnitude_range=magnitudes[[0, -1]] * u.mag,
        zenith_range=angles[[0, -1]] * u.deg,
        photometry=first.photometry,
        response_magnitudes=magnitudes * u.mag if order_resolved else None,
        response_zeniths=angles * u.deg if order_resolved else None,
        higher_order_response=responses[..., 1:] * u.mas / u.nm if order_resolved else None,
    )
    return ComaCalibrationResult(
        model=_grid_coma_response(model, magnitude_grid) if order_resolved else model,
        diagnostics={
            "planes": {
                f"{angle:g}": fit for angle, fit in zip(angles, fits, strict=True)
            },
            "joint": joint,
            "bootstrap_seeds": [item.bootstrap_seed for item in measurements],
        },
    )


def save_coma_measurements(
    measurements: ComaCalibrationMeasurements, path: str | Path
) -> None:
    """Atomically save sufficient paired measurements and effective numerical controls.

    Args:
        measurements: Paired coma measurements with their fit controls.
        path: Destination NPZ file. Create its parent directories if
            needed. Atomically replace any existing destination.

    Raises:
        TypeError: If the input is not the expected calibration record.
    """
    if not isinstance(measurements, ComaCalibrationMeasurements):
        raise TypeError("unsupported coma measurement type")
    header = {
        "schema": _MEASUREMENTS,
        "version": 3 if measurements.response.coma.shape[-1] == 6 else 2,
        "precision": measurements.dtype.name,
        "zenith_angle_deg": float(measurements.zenith_angle.value),
        "sensing_wavelength_m": float(measurements.sensing_wavelength.value),
        "photometry": photometry_header(measurements.photometry),
        "settings": {
            **asdict(measurements.settings),
            "bootstrap_seed": measurements.bootstrap_seed,
        },
        "units": _UNITS,
    }
    with atomic_output_path(Path(path)) as temporary, temporary.open("wb") as stream:
        np.savez_compressed(
            stream,
            __header__=json.dumps(header, allow_nan=False),
            **{name: getattr(measurements.response, name).value for name in _FIELDS},
        )


def load_coma_measurements(path: str | Path) -> ComaCalibrationMeasurements:
    """Load strict paired response measurements without wavefront/native resources.

    Args:
        path: Path to the saved NPZ file.

    Returns:
        Paired coma measurements with their fit controls reconstructed at its stored precision.

    Raises:
        FileNotFoundError: If a required file is missing.
        ValueError: If its schema or numerical contents are invalid.
    """
    with np.load(Path(path), allow_pickle=False) as saved:
        header = json.loads(str(saved["__header__"]))
        validate_calibration_data_precision(header, saved)
        if (
            (set(header) - ({"precision"} if header.get("version") in (2, 3) else set()))
            != {
                "schema",
                "version",
                "zenith_angle_deg",
                "sensing_wavelength_m",
                "photometry",
                "settings",
                "units",
            }
            or header["schema"] != _MEASUREMENTS
            or type(header["version"]) is not int
            or header["version"] not in (1, 2, 3)
            or header["units"] != _UNITS
            or set(saved.files) != {"__header__", *_FIELDS}
        ):
            raise ValueError("invalid coma measurements schema/units/fields")
        if (header["version"] == 3) != (saved["coma"].shape[-1:] == (6,)):
            raise ValueError("coma measurement version and component count disagree")
        settings = dict(header["settings"])
        bootstrap_seed = settings.pop("bootstrap_seed", _BOOTSTRAP_SEED)
        return ComaCalibrationMeasurements(
            dtype=header.get("precision", np.float64),
            zenith_angle=header["zenith_angle_deg"] * u.deg,
            response=ComaResponseMeasurements(
                dtype=header.get("precision", np.float64),
                **{name: saved[name] * u.Unit(_UNITS[name]) for name in _FIELDS},
            ),
            sensing_wavelength=header["sensing_wavelength_m"] * u.m,
            photometry=read_photometry_header(
                header["photometry"], dtype=header.get("precision", np.float64)
            ),
            settings=ComaCalibrationSettings(**settings),
            bootstrap_seed=bootstrap_seed,
        )

def save_coma_calibration(
    model: ComaResponseModel | GriddedComaResponse | ComaCalibrationResult, path: str | Path
) -> None:
    """Save the fitted model and, when supplied, its calibration diagnostics."""
    if isinstance(model, ComaCalibrationResult):
        save_coma_calibration_product(model.model, path, diagnostics=model.diagnostics)
    else:
        save_coma_calibration_product(model, path)
