"""Calibrate WFS coma responses in the supplied sampled pupil basis."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

import numpy as np
from astropy import units as u
from numpy.typing import DTypeLike
from scipy.interpolate import RegularGridInterpolator

from ..._io import atomic_output_path
from ..._units import _angle, _quantity
from ..._validation import coarsest_precision, snap_coordinate_range, validate_psf_dtype
from .coma_fitting import (
    _ResponseArrays,
    fit_airmass,
    fit_order_resolved_response,
    fit_response,
)
from .config import ComaCalibrationSettings
from .contracts import (
    CalibrationPhotometry,
    ComaResponseMeasurements,
    ComaWavefronts,
    ComaWfsMeasurements,
    ComaWfsSampling,
    _count,
    _PhysicalRecord,
)
from .io import validate_calibration_data_precision
from .products import (
    immutable_metadata,
    load_product,
    photometry_header,
    read_photometry_header,
    save_product,
)

_KIND = "hybrid-ao-psf-coma-response"
_MEASUREMENTS = "hybrid-ao-psf-coma-measurements"
_BOOTSTRAP_SEED = 901732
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


def _airmass_offset(zenith_deg):
    """Compute secant minus one without collapsing knots near zero zenith."""
    radians = np.deg2rad(np.asarray(zenith_deg, dtype=np.float64))
    return 2 * np.sin(radians / 2) ** 2 / np.cos(radians)


@dataclass(frozen=True, kw_only=True, eq=False)
class ComaResponseModel(_PhysicalRecord):
    """Primary-coma response law and optional measured higher-order responses.

    Attributes:
        producer_dtype: Recorded calibration precision, or None when unknown.
        grid_precision: Coarsest coordinate precision retained through preparation.
        dtype: Real calculation/state precision, float32 by default or float64.
        a0: Zenith bright-star response in angular tilt per OPD length.
        b: Response change per unit increase in airmass, in the same units.
        m_half: Magnitude at half response, inside the measured magnitude range.
        magnitude_range: Two increasing measured magnitude limits.
        zenith_range: Two increasing measured angular viewing limits.
        photometry: Incident photon-count zeropoint used for fitting.
        response_magnitudes: Measured magnitude grid for orders 5 and 7.
        response_zeniths: Measured zenith grid for orders 5 and 7.
        higher_order_response: Responses in mas/nm with axes
            (zenith, magnitude, order), ordered 5 then 7.

    The primary response is (a0+b*(airmass-1))/(1+10**(0.4*(m-m_half))).
    The higher orders interpolate linearly in magnitude and airmass.
    """

    a0: u.Quantity
    b: u.Quantity
    m_half: u.Quantity
    magnitude_range: u.Quantity
    zenith_range: u.Quantity
    photometry: CalibrationPhotometry
    response_magnitudes: u.Quantity | None = None
    response_zeniths: u.Quantity | None = None
    higher_order_response: u.Quantity | None = None

    dtype: DTypeLike = field(default=np.float32, kw_only=True)
    producer_dtype: DTypeLike | None = field(default=None, kw_only=True)
    grid_precision: DTypeLike | None = field(default=None, kw_only=True)
    _higher_order_interpolator: RegularGridInterpolator | None = field(
        init=False, default=None, repr=False,
    )

    def __post_init__(self):
        object.__setattr__(self, "dtype", validate_psf_dtype(self.dtype))
        if self.producer_dtype is not None:
            object.__setattr__(
                self, "producer_dtype", validate_psf_dtype(self.producer_dtype)
            )
        object.__setattr__(
            self,
            "grid_precision",
            coarsest_precision(self.dtype, self.producer_dtype, self.grid_precision),
        )
        values = {
            name: _quantity(getattr(self, name), unit, name, ndim, dtype=self.dtype)
            for name, unit, ndim in (
                ("a0", u.mas / u.nm, 0),
                ("b", u.mas / u.nm, 0),
                ("m_half", u.mag, 0),
                ("magnitude_range", u.mag, 1),
                ("zenith_range", u.deg, 1),
            )
        }
        magnitude, angles = (
            values["magnitude_range"].value,
            values["zenith_range"].value,
        )
        if (
            magnitude.shape != (2,)
            or angles.shape != (2,)
            or magnitude[0] >= magnitude[1]
            or not 0 <= angles[0] < angles[1] < 90
        ):
            raise ValueError("increasing measured magnitude/zenith ranges required")
        if not magnitude[0] < values["m_half"].value < magnitude[1]:
            raise ValueError("half-response magnitude must lie inside measured range")
        amplitude = values["a0"].value + values["b"].value * (
            1 / np.cos(np.deg2rad(angles)) - 1
        )
        if np.min(amplitude) <= 0:
            raise ValueError("coma response must be positive over its measured range")
        if not isinstance(self.photometry, CalibrationPhotometry):
            raise TypeError("photometry must be CalibrationPhotometry")
        for name, value in values.items():
            object.__setattr__(self, name, value)
        if any(value is not None for value in (
            self.response_magnitudes, self.response_zeniths, self.higher_order_response
        )):
            mag_grid = _quantity(self.response_magnitudes, u.mag, "response_magnitudes", 1, dtype=self.dtype)
            za_grid = _quantity(self.response_zeniths, u.deg, "response_zeniths", 1, dtype=self.dtype)
            grid = _quantity(self.higher_order_response, u.mas / u.nm, "higher_order_response", 3, dtype=self.dtype)
            for axis, bounds in ((mag_grid.value, magnitude), (za_grid.value, angles)):
                if len(axis) < 2 or np.any(np.diff(axis) <= 0) or not np.array_equal(axis[[0, -1]], bounds):
                    raise ValueError("higher-order response axes must span the measured ranges")
            if grid.shape != (len(za_grid), len(mag_grid), 2):
                raise ValueError("higher-order response grid must contain orders 5 and 7")
            object.__setattr__(self, "response_magnitudes", mag_grid)
            object.__setattr__(self, "response_zeniths", za_grid)
            object.__setattr__(self, "higher_order_response", grid)
            object.__setattr__(self, "_higher_order_interpolator", RegularGridInterpolator(
                (_airmass_offset(za_grid.value), mag_grid.value), grid.value,
            ))

    @property
    def num_orders(self) -> int:
        """Number of fitted coma orders supplied by this calibration."""
        return 1 if self.higher_order_response is None else 3

    def prepare(self, *, dtype: DTypeLike = np.float32) -> ComaResponseModel:
        """Copy runtime coefficients while retaining producer precision.

        Args:
            dtype: Numerical precision, either float32 or float64.

        Returns:
            A separate response model with the same measured range at the requested precision.

        Raises:
            ValueError: If the precision is unsupported or conversion invalidates the calibrated range.
        """
        return replace(
            self,
            dtype=validate_psf_dtype(dtype),
            photometry=replace(self.photometry, dtype=dtype),
        )

    def predict(self, *, magnitude: u.Quantity, zenith_angle: u.Quantity) -> u.Quantity:
        """Return the WFS coma responses in mas/nm OPD.

        Require finite physical magnitude/angle values inside actual measured
        ranges. The caller uses this model's explicit magnitude convention.

        Args:
            magnitude: Magnitude quantities in the calibrated photometric convention.
            zenith_angle: Angular viewing coordinate, broadcast with magnitude.

        Returns:
            Angular WFS tilt per unit coma OPD. Three-order models append an
            axis in order 3, 5, 7 to the broadcast query shape.

        Raises:
            TypeError: If a required physical quantity is missing.
            ValueError: If query values or units are invalid or outside measured range.
        """
        if not isinstance(magnitude, u.Quantity) or not isinstance(
            zenith_angle, u.Quantity
        ):
            raise TypeError("magnitude and zenith_angle must be physical quantities")
        mag, angle = np.broadcast_arrays(
            np.asarray(magnitude.to_value(u.mag), dtype=self.dtype),
            np.asarray(zenith_angle.to_value(u.deg), dtype=self.dtype),
        )
        if any(
            v.dtype.kind not in "fiu" or not np.isfinite(v).all() for v in (mag, angle)
        ):
            raise ValueError("finite real magnitude/angle values required")
        precision = self.grid_precision
        mag = snap_coordinate_range(
            mag,
            self.magnitude_range.value,
            dtype=precision,
            label="coma-response magnitude",
        )
        angle = snap_coordinate_range(
            angle,
            self.zenith_range.value,
            dtype=precision,
            label="coma-response zenith angle",
        )
        airmass = 1 / np.cos(np.deg2rad(angle))
        amplitude = self.a0 + self.b * (airmass - 1)
        primary = (amplitude / (1 + 10 ** (0.4 * (mag - self.m_half.value)))).to(
            u.mas / u.nm
        )
        if self._higher_order_interpolator is None:
            return primary
        higher = self._higher_order_interpolator(
            np.column_stack((_airmass_offset(angle).ravel(), mag.ravel()))
        ).reshape(*mag.shape, 2).astype(self.dtype, copy=False)
        return np.concatenate((primary.value[..., None], higher), axis=-1) * primary.unit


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
    """Standalone response law and immutable regression/fit diagnostics.

    Attributes:
        model: Accepted response law with bounds from actual measured planes.
        diagnostics: Per-plane scalar/matrix/bootstrap estimates and joint-law
            checks. Array dimensions are retained as tuples; undefined optional
            matrix/half uncertainties are None, never invented finite values.
    """

    model: ComaResponseModel
    diagnostics: Mapping

    def __post_init__(self):
        if not isinstance(self.model, ComaResponseModel):
            raise TypeError("model must be ComaResponseModel")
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


def build_coma_calibration(
    measurements: Iterable[ComaCalibrationMeasurements],
    *,
    dtype: DTypeLike = np.float32,
) -> ComaCalibrationResult:
    """Fit coma response from paired wavefront coefficients and measured WFS tilt.

    The primary-only fit estimates scalar and matrix responses and uses
    wavefront and detector-batch diagnostics. The three-order fit estimates
    one scalar per order jointly and reports wavefront bootstrap and split-half
    results. Both fit the primary magnitude–airmass law. When at least three
    other planes are available, they also check the 30-degree primary response.
    That coefficient check is diagnostic for the three-order fit.

    Supply at least three zenith planes with common magnitude values,
    photometry and sensing wavelength. Each plane supplies its resampling seed.

    Args:
        measurements: Compatible paired WFS measurements by zenith plane.
        dtype: Numerical precision, either float32 or float64.

    Returns:
        The fitted response law and fit and resampling diagnostics.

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
        model=model,
        diagnostics={
            "planes": {
                f"{angle:g}": fit for angle, fit in zip(angles, fits, strict=True)
            },
            "joint": joint,
            "bootstrap_seeds": [item.bootstrap_seed for item in measurements],
        },
    )


def save_coma_calibration(
    model: ComaResponseModel | ComaCalibrationResult, path: str | Path
) -> None:
    """Atomically save a JSON-only response model with physical ranges.

    Args:
        model: The fitted response for one or three coma orders and its measured range.
            Pass the calibration result to save its diagnostics with the model.
        path: Destination JSON manifest. Create its parent directories if
            needed. Atomically replace any existing destination.

    Raises:
        TypeError: If the input is not the expected calibration record.
    """
    diagnostics = None
    if isinstance(model, ComaCalibrationResult):
        diagnostics = model.diagnostics
        model = model.model
    if not isinstance(model, ComaResponseModel):
        raise TypeError("model must be ComaResponseModel")
    higher_orders = {}
    if model.num_orders == 3:
        higher_orders["higher_orders"] = {
            "magnitudes": model.response_magnitudes.value.tolist(),
            "zenith_deg": model.response_zeniths.value.tolist(),
            "response_mas_per_nm": model.higher_order_response.value.tolist(),
        }
    save_product(
        path,
        _KIND,
        {
            "precision": model.dtype.name,
            "grid_precision": model.grid_precision.name,
            "producer_precision": None
            if model.producer_dtype is None
            else np.dtype(model.producer_dtype).name,
            "parameters": {
                "a0_mas_per_nm": float(model.a0.value),
                "b_mas_per_nm": float(model.b.value),
                "m_half_mag": float(model.m_half.value),
            },
            "magnitude_range": model.magnitude_range.value.tolist(),
            "zenith_range_deg": model.zenith_range.value.tolist(),
            "photometry": photometry_header(model.photometry),
            "units": {"response": "mas/nm", "magnitude": "mag", "zenith": "deg"},
            **higher_orders,
        },
        diagnostics=diagnostics,
        version=3 if model.num_orders == 3 else 2,
    )


def load_coma_calibration(path: str | Path) -> ComaResponseModel:
    """Load exactly the shared response schema; never search native output trees.

    Args:
        path: Path to the saved JSON manifest.

    Returns:
        The fitted response and its measured range at the stored precision.

    Raises:
        FileNotFoundError: If a required file is missing.
        ValueError: If its schema or numerical contents are invalid.
    """
    header, arrays = load_product(path, _KIND)
    order_resolved = header["version"] == 3
    if (
        arrays is not None
        or (set(header) - {"precision", "producer_precision", "grid_precision"})
        != ({
            "schema",
            "version",
            "parameters",
            "magnitude_range",
            "zenith_range_deg",
            "photometry",
            "units",
        } | ({"higher_orders"} if order_resolved else set()))
        or header["units"]
        != {"response": "mas/nm", "magnitude": "mag", "zenith": "deg"}
        or set(header["parameters"]) != {"a0_mas_per_nm", "b_mas_per_nm", "m_half_mag"}
    ):
        raise ValueError("invalid coma model fields/units")
    coefficients = header["parameters"]
    options = {}
    if order_resolved:
        grid = header["higher_orders"]
        if set(grid) != {"magnitudes", "zenith_deg", "response_mas_per_nm"}:
            raise ValueError("invalid higher-order coma response fields")
        options = {
            "response_magnitudes": grid["magnitudes"] * u.mag,
            "response_zeniths": grid["zenith_deg"] * u.deg,
            "higher_order_response": grid["response_mas_per_nm"] * u.mas / u.nm,
        }
    return ComaResponseModel(
        dtype=header.get("precision", np.float64),
        producer_dtype=header.get("producer_precision"),
        grid_precision=header.get("grid_precision"),
        a0=coefficients["a0_mas_per_nm"] * u.mas / u.nm,
        b=coefficients["b_mas_per_nm"] * u.mas / u.nm,
        m_half=coefficients["m_half_mag"] * u.mag,
        magnitude_range=header["magnitude_range"] * u.mag,
        zenith_range=header["zenith_range_deg"] * u.deg,
        photometry=read_photometry_header(
            header["photometry"], dtype=header.get("precision", np.float64)
        ),
        **options,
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
