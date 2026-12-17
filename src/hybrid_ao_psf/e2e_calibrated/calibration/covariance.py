"""Six pooled covariance functions, rectangular building and portable evaluation."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType

import numpy as np
from ao_core.models.config import AtmosphereConfig
from ao_core.models.control import FixedGainIntegrator, settling_cut
from astropy import units as u
from numpy.typing import DTypeLike

from ..._io import atomic_output_path
from ..._units import _angle, _quantity
from ..._validation import coarsest_precision, validate_psf_dtype
from ...fitted._atmosphere import (
    _nominal_atmosphere,
)
from ...fitted.contracts import FixedGainIntegrator as _HybridFixedGainIntegrator
from ...fitted.contracts import _controller_at_precision, _count
from ...fitted.covariance import (
    CovarianceFunctions,
)
from ...fitted.covariance import (
    save_covariance_calibration as save_covariance_calibration_product,
)
from ...fitted.covariance_grid import (
    FUNCTIONS,
    FilterSettings,
    component_shape,
)
from ...fitted.products import (
    controller_header,
    immutable_metadata,
    json_metadata,
)
from .config import CovarianceCalibrationSettings
from .contracts import CovarianceTelemetry, _PhysicalRecord
from .covariance_statistics import HistoryArrays, PooledCovariances, features
from .covariance_validation import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    InterpolationDiagnostics,
    joint_query_check,
    pilot_diagnostics,
    precision_report,
)
from .io import validate_calibration_data_precision

_KIND = "hybrid-ao-psf-covariance-functions"
_MEASUREMENTS = "hybrid-ao-psf-covariance-measurements"
_UNITS = {name: spec[2] for name, spec in FUNCTIONS.items()}


# Measured covariance planes


@dataclass(frozen=True, kw_only=True, eq=False)
class CovarianceCalibrationMeasurements(_PhysicalRecord):
    """One numerical covariance plane, independent of native source layout.

    Attributes:
        dtype: Real calculation/state precision, float32 by default or float64.
        zenith_angle: Viewing angle in [0,90) degrees.
        positions: Cartesian angular directions, (directions,2).
        controller: Fixed gain/delay/frame rate used for every independent reset.
        settings: Feedback grid points and settling settings.
        discard: Common discarded frame count for all six functions.
        frames: Input frames per independent realization, before discard.
        realizations: Actual number of equally weighted histories.
        tables: Six physical covariance arrays, in direction1,direction2,
            optional feedback1/feedback2,axis1,axis2 order. Tilt uses angular
            units; coma coefficients use unit-pupil-RMS OPD length.
        diagnostics: Immutable numerical, interpolation and sampling diagnostics.

    The population estimator uses one pooled mean across all retained frames
    and realizations. Arrays and stored unit metadata cannot be mutated.
    """

    zenith_angle: u.Quantity
    positions: u.Quantity
    controller: FixedGainIntegrator
    settings: CovarianceCalibrationSettings
    discard: int
    frames: int
    realizations: int
    tables: Mapping[str, u.Quantity]
    diagnostics: Mapping
    dtype: DTypeLike = field(default=np.float32, kw_only=True)

    def __post_init__(self):
        object.__setattr__(self, "dtype", validate_psf_dtype(self.dtype))
        angle = _angle(self.zenith_angle, dtype=self.dtype)
        positions = _quantity(
            self.positions, u.arcsec, "positions", 2, dtype=self.dtype
        )
        if positions.shape[1] != 2 or len(np.unique(positions.value, axis=0)) != len(
            positions
        ):
            raise ValueError("distinct positions (directions,2) required")
        if not isinstance(self.controller, FixedGainIntegrator) or not isinstance(
            self.settings, CovarianceCalibrationSettings
        ):
            raise TypeError("typed controller and covariance settings required")
        object.__setattr__(
            self, "controller", _controller_at_precision(self.controller, self.dtype)
        )
        # Retain only the controls applied to these measured covariances.
        settings = self.settings
        object.__setattr__(
            self, "settings", CovarianceCalibrationSettings(
                feedback=settings.feedback,
                settling_tolerance=settings.settling_tolerance,
                maximum_discard=settings.maximum_discard,
            ),
        )
        _count(self.frames, "frames", 3)
        _count(self.realizations, "realizations")
        _count(self.discard, "discard", 0)
        window, _ = _window(self.controller, self.settings)
        if self.discard != window.discard or self.frames - self.discard < 3:
            raise ValueError("covariance plane must use its common settled window")
        if set(self.tables) != set(FUNCTIONS):
            raise ValueError("exactly six covariance functions required")
        coma_axis = np.shape(self.tables["C_Tc_Tc"])[-1:]
        if coma_axis not in ((2,), (6,)):
            raise ValueError("covariance tables require 2 or 6 coma components")
        (coma_components,) = coma_axis
        tables = {}
        for name, (left, right, unit) in FUNCTIONS.items():
            shape = (
                (len(positions), len(positions))
                + ((len(self.settings.feedback),) if left else ())
                + ((len(self.settings.feedback),) if right else ())
                + component_shape(name, coma_components)
            )
            value = _quantity(
                self.tables[name], u.Unit(unit), name, len(shape), dtype=self.dtype
            )
            if value.shape != shape:
                raise ValueError(
                    f"incorrect covariance table shape for {name}: expected {shape}"
                )
            tables[name] = value
        for name, value in (
            ("zenith_angle", angle),
            ("positions", positions),
            ("tables", MappingProxyType(tables)),
            ("diagnostics", immutable_metadata(self.diagnostics)),
        ):
            object.__setattr__(self, name, value)

    def __getattribute__(self, name):
        value = super().__getattribute__(name)
        if name == "tables":
            return MappingProxyType({key: item.view() for key, item in value.items()})
        return value


# Measure covariance planes


def _window(controller, settings):
    cut, envelope = settling_cut(
        controller.gain,
        controller.delay,
        settings.feedback,
        tolerance=settings.settling_tolerance,
        maximum=settings.maximum_discard,
        dtype=controller.dtype,
    )
    return FilterSettings(
        settings.feedback, controller.gain, controller.delay, cut
    ), envelope


def _sampling_moments(
    filtered_histories: tuple[np.ndarray, np.ndarray, np.ndarray],
    direction_indices: np.ndarray,
    feedback_indices: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Retain per-realization moments on a bounded grid for sampling checks."""
    tilt, filtered_tilt, filtered_coma = (
        history[direction_indices] for history in filtered_histories
    )
    num_frames = tilt.shape[-1]
    vectors = np.concatenate(
        [
            tilt.reshape(-1, num_frames),
            filtered_tilt[:, feedback_indices].reshape(-1, num_frames),
            filtered_coma[:, feedback_indices].reshape(-1, num_frames),
        ]
    )
    mean = vectors.mean(axis=-1)
    centred = vectors - mean[:, None]
    return centred @ centred.T / num_frames, mean


def measure_covariance_calibration(
    telemetry: CovarianceTelemetry,
    controller: FixedGainIntegrator,
    *,
    settings: CovarianceCalibrationSettings | None = None,
    dtype: DTypeLike = np.float32,
) -> CovarianceCalibrationMeasurements:
    """Measure six functions from aligned histories with independent LO resets.

    Validate cadence and the common settling window before processing. Preserve
    equal realization weights, population divisors, all x/y and direction cross
    terms and one pooled retained-sample mean. Report bounded same-realization
    interpolation errors and whole-realization sampling uncertainty separately.
    No native modules, files or instrument metadata are required.

    Args:
        telemetry: Aligned atmospheric tilt and residual coma for independent
            realizations of one zenith plane.
        controller: Fixed gain, delay and frame rate of the sampled system.
        settings: Feedback grid and settling and sampling controls. Uses
            CovarianceCalibrationSettings defaults when omitted.
        dtype: Precision of filtering, measurement and output.

    Returns:
        Six measured covariance tables and diagnostics for the plane.

    Raises:
        TypeError: If inputs are not the required typed records.
        ValueError: If cadence, settling or numerical checks fail.
    """
    if not isinstance(telemetry, CovarianceTelemetry) or not isinstance(
        controller, FixedGainIntegrator
    ):
        raise TypeError("typed telemetry and controller required")
    dtype = validate_psf_dtype(dtype)
    controller = replace(controller, dtype=dtype)
    settings = CovarianceCalibrationSettings() if settings is None else settings
    if not isinstance(settings, CovarianceCalibrationSettings):
        raise TypeError("typed covariance settings required")
    if telemetry.frame_rate != controller.frame_rate:
        raise ValueError("telemetry and controller frame rates differ")
    window, _ = _window(controller, settings)
    if telemetry.tilt.shape[1] - window.discard < 3:
        raise ValueError("insufficient frames after simulation settling")

    def histories():
        for index in range(len(telemetry.tilt)):
            yield HistoryArrays(
                np.asarray(
                    telemetry.tilt[index].to_value(u.mas), dtype=dtype
                ).transpose(1, 2, 0),
                np.asarray(telemetry.coma[index].to_value(u.nm), dtype=dtype).transpose(
                    1, 2, 0
                ),
                np.asarray(telemetry.positions.to_value(u.arcsec), dtype=dtype),
            )

    # The pilot consumes at most two histories; full histories are not duplicated.
    import itertools

    pilot = pilot_diagnostics(
        list(itertools.islice(histories(), 2)),
        window,
        tolerance=settings.settling_tolerance,
        maximum=settings.maximum_discard,
    )
    accumulator = PooledCovariances()
    grams = []
    means = []
    interpolation = None
    direction_count = len(telemetry.positions)
    direction_indices = np.linspace(
        0, direction_count - 1, min(3, direction_count), dtype=int
    )
    feedback_count = len(window.strengths)
    feedback_indices = sorted({0, feedback_count // 2, feedback_count - 1})
    for source in histories():
        if interpolation is None:
            interpolation = InterpolationDiagnostics(source, window)
        filtered_histories = features(source, window)
        accumulator.add(filtered_histories)
        interpolation.add(source)
        gram, mean = _sampling_moments(
            filtered_histories, direction_indices, feedback_indices
        )
        grams.append(gram)
        means.append(mean)
    tables = accumulator.tables()
    diagnostics = {
        "pilot": pilot,
        "ph_count": len(telemetry.tilt),
        "native_table_bytes": sum(a.nbytes for a in tables.values()),
        "interpolation": interpolation.report(),
        "precision": precision_report(
            np.array(grams),
            np.array(means),
            direction_count=len(direction_indices),
            strength_count=len(feedback_indices),
        ),
    }
    for name in ("C_t_t", "C_Tc_Tc", "C_Tt_Tt"):
        table = tables[name]
        transpose = (
            table.transpose(1, 0, 3, 2, 5, 4)
            if table.ndim == 6
            else table.transpose(1, 0, 3, 2)
        )
        diagnostics[name + "_transpose_max_abs"] = float(np.max(abs(table - transpose)))
        if np.linalg.norm(table - transpose) > max(
            1e-12, 16 * np.finfo(dtype).eps
        ) * max(np.linalg.norm(table), np.finfo(float).tiny):
            raise ValueError(f"covariance transpose identity failed for {name}")
    return CovarianceCalibrationMeasurements(
        dtype=dtype,
        zenith_angle=telemetry.zenith_angle,
        positions=telemetry.positions,
        controller=controller,
        settings=settings,
        discard=window.discard,
        frames=telemetry.tilt.shape[1],
        realizations=len(telemetry.tilt),
        tables={
            name: values * u.Unit(FUNCTIONS[name][2]) for name, values in tables.items()
        },
        diagnostics=diagnostics,
    )


@dataclass(frozen=True, kw_only=True)
class CovarianceCalibrationResult:
    """Standalone covariance build output, without implicit saving.

    Attributes:
        model: Immutable combined multi-zenith six-function interpolator.
        diagnostics: Grid point errors, joint covariance checks and per-plane diagnostics.
    """

    model: CovarianceFunctions
    diagnostics: Mapping

    def __post_init__(self):
        if not isinstance(self.model, CovarianceFunctions):
            raise TypeError("model must be CovarianceFunctions")
        object.__setattr__(self, "diagnostics", immutable_metadata(self.diagnostics))


def build_covariance_calibration(
    planes: Iterable[CovarianceCalibrationMeasurements],
    *,
    dtype: DTypeLike = np.float32,
    atmosphere: AtmosphereConfig | None = None,
) -> CovarianceCalibrationResult:
    """Combine compatible measured planes into rectangular covariance interpolators.

    Require the same directions, cadence, controller, feedback and settled window;
    realization counts may differ. Fill corners from the nearest measured point,
    normalize by feedback and interpolate in airmass.
    Native metadata and sources are neither inspected nor retained.

    Args:
        planes: Measurements with distinct zenith angles and compatible grids.
        dtype: Float32 or float64 for fitted state and queries.
        atmosphere: Complete nominal zenith atmosphere shared by the measured
            planes. Omit for measurements without a physical profile.

    Returns:
        A read-only six-function interpolator and numerical validation diagnostics.

    Raises:
        ValueError: If measurements conflict, precision is unsupported or
            interpolation fails to reproduce values at grid points.
    """
    if atmosphere is not None:
        atmosphere = _nominal_atmosphere(atmosphere)
    planes = sorted(planes, key=lambda plane: plane.zenith_angle.value)
    if not planes or any(
        not isinstance(plane, CovarianceCalibrationMeasurements) for plane in planes
    ):
        raise ValueError("provide accepted covariance measurement planes")
    dtype = validate_psf_dtype(dtype)
    coordinate_precision = coarsest_precision(dtype, *(plane.dtype for plane in planes))
    planes = [
        plane if plane.dtype == dtype else
        replace(plane, dtype=dtype, controller=replace(plane.controller, dtype=dtype))
        for plane in planes
    ]
    first = planes[0]
    if len({float(p.zenith_angle.value) for p in planes}) != len(planes):
        raise ValueError("duplicate measured zenith planes")
    grid_checks = []
    diagnostics = []
    for plane in planes:
        if (
            not np.array_equal(plane.positions.value, first.positions.value)
            or plane.dtype != first.dtype
            or plane.settings != first.settings
            or plane.controller.gain != first.controller.gain
            or plane.controller.delay != first.controller.delay
            or plane.controller.frame_rate != first.controller.frame_rate
            or plane.frames != first.frames
            or plane.discard != first.discard
            or plane.tables["C_Tc_Tc"].shape != first.tables["C_Tc_Tc"].shape
        ):
            raise ValueError(
                "incompatible covariance directions, timing, controller or measurement settings"
            )
        angle = float(plane.zenith_angle.value)
        points = plane.positions.value
        tables = plane.tables
        for name, (left, right, _) in FUNCTIONS.items():
            samples = []
            for i, j in (
                (0, 0),
                (0, len(points) - 1),
                (len(points) // 2, len(points) // 2),
            ):
                args = [*points[i], *points[j]]
                index = [i, j]
                if left:
                    args.append(plane.settings.feedback[0])
                    index.append(0)
                if right:
                    args.append(plane.settings.feedback[-1])
                    index.append(len(plane.settings.feedback) - 1)
                samples.append((args, tables[name].value[tuple(index)].copy()))
            grid_checks.append((angle, name, samples))
        diagnostics.append(json_metadata(plane.diagnostics))
    angles = np.array([plane.zenith_angle.value for plane in planes], dtype=dtype)
    controller, discard = first.controller, first.discard
    positions = first.positions.value
    feedback = np.array(first.settings.feedback, dtype=dtype)
    samples = ({name: value.value for name, value in plane.tables.items()} for plane in planes)
    del planes, first, plane, tables
    model = CovarianceFunctions.from_samples(
        zenith=angles, positions=positions, feedback=feedback, planes=samples,
        controller=controller, discard=discard, grid_precision=coordinate_precision,
        atmosphere=atmosphere,
    )
    errors = {}
    for angle, name, samples in grid_checks:
        maximum = 0.0
        for query, expected in samples:
            actual = model._interpolator.evaluate(name, query, angle)
            scale = max(float(np.linalg.norm(expected)), np.finfo(float).tiny)
            maximum = max(maximum, float(np.linalg.norm(actual - expected) / scale))
        if maximum > max(1e-12, 16 * np.finfo(dtype).eps):
            raise ValueError(f"interpolation did not reproduce grid values for {name}")
        errors[f"za{angle:g}_{name}"] = maximum
    return CovarianceCalibrationResult(
        model=model,
        diagnostics={
            "grid_point_scaled_errors": errors,
            "za_count": len(angles),
            "array_bytes": sum(value.nbytes for value in model._interpolator.arrays.values()),
            "joint_query": joint_query_check(model._interpolator),
            "plane_diagnostics": diagnostics,
        },
    )


# Save and load fitted interpolators


# Save and load measured planes


def save_covariance_measurements(
    measurements: CovarianceCalibrationMeasurements, path: str | Path
) -> None:
    """Atomically save one measured plane with numerical settings and diagnostics.

    Args:
        measurements: Reusable measurement record for one zenith plane.
        path: Destination NPZ file. An existing file is atomically replaced.

    Raises:
        TypeError: If measurements is not a covariance measurement record.
    """
    if not isinstance(measurements, CovarianceCalibrationMeasurements):
        raise TypeError("unsupported covariance measurement type")
    bootstrap = measurements.diagnostics.get("precision")
    if not isinstance(bootstrap, Mapping):
        bootstrap = {}
    header = {
        "schema": _MEASUREMENTS,
        "version": 3 if measurements.tables["C_Tc_Tc"].shape[-1] == 6 else 2,
        "precision": measurements.dtype.name,
        "units": _UNITS,
        "zenith_angle_deg": float(measurements.zenith_angle.value),
        "controller": controller_header(measurements.controller),
        "settings": {
            "feedback": measurements.settings.feedback,
            "settling_tolerance": measurements.settings.settling_tolerance,
            "maximum_discard": measurements.settings.maximum_discard,
            "bootstrap_draws": bootstrap.get("bootstrap_samples", BOOTSTRAP_DRAWS),
            "seed": bootstrap.get("bootstrap_seed", BOOTSTRAP_SEED),
        },
        "discard": measurements.discard,
        "frames": measurements.frames,
        "realizations": measurements.realizations,
        "diagnostics": json_metadata(measurements.diagnostics),
    }
    arrays = {name: value.value for name, value in measurements.tables.items()}
    with atomic_output_path(Path(path)) as temporary, temporary.open("wb") as stream:
        np.savez_compressed(
            stream,
            __header__=json.dumps(header, allow_nan=False),
            positions_arcsec=measurements.positions.value,
            **arrays,
        )


def load_covariance_measurements(path: str | Path) -> CovarianceCalibrationMeasurements:
    """Load strict reusable numerical measurements; never open native sources.

    Args:
        path: NPZ file produced by the measurement writer.

    Returns:
        The stored measured plane with its precision, settings and diagnostics.

    Raises:
        FileNotFoundError: If the measurements are missing.
        ValueError: If schema, precision or numerical contents are invalid.
    """
    with np.load(Path(path), allow_pickle=False) as saved:
        header = json.loads(str(saved["__header__"]))
        validate_calibration_data_precision(header, saved)
        expected = {
            "schema",
            "version",
            "units",
            "zenith_angle_deg",
            "controller",
            "settings",
            "discard",
            "frames",
            "realizations",
            "diagnostics",
        }
        if (
            set(header)
            != expected | ({"precision"} if header.get("version") in (2, 3) else set())
            or header["schema"] != _MEASUREMENTS
            or type(header["version"]) is not int
            or header["version"] not in (1, 2, 3)
            or header["units"] != _UNITS
            or set(saved.files) != set(FUNCTIONS) | {"__header__", "positions_arcsec"}
        ):
            raise ValueError("invalid covariance measurement schema/units/fields")
        if (header["version"] == 3) != (saved["C_Tc_Tc"].shape[-1:] == (6,)):
            raise ValueError("covariance measurement version and component count disagree")
        dtype = validate_psf_dtype(header.get("precision", saved["C_t_t"].dtype))
        controller = header["controller"]
        if set(controller) != {"gain", "delay", "frame_rate_hz"}:
            raise ValueError("invalid covariance controller fields")
        settings = dict(header["settings"])
        # The file format records how the saved uncertainty report was generated.
        _count(settings.pop("bootstrap_draws", BOOTSTRAP_DRAWS), "bootstrap draw count")
        _count(settings.pop("seed", BOOTSTRAP_SEED), "bootstrap seed", 0)
        return CovarianceCalibrationMeasurements(
            dtype=dtype,
            zenith_angle=header["zenith_angle_deg"] * u.deg,
            positions=saved["positions_arcsec"] * u.arcsec,
            controller=_HybridFixedGainIntegrator(
                dtype=dtype,
                gain=controller["gain"],
                delay=controller["delay"],
                frame_rate=controller["frame_rate_hz"] * u.Hz,
            ),
            settings=CovarianceCalibrationSettings(**settings),
            discard=header["discard"],
            frames=header["frames"],
            realizations=header["realizations"],
            tables={
                name: saved[name] * u.Unit(unit)
                for name, (_, _, unit) in FUNCTIONS.items()
            },
            diagnostics=header["diagnostics"],
        )

def save_covariance_calibration(model: CovarianceFunctions | CovarianceCalibrationResult, path: str | Path) -> None:
    """Save the fitted model and, when supplied, its calibration diagnostics."""
    if isinstance(model, CovarianceCalibrationResult):
        save_covariance_calibration_product(model.model, path, diagnostics=model.diagnostics)
    else:
        save_covariance_calibration_product(model, path)
