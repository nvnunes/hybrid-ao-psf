"""Six pooled covariance functions, rectangular building and portable evaluation."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, field, replace
from functools import partial
from pathlib import Path
from types import MappingProxyType

import numpy as np
from ao_core.models.config import AtmosphereConfig
from ao_core.models.control import FixedGainIntegrator, settling_cut
from astropy import units as u
from numpy.typing import ArrayLike, DTypeLike, NDArray
from scipy.interpolate import RegularGridInterpolator

from ..._io import atomic_output_path
from ..._units import _angle, _quantity
from ..._validation import coarsest_precision, validate_psf_dtype
from ._atmosphere import (
    _atmosphere_from_header,
    _atmosphere_header,
    _nominal_atmosphere,
)
from .config import CovarianceCalibrationSettings
from .contracts import (
    CovarianceTelemetry,
    _controller_at_precision,
    _count,
    _PhysicalRecord,
)
from .contracts import FixedGainIntegrator as _HybridFixedGainIntegrator
from .covariance_grid import rectangular_tables
from .covariance_packing import PackedCovarianceGrid
from .covariance_statistics import (
    FUNCTIONS,
    NORMALIZATION,
    FilterSettings,
    HistoryArrays,
    PooledCovariances,
    component_shape,
    features,
)
from .covariance_validation import (
    BOOTSTRAP_DRAWS,
    BOOTSTRAP_SEED,
    InterpolationDiagnostics,
    joint_query_check,
    pilot_diagnostics,
    precision_report,
)
from .io import validate_calibration_data_precision
from .products import (
    controller_header,
    immutable_metadata,
    json_metadata,
    load_product,
    save_product,
)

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


# Fitted covariance interpolators and physical queries


def _readonly(value, dtype=None):
    value = np.ascontiguousarray(value, dtype=dtype)
    return np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)


class _CovarianceInterpolator:
    """Private canonical-unit evaluator used by numerical diagnostics and queries."""

    def __init__(self, arrays, grid_precision, coma_components, *, packed):
        self.grid_precision = grid_precision
        self.dtype = arrays["C_t_t"].dtype
        self.coma_components = coma_components
        self.packed = packed
        self.arrays = {
            name: _readonly(value) for name, value in arrays.items() if name not in FUNCTIONS
        }
        self.x = self.arrays["x_arcsec"]
        self.y = self.arrays["y_arcsec"]
        self.zeniths = self.arrays["zenith_deg"]
        self.strengths = self.arrays["strengths"]
        self._packed_grids = {}
        self._interpolators = {}
        for name in FUNCTIONS:
            axes = self._axes(name)
            values = arrays[name]
            if packed:
                grid = self._packed_grid(name, axes)
                shape = grid.shape
            else:
                shape = tuple(map(len, axes)) + component_shape(name, coma_components)
            if values.shape != shape or values.dtype != self.dtype or not np.isfinite(values).all():
                raise ValueError(f"invalid normalized covariance table {name}")
            if packed:
                # Packed tables are owned by the loader or precision conversion.
                # Public table access expands independent arrays.
                values.setflags(write=False)
                self.arrays[name] = values
                self._packed_grids[name] = grid
                self._interpolators[name] = partial(grid.evaluate, values)
            else:
                self.arrays[name] = _readonly(values)
                self._interpolators[name] = RegularGridInterpolator(
                    axes, self.arrays[name], bounds_error=True
                )

    def _axes(self, name):
        left, right, _ = FUNCTIONS[name]
        return [self.arrays["airmass"], self.x, self.y, self.x, self.y] + [
            self.strengths
        ] * (left + right)

    def _packed_grid(self, name, axes):
        return PackedCovarianceGrid(
            name, axes, self.arrays["source_mapping"], self.coma_components
        )

    def pack(self):
        if self.packed:
            return self.arrays
        arrays = dict(self.arrays)
        mask = arrays["measured_mask"]
        for name in FUNCTIONS:
            arrays[name] = self._packed_grid(name, self._axes(name)).pack(arrays[name], mask)
        return arrays

    def dense_table(self, name):
        values = self.arrays[name]
        return self._packed_grids[name].expand(values) if self.packed else values

    def evaluate(self, name, coordinates, zenith_deg):
        fields = np.broadcast_arrays(
            np.asarray(zenith_deg, self.dtype),
            *[np.asarray(x, self.dtype) for x in coordinates],
        )
        if any(not np.isfinite(x).all() for x in fields):
            raise ValueError("covariance query must be finite")
        za, *args = fields
        za_bound = (
            2
            * np.finfo(self.grid_precision).eps
            * max(1.0, abs(float(self.zeniths[0])), abs(float(self.zeniths[-1])))
        )
        if np.any(za < self.zeniths[0] - za_bound) or np.any(
            za > self.zeniths[-1] + za_bound
        ):
            raise ValueError("zenith outside calibrated range")
        za = np.clip(za, self.zeniths[0], self.zeniths[-1])
        names = (
            ["x1", "y1", "x2", "y2"]
            + (["b1"] if FUNCTIONS[name][0] else [])
            + (["b2"] if FUNCTIONS[name][1] else [])
        )
        axes = self._axes(name)[1:]
        for index, (label, value, axis) in enumerate(
            zip(names, args, axes, strict=True)
        ):
            bound = (
                2
                * np.finfo(self.grid_precision).eps
                * max(1.0, abs(float(axis[0])), abs(float(axis[-1])))
            )
            if np.any(value < axis[0] - bound) or np.any(value > axis[-1] + bound):
                raise ValueError(
                    f"covariance query outside calibrated {label} range [{axis[0]}, {axis[-1]}]"
                )
            args[index] = np.clip(value, axis[0], axis[-1])
        points = np.column_stack(
            [
                np.clip(
                    1 / np.cos(np.deg2rad(za)),
                    self.arrays["airmass"][0],
                    self.arrays["airmass"][-1],
                ).reshape(-1),
                *[x.reshape(-1) for x in args],
            ]
        )
        result = np.asarray(
            self._interpolators[name](points), dtype=self.dtype
        ).reshape(*za.shape, *component_shape(name, self.coma_components))
        left, right, _ = FUNCTIONS[name]
        scaling = 1
        if left:
            scaling = args[4]
        if right:
            scaling = scaling * args[5 if left else 4]
        return result / np.asarray(scaling, dtype=self.dtype)[..., None, None]

    def __getattr__(self, name):
        # Only private numerical checks use the six canonical-unit call forms.
        if name in FUNCTIONS:
            return lambda *args, zenith_deg: self.evaluate(name, args, zenith_deg)
        raise AttributeError(name)


class _NormalizedTables(Mapping):
    """Expose each dense table on demand without retaining expanded copies."""

    def __init__(self, interpolator):
        self._interpolator = interpolator

    def __getitem__(self, name):
        _, _, unit = FUNCTIONS[name]
        return u.Quantity(self._interpolator.dense_table(name), u.Unit(unit), copy=False)

    def __iter__(self):
        return iter(FUNCTIONS)

    def __len__(self):
        return len(FUNCTIONS)


@dataclass(frozen=True, init=False, eq=False)
class CovarianceFunctions:
    """Immutable six-function interpolator with physical public inputs and outputs.

    Construction is performed by build_covariance_calibration or the strict
    loader. Queries broadcast Cartesian angular coordinates and dimensionless
    feedback strengths, with a physical zenith angle. Outputs have shape
    ``(..., 2, 2)`` for tilt axes. A coma axis has two components for primary
    coma or six in order ``(3x, 3y, 5x, 5y, 7x, 7y)``. Queries stay within
    the calibrated domain. Feedback normalization is undone after rectangular
    interpolation in airmass.
    """

    _interpolator: _CovarianceInterpolator
    _controller: FixedGainIntegrator
    _discard: int
    _producer_dtype: np.dtype | None
    _grid_precision: np.dtype
    _atmosphere: AtmosphereConfig | None

    def __init__(self):
        raise TypeError(
            "Use build_covariance_calibration or load_covariance_calibration"
        )

    @classmethod
    def _from_arrays(
        cls,
        arrays: Mapping[str, NDArray],
        controller: FixedGainIntegrator,
        discard: int,
        producer_dtype: DTypeLike | None = None,
        grid_precision: DTypeLike | None = None,
        *,
        atmosphere: AtmosphereConfig | None = None,
        packed_coma_components: int | None = None,
    ) -> CovarianceFunctions:
        """Validate and own a rectangular interpolator for build, load, and preparation.

        Args:
            arrays: Airmass and zenith-in-degrees axes for the same planes, x/y
                axes in arcseconds, and dimensionless feedback strengths. The
                six normalized tables use axis order ``(airmass, x1, y1, x2, y2,
                [b1], [b2], components1, components2)``. Include a feedback
                axis for each filtered input, in left-to-right order. The
                final axes use two tilt or two or six coma components, with
                units given by ``FUNCTIONS``. The
                ``(x, y)`` measured mask and source-index map identify which
                rectangular grid coordinates come from each measured direction.
            controller: Fixed integrator used to measure all planes.
            discard: Number of settling frames removed from each history.
            producer_dtype: Original calibration precision, if recorded.
            grid_precision: Coarsest precision already retained for grid
                comparisons. The interpolator uses the coarsest of this, producer
                precision, and the current table dtype.
            atmosphere: Complete nominal zenith profile, if recorded.
            packed_coma_components: Coma axis size for an owned packed array bank.
                Omit for dense tables.

        Returns:
            A provider with read-only array copies and interpolators at the
            precision of the supplied covariance tables.

        Raises:
            ValueError: If grid ranges, mapping, table shapes, precision, or
                settling metadata are inconsistent.
        """
        dtype = validate_psf_dtype(arrays["C_t_t"].dtype)
        if set(arrays) != set(FUNCTIONS) | {
            "x_arcsec",
            "y_arcsec",
            "strengths",
            "zenith_deg",
            "airmass",
            "measured_mask",
            "source_mapping",
        }:
            raise ValueError("unexpected covariance interpolation arrays")
        for key in ("x_arcsec", "y_arcsec", "strengths", "zenith_deg", "airmass"):
            axis = arrays[key]
            if (
                axis.ndim != 1
                or not len(axis)
                or not np.isfinite(axis).all()
                or np.any(np.diff(axis) <= 0)
            ):
                raise ValueError(f"invalid covariance axis {key}")
        b = arrays["strengths"]
        za = arrays["zenith_deg"]
        if (
            len(b) < 2
            or np.any(b <= 0)
            or np.any(za < 0)
            or np.any(za >= 90)
            or len(arrays["x_arcsec"]) < 2
            or len(arrays["y_arcsec"]) < 2
        ):
            raise ValueError("invalid covariance spatial/feedback/zenith ranges")
        grid_precision = coarsest_precision(dtype, producer_dtype, grid_precision)
        if not np.allclose(
            arrays["airmass"],
            1 / np.cos(np.deg2rad(za)),
            rtol=max(1e-12, 4 * np.finfo(grid_precision).eps),
            atol=0,
        ):
            raise ValueError("airmass and zenith axes disagree")
        FilterSettings(tuple(b), controller.gain, controller.delay, discard)
        shape = (len(arrays["x_arcsec"]), len(arrays["y_arcsec"]))
        mapping, mask = arrays["source_mapping"], arrays["measured_mask"]
        if (
            mapping.shape != shape
            or mask.shape != shape
            or mapping.dtype.kind not in "iu"
            or mask.dtype != bool
        ):
            raise ValueError("invalid rectangular source mapping")
        count = int(mask.sum())
        if (
            count < 1
            or not np.array_equal(np.sort(mapping[mask]), np.arange(count))
            or np.any(mapping < 0)
            or np.any(mapping >= count)
        ):
            raise ValueError("source mapping must reference actual measured directions")
        packed = packed_coma_components is not None
        coma_axis = (
            (packed_coma_components,) if packed else arrays["C_Tc_Tc"].shape[-1:]
        )
        if coma_axis not in ((2,), (6,)):
            raise ValueError("covariance tables require 2 or 6 coma components")
        (coma_components,) = coma_axis
        result = object.__new__(cls)
        object.__setattr__(result, "_grid_precision", grid_precision)
        object.__setattr__(
            result,
            "_interpolator",
            _CovarianceInterpolator(arrays, grid_precision, coma_components, packed=packed),
        )
        object.__setattr__(
            result, "_controller", _controller_at_precision(controller, dtype)
        )
        object.__setattr__(result, "_discard", discard)
        object.__setattr__(
            result,
            "_producer_dtype",
            None if producer_dtype is None else validate_psf_dtype(producer_dtype),
        )
        object.__setattr__(result, "_atmosphere", atmosphere)
        return result

    @property
    def atmosphere(self) -> AtmosphereConfig | None:
        """Return the nominal zenith atmosphere of the calibration, when recorded."""
        return None if self._atmosphere is None else replace(self._atmosphere)

    @property
    def dtype(self) -> np.dtype:
        """Numerical precision of this loaded or prepared interpolator."""
        return self._interpolator.dtype

    @property
    def producer_dtype(self) -> np.dtype | None:
        """Recorded calibration precision, or None for older unlabelled products."""
        return self._producer_dtype

    @property
    def grid_precision(self) -> np.dtype:
        """Coarsest coordinate precision retained through preparation and loading."""
        return self._grid_precision

    @property
    def controller(self) -> FixedGainIntegrator:
        """Return the fixed numerical controller shared by every calibrated plane."""
        return self._controller

    @property
    def discard(self) -> int:
        """Return the common settling cut in saved frames."""
        return self._discard

    @property
    def zenith_angles(self) -> u.Quantity:
        """Return the measured zenith angles, in degrees."""
        return u.Quantity(self._interpolator.zeniths, u.deg, copy=False)

    @property
    def x(self) -> u.Quantity:
        """Return the rectangular Cartesian x coordinates, in arcseconds."""
        return u.Quantity(self._interpolator.x, u.arcsec, copy=False)

    @property
    def y(self) -> u.Quantity:
        """Return the rectangular Cartesian y coordinates, in arcseconds."""
        return u.Quantity(self._interpolator.y, u.arcsec, copy=False)

    @property
    def feedback(self) -> np.ndarray:
        """Return immutable increasing scalar feedback grid points."""
        return self._interpolator.strengths.view()

    @property
    def coma_components(self) -> int:
        """Number of coma coefficients, in radial-order then x/y order."""
        return self._interpolator.coma_components

    @property
    def normalized_tables(self) -> Mapping[str, u.Quantity]:
        """Return immutable tables multiplied by one strength per filtered input.

        Axis order is airmass,x1,y1,x2,y2,optional b1/b2,axis1,axis2.
        Arrays use mas squared, nm squared OPD or mas*nm as appropriate.
        A packed model expands each requested table for inspection.
        """
        return _NormalizedTables(self._interpolator)

    def prepare(self, *, dtype: DTypeLike = np.float32) -> CovarianceFunctions:
        """Copy runtime arrays without rewriting the source or producer record.

        Args:
            dtype: Float32 or float64 for query calculations.

        Returns:
            A separate provider with the same grid and controller.

        Raises:
            ValueError: If the precision is unsupported or rounding collapses
                the calibrated grid.
        """
        dtype = validate_psf_dtype(dtype)
        arrays = {
            name: value.astype(dtype) if value.dtype.kind == "f" else value.copy()
            for name, value in self._interpolator.arrays.items()
        }
        return self._from_arrays(
            arrays,
            replace(self.controller, dtype=dtype),
            self.discard,
            self.producer_dtype,
            self.grid_precision,
            atmosphere=self.atmosphere,
            packed_coma_components=self.coma_components if self._interpolator.packed else None,
        )

    def _evaluate(self, name, coordinates, zenith_angle):
        if not all(
            isinstance(value, u.Quantity) for value in coordinates[:4]
        ) or not isinstance(zenith_angle, u.Quantity):
            raise TypeError(
                "field coordinates and zenith angle must be physical quantities"
            )
        feedback = [
            value.to_value(u.one) if isinstance(value, u.Quantity) else value
            for value in coordinates[4:]
        ]
        args = [value.to_value(u.arcsec) for value in coordinates[:4]] + feedback
        if any(
            np.asarray(value).dtype.kind not in "fiu"
            for value in [*args, zenith_angle.value]
        ):
            raise ValueError("covariance coordinates and feedback must be real")
        return self._interpolator.evaluate(
            name, args, zenith_angle.to_value(u.deg)
        ) * u.Unit(FUNCTIONS[name][2])

    def C_t_t(
        self,
        x1: u.Quantity,
        y1: u.Quantity,
        x2: u.Quantity,
        y2: u.Quantity,
        *,
        zenith_angle: u.Quantity,
    ) -> u.Quantity:
        """Return unfiltered atmospheric tilt covariance, in mas squared.

        Args:
            x1: First field direction's x-coordinate in angular units.
            y1: First field direction's y-coordinate in angular units.
            x2: Second field direction's x-coordinate in angular units.
            y2: Second field direction's y-coordinate in angular units.
            zenith_angle: Measurement zenith angle in angular units.

        Returns:
            Covariance in square milliarcseconds, with shape
            ``(*broadcast_shape, 2, 2)``. Matrix rows and columns
            follow the x/y components of their directions.

        Raises:
            TypeError: If field coordinates or zenith angle lack physical quantities.
            ValueError: If inputs cannot broadcast or are outside calibrated range.
        """
        return self._evaluate("C_t_t", [x1, y1, x2, y2], zenith_angle)

    def C_Tc_Tc(
        self,
        x1: u.Quantity,
        y1: u.Quantity,
        x2: u.Quantity,
        y2: u.Quantity,
        b1: ArrayLike | u.Quantity,
        b2: ArrayLike | u.Quantity,
        *,
        zenith_angle: u.Quantity,
    ) -> u.Quantity:
        """Return filtered coma covariance, in nm squared OPD.

        Args:
            x1: First field direction's x-coordinate in angular units.
            y1: First field direction's y-coordinate in angular units.
            x2: Second field direction's x-coordinate in angular units.
            y2: Second field direction's y-coordinate in angular units.
            b1: Dimensionless loop feedback for the first direction.
            b2: Dimensionless loop feedback for the second direction.
            zenith_angle: Measurement zenith angle in angular units.

        Returns:
            Covariance in square nanometres of OPD, with shape
            ``(*broadcast_shape, n_coma, n_coma)``. Matrix rows and columns
            follow the coma components of their directions.

        Raises:
            TypeError: If field coordinates or zenith angle lack physical quantities.
            ValueError: If inputs cannot broadcast or are outside calibrated range.
        """
        return self._evaluate("C_Tc_Tc", [x1, y1, x2, y2, b1, b2], zenith_angle)

    def C_t_Tc(
        self,
        x1: u.Quantity,
        y1: u.Quantity,
        x2: u.Quantity,
        y2: u.Quantity,
        b2: ArrayLike | u.Quantity,
        *,
        zenith_angle: u.Quantity,
    ) -> u.Quantity:
        """Return atmospheric tilt versus filtered coma covariance, in mas*nm.

        Args:
            x1: First field direction's x-coordinate in angular units.
            y1: First field direction's y-coordinate in angular units.
            x2: Second field direction's x-coordinate in angular units.
            y2: Second field direction's y-coordinate in angular units.
            b2: Dimensionless loop feedback for the second direction.
            zenith_angle: Measurement zenith angle in angular units.

        Returns:
            Covariance in milliarcseconds times nanometres of OPD, with shape
            ``(*broadcast_shape, 2, n_coma)``. Matrix rows are tilt x/y.
            Columns follow the coma order as described above.

        Raises:
            TypeError: If field coordinates or zenith angle lack physical quantities.
            ValueError: If inputs cannot broadcast or are outside calibrated range.
        """
        return self._evaluate("C_t_Tc", [x1, y1, x2, y2, b2], zenith_angle)

    def C_Tt_Tc(
        self,
        x1: u.Quantity,
        y1: u.Quantity,
        x2: u.Quantity,
        y2: u.Quantity,
        b1: ArrayLike | u.Quantity,
        b2: ArrayLike | u.Quantity,
        *,
        zenith_angle: u.Quantity,
    ) -> u.Quantity:
        """Return filtered tilt versus filtered coma covariance, in mas*nm.

        Args:
            x1: First field direction's x-coordinate in angular units.
            y1: First field direction's y-coordinate in angular units.
            x2: Second field direction's x-coordinate in angular units.
            y2: Second field direction's y-coordinate in angular units.
            b1: Dimensionless loop feedback for the first direction.
            b2: Dimensionless loop feedback for the second direction.
            zenith_angle: Measurement zenith angle in angular units.

        Returns:
            Covariance in milliarcseconds times nanometres of OPD, with shape
            ``(*broadcast_shape, 2, n_coma)``. Matrix rows are tilt x/y.
            Columns follow the coma components of the second direction.

        Raises:
            TypeError: If field coordinates or zenith angle lack physical quantities.
            ValueError: If inputs cannot broadcast or are outside calibrated range.
        """
        return self._evaluate("C_Tt_Tc", [x1, y1, x2, y2, b1, b2], zenith_angle)

    def C_Tt_Tt(
        self,
        x1: u.Quantity,
        y1: u.Quantity,
        x2: u.Quantity,
        y2: u.Quantity,
        b1: ArrayLike | u.Quantity,
        b2: ArrayLike | u.Quantity,
        *,
        zenith_angle: u.Quantity,
    ) -> u.Quantity:
        """Return filtered atmospheric tilt covariance, in mas squared.

        Args:
            x1: First field direction's x-coordinate in angular units.
            y1: First field direction's y-coordinate in angular units.
            x2: Second field direction's x-coordinate in angular units.
            y2: Second field direction's y-coordinate in angular units.
            b1: Dimensionless loop feedback for the first direction.
            b2: Dimensionless loop feedback for the second direction.
            zenith_angle: Measurement zenith angle in angular units.

        Returns:
            Covariance in square milliarcseconds, with shape
            ``(*broadcast_shape, 2, 2)``. Matrix rows follow the first direction's
            x/y components and columns follow the second's.

        Raises:
            TypeError: If field coordinates or zenith angle lack physical quantities.
            ValueError: If inputs cannot broadcast or are outside calibrated range.
        """
        return self._evaluate("C_Tt_Tt", [x1, y1, x2, y2, b1, b2], zenith_angle)

    def C_t_Tt(
        self,
        x1: u.Quantity,
        y1: u.Quantity,
        x2: u.Quantity,
        y2: u.Quantity,
        b2: ArrayLike | u.Quantity,
        *,
        zenith_angle: u.Quantity,
    ) -> u.Quantity:
        """Return atmospheric tilt versus filtered tilt covariance, in mas squared.

        Args:
            x1: First field direction's x-coordinate in angular units.
            y1: First field direction's y-coordinate in angular units.
            x2: Second field direction's x-coordinate in angular units.
            y2: Second field direction's y-coordinate in angular units.
            b2: Dimensionless loop feedback for the second direction.
            zenith_angle: Measurement zenith angle in angular units.

        Returns:
            Covariance in square milliarcseconds, with shape
            ``(*broadcast_shape, 2, 2)``. Matrix rows follow the first direction's
            x/y components and columns follow the second's.

        Raises:
            TypeError: If field coordinates or zenith angle lack physical quantities.
            ValueError: If inputs cannot broadcast or are outside calibrated range.
        """
        return self._evaluate("C_t_Tt", [x1, y1, x2, y2, b2], zenith_angle)


# Build a multi-zenith interpolator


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
    arrays = {}
    grid_checks = []
    diagnostics = []
    for index, plane in enumerate(planes):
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
        rectangular = rectangular_tables(
            {
                **{name: value.value for name, value in plane.tables.items()},
                "positions_arcsec": plane.positions.value,
                "strengths": np.array(plane.settings.feedback, dtype=plane.dtype),
            }
        )
        if index == 0:
            arrays.update({name: value for name, value in rectangular.items() if name not in FUNCTIONS})
            arrays.update({
                name: np.empty((len(planes), *rectangular[name].shape), dtype=dtype)
                for name in FUNCTIONS
            })
        for name in FUNCTIONS:
            arrays[name][index] = rectangular[name]
        del rectangular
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
    # Keep only the sampled checks while the interpolator takes its array copies.
    del planes, first, plane, tables
    arrays.update(zenith_deg=angles, airmass=1 / np.cos(np.deg2rad(angles)))
    model = CovarianceFunctions._from_arrays(
        arrays, controller, discard, dtype, coordinate_precision, atmosphere=atmosphere,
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
            "array_bytes": sum(value.nbytes for value in arrays.values()),
            "joint_query": joint_query_check(model._interpolator),
            "plane_diagnostics": diagnostics,
        },
    )


# Save and load fitted interpolators


def save_covariance_calibration(
    model: CovarianceFunctions | CovarianceCalibrationResult, path: str | Path
) -> None:
    """Save the covariance model as a manifest and packed array file.

    Args:
        model: Fitted covariance interpolators to save.
            Pass the calibration result to save its diagnostics with the model.
        path: Destination JSON manifest. The companion array file is stored
            beside it. The manifest is replaced after saving the array file.

    Raises:
        TypeError: If model is not a CovarianceFunctions interpolator.
    """
    diagnostics = None
    if isinstance(model, CovarianceCalibrationResult):
        diagnostics = model.diagnostics
        model = model.model
    if not isinstance(model, CovarianceFunctions):
        raise TypeError("model must be CovarianceFunctions")
    metadata = {
        "coma_components": model.coma_components,
        "units": _UNITS,
        "precision": model.dtype.name,
        "grid_precision": model.grid_precision.name,
        "producer_precision": None if model.producer_dtype is None else model.producer_dtype.name,
        "normalization": NORMALIZATION,
        "controller": controller_header(model.controller),
        "discard": model.discard,
    }
    if model.atmosphere is not None:
        metadata["atmosphere"] = _atmosphere_header(model.atmosphere)
    save_product(
        path, _KIND, metadata, model._interpolator.pack(), diagnostics=diagnostics,
        version=4,
    )


def load_covariance_calibration(path: str | Path) -> CovarianceFunctions:
    """Load a strict immutable interpolator without source histories or E2E software.

    Args:
        path: JSON manifest identifying the companion array file.

    Returns:
        The fitted covariance interpolators in its stored precision.

    Raises:
        FileNotFoundError: If the manifest or array file is missing.
        ValueError: If schema, array file identity, units or ranges are invalid.
    """
    header, arrays = load_product(path, _KIND)
    packed = header["version"] == 4
    expected = {
        "schema",
        "version",
        "array_file",
        "array_file_sha256",
        "units",
        "normalization",
        "controller",
        "discard",
    }
    if packed:
        expected.add("coma_components")
    if (
        (set(header) - {"precision", "producer_precision", "grid_precision", "atmosphere"})
        != expected
        or header["units"] != _UNITS
        or header["normalization"] != NORMALIZATION
        or set(header["controller"]) != {"gain", "delay", "frame_rate_hz"}
    ):
        raise ValueError("invalid covariance product fields, units or normalization")
    dtype = validate_psf_dtype(header.get("precision", arrays["C_t_t"].dtype))
    if dtype != arrays["C_t_t"].dtype:
        raise ValueError("covariance array file precision disagrees with header")
    if packed:
        components = header["coma_components"]
        if type(components) is not int or components not in (2, 6):
            raise ValueError("packed covariance requires 2 or 6 coma components")
    elif arrays["C_Tc_Tc"].shape[-1:] != (6 if header["version"] == 3 else 2,):
        raise ValueError("covariance array layout disagrees with product version")
    controller = _HybridFixedGainIntegrator(
        dtype=dtype,
        gain=header["controller"]["gain"],
        delay=header["controller"]["delay"],
        frame_rate=header["controller"]["frame_rate_hz"] * u.Hz,
    )
    _count(header["discard"], "discard", 0)
    return CovarianceFunctions._from_arrays(
        arrays,
        controller,
        header["discard"],
        header.get("producer_precision"),
        header.get("grid_precision"),
        atmosphere=_atmosphere_from_header(header["atmosphere"]) if "atmosphere" in header else None,
        packed_coma_components=components if packed else None,
    )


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
            **asdict(measurements.settings),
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
