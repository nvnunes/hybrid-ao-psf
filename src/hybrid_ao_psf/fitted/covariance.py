"""Six pooled covariance functions, rectangular building and portable evaluation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path

import numpy as np
from ao_core.models.config import AtmosphereConfig
from ao_core.models.control import FixedGainIntegrator
from astropy import units as u
from numpy.typing import ArrayLike, DTypeLike, NDArray
from scipy.interpolate import RegularGridInterpolator

from .._validation import coarsest_precision, validate_psf_dtype
from ..interpolation._spatial import fit_spatial_spline, spatial_weights
from ._atmosphere import (
    _atmosphere_from_header,
    _atmosphere_header,
)
from .contracts import FixedGainIntegrator as _HybridFixedGainIntegrator
from .contracts import (
    _controller_at_precision,
    _count,
)
from .covariance_grid import (
    FUNCTIONS,
    NORMALIZATION,
    FilterSettings,
    component_shape,
    normalize_feedback,
    rectangular_tables,
)
from .covariance_packing import PackedCovarianceGrid
from .products import (
    controller_header,
    load_product,
    save_product,
)

_KIND = "hybrid-ao-psf-covariance-functions"
_UNITS = {name: spec[2] for name, spec in FUNCTIONS.items()}
_STATIONARY = {"C_t_t", "C_t_Tt", "C_Tt_Tt"}
_SEPARATION_AXES = ("separation_x_arcsec", "separation_y_arcsec")


def _readonly(value, dtype=None):
    value = np.ascontiguousarray(value, dtype=dtype)
    return np.frombuffer(value.tobytes(), dtype=value.dtype).reshape(value.shape)


class _CovarianceInterpolator:
    """Private canonical-unit evaluator used by numerical diagnostics and queries."""

    def __init__(self, arrays, grid_precision, coma_components, *, packed, field_interpolation):
        self.grid_precision = grid_precision
        self.dtype = arrays["C_t_t"].dtype
        self.coma_components = coma_components
        self.packed = packed
        self.field_interpolation = field_interpolation
        self.arrays = {
            name: _readonly(value) for name, value in arrays.items() if name not in FUNCTIONS
        }
        self.x = self.arrays["x_arcsec"]
        self.y = self.arrays["y_arcsec"]
        self.zeniths = self.arrays["zenith_deg"]
        self.strengths = self.arrays["strengths"]
        self._packed_grids = {}
        self._interpolators = {}
        if field_interpolation == "thin-plate":
            mask = self.arrays["measured_mask"]
            ix, iy = np.nonzero(mask)
            order = np.argsort(self.arrays["source_mapping"][mask])
            self._field_nodes = np.column_stack((self.x[ix], self.y[iy]))[order]
            self._field_spline = fit_spatial_spline(self._field_nodes)
        for name in FUNCTIONS:
            axes = self._axes(name)
            values = arrays[name]
            packed_table = packed and not self._uses_separation(name)
            if packed_table:
                grid = self._packed_grid(name, axes)
                shape = grid.shape
            else:
                shape = tuple(map(len, axes)) + component_shape(name, coma_components)
            if values.shape != shape or values.dtype != self.dtype or not np.isfinite(values).all():
                raise ValueError(f"invalid normalized covariance table {name}")
            if packed_table:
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
        field = (
            [self.arrays[key] for key in _SEPARATION_AXES]
            if self._uses_separation(name)
            else [self.x, self.y, self.x, self.y]
        )
        return [self.arrays["airmass"], *field] + [
            self.strengths
        ] * (left + right)

    def _uses_separation(self, name):
        return name in _STATIONARY and _SEPARATION_AXES[0] in self.arrays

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
            if not self._uses_separation(name):
                arrays[name] = self._packed_grid(name, self._axes(name)).pack(arrays[name], mask)
        return arrays

    def dense_table(self, name):
        values = self.arrays[name]
        grid = self._packed_grids.get(name)
        return grid.expand(values) if grid is not None else values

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
        left, right, _ = FUNCTIONS[name]
        if self._uses_separation(name):
            args = [args[0] - args[2], args[1] - args[3], *args[4:]]
            names = ["x separation", "y separation"]
        else:
            names = ["x1", "y1", "x2", "y2"]
        feedback_start = len(names)
        names += ["b1"] * left + ["b2"] * right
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
        if self.field_interpolation == "thin-plate":
            coordinates = np.concatenate((points[:, 1:3], points[:, 3:5]))
            unique, inverse = np.unique(coordinates, return_inverse=True, axis=0)
            tolerance = 2 * np.finfo(self.grid_precision).eps * max(
                1.0, float(np.max(np.abs(self._field_nodes)))
            )
            field_weights = spatial_weights(
                self._field_nodes, self._field_spline, unique, tolerance=tolerance
            )
            left_weights, right_weights = np.split(field_weights[inverse.reshape(-1)], 2)
            raw = self._packed_grids[name].evaluate_field_pairs(
                self.arrays[name], points, left_weights, right_weights
            )
        else:
            raw = self._interpolators[name](points)
        result = np.asarray(raw, dtype=self.dtype).reshape(
            *za.shape, *component_shape(name, self.coma_components)
        )
        scaling = 1
        if left:
            scaling = args[feedback_start]
        if right:
            scaling = scaling * args[feedback_start + left]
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
    the calibrated domain. Feedback normalization is undone after interpolation.
    Calibrated field-pair products use unsmoothed thin-plate spatial weights
    and linear interpolation in airmass and normalized feedback.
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
    def from_samples(
        cls, *, zenith, positions, feedback, planes, controller, discard,
        grid_precision=None, atmosphere=None, separation=None,
        field_interpolation="linear",
    ) -> CovarianceFunctions:
        """Fit covariance planes in canonical units on shared physical coordinates.

        Each plane maps the six covariance names to values in field, feedback,
        then component order. With separation axes, stationary blocks use
        Cartesian separation in arcseconds and the coma blocks use field pairs.
        Thin-plate interpolation uses measured field positions for all blocks.
        """
        zenith = np.asarray(zenith)
        names = FUNCTIONS if separation is None else FUNCTIONS.keys() - _STATIONARY
        arrays = {}
        for index, (_, plane) in enumerate(zip(zenith, planes, strict=True)):
            rectangular = rectangular_tables(
                {**plane, "positions_arcsec": positions, "strengths": feedback},
                names=names,
            )
            if separation is not None:
                rectangular.update(zip(_SEPARATION_AXES, separation, strict=True))
                rectangular.update({
                    name: normalize_feedback(name, plane[name].copy(), feedback)
                    for name in _STATIONARY
                })
            if index == 0:
                arrays.update({key: value for key, value in rectangular.items() if key not in FUNCTIONS})
                arrays.update({
                    key: np.empty((len(zenith), *rectangular[key].shape), dtype=rectangular[key].dtype)
                    for key in FUNCTIONS
                })
            for key in FUNCTIONS:
                arrays[key][index] = rectangular[key]
            del rectangular, plane
        arrays.update(zenith_deg=zenith, airmass=1 / np.cos(np.deg2rad(zenith)))
        return cls._from_arrays(
            arrays, controller, discard, arrays["C_t_t"].dtype, grid_precision,
            atmosphere=atmosphere, field_interpolation=field_interpolation,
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
        field_interpolation: str = "linear",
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
            field_interpolation: Linear rectangular or thin-plate field-pair weights.

        Returns:
            A provider with read-only array copies and interpolators at the
            precision of the supplied covariance tables.

        Raises:
            ValueError: If grid ranges, mapping, table shapes, precision, or
                settling metadata are inconsistent.
        """
        dtype = validate_psf_dtype(arrays["C_t_t"].dtype)
        separation = set(arrays).intersection(_SEPARATION_AXES)
        if field_interpolation not in ("linear", "thin-plate") or (
            field_interpolation == "thin-plate" and separation
        ):
            raise ValueError("Invalid spatial interpolation for covariance axes")
        if (separation and separation != set(_SEPARATION_AXES)) or (set(arrays) - separation != set(FUNCTIONS) | {
            "x_arcsec",
            "y_arcsec",
            "strengths",
            "zenith_deg",
            "airmass",
            "measured_mask",
            "source_mapping",
        }):
            raise ValueError("unexpected covariance interpolation arrays")
        for key in ("x_arcsec", "y_arcsec", "strengths", "zenith_deg", "airmass", *separation):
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
        if field_interpolation == "thin-plate" and not packed:
            packed_arrays = dict(arrays)
            for name, (left, right, _) in FUNCTIONS.items():
                axes = [arrays["airmass"], arrays["x_arcsec"], arrays["y_arcsec"],
                        arrays["x_arcsec"], arrays["y_arcsec"]] + [b] * (left + right)
                grid = PackedCovarianceGrid(name, axes, mapping, coma_components)
                packed_arrays[name] = grid.pack(arrays[name], mask)
            arrays = packed_arrays
            packed = True
        result = object.__new__(cls)
        object.__setattr__(result, "_grid_precision", grid_precision)
        object.__setattr__(
            result,
            "_interpolator",
            _CovarianceInterpolator(
                arrays, grid_precision, coma_components, packed=packed,
                field_interpolation=field_interpolation,
            ),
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
            field_interpolation=self._interpolator.field_interpolation,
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


def save_covariance_calibration(
    model: CovarianceFunctions, path: str | Path, *, diagnostics=None
) -> None:
    """Save the covariance model as a manifest and packed array file.

    Args:
        model: Fitted covariance interpolators to save.
        path: Destination JSON manifest. The companion array file is stored
            beside it. The manifest is replaced after saving the array file.

    Raises:
        TypeError: If model is not a CovarianceFunctions interpolator.
    """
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
    version = 5 if _SEPARATION_AXES[0] in model._interpolator.arrays else 4
    if model._interpolator.field_interpolation == "thin-plate":
        metadata["field_interpolation"] = "thin-plate"
        version = 6
    save_product(
        path, _KIND, metadata, model._interpolator.pack(), diagnostics=diagnostics,
        version=version,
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
    if arrays is None:
        raise ValueError("covariance product requires an array file")
    packed = header["version"] in (4, 5, 6)
    if (header["version"] == 5) != all(key in arrays for key in _SEPARATION_AXES):
        raise ValueError("covariance axes disagree with product version")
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
    method = "linear"
    if header["version"] == 6:
        expected.add("field_interpolation")
        method = header.get("field_interpolation")
        if method != "thin-plate":
            raise ValueError("Version 6 covariance products require thin-plate field interpolation")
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
        field_interpolation=method,
    )
