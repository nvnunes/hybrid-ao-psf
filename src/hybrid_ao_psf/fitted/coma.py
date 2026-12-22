"""Evaluate and persist fitted WFS coma responses."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path
from types import MappingProxyType

import numpy as np
from astropy import units as u
from numpy.typing import DTypeLike
from scipy.interpolate import RegularGridInterpolator
from scipy.special import expit

from .._units import _quantity
from .._validation import coarsest_precision, snap_coordinate_range, validate_psf_dtype
from ..interpolation._spatial import fit_spatial_spline, spatial_weights
from .contracts import (
    CalibrationPhotometry,
    _PhysicalRecord,
)
from .products import (
    load_product,
    photometry_header,
    read_photometry_header,
    save_product,
)

_KIND = "hybrid-ao-psf-coma-response"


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

    def predict(
        self, *, magnitude: u.Quantity, zenith_angle: u.Quantity,
        positions: u.Quantity | None = None,
    ) -> u.Quantity:
        """Return the WFS coma responses in mas/nm OPD.

        Require finite physical magnitude/angle values inside actual measured
        ranges. The caller uses this model's explicit magnitude convention.

        Args:
            magnitude: Magnitude quantities in the calibrated photometric convention.
            zenith_angle: Angular viewing coordinate, broadcast with magnitude.
            positions: NGS field positions. The magnitude–airmass law is field independent.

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


@dataclass(frozen=True, kw_only=True, eq=False)
class GriddedComaResponse:
    """Interpolate the responses for orders 3, 5 and 7 in mas/nm OPD.

    When both field axes have one node, the response applies across the field.
    """

    arrays: dict[str, np.ndarray]
    photometry: CalibrationPhotometry
    grid_precision: DTypeLike = np.float64
    num_orders = 3
    _evaluate: RegularGridInterpolator = field(init=False, repr=False)

    def __post_init__(self):
        names = ("zenith_deg", "x_arcsec", "y_arcsec", "magnitude")
        dtype = self.photometry.dtype
        if set(self.arrays) != {*names, "response_mas_per_nm"}:
            raise ValueError("unexpected gridded coma arrays")
        arrays = {}
        for key, value in self.arrays.items():
            value = np.ascontiguousarray(value, dtype=dtype)
            if not np.isfinite(value).all():
                raise ValueError(f"nonfinite coma array {key}")
            arrays[key] = np.frombuffer(value.tobytes(), dtype=dtype).reshape(value.shape)
        zenith, x, y, magnitude = (arrays[name] for name in names)
        if any(
            axis.ndim != 1 or not axis.size or np.any(np.diff(axis) <= 0)
            for axis in (zenith, x, y, magnitude)
        ) or zenith[0] < 0 or zenith[-1] >= 90:
            raise ValueError("invalid gridded coma axes")
        response = arrays["response_mas_per_nm"]
        if response.shape != (len(zenith), len(x), len(y), len(magnitude), 3):
            raise ValueError("invalid gridded coma response shape")
        if np.any(response[..., 0] <= 0):
            raise ValueError("primary coma response must be positive")
        object.__setattr__(self, "arrays", MappingProxyType(arrays))
        object.__setattr__(self, "grid_precision", coarsest_precision(dtype, self.grid_precision))
        object.__setattr__(
            self, "_evaluate",
            RegularGridInterpolator((_airmass_offset(zenith), x, y, magnitude), response),
        )

    @classmethod
    def from_samples(
        cls, *, zenith, x, y, magnitude, response, photometry, grid_precision=np.float64
    ):
        """Fit the three coma responses in mas/nm at the supplied grid points."""
        return cls(
            arrays={
                "zenith_deg": zenith,
                "x_arcsec": x,
                "y_arcsec": y,
                "magnitude": magnitude,
                "response_mas_per_nm": response,
            },
            photometry=photometry,
            grid_precision=grid_precision,
        )

    @property
    def dtype(self):
        return self.photometry.dtype

    def prepare(self, *, dtype):
        return replace(self, photometry=replace(self.photometry, dtype=dtype))

    def predict(self, *, magnitude, zenith_angle, positions):
        """Return one coma coefficient per order and NGS in mas/nm OPD."""
        x, y = positions.to_value(u.arcsec).T
        if not np.isfinite((x, y)).all():
            raise ValueError("coma response positions must be finite")
        field_x, field_y = self.arrays["x_arcsec"], self.arrays["y_arcsec"]
        if field_x.size == field_y.size == 1:
            x = np.full(x.shape, field_x[0], dtype=self.dtype)
            y = np.full(y.shape, field_y[0], dtype=self.dtype)
        values = np.broadcast_arrays(
            zenith_angle.to_value(u.deg), x, y, magnitude.to_value(u.mag)
        )
        coordinates = [
            snap_coordinate_range(value, self.arrays[key][[0, -1]],
                                  dtype=self.grid_precision, label=f"coma response {key}")
            for value, key in zip(
                values, ("zenith_deg", "x_arcsec", "y_arcsec", "magnitude"), strict=True
            )
        ]
        coordinates[0] = _airmass_offset(coordinates[0])
        result = self._evaluate(np.column_stack(coordinates))
        return result.astype(self.dtype) * u.mas / u.nm


def _magnitude_scale(magnitude, m_half):
    return expit(0.4 * np.log(10) * (m_half - magnitude))


@dataclass(frozen=True, kw_only=True, eq=False)
class FieldComaResponse(_PhysicalRecord):
    """Evaluate three coma responses from plateau amplitudes and one magnitude law.

    Positions and primary plateaus pair one-for-one at sampled field nodes.
    The higher plateaus are field-wide, ordered 5 then 7. All plateaus use
    mas per nm OPD. The half-response magnitude can lie beyond the calibrated
    query range.
    """

    positions: u.Quantity
    primary_plateaus: u.Quantity
    higher_plateaus: u.Quantity
    m_half: u.Quantity
    magnitude_range: u.Quantity
    photometry: CalibrationPhotometry
    producer_dtype: DTypeLike | None = None
    grid_precision: DTypeLike | None = None
    num_orders = 3
    _spline: object = field(init=False, repr=False)

    def __post_init__(self):
        if not isinstance(self.photometry, CalibrationPhotometry):
            raise TypeError("photometry must be CalibrationPhotometry")
        if self.producer_dtype is not None:
            object.__setattr__(self, "producer_dtype", validate_psf_dtype(self.producer_dtype))
        object.__setattr__(
            self, "grid_precision", coarsest_precision(self.dtype, self.producer_dtype, self.grid_precision),
        )
        for name, unit, ndim in (
            ("positions", u.arcsec, 2),
            ("primary_plateaus", u.mas / u.nm, 1),
            ("higher_plateaus", u.mas / u.nm, 1),
            ("m_half", u.mag, 0),
            ("magnitude_range", u.mag, 1),
        ):
            value = _quantity(getattr(self, name), unit, name, ndim, dtype=self.dtype)
            object.__setattr__(self, name, value)
        if self.positions.shape != (len(self.primary_plateaus), 2) or not len(self.positions):
            raise ValueError("each field position must have one primary coma plateau")
        if self.higher_plateaus.shape != (2,) or np.any(self.primary_plateaus.value <= 0):
            raise ValueError("invalid coma plateau amplitudes")
        bounds = self.magnitude_range.value
        if bounds.shape != (2,) or bounds[0] >= bounds[1]:
            raise ValueError("increasing coma magnitude bounds required")
        nodes = self.positions.to_value(u.arcsec).astype(np.float64, copy=False)
        object.__setattr__(self, "_spline", fit_spatial_spline(nodes))

    @property
    def dtype(self):
        return self.photometry.dtype

    def prepare(self, *, dtype):
        """Copy the fitted response to the requested prediction precision."""
        return replace(self, photometry=replace(self.photometry, dtype=dtype))

    def predict(self, *, magnitude: u.Quantity, positions: u.Quantity) -> u.Quantity:
        """Return responses in mas/nm for each field position, ordered 3, 5, 7."""
        field_positions = _quantity(positions, u.arcsec, "coma positions", 2, dtype=self.dtype).value
        if field_positions.shape[-1] != 2:
            raise ValueError("coma positions must contain Cartesian coordinates")
        mag = _quantity(magnitude, u.mag, "coma magnitude", np.ndim(magnitude), dtype=self.dtype).value
        mag = np.broadcast_to(mag, (len(field_positions),))
        mag = snap_coordinate_range(
            mag, self.magnitude_range.value, dtype=self.grid_precision, label="coma-response magnitude",
        )
        nodes = self.positions.value.astype(np.float64, copy=False)
        if len(nodes) > 1:
            field_positions = np.column_stack([
                snap_coordinate_range(
                    query, [axis.min(), axis.max()], dtype=self.grid_precision,
                    label=f"coma response {name}",
                )
                for name, query, axis in zip(("x", "y"), field_positions.T, nodes.T, strict=True)
            ])
        weights = spatial_weights(nodes, self._spline, field_positions, tolerance=0)
        primary = weights @ self.primary_plateaus.value
        higher = np.broadcast_to(self.higher_plateaus.value, (len(primary), 2))
        result = np.column_stack((primary, higher)) * _magnitude_scale(mag, self.m_half.value)[:, None]
        return result.astype(self.dtype) * u.mas / u.nm


_RESPONSE_UNITS = {"response": "mas/nm", "magnitude": "mag", "zenith": "deg"}
_FIELD_RESPONSE_UNITS = {"response": "mas/nm", "magnitude": "mag", "position": "arcsec"}


def save_coma_calibration(
    model: ComaResponseModel | GriddedComaResponse | FieldComaResponse,
    path: str | Path, *, diagnostics=None,
) -> None:
    """Save the fitted response and its physical ranges in a versioned manifest.

    Args:
        model: The fitted response for one or three coma orders and its measured range.
        path: Destination JSON manifest. Gridded products also write an NPZ.
            Create its parent directories if
            needed. Atomically replace any existing destination.

    Raises:
        TypeError: If the input is not the expected calibration record.
    """
    if isinstance(model, FieldComaResponse):
        save_product(
            path, _KIND,
            {
                "precision": model.dtype.name,
                "grid_precision": model.grid_precision.name,
                "producer_precision": model.producer_dtype.name if model.producer_dtype is not None else None,
                "photometry": photometry_header(model.photometry),
                "units": _FIELD_RESPONSE_UNITS,
                "positions": model.positions.value.tolist(),
                "primary_plateaus": model.primary_plateaus.value.tolist(),
                "higher_plateaus": model.higher_plateaus.value.tolist(),
                "m_half": float(model.m_half.value),
                "magnitude_range": model.magnitude_range.value.tolist(),
            },
            diagnostics=diagnostics, version=6,
        )
        return
    if isinstance(model, GriddedComaResponse):
        save_product(
            path, _KIND,
            {
                "precision": model.dtype.name,
                "grid_precision": model.grid_precision.name,
                "producer_precision": None,
                "photometry": photometry_header(model.photometry),
                "units": _RESPONSE_UNITS,
            },
            dict(model.arrays), diagnostics=diagnostics, version=5,
        )
        return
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
            "units": _RESPONSE_UNITS,
            **higher_orders,
        },
        diagnostics=diagnostics,
        version=3 if model.num_orders == 3 else 2,
    )


def load_coma_calibration(path: str | Path) -> ComaResponseModel | GriddedComaResponse | FieldComaResponse:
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
    if header["version"] == 6:
        if arrays is not None or header.get("units") != _FIELD_RESPONSE_UNITS or set(header) != {
            "schema", "version", "precision", "producer_precision", "grid_precision", "units",
            "photometry", "positions", "primary_plateaus", "higher_plateaus", "m_half", "magnitude_range",
        }:
            raise ValueError("invalid field coma model fields/units")
        return FieldComaResponse(
            positions=header["positions"] * u.arcsec,
            primary_plateaus=header["primary_plateaus"] * (u.mas / u.nm),
            higher_plateaus=header["higher_plateaus"] * (u.mas / u.nm),
            m_half=header["m_half"] * u.mag,
            magnitude_range=header["magnitude_range"] * u.mag,
            photometry=read_photometry_header(header["photometry"], dtype=header["precision"]),
            producer_dtype=header["producer_precision"],
            grid_precision=header["grid_precision"],
        )
    if header["version"] == 5:
        if arrays is None or header["units"] != _RESPONSE_UNITS or set(header) - {
            "schema", "version", "array_file", "array_file_sha256", "precision",
            "producer_precision", "grid_precision", "units", "photometry",
        }:
            raise ValueError("invalid gridded coma model fields/units")
        return GriddedComaResponse(
            arrays=arrays, grid_precision=header.get("grid_precision", header["precision"]),
            photometry=read_photometry_header(header["photometry"], dtype=header["precision"]),
        )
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
        != _RESPONSE_UNITS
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
