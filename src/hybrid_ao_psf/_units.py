"""Shared Astropy unit primitives for Hybrid AO PSF contracts."""

from __future__ import annotations

from typing import Any

import numpy as np
from astropy import units as u

from ._validation import validate_psf_dtype

UNITS_ATTRIBUTE = "units"


def parse_unit(value: Any, *, label: str) -> u.UnitBase:
    """Return one validated Astropy unit from a persisted or declared value."""
    try:
        return u.Unit(value)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{label} must be a valid Astropy unit.") from exc


def unit_string(unit: u.UnitBase) -> str:
    """Return the canonical generic string persisted for one Astropy unit."""
    unit = u.Unit(unit)
    if unit == u.dimensionless_unscaled:
        return "1"
    return unit.to_string("generic")


def require_quantity(
    value: Any,
    unit: u.UnitBase,
    *,
    label: str,
) -> u.Quantity:
    """Require a quantity and convert it to one canonical equivalent unit."""
    if not isinstance(value, u.Quantity):
        raise TypeError(f"{label} must be an Astropy Quantity.")
    try:
        return value.to(unit, copy=False)
    except u.UnitConversionError as exc:
        raise ValueError(
            f"{label} must have units equivalent to {unit_string(unit)!r}."
        ) from exc


def quantity_value(
    value: Any,
    unit: u.UnitBase,
    *,
    label: str,
    dtype: Any | None = None,
) -> np.ndarray:
    """Return the unit-normalized numerical view of one required quantity."""
    if dtype is not None and isinstance(value, u.Quantity):
        value = value.astype(dtype)
    quantity = require_quantity(value, unit, label=label)
    return np.asarray(quantity.value, dtype=dtype)


def quantity_from_value(value: Any, unit: u.UnitBase) -> u.Quantity:
    """Wrap numerical values in one unit without copying when NumPy permits."""
    return u.Quantity(np.asarray(value), unit=unit, copy=False)


def freeze_quantity(value: u.Quantity) -> u.Quantity:
    """Return a read-only quantity that retains its unit and numerical storage."""
    quantity = u.Quantity(value, copy=False)
    quantity.setflags(write=False)
    return quantity


def _quantity(value, unit, name, ndim, *, dtype=np.float64):
    if not isinstance(value, u.Quantity):
        raise TypeError(f"{name} must be an Astropy Quantity")
    dtype = validate_psf_dtype(dtype)
    if value.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be finite real {ndim}D values")
    array = np.asarray(value.astype(dtype).to_value(unit))
    if (
        array.dtype.kind not in "fiu"
        or array.ndim != ndim
        or not np.isfinite(array).all()
    ):
        raise ValueError(f"{name} must be finite real {ndim}D values")
    if any(n == 0 for n in array.shape):
        raise ValueError(f"{name} must not be empty")
    dtype = validate_psf_dtype(dtype)
    array = np.asarray(array, dtype=dtype, order="C")
    immutable = np.frombuffer(array.tobytes(), dtype=dtype).reshape(array.shape)
    return u.Quantity(immutable, unit, copy=False)


def _angle(value, *, dtype=np.float64):
    angle = _quantity(value, u.deg, "zenith_angle", 0, dtype=dtype)
    if not 0 <= angle.value < 90:
        raise ValueError("zenith_angle must lie in [0,90) degrees")
    return angle


class _PhysicalRecord:
    """Give callers quantity views, protecting owned unit metadata and values.

    Stored arrays have immutable byte backing. Each public quantity access
    returns a lightweight view: changing that view's unit cannot alter the
    record, and values cannot become writable through a NumPy flag change.
    """

    def __getattribute__(self, name):
        value = object.__getattribute__(self, name)
        return (
            u.Quantity(np.asarray(value), value.unit, dtype=value.dtype, copy=False)
            if isinstance(value, u.Quantity)
            else value
        )
