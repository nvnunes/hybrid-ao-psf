"""Physical calibration input and measurement contracts for native calibration hooks."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from ao_core.models.control import FixedGainIntegrator as _SharedFixedGainIntegrator
from astropy import units as u
from numpy.typing import DTypeLike

from .._units import _PhysicalRecord, _quantity
from .._validation import validate_psf_dtype


def _count(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True, kw_only=True, eq=False)
class FixedGainIntegrator(_SharedFixedGainIntegrator):
    """Shared delayed integrator with the Hybrid float32 default."""

    dtype: DTypeLike = field(default=np.float32, kw_only=True)


def _controller_at_precision(controller: _SharedFixedGainIntegrator, dtype: np.dtype):
    """Keep in-memory calibration controllers at their saved record precision."""
    if controller.dtype == dtype:
        return controller
    return replace(controller, dtype=dtype)


@dataclass(frozen=True, kw_only=True, eq=False)
class CalibrationPhotometry(_PhysicalRecord):
    """Numerical magnitude-to-incident-photon conversion supplied downstream.

    Attributes:
        dtype: Real calculation/state precision, float32 by default or float64.
        photons_per_frame_zeropoint: Positive zero-magnitude incident photon
            count per frame, including the native photon budget before cropping.
    """

    photons_per_frame_zeropoint: u.Quantity

    dtype: DTypeLike = field(default=np.float32, kw_only=True)

    def __post_init__(self):
        object.__setattr__(self, "dtype", validate_psf_dtype(self.dtype))
        count = _quantity(
            self.photons_per_frame_zeropoint,
            u.photon,
            "photons_per_frame_zeropoint",
            0,
            dtype=self.dtype,
        )
        if count.value <= 0:
            raise ValueError("photons_per_frame_zeropoint must be positive")
        object.__setattr__(self, "photons_per_frame_zeropoint", count)

    def magnitude_to_photons_per_frame(self, magnitudes: u.Quantity) -> u.Quantity:
        """Return incident counts for finite magnitude values in this convention.

        Args:
            magnitudes: Real finite magnitudes in this convention.

        Returns:
            Incident photon counts per frame, preserving the input shape.

        Raises:
            TypeError: If magnitudes is not an Astropy quantity.
            ValueError: If magnitudes or resulting photon counts are invalid.
        """
        if not isinstance(magnitudes, u.Quantity):
            raise TypeError("magnitudes must be an Astropy Quantity")
        values = np.asarray(magnitudes.to_value(u.mag))
        if values.dtype.kind not in "fiu":
            raise ValueError("magnitudes must be real")
        values = values.astype(self.dtype, copy=False)
        if not np.isfinite(values).all():
            raise ValueError("magnitudes must be finite")
        result = self.photons_per_frame_zeropoint * 10.0 ** (-0.4 * values)
        if not np.isfinite(result.value).all() or np.any(result.value <= 0):
            raise ValueError("magnitude conversion must produce positive finite counts")
        return result
