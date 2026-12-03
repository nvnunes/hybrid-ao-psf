"""Calibrated sensing gain and noise variance."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from ao_core.models.control import FixedGainIntegrator
from astropy import units as u
from numpy.typing import DTypeLike

from .._validation import validate_psf_dtype
from .products import (
    controller_header,
    load_product,
    photometry_header,
    read_controller_header,
    read_photometry_header,
    save_product,
)
from .sensing_response import (
    SensingPrediction,
    SensingResponseModel,
)

_KIND = "hybrid-ao-psf-sensing-calibration"
_UNITS = {
    "position": "arcsec",
    "magnitude": "mag",
    "zenith": "deg",
    "variance": "mas2",
    "gain": "",
}


@dataclass(frozen=True, kw_only=True)
class SensingModel:
    """Store an immutable gain and variance response for the closed-loop model."""

    response: SensingResponseModel

    def __post_init__(self):
        if not isinstance(self.response, SensingResponseModel):
            raise TypeError("typed sensing response required")

    @property
    def dtype(self) -> np.dtype:
        """Numerical precision used by this complete runtime model."""
        return self.response.dtype

    def prepare(self, *, dtype: DTypeLike = np.float32) -> SensingModel:
        """Create immutable runtime state at a requested precision.

        Args:
            dtype: Numerical precision, either float32 or float64.

        Returns:
            A separate sensing response at the requested precision.

        Raises:
            ValueError: If the precision is unsupported or conversion invalidates the calibrated range.
        """
        return SensingModel(response=self.response.prepare(dtype=dtype))

    @property
    def controller(self) -> FixedGainIntegrator:
        """Return the fixed gain, delay and frame rate declared by this calibration."""
        return self.response.controller

    def predict(
        self,
        *,
        positions: u.Quantity,
        magnitudes: u.Quantity,
        zenith_angle: u.Quantity,
        family: Literal["single", "multi"] | None = None,
    ) -> SensingPrediction:
        """Return scalar gain and angular per-axis noise variance for each NGS.

        Args:
            positions: Cartesian x/y coordinates with shape ``(NGS, 2)``.
            magnitudes: Calibrated-convention magnitude for each coordinate, or a scalar.
            zenith_angle: Common angular viewing coordinate.
            family: Asterism family for all queried stars. The default
                selects the family from the number of supplied stars.

        Returns:
            Dimensionless gains and per-axis variances in square milliarcseconds,
            in input order.

        Raises:
            TypeError: If a physical input lacks its required quantity.
            ValueError: If inputs are invalid or require interpolation outside measured range.
        """
        return self.response.predict(
            positions=positions, magnitudes=magnitudes, zenith_angle=zenith_angle, family=family
        )


def save_sensing_calibration(
    model: SensingModel, path: str | Path, *, diagnostics=None
) -> None:
    """Save the shared sensing response, retaining acquisition data.

    Args:
        model: The fitted gain and variance response.
        path: Destination JSON manifest. Create its parent directories if
            needed. Store the numerical array file beside the manifest. Replace
            the manifest only after saving the array file.

    Raises:
        TypeError: If the input is not the expected calibration record.
    """
    if not isinstance(model, SensingModel):
        raise TypeError("complete SensingModel required")
    response = model.response
    save_product(
        path,
        _KIND,
        {
            "units": _UNITS,
            "precision": model.dtype.name,
            "grid_precision": response.grid_precision.name,
            "producer_precision": None
            if response.producer_dtype is None
            else response.producer_dtype.name,
            "controller": controller_header(model.controller),
            "photometry": photometry_header(response.photometry),
            "field_radius_arcsec": float(response.field_radius.value),
            "magnitude_intervals": response.magnitude_intervals.value.tolist(),
            "noise_blur": None,
            "centring": "pooled",
        },
        response._arrays,
        diagnostics=diagnostics,
        version=5,
    )


def load_sensing_calibration(path: str | Path) -> SensingModel:
    """Load the exact shared runtime schema with immutable state and no native files.

    Args:
        path: Path to the saved JSON manifest.

    Returns:
        The gain and variance response at its stored precision.

    Raises:
        FileNotFoundError: If a required file is missing.
        ValueError: If its schema or numerical contents are invalid.
    """
    header, arrays = load_product(path, _KIND)
    if (
        (set(header) - {"precision", "producer_precision", "grid_precision"})
        != {
            "schema",
            "version",
            "array_file",
            "array_file_sha256",
            "units",
            "controller",
            "photometry",
            "field_radius_arcsec",
            "magnitude_intervals",
            "noise_blur",
            "centring",
        }
        or header["units"] != _UNITS
        or header["centring"] != "pooled"
        or arrays is None
    ):
        raise ValueError("invalid sensing model fields, units or centring")
    if header["version"] == 5 and header["noise_blur"] is not None:
        raise ValueError("response-only sensing model requires no mixture parameters")
    if header["version"] != 5 and (header["version"] == 4) != (arrays["gain"].ndim == 5):
        raise ValueError("sensing product version and response layout disagree")
    dtype = validate_psf_dtype(header.get("precision", arrays["gain"].dtype))
    response = SensingResponseModel._from_arrays(
        arrays,
        read_controller_header(header["controller"], dtype=dtype),
        read_photometry_header(header["photometry"], dtype=dtype),
        header["field_radius_arcsec"] * u.arcsec,
        header["magnitude_intervals"],
        producer_dtype=header.get("producer_precision"),
        grid_precision=header.get("grid_precision"),
    )
    return SensingModel(response=response)
