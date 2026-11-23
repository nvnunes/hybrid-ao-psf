"""Physical metadata for the atmosphere represented by the covariance fit."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
from ao_core.models.atmosphere import project_atmosphere
from ao_core.models.config import AtmosphereConfig
from astropy import units as u

_ATMOSPHERE_RTOL = 1e-6

# Manifest fields use the canonical AtmosphereConfig units.
_ATMOSPHERE_UNITS = {
    "reference_wavelength": u.m,
    "fried_parameter": u.m,
    "outer_scale": u.m,
    "layer_heights": u.m,
    "layer_weights": u.one,
    "wind_speeds": u.m / u.s,
    "wind_directions": u.deg,
}


def _nominal_atmosphere(atmosphere: AtmosphereConfig) -> AtmosphereConfig:
    """Require a complete zenith profile, storing the turbulence strength as r0."""
    if not isinstance(atmosphere, AtmosphereConfig):
        raise TypeError("atmosphere must be an AtmosphereConfig")
    for name in _ATMOSPHERE_UNITS.keys() - {"fried_parameter"}:
        if getattr(atmosphere, name) is None:
            raise ValueError(f"Calibration atmosphere requires {name}.")
    fried_parameter = atmosphere.fried_parameter
    if atmosphere.seeing is not None:
        from_seeing, _ = project_atmosphere(atmosphere, None)
        if fried_parameter is None:
            fried_parameter = from_seeing.fried_parameter
        elif not u.isclose(fried_parameter, from_seeing.fried_parameter, rtol=_ATMOSPHERE_RTOL):
            raise ValueError(
                f"Calibration atmosphere seeing implies {from_seeing.fried_parameter} "
                f"but the supplied Fried parameter is {fried_parameter}."
            )
    if fried_parameter is None:
        raise ValueError("Calibration atmosphere requires a Fried parameter or seeing.")
    return replace(atmosphere, fried_parameter=fried_parameter, seeing=None)


def _atmosphere_header(atmosphere: AtmosphereConfig) -> dict:
    """Encode a nominal profile in the covariance manifest's fixed units."""
    return {
        name: np.asarray(getattr(atmosphere, name).to_value(unit)).tolist()
        for name, unit in _ATMOSPHERE_UNITS.items()
    }


def _atmosphere_from_header(header: dict) -> AtmosphereConfig:
    """Require the complete manifest schema and validate its physical values."""
    if not isinstance(header, dict) or header.keys() != _ATMOSPHERE_UNITS.keys():
        raise ValueError("Invalid covariance calibration atmosphere fields.")
    return _nominal_atmosphere(AtmosphereConfig(**{
        name: u.Quantity(header[name], unit)
        for name, unit in _ATMOSPHERE_UNITS.items()
    }))


def _check_atmosphere(configured: AtmosphereConfig, calibrated: AtmosphereConfig) -> None:
    """Compare explicit prediction fields with the fitted zenith atmosphere."""
    wavelength = configured.reference_wavelength
    if wavelength is None:
        wavelength = calibrated.reference_wavelength
    expected_r0 = calibrated.fried_parameter * (wavelength / calibrated.reference_wavelength) ** 1.2
    if configured.fried_parameter is not None:
        _check_field("fried_parameter", configured.fried_parameter, expected_r0)
    if configured.seeing is not None:
        seeing_profile = replace(calibrated, reference_wavelength=wavelength, seeing=configured.seeing)
        projected, _ = project_atmosphere(seeing_profile, None)
        _check_field("seeing (converted to r0)", projected.fried_parameter, expected_r0)
    for name in ("outer_scale", "layer_heights", "layer_weights", "wind_speeds", "wind_directions"):
        value = getattr(configured, name)
        if value is not None:
            _check_field(name, value, getattr(calibrated, name))


def _check_field(name: str, actual: u.Quantity, expected: u.Quantity) -> None:
    """Reject different scalar or layer values, allowing direction wraparound."""
    if actual.shape == expected.shape:
        if name == "wind_directions":
            delta = (actual - expected + 180 * u.deg) % (360 * u.deg) - 180 * u.deg
            matches = np.all(np.abs(delta.to_value(u.deg)) <= 1e-6)
        else:
            matches = u.allclose(actual, expected, rtol=_ATMOSPHERE_RTOL, atol=0 * expected.unit)
        if matches:
            return
    raise ValueError(f"Prediction atmosphere {name} is {actual}; covariance calibration expects {expected}.")
