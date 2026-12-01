"""Portable calibration data and calibrated model file checks."""

from __future__ import annotations

import json
from dataclasses import fields
from pathlib import Path

import numpy as np
from astropy import units as u

from ..._io import atomic_output_path
from ..._validation import validate_psf_dtype
from .contracts import (
    ComaResponseMeasurements,
    ComaWavefronts,
    ComaWfsMeasurements,
    CovarianceTelemetry,
    ReconstructorNoiseInputs,
    ReconstructorNoiseMeasurements,
    SensingSpot,
    SensingWfsMeasurements,
)

_COMA_DATA_KINDS = {"covariance-telemetry", "coma-wavefronts", "coma-response"}

_DATA_SCHEMAS = {
    "covariance-telemetry": (
        CovarianceTelemetry,
        {
            "zenith_angle": "deg",
            "positions": "arcsec",
            "frame_rate": "Hz",
            "tilt": "mas",
            "coma": "nm",
        },
    ),
    "coma-wavefronts": (ComaWavefronts, {"wavefront": "nm", "coma": "nm"}),
    "coma-wfs": (ComaWfsMeasurements, {"measured": "mas", "noiseless": "mas"}),
    "coma-response": (
        ComaResponseMeasurements,
        {
            "coma": "nm",
            "magnitudes": "mag",
            "tilt_mean": "mas",
            "tilt_batches": "mas",
            "tilt_noiseless": "mas",
        },
    ),
    "sensing-spot": (
        SensingSpot,
        {
            "pixel_scale": "mas",
            "wavelength": "m",
            "photons_per_frame": "ph",
            "displacements": "mas",
        },
    ),
    "sensing-wfs": (SensingWfsMeasurements, {"zero": "mas", "shifted": "mas"}),
    "reconstructor-inputs": (
        ReconstructorNoiseInputs,
        {"photons_per_frame": "ph", "ee": "", "fwhm": "mas"},
    ),
    "reconstructor-noise": (ReconstructorNoiseMeasurements, {"covariance": "mas2"}),
}


def save_calibration_data(
    data: CovarianceTelemetry
    | ComaWavefronts
    | ComaWfsMeasurements
    | ComaResponseMeasurements
    | SensingSpot
    | SensingWfsMeasurements
    | ReconstructorNoiseInputs
    | ReconstructorNoiseMeasurements,
    path: str | Path,
) -> None:
    """Atomically save typed calibration data to numeric NPZ.

    The NPZ contains arrays plus a strict versioned JSON header with physical
    units and record kind. It contains no pickle/native setup/source identities.
    It is reusable input, not a fitted model. Existing destinations survive
    failed/interrupted writes and retain their permission bits.

    Args:
        data: Typed calibration inputs or measurements.
        path: Destination NPZ file. Create its parent directories if
            needed. Atomically replace any existing destination.

    Raises:
        TypeError: If the input is not the expected calibration record.
    """
    for kind, (cls, units) in _DATA_SCHEMAS.items():
        if type(data) is cls:
            break
    else:
        raise TypeError("unsupported calibration data type")
    version = 2 if hasattr(data, "dtype") else 1
    if (
        (kind in _COMA_DATA_KINDS and data.coma.shape[-1] == 6)
        or (kind == "sensing-wfs" and data.shifted.shape[0] > 4)
    ):
        version = 3
    header = {
        "schema": "hybrid-ao-psf-calibration-samples",
        "version": version,
        "kind": kind,
        "units": units,
    }
    if hasattr(data, "dtype"):
        header["precision"] = data.dtype.name
    arrays = {
        item.name: getattr(data, item.name)
        for item in fields(data)
        if item.name != "dtype"
    }
    arrays = {
        name: value.value if isinstance(value, u.Quantity) else value
        for name, value in arrays.items()
    }
    with atomic_output_path(Path(path)) as temporary, temporary.open("wb") as stream:
        np.savez(stream, __header__=json.dumps(header, sort_keys=True), **arrays)


def validate_calibration_data_precision(header, saved, *, history_fields=()):
    """Reject missing/mismatched precision declarations before coercing constructors.

    Simulation history fields retain their actual captured precision independently
    of calculation precision, including legacy histories rewritten as v2.
    """
    if not isinstance(header, dict):
        raise ValueError("invalid calibration-data header")  # noqa: TRY004 -- persisted schema, not a call argument.
    if header.get("version") not in (2, 3):
        return
    if header.get("precision") not in ("float32", "float64"):
        raise ValueError("calibration data require precision float32 or float64")
    dtype = validate_psf_dtype(header["precision"])
    for name in saved.files:
        if name == "__header__":
            continue
        if name == "pupil" and saved[name].dtype == np.dtype(bool):
            continue
        if name in history_fields:
            validate_psf_dtype(saved[name].dtype)
        elif saved[name].dtype != dtype:
            raise ValueError(f"calibration-data precision mismatch at {name}")


def load_calibration_data(
    path: str | Path,
) -> (
    CovarianceTelemetry
    | ComaWavefronts
    | ComaWfsMeasurements
    | ComaResponseMeasurements
    | SensingSpot
    | SensingWfsMeasurements
    | ReconstructorNoiseInputs
    | ReconstructorNoiseMeasurements
):
    """Load exactly a supported calibration-data schema, validating units, axes and values.

    Native and historical measurement formats are rejected. The downstream
    one-time importer owns conversion from accepted older local records.
    Returns the corresponding immutable calibration-data type.

    Args:
        path: Path to the saved NPZ file.

    Returns:
        The typed calibration data reconstructed at its stored precision.

    Raises:
        FileNotFoundError: If a required file is missing.
        ValueError: If its schema or numerical contents are invalid.
    """
    with np.load(Path(path), allow_pickle=False) as saved:
        if "__header__" not in saved.files or saved["__header__"].ndim != 0:
            raise ValueError("missing scalar calibration-data header")
        header = json.loads(str(saved["__header__"]))
        if (
            not isinstance(header, dict)
            or set(header)
            != {"schema", "version", "kind", "units"}
            | ({"precision"} if header.get("version") in (2, 3) else set())
            or header["schema"] != "hybrid-ao-psf-calibration-samples"
            or type(header["version"]) is not int
            or header["version"] not in (1, 2, 3)
            or header["kind"] not in _DATA_SCHEMAS
        ):
            raise ValueError("unsupported calibration-data schema")
        validate_calibration_data_precision(header, saved)
        cls, units = _DATA_SCHEMAS[header["kind"]]
        if header["units"] != units or set(saved.files) != {
            "__header__",
            *(item.name for item in fields(cls) if item.name != "dtype"),
        }:
            raise ValueError(
                "calibration data fields/units do not match their schema"
            )
        values = {
            item.name: saved[item.name] for item in fields(cls) if item.name != "dtype"
        }
        has_higher_coma = header["kind"] in _COMA_DATA_KINDS and values["coma"].shape[-1:] == (6,)
        has_wider_shifts = header["kind"] == "sensing-wfs" and len(values["shifted"]) > 4
        if (header["version"] == 3) != (has_higher_coma or has_wider_shifts):
            raise ValueError("calibration data version and array layout disagree")
        if any(item.name == "dtype" for item in fields(cls)):
            values["dtype"] = header.get("precision", np.float64)
        for name, unit in units.items():
            values[name] = values[name] * u.Unit(unit)
        return cls(**values)
