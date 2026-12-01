"""Reusable pre-filter noise measurements and the calibrated LO noise prior."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from astropy import units as u
from numpy.typing import DTypeLike

from ..._io import atomic_output_path
from ..._units import _quantity
from ..._validation import coarsest_precision, validate_psf_dtype
from ...fitted.contracts import _count
from ...fitted.products import immutable_metadata
from ...fitted.reconstructor import (
    ReconstructorNoiseModel,
)
from ...fitted.reconstructor import (
    save_reconstructor_calibration as save_reconstructor_calibration_product,
)
from .contracts import (
    ReconstructorNoiseInputs,
    ReconstructorNoiseMeasurements,
    _PhysicalRecord,
)
from .io import validate_calibration_data_precision

_KIND = "hybrid-ao-psf-reconstructor-noise"
_MEASUREMENTS = "hybrid-ao-psf-reconstructor-measurements"
_INTERPOLATION_CHECK_COUNT = 1200
_INTERPOLATION_CHECK_SEED = 20261014
_REDUCTION_QUERY_COUNT = 72


def _axis(value, unit, name, *, dtype=np.float64):
    value = _quantity(value, unit, name, 1, dtype=dtype)
    if len(value) < 2 or np.any(value.value <= 0) or np.any(np.diff(value.value) <= 0):
        raise ValueError(f"{name} requires >=2 increasing positive grid points")
    return value


# Measurement records and sampling grid


@dataclass(frozen=True, kw_only=True, eq=False)
class ReconstructorCalibrationMeasurements(_PhysicalRecord):
    """Ordered grid measurements and their validation measurements.

    Attributes:
        dtype: Real calculation/state precision, float32 by default or float64.
        photons_per_frame: Increasing count axis; P*EE signal when ee is None.
        fwhm: Increasing angular width axis.
        ee: Increasing fractions in (0,1], or None for the product representation.
        inputs: Flattened grid, interpolation check points, then 24 triples with
            identical P*EE and width but distinct P and EE.
        covariance: Matching (queries,2,2) angular-squared measurements.
        seed: Acquisition seed for native measurements. Use None for captured
            validation points supplied directly by a file producer.
        grid_precision: Stored precision of the grid coordinates when it differs
            from the measurement array precision.

    No detector settings or native files are retained. The full validation
    measurements are required to justify isotropy and the product reduction.
    """

    photons_per_frame: u.Quantity
    fwhm: u.Quantity
    inputs: ReconstructorNoiseInputs
    covariance: u.Quantity
    seed: int | None = _INTERPOLATION_CHECK_SEED
    ee: u.Quantity | None = None

    dtype: DTypeLike = field(default=np.float32, kw_only=True)
    grid_precision: DTypeLike | None = None
    _interpolation_check_count: int = field(init=False, repr=False)

    def __post_init__(self):
        object.__setattr__(self, "dtype", validate_psf_dtype(self.dtype))
        grid_precision = coarsest_precision(
            self.dtype,
            self.dtype if self.grid_precision is None else self.grid_precision,
        )
        object.__setattr__(self, "grid_precision", grid_precision)
        photons = _axis(
            self.photons_per_frame, u.photon, "photons_per_frame", dtype=self.dtype
        )
        widths = _axis(self.fwhm, u.mas, "fwhm", dtype=self.dtype)
        encircled = (
            None if self.ee is None else _axis(self.ee, u.one, "ee", dtype=self.dtype)
        )
        if encircled is not None and np.any(encircled.value > 1):
            raise ValueError("ee must be <=1")
        if not isinstance(self.inputs, ReconstructorNoiseInputs):
            raise TypeError("inputs must be ReconstructorNoiseInputs")
        if self.inputs.dtype != self.dtype:
            raise ValueError("inputs precision must match measurement dtype")
        covariance = ReconstructorNoiseMeasurements(
            covariance=self.covariance, dtype=self.dtype
        ).covariance
        if covariance.shape[0] != len(self.inputs.ee):
            raise ValueError("noise measurements must align with ordered inputs")
        object.__setattr__(self, "photons_per_frame", photons)
        object.__setattr__(self, "fwhm", widths)
        object.__setattr__(self, "ee", encircled)
        object.__setattr__(self, "covariance", covariance)
        grid_count = photons.size * widths.size
        if encircled is not None:
            grid_count *= encircled.size
        check_count = len(self.inputs.ee) - grid_count - _REDUCTION_QUERY_COUNT
        _count(check_count, "interpolation check count")
        if self.seed is None:
            _check_captured_reconstructor_inputs(self, grid_count, check_count)
        else:
            _count(self.seed, "seed", 0)
            expected = _reconstructor_calibration_inputs(
                photons,
                widths,
                ee=encircled,
                check_count=check_count,
                seed=self.seed,
                dtype=self.dtype,
            )
            for name in ("photons_per_frame", "ee", "fwhm"):
                if not np.array_equal(
                    getattr(expected, name).value, getattr(self.inputs, name).value
                ):
                    raise ValueError(
                        "measurement inputs do not match the ordered grid and validation points"
                    )

        object.__setattr__(self, "_interpolation_check_count", check_count)


def _check_captured_reconstructor_inputs(measurements, grid_count, check_count):
    """Validate captured grid points and probes by their physical coordinates."""
    counts = measurements.inputs.photons_per_frame.value
    fractions = measurements.inputs.ee.value
    widths = measurements.inputs.fwhm.value
    count_axis = measurements.photons_per_frame.value
    width_axis = measurements.fwhm.value
    product = measurements.ee is None
    if product:
        grid_counts, grid_widths = np.meshgrid(count_axis, width_axis, indexing="ij")
        grid_fractions = np.ones_like(grid_counts)
        interpolation_counts = counts * fractions
    else:
        ee_axis = measurements.ee.value
        grid_counts, grid_fractions, grid_widths = np.meshgrid(
            count_axis, ee_axis, width_axis, indexing="ij"
        )
        interpolation_counts = counts

    for captured, grid in zip(
        (counts, fractions, widths),
        (grid_counts, grid_fractions, grid_widths),
        strict=True,
    ):
        if not np.array_equal(captured[:grid_count], grid.ravel()):
            raise ValueError(
                "Reconstructor measurements do not match the ordered grid."
            )

    checks = slice(grid_count, grid_count + check_count)
    axes = [(interpolation_counts[checks], count_axis), (widths[checks], width_axis)]
    if not product:
        axes.append((fractions[checks], ee_axis))
    if any(np.any((values < axis[0]) | (values > axis[-1])) for values, axis in axes):
        raise ValueError("Reconstructor interpolation checks must be inside the grid.")

    equal_signal = slice(grid_count + check_count, None)
    signal = (counts[equal_signal] * fractions[equal_signal]).reshape(-1, 3)
    width = widths[equal_signal].reshape(-1, 3)
    ee = fractions[equal_signal].reshape(-1, 3)
    # The nominal signal is held fixed even when flux and EE were separately rounded.
    tolerance = 8 * np.finfo(np.float32).eps
    if (
        not np.allclose(signal, signal[:, :1], rtol=tolerance, atol=0)
        or not np.allclose(width, width[:, :1], rtol=tolerance, atol=0)
        or np.any(np.diff(np.sort(ee, axis=1), axis=1) <= 0)
    ):
        raise ValueError(
            "Each equal-signal check needs three distinct EE values at fixed signal and FWHM."
        )


def _reconstructor_calibration_inputs(
    photons_per_frame: u.Quantity,
    fwhm: u.Quantity,
    *,
    ee: u.Quantity | None = None,
    check_count: int = _INTERPOLATION_CHECK_COUNT,
    seed: int = _INTERPOLATION_CHECK_SEED,
    dtype: DTypeLike = np.float32,
) -> ReconstructorNoiseInputs:
    """Construct the deterministic ordered batch for pre-filter noise calibration.

    Count/width inputs are increasing physical axes. ee=None uses a P*EE axis;
    a supplied increasing fraction axis keeps P and EE separate. The batch
    contains flattened ij-grid points, seeded interpolation check points and
    24 equal-signal triples.
    This function requires no calibration object or native software.

    Args:
        photons_per_frame: Increasing axis of photon counts or, with ``ee=None``,
            the product of photon count and encircled energy.
        fwhm: Increasing angular FWHM axis.
        ee: Optional increasing encircled-energy fractions.
        check_count: Number of interpolation check points. Use the batch's
            count when validating retained measurements.
        seed: Seed controlling the ordered interpolation checks.
        dtype: Numerical precision for the generated coordinates.

    Returns:
        Ordered grid, interpolation and equal-signal cases for native measurement.

    Raises:
        ValueError: If axes, validation settings or precision are invalid.
    """
    dtype = validate_psf_dtype(dtype)
    photons = _axis(photons_per_frame, u.photon, "photons_per_frame", dtype=dtype).value
    widths = _axis(fwhm, u.mas, "fwhm", dtype=dtype).value
    encircled = None if ee is None else _axis(ee, u.one, "ee", dtype=dtype).value
    if encircled is not None and np.any(encircled > 1):
        raise ValueError("ee must be <=1")
    _count(seed, "seed", 0)
    axes = (
        {"signal": photons, "fwhm": widths}
        if ee is None
        else {"photons": photons, "ee": encircled, "fwhm": widths}
    )
    grid = np.meshgrid(*axes.values(), indexing="ij")
    rng = np.random.default_rng(seed)
    random = {
        name: rng.uniform(a[0], a[-1], check_count).astype(dtype)
        if name == "ee"
        else np.exp(rng.uniform(np.log(a[0]), np.log(a[-1]), check_count).astype(dtype))
        for name, a in axes.items()
    }
    values = {
        name: np.r_[part.ravel(), random[name]]
        for name, part in zip(axes, grid, strict=True)
    }
    counts = values["signal"] if ee is None else values["photons"]
    fractions = np.ones_like(counts) if ee is None else values["ee"]
    bounds = photons[[0, -1]] if ee is None else photons[[0, -1]] * encircled[[0, -1]]
    signal = np.repeat(np.geomspace(*bounds, 6), 12)
    product_width = np.tile(np.repeat(np.geomspace(*widths[[0, -1]], 4), 3), 6)
    product_ee = np.tile(np.array([0.2, 0.5, 1.0], dtype=dtype), 24)
    return ReconstructorNoiseInputs(
        dtype=dtype,
        photons_per_frame=np.r_[counts, signal / product_ee] * u.photon,
        ee=np.r_[fractions, product_ee] * u.one,
        fwhm=np.r_[values["fwhm"], product_width] * u.mas,
    )


# Fitted noise prior and physical queries


@dataclass(frozen=True, kw_only=True)
class ReconstructorCalibrationResult:
    """Standalone build output; saving remains an explicit operation.

    Attributes:
        model: Immutable pre-filter noise prior.
        diagnostics: Grid point, interpolation and representation checks.
    """

    model: ReconstructorNoiseModel
    diagnostics: Mapping

    def __post_init__(self):
        if not isinstance(self.model, ReconstructorNoiseModel):
            raise TypeError("model must be ReconstructorNoiseModel")
        object.__setattr__(self, "diagnostics", immutable_metadata(self.diagnostics))


def build_reconstructor_calibration(
    measurements: ReconstructorCalibrationMeasurements,
    *,
    interpolation: str = "log-linear",
    dtype: DTypeLike = np.float32,
) -> ReconstructorCalibrationResult:
    """Validate measurements and build the calibrated prior without native access.

    Reject anisotropic/cross-axis priors and unjustified P*EE reduction. Preserve
    population/isotropy thresholds, recorded interpolation checks and interpolation
    arithmetic. No files are opened or saved by this operation.

    Args:
        measurements: Pre-filter covariance measurements for fitting and validation.
        interpolation: Strategy for interpolating the scalar variance prior.
        dtype: Numerical precision for validation and fitted state.

    Returns:
        The prior and interpolation, isotropy and equal-signal diagnostics.

    Raises:
        TypeError: If measurements is not an ordered reconstructor record.
        ValueError: If the measurements do not support a valid scalar prior.
    """
    if not isinstance(measurements, ReconstructorCalibrationMeasurements):
        raise TypeError("measurements must be ReconstructorCalibrationMeasurements")
    dtype = validate_psf_dtype(dtype)
    # Captured query coordinates remain authoritative; rebuilding at another
    # precision must not regenerate a different random acquisition batch.
    covariance = np.asarray(measurements.covariance.to_value(u.mas**2), dtype=dtype)
    variance = np.diagonal(covariance, axis1=-2, axis2=-1)
    if np.any(variance <= 0):
        raise ValueError("nonpositive noise variance")
    scale = np.sqrt(variance[:, 0] * variance[:, 1])
    if np.any(abs(covariance[:, 0, 1]) / scale > 1e-8) or np.any(
        abs(covariance[:, 1, 0]) / scale > 1e-8
    ):
        raise ValueError("cross-axis noise cannot be represented by the scalar prior")
    isotropy = float(np.max(abs(variance[:, 0] / variance[:, 1] - 1)))
    if isotropy > 1e-8:
        raise ValueError("anisotropic noise cannot be represented by the scalar prior")
    scalar = variance.mean(axis=1)
    dimensions = (
        (len(measurements.photons_per_frame), len(measurements.fwhm))
        if measurements.ee is None
        else (
            len(measurements.photons_per_frame),
            len(measurements.ee),
            len(measurements.fwhm),
        )
    )
    count = int(np.prod(dimensions))
    check_count = measurements._interpolation_check_count
    if len(scalar) != count + check_count + _REDUCTION_QUERY_COUNT:
        raise ValueError("unexpected calibration batch length")
    product = scalar[count + check_count :].reshape(-1, 3)
    reduction = float(np.max(abs(product / product[:, :1] - 1)))
    if measurements.ee is None and reduction > max(1e-10, 8 * np.finfo(dtype).eps):
        raise ValueError("P*EE reduction is unsupported; use separate inputs")
    model = ReconstructorNoiseModel(
        dtype=dtype,
        producer_dtype=dtype,
        grid_precision=coarsest_precision(dtype, measurements.grid_precision),
        photons_per_frame=measurements.photons_per_frame,
        fwhm=measurements.fwhm,
        ee=measurements.ee,
        variance=scalar[:count].reshape(dimensions) * u.mas**2,
        interpolation=interpolation,
    )
    prediction = model.predict(
        photons_per_frame=measurements.inputs.photons_per_frame[: count + check_count],
        ee=measurements.inputs.ee[: count + check_count],
        fwhm=measurements.inputs.fwhm[: count + check_count],
    ).value[..., 0, 0]
    grid_point_error = float(np.max(abs(prediction[:count] / scalar[:count] - 1)))
    if grid_point_error > max(1e-12, 16 * np.finfo(dtype).eps):
        raise ValueError("interpolator does not reproduce values at grid points")
    error = prediction[count:] / scalar[count : count + check_count] - 1
    return ReconstructorCalibrationResult(
        model=model,
        diagnostics={
            "grid_point_max_relative_error": grid_point_error,
            "interpolation_check_count": check_count,
            "interpolation_check_median_abs_percent": float(
                np.median(abs(error)) * 100
            ),
            "interpolation_check_p95_abs_percent": float(
                np.percentile(abs(error), 95) * 100
            ),
            "interpolation_check_max_abs_percent": float(np.max(abs(error)) * 100),
            "isotropy_max_relative_error": isotropy,
            "product_max_relative_error": reduction,
            "product_reduction_verified": reduction <= 1e-10,
            "product_group_count": 24,
            "native_points": len(scalar),
            "interpolation": interpolation,
            "shape": list(dimensions),
        },
    )


# Save and load fitted noise priors


def save_reconstructor_measurements(
    measurements: ReconstructorCalibrationMeasurements, path: str | Path
) -> None:
    """Atomically retain the complete ordered physical batch for offline building.

    Args:
        measurements: The ordered grid and validation measurements.
        path: Destination NPZ file. Create its parent directories if
            needed. Atomically replace any existing destination.

    Raises:
        TypeError: If the input is not the expected calibration record.
    """
    if not isinstance(measurements, ReconstructorCalibrationMeasurements):
        raise TypeError("unsupported measurement type")
    header = {
        "schema": _MEASUREMENTS,
        "version": 2,
        "precision": measurements.dtype.name,
        "holdouts": measurements._interpolation_check_count,
        "seed": measurements.seed,
        "representation": "product" if measurements.ee is None else "separate",
        "units": {"count": "ph", "fwhm": "mas", "ee": "", "covariance": "mas2"},
    }
    if measurements.grid_precision != measurements.dtype:
        header["grid_precision"] = measurements.grid_precision.name
    arrays = {
        "photons_per_frame": measurements.photons_per_frame.value,
        "fwhm": measurements.fwhm.value,
        "input_photons": measurements.inputs.photons_per_frame.value,
        "input_ee": measurements.inputs.ee.value,
        "input_fwhm": measurements.inputs.fwhm.value,
        "covariance": measurements.covariance.value,
    }
    if measurements.ee is not None:
        arrays["ee"] = measurements.ee.value
    import json

    with atomic_output_path(Path(path)) as temporary, temporary.open("wb") as stream:
        np.savez_compressed(stream, __header__=json.dumps(header), **arrays)


def load_reconstructor_measurements(
    path: str | Path,
) -> ReconstructorCalibrationMeasurements:
    """Load strict physical measurement arrays; never inspect native acquisition files.

    Args:
        path: Path to the saved NPZ file.

    Returns:
        The ordered grid and validation measurements reconstructed at its stored precision.

    Raises:
        FileNotFoundError: If a required file is missing.
        ValueError: If its schema or numerical contents are invalid.
    """
    import json

    with np.load(Path(path), allow_pickle=False) as saved:
        header = json.loads(str(saved["__header__"]))
        validate_calibration_data_precision(header, saved)
        if (
            (
                set(header)
                - (
                    {"precision", "grid_precision"}
                    if header.get("version") == 2
                    else set()
                )
            )
            != {"schema", "version", "holdouts", "seed", "representation", "units"}
            or header["schema"] != _MEASUREMENTS
            or type(header["version"]) is not int
            or header["version"] not in (1, 2)
            or header["units"]
            != {"count": "ph", "fwhm": "mas", "ee": "", "covariance": "mas2"}
        ):
            raise ValueError("invalid reconstructor measurement schema/units")
        product = header["representation"] == "product"
        if header["representation"] not in ("product", "separate") or set(
            saved.files
        ) != {
            "__header__",
            "photons_per_frame",
            "fwhm",
            "input_photons",
            "input_ee",
            "input_fwhm",
            "covariance",
            *(["ee"] if not product else []),
        }:
            raise ValueError("invalid reconstructor measurement fields")
        _count(header["holdouts"], "stored interpolation check count")
        measurements = ReconstructorCalibrationMeasurements(
            dtype=header.get("precision", np.float64),
            photons_per_frame=saved["photons_per_frame"] * u.photon,
            fwhm=saved["fwhm"] * u.mas,
            ee=None if product else saved["ee"] * u.one,
            inputs=ReconstructorNoiseInputs(
                dtype=header.get("precision", np.float64),
                photons_per_frame=saved["input_photons"] * u.photon,
                ee=saved["input_ee"] * u.one,
                fwhm=saved["input_fwhm"] * u.mas,
            ),
            covariance=saved["covariance"] * u.mas**2,
            seed=header["seed"],
            grid_precision=header.get("grid_precision"),
        )
        if header["holdouts"] != measurements._interpolation_check_count:
            raise ValueError(
                "stored interpolation check count does not match the measurements"
            )
        return measurements


# Solve the field-centre reconstructor

def save_reconstructor_calibration(model: ReconstructorNoiseModel | ReconstructorCalibrationResult, path: str | Path) -> None:
    """Save the fitted model and, when supplied, its calibration diagnostics."""
    if isinstance(model, ReconstructorCalibrationResult):
        save_reconstructor_calibration_product(model.model, path, diagnostics=model.diagnostics)
    else:
        save_reconstructor_calibration_product(model, path)
