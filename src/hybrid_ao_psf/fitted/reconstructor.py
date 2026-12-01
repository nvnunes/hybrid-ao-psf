"""Reusable pre-filter noise measurements and the calibrated LO noise prior."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
from ao_core.models.reconstruction import lo_reconstructor
from ao_core.models.reconstruction import (
    solve_lo_reconstructor as _shared_solve_lo_reconstructor,
)
from astropy import units as u
from numpy.typing import DTypeLike
from scipy.interpolate import RegularGridInterpolator

from .._units import _quantity
from .._validation import coarsest_precision, snap_coordinate_range, validate_psf_dtype
from .contracts import (
    _PhysicalRecord,
)
from .covariance import CovarianceFunctions
from .products import load_product, save_product

_KIND = "hybrid-ao-psf-reconstructor-noise"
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
class ReconstructorNoiseModel(_PhysicalRecord):
    """Immutable rectangular, isotropic pre-filter noise prior.

    Attributes:
        producer_dtype: Recorded calibration precision, or None when unknown.
        grid_precision: Coarsest coordinate precision retained through preparation.
        dtype: Real calculation/state precision, float32 by default or float64.
        photons_per_frame: Positive increasing count axis, P*EE when ee=None.
        fwhm: Positive increasing angular width axis.
        variance: Positive angular-squared grid with ij axis ordering.
        ee: Optional increasing EE axis between photon count and width.
        interpolation: linear or log-linear; counts, width and variance are
            logarithmic in the latter, while EE remains linear.

    This is the centred prior used to choose reconstruction weights, not the
    measured WFS variance used in noise-command propagation. Queries never
    extrapolate and require no native configuration or controller settings.
    """

    photons_per_frame: u.Quantity
    fwhm: u.Quantity
    variance: u.Quantity
    ee: u.Quantity | None = None
    interpolation: str = "log-linear"
    _interpolator: object = field(init=False, repr=False, compare=False)

    dtype: DTypeLike = field(default=np.float32, kw_only=True)
    producer_dtype: DTypeLike | None = field(default=None, kw_only=True)
    grid_precision: DTypeLike | None = field(default=None, kw_only=True)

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
        photons = _axis(
            self.photons_per_frame, u.photon, "photons_per_frame", dtype=self.dtype
        )
        widths = _axis(self.fwhm, u.mas, "fwhm", dtype=self.dtype)
        ee = None if self.ee is None else _axis(self.ee, u.one, "ee", dtype=self.dtype)
        if ee is not None and np.any(ee.value > 1):
            raise ValueError("ee must be <=1")
        axes = (
            (photons.value, widths.value)
            if ee is None
            else (photons.value, ee.value, widths.value)
        )
        variance = _quantity(
            self.variance, u.mas**2, "variance", len(axes), dtype=self.dtype
        )
        if variance.shape != tuple(map(len, axes)) or np.any(variance.value <= 0):
            raise ValueError("variance must be positive and match the declared grid")
        if self.interpolation not in ("linear", "log-linear"):
            raise ValueError("interpolation must be linear or log-linear")
        logarithmic = self.interpolation == "log-linear"
        coordinates = tuple(
            np.log(axis) if logarithmic and not (len(axes) == 3 and i == 1) else axis
            for i, axis in enumerate(axes)
        )
        interpolator = RegularGridInterpolator(
            coordinates,
            np.log(variance.value) if logarithmic else variance.value,
            bounds_error=True,
        )
        for name, value in (
            ("photons_per_frame", photons),
            ("fwhm", widths),
            ("ee", ee),
            ("variance", variance),
            ("_interpolator", interpolator),
        ):
            object.__setattr__(self, name, value)

    def prepare(self, *, dtype: DTypeLike = np.float32) -> ReconstructorNoiseModel:
        """Copy runtime table state without changing saved producer precision.

        Args:
            dtype: Numerical precision, either float32 or float64.

        Returns:
            A separate pre-filter noise provider at the requested precision.

        Raises:
            ValueError: If the precision is unsupported or conversion invalidates the calibrated range.
        """
        return replace(self, dtype=validate_psf_dtype(dtype))

    def predict(
        self, *, photons_per_frame: u.Quantity, ee: u.Quantity, fwhm: u.Quantity
    ) -> u.Quantity:
        """Return broadcast (...,2,2) angular covariance blocks in physical x/y.

        Positive counts and widths and EE in (0,1] must lie inside table range.
        Product tables bound P*EE, rather than P and EE separately. No additional
        scientific approximation or extrapolation is applied during evaluation.

        Args:
            photons_per_frame: Incident photon counts for the NGS query.
            ee: Encircled-energy fractions in (0, 1].
            fwhm: Angular spot widths.

        Returns:
            Independent x/y covariance for each broadcast query, in square milliarcseconds.

        Raises:
            ValueError: If queries cannot broadcast or exceed measured range.
        """
        if not all(isinstance(v, u.Quantity) for v in (photons_per_frame, ee, fwhm)):
            raise TypeError("noise queries require physical quantities")
        photons, fraction, width = np.broadcast_arrays(
            np.asarray(photons_per_frame.to_value(u.photon), dtype=self.dtype),
            np.asarray(ee.to_value(u.one), dtype=self.dtype),
            np.asarray(fwhm.to_value(u.mas), dtype=self.dtype),
        )
        if any(
            v.dtype.kind not in "fiu" or not np.isfinite(v).all() or np.any(v <= 0)
            for v in (photons, fraction, width)
        ) or np.any(fraction > 1):
            raise ValueError("positive counts/FWHM and EE in (0,1] required")
        values = (
            (photons * fraction, width)
            if self.ee is None
            else (photons, fraction, width)
        )
        axes = (
            (self.photons_per_frame.value, self.fwhm.value)
            if self.ee is None
            else (self.photons_per_frame.value, self.ee.value, self.fwhm.value)
        )
        names = (
            ("signal", "fwhm")
            if self.ee is None
            else ("photons_per_frame", "ee", "fwhm")
        )
        precision = self.grid_precision
        values = tuple(
            snap_coordinate_range(value, axis, dtype=precision, label=name)
            for name, value, axis in zip(names, values, axes, strict=True)
        )
        logarithmic = self.interpolation == "log-linear"
        coordinates = [
            np.log(v) if logarithmic and not (self.ee is not None and i == 1) else v
            for i, v in enumerate(values)
        ]
        coordinates = [
            snap_coordinate_range(value, axis, dtype=precision, label=name)
            for value, axis, name in zip(
                coordinates, self._interpolator.grid, names, strict=True
            )
        ]
        predicted = self._interpolator(
            np.column_stack([v.ravel() for v in coordinates])
        )
        predicted = np.asarray(predicted, dtype=self.dtype)
        if logarithmic:
            predicted = np.exp(predicted)
        return (
            predicted.reshape(width.shape)[..., None, None]
            * np.eye(2, dtype=self.dtype)
            * u.mas**2
        )

    def build_measurement_noise_covariance(
        self, *, photons_per_frame: u.Quantity, ee: u.Quantity, fwhm: u.Quantity
    ) -> u.Quantity:
        """Return block-diagonal C_eta for a nonempty one-dimensional NGS list.

        Args:
            photons_per_frame: Incident photon counts for the NGS query.
            ee: Encircled-energy fractions in (0, 1].
            fwhm: Angular spot widths.

        Returns:
            Block-diagonal ``(2*NGS, 2*NGS)`` covariance in square milliarcseconds,
            with interleaved x/y coordinates.

        Raises:
            ValueError: If inputs are invalid or outside the model range.
        """
        blocks = self.predict(photons_per_frame=photons_per_frame, ee=ee, fwhm=fwhm)
        if blocks.ndim != 3 or not len(blocks):
            raise ValueError("C_eta requires a nonempty one-dimensional NGS list")
        return np.diag(np.repeat(blocks.value[:, 0, 0], 2)) * u.mas**2


# Build the noise prior


def save_reconstructor_calibration(
    model: ReconstructorNoiseModel, path: str | Path, *, diagnostics=None
) -> None:
    """Save the runtime prior to a JSON manifest, preserving accepted data on failure.

    Args:
        model: The fitted pre-filter reconstructor noise prior.
        path: Destination JSON manifest. Create its parent directories if
            needed. Store the numerical array file beside the manifest. Replace
            the manifest only after saving the array file.

    Raises:
        TypeError: If the input is not the expected calibration record.
    """
    if not isinstance(model, ReconstructorNoiseModel):
        raise TypeError("model must be ReconstructorNoiseModel")
    arrays = {
        "photons_per_frame": model.photons_per_frame.value,
        "fwhm": model.fwhm.value,
        "variance": model.variance.value,
    }
    if model.ee is not None:
        arrays["ee"] = model.ee.value
    save_product(
        path,
        _KIND,
        {
            "precision": model.dtype.name,
            "grid_precision": model.grid_precision.name,
            "producer_precision": None
            if model.producer_dtype is None
            else np.dtype(model.producer_dtype).name,
            "representation": "product" if model.ee is None else "separate",
            "interpolation": model.interpolation,
            "units": {
                "photons_per_frame": "ph",
                "fwhm": "mas",
                "variance": "mas2",
                "ee": "",
            },
        },
        arrays,
        diagnostics=diagnostics,
    )


def load_reconstructor_calibration(path: str | Path) -> ReconstructorNoiseModel:
    """Load a strict shared prior without detector metadata or native software.

    Args:
        path: Path to the saved JSON manifest.

    Returns:
        The fitted pre-filter reconstructor noise prior reconstructed at its stored precision.

    Raises:
        FileNotFoundError: If a required file is missing.
        ValueError: If its schema or numerical contents are invalid.
    """
    header, arrays = load_product(path, _KIND)
    if (set(header) - {"precision", "producer_precision", "grid_precision"}) != {
        "schema",
        "version",
        "array_file",
        "array_file_sha256",
        "representation",
        "interpolation",
        "units",
    } or header["units"] != {
        "photons_per_frame": "ph",
        "fwhm": "mas",
        "variance": "mas2",
        "ee": "",
    }:
        raise ValueError("invalid reconstructor model fields/units")
    representation = header["representation"]
    if (
        representation not in ("product", "separate")
        or arrays is None
        or set(arrays)
        != {
            "photons_per_frame",
            "fwhm",
            "variance",
            *(["ee"] if representation == "separate" else []),
        }
    ):
        raise ValueError("invalid reconstructor axes/representation")
    return ReconstructorNoiseModel(
        dtype=header.get("precision", arrays["variance"].dtype),
        producer_dtype=header.get("producer_precision"),
        grid_precision=header.get("grid_precision"),
        photons_per_frame=arrays["photons_per_frame"] * u.photon,
        fwhm=arrays["fwhm"] * u.mas,
        variance=arrays["variance"] * u.mas**2,
        ee=None if representation == "product" else arrays["ee"] * u.one,
        interpolation=header["interpolation"],
    )


# Save and load noise measurements


def solve_lo_reconstructor(
    ngs_covariance: u.Quantity,
    centre_ngs_covariance: u.Quantity,
    measurement_noise: u.Quantity,
    *,
    dtype: DTypeLike = np.float32,
) -> u.Quantity:
    """Solve absolute field-centre LO weights from explicit angular covariances.

    NGS/NGS and noise inputs have shape (2*N,2*N); field-centre/NGS has shape
    (2,2*N), in interleaved physical x/y order. Convert all to mas squared and
    solve R=Cas(Css+C_eta)^-1 without conditioning or block normalization. One
    NGS returns I. Return an immutable dimensionless (2,2*N) quantity. No
    calibrated model or native software is required; singular matrices raise.

    Args:
        ngs_covariance: Atmospheric covariance between all NGS tilt axes.
        centre_ngs_covariance: Field-centre tilt cross-covariance with NGS axes.
        measurement_noise: Pre-filter NGS measurement-noise covariance.
        dtype: Numerical precision of the solve.

    Returns:
        Dimensionless field-centre weights in interleaved NGS x/y order.

    Raises:
        TypeError: If a covariance lacks an Astropy quantity.
        ValueError: If covariance inputs are invalid.
        numpy.linalg.LinAlgError: If the required multistar matrix is singular.
    """
    return _shared_solve_lo_reconstructor(
        ngs_covariance, centre_ngs_covariance, measurement_noise, dtype=dtype
    )


def _evaluate_reconstructor_covariances(
    covariances: CovarianceFunctions,
    ngs_positions: u.Quantity,
    zenith_angle: u.Quantity,
) -> tuple[u.Quantity, u.Quantity]:
    """Pack unfiltered NGS/NGS and centre/NGS covariance in interleaved x/y order."""
    x, y = ngs_positions.T
    blocks = covariances.C_t_t(
        x[:, None], y[:, None], x[None, :], y[None, :], zenith_angle=zenith_angle
    ).to(u.mas**2)
    centre = covariances.C_t_t(
        0 * u.arcsec, 0 * u.arcsec, x, y, zenith_angle=zenith_angle
    ).to(u.mas**2)
    components = 2 * len(ngs_positions)
    return (
        blocks.transpose(0, 2, 1, 3).reshape(components, components),
        centre.transpose(1, 0, 2).reshape(2, components),
    )


def build_lo_reconstructor(
    covariances: CovarianceFunctions,
    noise: ReconstructorNoiseModel,
    *,
    ngs_positions: u.Quantity,
    zenith_angle: u.Quantity,
    photons_per_frame: u.Quantity,
    ee: u.Quantity,
    fwhm: u.Quantity,
    dtype: DTypeLike = np.float32,
) -> np.ndarray:
    """Return absolute dimensionless field-centre LO weights, shape (2,2*N).

    Use the calibrated unfiltered atmospheric covariance and separate centred
    pre-filter noise prior. Physical inputs are an (N,2) angular direction list,
    scalar zenith angle and per-NGS photon counts, EE and angular FWHM. One NGS
    returns identity without querying either provider. No sensing gain, measured
    noise variance, weight normalization or covariance conditioning is introduced.
    Unsupported queries and unsolvable covariance matrices propagate errors.

    Args:
        covariances: Calibrated interpolator supplying atmospheric field covariances.
        noise: Calibrated reconstructor noise prior.
        ngs_positions: Cartesian angular NGS positions with shape ``(NGS, 2)``.
        zenith_angle: Common angular viewing coordinate.
        photons_per_frame: Incident photon count per NGS.
        ee: Encircled-energy fraction per NGS.
        fwhm: Angular spot width per NGS.
        dtype: Numerical precision of the reconstruction.

    Returns:
        Dimensionless reconstructing weights with two interleaved columns per NGS.

    Raises:
        ValueError: If the supplied inputs or their calibrated range are invalid.
    """
    from .._units import _angle

    dtype = validate_psf_dtype(dtype)
    positions = _quantity(ngs_positions, u.arcsec, "ngs_positions", 2, dtype=dtype)
    angle = _angle(zenith_angle, dtype=dtype)
    if positions.shape[1] != 2:
        raise ValueError("ngs_positions must have shape (N,2)")
    if not all(
        isinstance(value, u.Quantity) for value in (photons_per_frame, ee, fwhm)
    ):
        raise TypeError("counts, EE and FWHM must be physical quantities")
    counts, fractions, widths = (
        np.atleast_1d(np.asarray(value.to_value(unit), dtype=dtype))
        for value, unit in ((photons_per_frame, u.photon), (ee, u.one), (fwhm, u.mas))
    )
    n = len(positions)
    if any(
        value.shape != (n,) or not np.isfinite(value).all() or np.any(value <= 0)
        for value in (counts, fractions, widths)
    ) or np.any(fractions > 1):
        raise ValueError("one positive count/FWHM and EE in (0,1] required per NGS")
    if n == 1:
        return np.eye(2, dtype=dtype)
    if covariances is None or not isinstance(noise, ReconstructorNoiseModel):
        raise ValueError(
            "multiple NGS require calibrated atmospheric and noise providers"
        )
    ngs_covariance, centre_ngs_covariance = _evaluate_reconstructor_covariances(
        covariances, positions, angle
    )
    prior = noise.build_measurement_noise_covariance(
        photons_per_frame=counts * u.photon, ee=fractions * u.one, fwhm=widths * u.mas
    ).to_value(u.mas**2)
    return lo_reconstructor(
        ngs_covariance.value, centre_ngs_covariance.value, prior, dtype=dtype
    )
