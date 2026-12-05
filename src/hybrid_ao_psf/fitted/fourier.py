"""Packed fitted centroid-error Fourier tables shared by the input providers."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
from ao_core.models.lo import (
    CentroidErrorFourierTable,
    NormalizedCentroidErrorFourierTable,
)
from astropy import units as u

from .._io import atomic_output_path
from .._validation import snap_coordinate_range
from ..interpolation._core import make_read_only
from .sensing_grid import rectangular_neighbors

FOURIER_TABLE_FILE = "fourier.h5"
FOURIER_FREQUENCY_SPACING = 0.05
FOURIER_FREQUENCY_BAND = 4.5
_AXIS_NAMES = ("zenith_deg", "x_arcsec", "y_arcsec", "magnitude")
_SCHEMA = "hybrid-ao-psf-fitted-fourier"


def _packed_centroid_table(samples):
    """Tabulate dimensionless centroid pairs on the shared fitted frequency grid."""
    table = CentroidErrorFourierTable.from_samples(
        samples * u.mas,
        fft_side=1024,
        frequency_band=FOURIER_FREQUENCY_BAND / u.mas,
        frequency_spacing=FOURIER_FREQUENCY_SPACING / u.mas,
    )
    return table.coefficients[len(table.coefficients) // 2 :].astype(np.complex64)


def _checked_axes(axes):
    axes = tuple(np.asarray(axis, dtype=np.float64) for axis in axes)
    if len(axes) != len(_AXIS_NAMES):
        raise ValueError("Fourier tables require zenith, x, y and magnitude axes.")
    for name, axis in zip(_AXIS_NAMES, axes, strict=True):
        if (
            axis.ndim != 1
            or not axis.size
            or not np.isfinite(axis).all()
            or np.any(np.diff(axis) <= 0)
        ):
            raise ValueError(
                f"Fourier table axis {name} must be finite and increasing."
            )
    if axes[0][0] < 0 or axes[0][-1] >= 90:
        raise ValueError("Fourier zenith angles must be in [0, 90) degrees.")
    return axes


def _packed_shape(spacing, band):
    if not np.isfinite([spacing, band]).all() or min(spacing, band) <= 0:
        raise ValueError(
            "Fourier frequency spacing and band must be positive and finite."
        )
    ratio = band / spacing
    # Snap an integral band to its knot before allowing the cubic margin.
    nearest = round(ratio)
    radius = (
        nearest
        if np.isclose(ratio, nearest, rtol=1e-12, atol=0)
        else int(np.ceil(ratio))
    ) + 3
    return radius + 1, 2 * radius + 1


def save_fourier_tables(path, axes, spacing, band, tables):
    """Save complete indexed packed tables on normalized centroid-frequency axes."""
    axes = _checked_axes(axes)
    packed_shape = _packed_shape(spacing, band)
    grid_shape = (2, *(len(axis) for axis in axes))
    with atomic_output_path(Path(path)) as temporary, h5py.File(temporary, "w") as file:
        file.attrs.update(
            schema=_SCHEMA,
            schema_version=1,
            frequency_spacing=spacing,
            frequency_band=band,
        )
        for name, axis in zip(_AXIS_NAMES, axes, strict=True):
            file.create_dataset(name, data=axis)
        dataset = file.create_dataset(
            "coefficients",
            shape=(*grid_shape, *packed_shape),
            dtype=np.complex64,
            chunks=(1, 1, 1, 1, 1, *packed_shape),
        )
        written = np.zeros(grid_shape, dtype=bool)
        for index, table in tables:
            if written[index]:
                raise ValueError(f"Duplicate Fourier table at {index}.")
            if table.shape != packed_shape or not np.isfinite(table).all():
                raise ValueError(f"Invalid packed Fourier table at {index}.")
            dataset[index] = table
            written[index] = True
        if not written.all():
            raise ValueError("The Fourier table grid is incomplete.")


@dataclass(frozen=True, eq=False)
class FittedFourierTables:
    """Immutable grid metadata with resident or HDF5-backed packed coefficients."""

    path: Path
    zenith: np.ndarray
    axes: tuple[np.ndarray, ...]
    spacing: float
    band: float
    _coefficients: np.ndarray | None = field(default=None, repr=False)

    @classmethod
    def load(cls, path, *, eager: bool = False):
        """Validate the fitted table schema and preload coefficients when requested."""
        path = Path(path).resolve()
        with h5py.File(path, "r") as file:
            if (
                file.attrs.get("schema") != _SCHEMA
                or file.attrs.get("schema_version") != 1
            ):
                raise ValueError(f"Unsupported fitted Fourier table file: {path}")
            zenith, x, y, magnitude = _checked_axes(
                [file[key][:] for key in _AXIS_NAMES]
            )
            spacing = float(file.attrs["frequency_spacing"])
            band = float(file.attrs["frequency_band"])
            packed = _packed_shape(spacing, band)
            coefficients = file["coefficients"]
            if (
                coefficients.shape
                != (2, len(zenith), len(x), len(y), len(magnitude), *packed)
                or coefficients.dtype != np.dtype(np.complex64)
                or coefficients.chunks != (1, 1, 1, 1, 1, *packed)
            ):
                raise ValueError(f"Invalid packed Fourier coefficient dataset: {path}")
            packed_coefficients = coefficients[...] if eager else None
        axes = (1 / np.cos(np.deg2rad(zenith)), x, y, magnitude)
        for axis in (zenith, *axes):
            axis.setflags(write=False)
        if packed_coefficients is not None:
            packed_coefficients.setflags(write=False)
        return cls(path, zenith, axes, spacing, band, packed_coefficients)

    @contextmanager
    def _coefficient_source(self):
        if self._coefficients is not None:
            yield self._coefficients
        else:
            with h5py.File(self.path, "r") as file:
                yield file["coefficients"]

    def lookup(self, positions, magnitudes, zenith_angle, *, family):
        """Blend the needed unit-variance table chunks in star order."""
        dtype = positions.dtype
        zenith = snap_coordinate_range(
            zenith_angle.to_value(u.deg),
            self.zenith,
            dtype=dtype,
            label="Fourier zenith angle",
        ).item()
        airmass = 1 / np.cos(np.deg2rad(zenith))
        coordinates = (
            np.full(len(positions), airmass),
            *positions.to_value(u.arcsec).T,
            magnitudes.to_value(u.mag),
        )
        points = np.column_stack(
            [
                snap_coordinate_range(
                    values, axis, dtype=dtype, label=f"Fourier {label}"
                )
                for values, axis, label in zip(
                    coordinates, self.axes, _AXIS_NAMES, strict=True
                )
            ]
        )
        family_index = int(family == "multi")
        result = []
        with self._coefficient_source() as dataset:
            for point in points:
                packed = np.zeros(dataset.shape[-2:], dtype=np.complex128)
                for corner, weight in rectangular_neighbors(point, self.axes):
                    index = tuple(
                        np.searchsorted(axis, value)
                        for axis, value in zip(self.axes, corner, strict=True)
                    )
                    packed += weight * dataset[(family_index, *index)].astype(
                        np.complex128
                    )
                coefficients = np.concatenate((packed[:0:-1, ::-1].conj(), packed))
                result.append(
                    NormalizedCentroidErrorFourierTable(
                        coefficients=make_read_only(coefficients),
                        frequency_spacing=self.spacing,
                        frequency_band=self.band,
                    )
                )
        return tuple(result)
