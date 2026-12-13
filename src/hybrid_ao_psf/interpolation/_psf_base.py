"""Shared HDF5 lifecycle for PSF image interpolators."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, ClassVar, Self

import h5py
import numpy as np
from astropy import units as u
from numpy.typing import DTypeLike

from .._io import atomic_output_path
from .._units import _PhysicalRecord
from .._validation import (
    coarsest_precision,
    require_positive_scalar,
    validate_psf_dtype,
)
from ..contracts import PsfPrediction
from ..psf_library import _KIND, _VERSION, PsfLibrary, _create_library
from ._core import cast_interpolator_value, interpolator_views, make_read_only

_AXES = {
    "zenith_angle_axis": u.deg,
    "airmass_axis": u.one,
    "wavelength_axis": u.um,
    "x": u.arcsec,
    "y": u.arcsec,
    "pixel_scale_grid": u.mas,
}


@dataclass(frozen=True)
class BasePsfInterpolator(PsfLibrary, _PhysicalRecord, ABC):
    """PSF library with a versioned interpolation group and read-only fitting data.

    A subclass supplies a method name, evaluation and validation. It can
    provide its own HDF5 datasets within the interpolation group using the
    read and write hooks. The base saves the common grid axes and image rows,
    so a plain PSF library can still return exact samples from the file.

    The grid stores the dimensions named by `coordinate_order`, followed
    by the image rows and columns. `x` and `y` are angular field axes or paired
    field positions. Pixel scales are indexed by the varying physical axes.
    """

    interpolation_group: ClassVar[str] = "interpolation"
    interpolation_version: ClassVar[int] = 1
    method: ClassVar[str]

    coordinate_order: tuple[str, ...]
    zenith_angle_axis: u.Quantity
    airmass_axis: u.Quantity
    wavelength_axis: u.Quantity
    x: u.Quantity
    y: u.Quantity
    psf_shape: tuple[int, int] = field()
    pixel_scale_grid: u.Quantity
    tel_diameter: u.Quantity
    tel_pupil: u.Quantity
    psf_grid: np.ndarray
    path: Path | None = field(default=None, kw_only=True)
    full_flux: float = field(default=1.0, kw_only=True)
    grid_precision: DTypeLike | None = field(default=None, kw_only=True)
    dtype: DTypeLike = field(default=np.float32, kw_only=True)

    def __post_init__(self) -> None:
        if self.path is not None:
            super().__post_init__()
        object.__setattr__(
            self,
            "full_flux",
            require_positive_scalar(self.full_flux, label="full_flux"),
        )
        object.__setattr__(self, "coordinate_order", tuple(self.coordinate_order))
        object.__setattr__(
            self, "psf_shape", tuple(int(value) for value in self.psf_shape)
        )
        dtype = validate_psf_dtype(self.dtype)
        object.__setattr__(self, "dtype", dtype)
        object.__setattr__(
            self, "psf_grid", make_read_only(np.asarray(self.psf_grid, dtype=dtype))
        )
        object.__setattr__(
            self, "grid_precision", coarsest_precision(dtype, self.grid_precision)
        )
        for name in (*_AXES, "tel_diameter", "tel_pupil"):
            object.__setattr__(self, name, make_read_only(getattr(self, name)))

    def __getattribute__(self, name: str) -> Any:
        value = super().__getattribute__(name)
        return interpolator_views(value) if name == "psf_grid" else value

    def _with_dtype(self, dtype: DTypeLike) -> Self:
        """Return a provider at another image precision using the stored axes."""
        return replace(self, dtype=validate_psf_dtype(dtype))

    def _with_grid_dtype(self, dtype: DTypeLike) -> Self:
        """Convert a grid whose evaluator uses the same precision for coordinates and images."""
        dtype = validate_psf_dtype(dtype)
        return replace(
            self,
            dtype=dtype,
            grid_precision=coarsest_precision(self.grid_precision, dtype),
            **{
                name: cast_interpolator_value(getattr(self, name), dtype)
                for name in (*_AXES, "tel_diameter", "tel_pupil", "psf_grid")
            },
        )

    @abstractmethod
    def evaluate(
        self,
        *,
        zenith_angle: u.Quantity | None = None,
        wavelength: u.Quantity | None = None,
        x: u.Quantity,
        y: u.Quantity,
    ) -> PsfPrediction:
        """Return one interpolated PSF per paired field coordinate in request order."""

    @abstractmethod
    def _validate_interpolation(self) -> None:
        """Reject inconsistent axes, pixel data or fitted state before loading or saving."""

    def _field_sample_pairs(self) -> tuple[np.ndarray, np.ndarray]:
        """Return paired x and y in arcseconds in the order of one stored field plane."""
        return self.x.value, self.y.value

    @classmethod
    def _read_interpolation_data(cls, group: h5py.Group) -> dict[str, Any]:
        """Check the method and return constructor arguments for its fitted state."""
        if group.attrs["method"] != cls.method:
            raise ValueError(f"Expected the {cls.method!r} PSF interpolation method.")
        return {}

    def _write_interpolation_data(self, group: h5py.Group) -> None:
        """Write method-specific fitted state within the interpolation group."""

    @classmethod
    def hdf5_method(cls, path: Path) -> str | None:
        """Return the method for this library and interpolation version, if present."""
        with h5py.File(path, "r") as file:
            if file.attrs.get("kind") != _KIND or file.attrs.get("version") != _VERSION:
                return None
            group = file.get(cls.interpolation_group)
            if group is None or group.attrs.get("version") != cls.interpolation_version:
                return None
            method = group.attrs.get("method")
            return str(method) if method is not None else None

    @classmethod
    def load(cls, path: Path, *, dtype: DTypeLike | None = None) -> Self:
        """Load a fitted provider, preserving stored precision unless `dtype` is supplied."""
        path = Path(path).expanduser().resolve()
        library = PsfLibrary(path)
        try:
            with h5py.File(path, "r") as file:
                group = file[cls.interpolation_group]
                if group.attrs.get("version") != cls.interpolation_version:
                    raise ValueError("Unsupported PSF interpolation version.")
                method_data = cls._read_interpolation_data(group)
                order = tuple(group.attrs["coordinate_order"])
                grid_shape = tuple(int(length) for length in group.attrs["grid_shape"])
                axes = {
                    name: u.Quantity(group[name][...], unit, dtype=None)
                    for name, unit in _AXES.items()
                }
            images = library._read_rows(slice(None)).reshape(
                *grid_shape, *library.psf_shape
            )
            result = cls(
                path=path,
                coordinate_order=order,
                dtype=library.dtype,
                grid_precision=library._grid_precision,
                psf_shape=library.psf_shape,
                psf_grid=images,
                full_flux=library._full_flux,
                tel_diameter=library._tel_diameter * u.m,
                tel_pupil=u.Quantity(library._tel_pupil, u.one, dtype=None),
                **axes,
                **method_data,
            )
            result._validate_interpolation()
        except (KeyError, TypeError, ValueError, OSError) as error:
            raise ValueError(
                f"{path}: invalid PSF interpolation layout ({error})."
            ) from error
        library._check_current_file()
        if dtype is not None and validate_psf_dtype(dtype) != result.dtype:
            return result._with_dtype(dtype)
        return result

    def save(self, path: Path, *, overwrite: bool = False) -> None:
        """Atomically write the PSF library and its fitted interpolation data to HDF5."""
        path = Path(path)
        if path.exists() and not overwrite:
            raise FileExistsError(f"Refusing to overwrite existing file: {path}")
        self._validate_interpolation()
        grid = self.psf_grid
        shape = self.psf_shape
        zenith = self.zenith_angle_axis.value
        zenith = zenith if zenith.size else np.array([0.0])
        wavelength = self.wavelength_axis.value
        scales = self.pixel_scale_grid.value.reshape(-1)
        x, y = self._field_sample_pairs()
        points = len(x)
        planes = len(zenith) * len(wavelength)
        lookup = np.column_stack(
            (
                np.repeat(zenith, len(wavelength) * points),
                np.tile(np.repeat(wavelength, points), len(zenith)),
                np.tile(x, planes),
                np.tile(y, planes),
                np.repeat(scales, points),
            )
        )
        with (
            atomic_output_path(path) as temporary,
            h5py.File(temporary, "w") as library,
        ):
            pixels = _create_library(
                library,
                lookup,
                shape,
                grid.dtype,
                self.grid_precision,
                self.tel_diameter.value,
                self.tel_pupil.value,
                full_flux=self.full_flux,
            )
            pixels[:] = grid.reshape(-1, *shape)
            group = library.create_group(self.interpolation_group)
            group.attrs.update(
                version=self.interpolation_version,
                method=self.method,
                coordinate_order=np.asarray(
                    self.coordinate_order, dtype=h5py.string_dtype()
                ),
                grid_shape=grid.shape[:-2],
            )
            for name, unit in _AXES.items():
                group.create_dataset(name, data=getattr(self, name).to_value(unit))
            self._write_interpolation_data(group)
