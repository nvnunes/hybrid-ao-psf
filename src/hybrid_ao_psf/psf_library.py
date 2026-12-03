"""Store and retrieve PSFs at saved observing coordinates in HDF5."""

from __future__ import annotations

from collections.abc import Sequence
from copy import copy
from dataclasses import dataclass, field
from pathlib import Path

import h5py
import numpy as np
from ao_core.stats import PsfMetadata
from astropy import units as u
from numpy.typing import DTypeLike

from ._io import atomic_output_path
from ._units import _angle, quantity_value
from ._validation import (
    coarsest_precision,
    coordinate_precision,
    require_positive_scalar,
    validate_psf_dtype,
)
from .contracts import PsfPrediction
from .interpolation._core import (
    field_coordinates,
    require_pupil,
)
from .interpolation.psf import (
    PsfInterpolator,
    PsfSamples,
    _validate_and_convert_psf_samples,
    load_psf_interpolator,
)
from .psf_files import _coordinate_matches

_KIND = "psf-library"
_VERSION = 1
_LOOKUP_FIELDS = ("zenith_angle", "wavelength", "x", "y", "pixel_scale")


def _file_identity(path: Path) -> tuple[int, int, int, int, int]:
    info = path.stat()
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns


def _validate_lookup(lookup: np.ndarray) -> None:
    if not np.isfinite(lookup).all():
        raise ValueError("PSF library lookup values must be finite.")
    if np.any((lookup[:, 0] < 0) | (lookup[:, 0] >= 90)):
        raise ValueError("PSF library zenith angles must be in [0, 90) degrees.")
    if np.any(lookup[:, [1, 4]] <= 0):
        raise ValueError("PSF library wavelengths and pixel scales must be positive.")
    if len(np.unique(lookup[:, :4], axis=0)) != len(lookup):
        raise ValueError("Multiple saved PSFs match the same observing coordinates.")


@dataclass(frozen=True, eq=False)
class PsfLibrary:
    """Provide exact saved PSFs from a Hybrid HDF5 library.

    Opening the library reads its coordinate and telescope metadata. Evaluation
    reads the requested images and preserves their order, sampling and flux.
    Open a new provider after replacing the library file.

    Args:
        path: Path to a file written by `save_psf_library()`.
        dtype: Float32 or float64 image precision. Defaults to the file's dtype.

    Attributes:
        psf_shape: Common image dimensions as `(y, x)`.

    Raises:
        FileNotFoundError: If the path does not exist.
        ValueError: If the file format or metadata are invalid.
    """

    path: Path
    dtype: DTypeLike | None = None
    psf_shape: tuple[int, int] = field(init=False)
    _lookup: np.ndarray = field(init=False, repr=False)
    _grid_precision: np.dtype = field(init=False, repr=False)
    _tel_diameter: float = field(init=False, repr=False)
    _tel_pupil: np.ndarray = field(init=False, repr=False)
    _identity: tuple[int, int, int, int, int] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        path = Path(self.path).expanduser().resolve()
        identity = _file_identity(path)
        try:
            with h5py.File(path, "r") as library:
                if (
                    library.attrs.get("kind") != _KIND
                    or library.attrs.get("version") != _VERSION
                ):
                    raise ValueError("Unsupported PSF library kind or version.")
                psfs = library["psfs"]
                if (
                    not isinstance(psfs, h5py.Dataset)
                    or psfs.ndim != 3
                    or not all(psfs.shape)
                ):
                    raise ValueError("psfs must be a nonempty (image, y, x) array.")
                stored_dtype = validate_psf_dtype(psfs.dtype.newbyteorder("="))
                shape = psfs.shape[1:]
                columns = [library[name][...] for name in _LOOKUP_FIELDS]
                if any(
                    column.shape != (psfs.shape[0],) or column.dtype.kind not in "fiu"
                    for column in columns
                ):
                    raise ValueError(
                        "Each lookup field must contain one real value per image."
                    )
                lookup = np.column_stack(columns).astype(np.float64)
                _validate_lookup(lookup)
                grid_precision = validate_psf_dtype(library.attrs["grid_precision"])
                diameter = require_positive_scalar(
                    library["tel_diameter"][()], label="tel_diameter"
                )
                pupil = require_pupil(library["tel_pupil"][...], dtype=stored_dtype)
                if not pupil.size:
                    raise ValueError("tel_pupil must be nonempty.")
        except (KeyError, OSError, TypeError, ValueError, AttributeError) as error:
            raise ValueError(f"{path}: invalid PSF library ({error}).") from error
        if _file_identity(path) != identity:
            raise ValueError(f"{path}: PSF library changed while opening it.")

        dtype = stored_dtype if self.dtype is None else validate_psf_dtype(self.dtype)
        lookup.setflags(write=False)
        pupil.setflags(write=False)
        object.__setattr__(self, "path", path)
        object.__setattr__(self, "dtype", dtype)
        object.__setattr__(self, "psf_shape", shape)
        object.__setattr__(self, "_lookup", lookup)
        object.__setattr__(self, "_grid_precision", grid_precision)
        object.__setattr__(self, "_tel_diameter", diameter)
        object.__setattr__(self, "_tel_pupil", pupil)
        object.__setattr__(self, "_identity", identity)

    def _with_dtype(self, dtype: DTypeLike) -> PsfLibrary:
        """Select output precision and reuse the existing lookup."""
        library = copy(self)
        object.__setattr__(library, "dtype", validate_psf_dtype(dtype))
        return library

    def _check_current_file(self):
        if _file_identity(self.path) != self._identity:
            raise ValueError(f"{self.path}: PSF library changed. Open it again.")

    def evaluate(
        self,
        *,
        zenith_angle: u.Quantity,
        wavelength: u.Quantity,
        x: u.Quantity,
        y: u.Quantity,
    ) -> PsfPrediction:
        """Read the saved image for each requested field point.

        Coordinates use degrees for zenith angle, micrometres for wavelength,
        and arcseconds for Cartesian field x and y, with unit conversion
        accepted. Rounding tolerance follows the saved coordinate precision
        and the precision of the request. Missing or ambiguous matches and
        mixed pixel scales in one call raise ValueError.
        """
        coordinates = field_coordinates(x, y)
        wave = require_positive_scalar(
            quantity_value(wavelength, u.um, label="wavelength"), label="wavelength"
        )
        angle = float(_angle(zenith_angle).value)
        precision = coordinate_precision(
            self._grid_precision, x, y, wavelength, zenith_angle
        )
        rows = np.flatnonzero(
            _coordinate_matches(self._lookup[:, 0], angle, precision)
            & _coordinate_matches(self._lookup[:, 1], wave, precision)
        )
        field = self._lookup[rows, 2:4]
        indices = []
        for point in coordinates:
            matches = rows[_coordinate_matches(field, point, precision).all(axis=1)]
            if len(matches) != 1:
                message = "No saved PSF" if not len(matches) else "Multiple saved PSFs"
                raise ValueError(
                    f"{message} at zenith angle {angle:g} deg, wavelength {wave:g} um "
                    f"and field coordinate {point} arcsec."
                )
            indices.append(matches[0])

        pixel_scales = self._lookup[indices, 4]
        if not np.all(pixel_scales == pixel_scales[0]):
            raise ValueError("Requested PSFs must share a pixel scale.")
        # HDF5 requires increasing, distinct row indices. Restore caller order
        # after reading, including any repeated requests.
        rows, order = np.unique(indices, return_inverse=True)
        self._check_current_file()
        with h5py.File(self.path, "r") as library:
            images = library["psfs"][rows][order]
        if _file_identity(self.path) != self._identity:
            raise ValueError(f"{self.path}: PSF library changed while reading images.")
        pixel_scale = pixel_scales[0] * u.mas
        return PsfPrediction(
            psfs=images,
            pixel_scale=pixel_scale,
            metadata=PsfMetadata(
                wavelength=wave * u.um,
                pixel_scale=pixel_scale,
                tel_diameter=self._tel_diameter * u.m,
                tel_pupil=self._tel_pupil * u.one,
            ),
            dtype=self.dtype,
        )


def _sample_lookup(samples: PsfSamples) -> np.ndarray:
    """Repeat cube metadata and field coordinates in packed image order."""
    cubes, points = samples.psfs.shape[:2]
    return np.column_stack(
        (
            np.repeat(samples.zenith_angle.value, points),
            np.repeat(samples.wavelength.value, points),
            np.tile(samples.x.value, cubes),
            np.tile(samples.y.value, cubes),
            np.repeat(samples.pixel_scale.value, points),
        )
    )


def save_psf_library(
    samples: PsfSamples | Sequence[PsfSamples],
    path: Path,
    *,
    overwrite: bool = False,
) -> None:
    """Save exact PSF samples as a single portable Hybrid HDF5 file.

    Args:
        samples: One cube, a stack of cubes, or a sequence of sample sets.
            Different sets can supply different field points. All images
            share dimensions, telescope diameter and pupil. Every cube needs
            a zenith angle and wavelength. Stored images use the common
            floating precision of the inputs and retain their flux.
        path: Destination file. Missing parent directories are created.
        overwrite: Whether an existing library may be replaced atomically.

    Raises:
        FileExistsError: If the file exists and overwrite is false.
        TypeError: If an input is not PsfSamples.
        ValueError: If no images are supplied or their metadata conflict.
    """
    path = Path(path)
    if path.exists() and not overwrite:
        raise FileExistsError(f"PSF library already exists: {path}")
    sets = (samples,) if isinstance(samples, PsfSamples) else tuple(samples)
    if not sets:
        raise ValueError("Supply at least one PSF sample set.")
    if not all(isinstance(sample, PsfSamples) for sample in sets):
        raise TypeError("Every sample set must be PsfSamples.")
    dtype = validate_psf_dtype(
        np.result_type(np.float32, *(np.asarray(s.psfs).dtype for s in sets))
    )
    grid_precision = coarsest_precision(
        *(
            coordinate_precision(np.float64, s.x, s.y, s.wavelength, s.zenith_angle)
            for s in sets
        )
    )
    cubes = [
        _validate_and_convert_psf_samples(
            sample, dtype=dtype, coordinate_dtype=np.dtype("float64")
        )
        for sample in sets
    ]
    reference = cubes[0]
    shape = reference.psfs.shape[-2:]
    for cube in cubes:
        if cube.zenith_angle is None:
            raise ValueError("PSF library samples require a zenith angle.")
        if cube.psfs.shape[-2:] != shape:
            raise ValueError("PSF library images must share dimensions.")
        if cube.tel_diameter != reference.tel_diameter or not np.array_equal(
            cube.tel_pupil, reference.tel_pupil
        ):
            raise ValueError(
                "PSF library samples must share telescope diameter and pupil."
            )
        if not all(cube.psfs.shape) or not cube.tel_pupil.size:
            raise ValueError("PSF library images and pupils must be nonempty.")

    lookup = np.concatenate([_sample_lookup(cube) for cube in cubes])
    _validate_lookup(lookup)
    with atomic_output_path(path) as temporary, h5py.File(temporary, "w") as library:
        library.attrs.update(
            kind=_KIND, version=_VERSION, grid_precision=grid_precision.name
        )
        for name, values in zip(_LOOKUP_FIELDS, lookup.T, strict=True):
            library.create_dataset(name, data=values)
        library.create_dataset("tel_diameter", data=reference.tel_diameter.value)
        library.create_dataset("tel_pupil", data=reference.tel_pupil.value)
        images = library.create_dataset(
            "psfs", (len(lookup), *shape), dtype=dtype, chunks=(1, *shape)
        )
        start = 0
        for cube in cubes:
            block = cube.psfs.reshape(-1, *shape)
            images[start : start + len(block)] = block
            start += len(block)


def _load_psf_source(path: Path, *, dtype: DTypeLike) -> PsfInterpolator | PsfLibrary:
    if h5py.is_hdf5(path):
        return PsfLibrary(path, dtype=dtype)
    return load_psf_interpolator(path, dtype=dtype)
