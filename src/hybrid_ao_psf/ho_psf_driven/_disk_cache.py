"""Private on-disk cache for HO PSF-Driven calculations."""

from hashlib import sha256
from pathlib import Path
from zipfile import BadZipFile

import numpy as np
from astropy import units as u

from .._io import atomic_output_path

_CACHE_VERSION = b"1"


def _cache_key(*values):
    digest = sha256(_CACHE_VERSION)
    for value in values:
        if value is None:
            digest.update(b"none\0")
            continue
        unit = str(value.unit) if isinstance(value, u.Quantity) else ""
        array = np.asarray(value)
        digest.update(f"{unit}:{array.dtype.str}:{array.shape}\0".encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _read_cache(path: Path):
    try:
        with np.load(path, allow_pickle=False) as arrays:
            return dict(arrays)
    except (OSError, ValueError, BadZipFile):
        return None


def _write_cache(path: Path, **arrays):
    with atomic_output_path(path) as temporary, temporary.open("wb") as stream:
        np.savez(stream, **arrays)
