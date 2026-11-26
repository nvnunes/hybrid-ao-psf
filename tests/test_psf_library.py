"""HDF5 libraries preserve exact images and their physical lookup."""

from dataclasses import replace

import h5py
import numpy as np
import pytest
from astropy import units as u

from hybrid_ao_psf import PsfLibrary, PsfSamples, save_psf_library


@pytest.fixture
def samples():
    return PsfSamples(
        x=[0, 1] * u.arcsec,
        y=[1, 0] * u.arcsec,
        wavelength=710 * u.nm,
        zenith_angle=20 * u.deg,
        pixel_scale=4 * u.mas,
        tel_diameter=8 * u.m,
        tel_pupil=np.eye(3) * u.one,
        psfs=np.arange(24, dtype=np.float64).reshape(2, 3, 4) / 1000,
    )


def test_library_selects_exact_images_across_independent_field_grids(tmp_path, samples):
    other = replace(
        samples,
        x=[10, 12] * u.arcsec,
        wavelength=0.8 * u.um,
        zenith_angle=30 * u.deg,
        pixel_scale=5 * u.mas,
        psfs=samples.psfs + 0.01,
    )
    path = tmp_path / "library.h5"
    save_psf_library([samples, other], path)
    library = PsfLibrary(path)
    assert library.psf_shape == (3, 4)
    assert library.dtype == np.dtype("float64")
    result = library.evaluate(
        x=[12, 10, 12] * u.arcsec,
        y=[0, 1, 0] * u.arcsec,
        wavelength=800 * u.nm,
        zenith_angle=30 * u.deg,
    )
    np.testing.assert_array_equal(result.psfs, other.psfs[[1, 0, 1]])
    assert result.pixel_scale == 5 * u.mas
    np.testing.assert_array_equal(result.metadata.tel_pupil, samples.tel_pupil)
    assert result.metadata.tel_diameter == 8 * u.m


def test_library_rejects_duplicate_and_missing_coordinates(tmp_path, samples):
    path = tmp_path / "library.h5"
    with pytest.raises(ValueError, match="Multiple saved PSFs"):
        save_psf_library([samples, samples], path)
    assert not path.exists()
    save_psf_library(samples, path)
    with pytest.raises(ValueError, match="No saved PSF"):
        PsfLibrary(path).evaluate(
            x=[0.5] * u.arcsec,
            y=[1] * u.arcsec,
            wavelength=samples.wavelength,
            zenith_angle=samples.zenith_angle,
        )


def test_library_rejects_unsupported_versions(tmp_path, samples):
    path = tmp_path / "library.h5"
    save_psf_library(samples, path)
    with h5py.File(path, "r+") as file:
        file.attrs["version"] = 2
    with pytest.raises(ValueError, match="Unsupported PSF library"):
        PsfLibrary(path)


def test_library_requires_reload_after_replacement(tmp_path, samples):
    path = tmp_path / "library.h5"
    save_psf_library(samples, path)
    library = PsfLibrary(path)
    replacement = replace(samples, psfs=samples.psfs * 2)
    with pytest.raises(FileExistsError):
        save_psf_library(replacement, path)
    save_psf_library(replacement, path, overwrite=True)
    query = {
        "x": samples.x,
        "y": samples.y,
        "zenith_angle": samples.zenith_angle,
        "wavelength": samples.wavelength,
    }
    with pytest.raises(ValueError, match="PSF library changed"):
        library.evaluate(**query)
    np.testing.assert_array_equal(
        PsfLibrary(path).evaluate(**query).psfs, replacement.psfs
    )
