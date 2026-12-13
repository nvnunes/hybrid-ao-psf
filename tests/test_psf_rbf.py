"""Tests for the science HO spatial, airmass and log-OTF chain."""

import numpy as np
from astropy import units as u
from scipy.interpolate import RBFInterpolator

from hybrid_ao_psf import (
    PsfLibrary,
    PsfSamples,
    ScienceHoPsfInterpolator,
    build_psf_interpolator,
    load_psf_interpolator,
)
from hybrid_ao_psf.interpolation._wavelength import project_positive_flux


def test_science_ho_combines_spatial_airmass_and_log_otf(tmp_path):
    xy = np.array([[-1, -1], [1, -1], [-1, 1], [1, 1], [0, 0]], dtype=float)
    shapes = np.array(
        [
            [[0.01, 0.04, 0.01], [0.09, 0.66, 0.10], [0.01, 0.06, 0.02]],
            [[0.03, 0.09, 0.03], [0.14, 0.33, 0.14], [0.03, 0.13, 0.04]],
        ]
    )
    # Vary flux and shape by all three physical axes.
    grid = np.array(
        [
            [
                (1 + i / 20) * ((1 - w) * shapes[0] + w * shapes[1])
                for i, w in enumerate(np.linspace(start, start + 0.4, len(xy)))
            ]
            for start in (0.0, 0.1, 0.3, 0.6)
        ]
    )
    samples = PsfSamples(
        x=xy[:, 0] * u.arcsec,
        y=xy[:, 1] * u.arcsec,
        psfs=grid,
        wavelength=[1, 2, 1, 2] * u.um,
        zenith_angle=[0, 0, 40, 40] * u.deg,
        pixel_scale=[5, 10, 5, 10] * u.mas,
        tel_diameter=8 * u.m,
        tel_pupil=np.ones((4, 4)) * u.one,
    )
    path = tmp_path / "science.h5"
    build_psf_interpolator(samples, dtype=np.float64).save(path)
    model = load_psf_interpolator(path)
    assert isinstance(model, ScienceHoPsfInterpolator)
    query = {"x": [0.2, 0] * u.arcsec, "y": [-0.4, 0] * u.arcsec}
    prediction = model.evaluate(zenith_angle=25 * u.deg, wavelength=1.5 * u.um, **query)

    scale = xy.std(axis=0)
    xy_query = np.column_stack((query["x"].value, query["y"].value))
    fitted = RBFInterpolator(
        xy / scale,
        grid.transpose(1, 0, 2, 3),
        kernel="thin_plate_spline",
        degree=1,
        smoothing=0,
    )(xy_query / scale)
    za = (1 / np.cos(np.deg2rad(25)) - 1) / (1 / np.cos(np.deg2rad(40)) - 1)
    low, high = np.moveaxis((1 - za) * fitted[:, :2] + za * fitted[:, 2:], 1, 0)
    wave = (1.5**-2 - 1) / (2.0**-2 - 1)
    lo, hi = [
        np.fft.fft2(np.fft.ifftshift(image, axes=(-2, -1))) for image in (low, high)
    ]
    lo_flux, hi_flux = lo[:, :1, :1].real.copy(), hi[:, :1, :1].real.copy()
    lo /= lo_flux
    hi /= hi_flux
    blend = (1 - wave) * lo + wave * hi
    reliable = (lo.real > 1e-3) & (hi.real > 1e-3)
    blend.real[reliable] = lo.real[reliable] ** (1 - wave) * hi.real[reliable] ** wave
    reference = np.fft.fftshift(
        np.fft.ifft2(blend * ((1 - wave) * lo_flux + wave * hi_flux)).real,
        axes=(-2, -1),
    )
    np.testing.assert_allclose(prediction.psfs, reference, atol=2e-15)
    assert prediction.pixel_scale == 7.5 * u.mas

    query = {
        "x": samples.x,
        "y": samples.y,
        "zenith_angle": 40 * u.deg,
        "wavelength": 2 * u.um,
    }
    np.testing.assert_array_equal(model.evaluate(**query).psfs, grid[-1])
    np.testing.assert_array_equal(PsfLibrary(path).evaluate(**query).psfs, grid[-1])


def test_flux_projection_preserves_total_and_only_changes_predictions_with_negative_pixels():
    images = np.array([[[0.1, 0.4], [-0.15, 0.25]], [[0.2, 0.3], [0.1, 0.4]]])
    expected_flux = images.sum(axis=(1, 2))
    expected_other = images[1].copy()
    project_positive_flux(images)
    np.testing.assert_allclose(images.sum(axis=(1, 2)), expected_flux)
    np.testing.assert_allclose(images[0], [[0.05, 0.35], [0, 0.20]])
    np.testing.assert_array_equal(images[1], expected_other)
