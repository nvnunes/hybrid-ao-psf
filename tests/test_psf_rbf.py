"""Check image RBF predictions against independent SciPy fits."""

import pickle

import astropy.units as u
import numpy as np
import pytest
from scipy.interpolate import RBFInterpolator, RegularGridInterpolator

from hybrid_ao_psf import (
    PsfSamples,
    build_psf_interpolator,
    load_psf_interpolator,
    save_psf_interpolator,
    zenith_angle_to_airmass,
)


@pytest.mark.parametrize("method", ["joint_rbf", "spatial_rbf"])
def test_rbf_image_round_trip_matches_direct_pixel_fit(tmp_path, method):
    xy = np.array([[-1.0, 0.0], [0.0, -1.0], [0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    angles = np.array([0.0, 15.0, 40.0])
    waves = np.array([1.0]) if method == "joint_rbf" else np.array([1.0, 2.0])
    mass = zenith_angle_to_airmass(angles * u.deg).value
    rng = np.random.default_rng(18)
    images = rng.uniform(0.08, 0.12, (len(angles), len(waves), len(xy), 3, 3))
    pixel_scale = 5 * waves[None, :] + mass[:, None]
    samples = PsfSamples(
        x=xy[:, 0] * u.arcsec,
        y=xy[:, 1] * u.arcsec,
        psfs=images.reshape(-1, len(xy), 3, 3),
        wavelength=np.tile(waves, len(angles)) * u.um,
        zenith_angle=np.repeat(angles, len(waves)) * u.deg,
        pixel_scale=pixel_scale.ravel() * u.mas,
        tel_diameter=8 * u.m,
        tel_pupil=np.ones((4, 4)) * u.one,
    )
    query_xy = np.array([[0.2, -0.4], [-0.25, 0.15], [0.0, 0.0]])
    query_za = 35 * u.deg
    query_wave = waves.mean() * u.um
    query_mass = zenith_angle_to_airmass(query_za).value

    if method == "joint_rbf":
        coordinates = np.array([[a, x, y] for a in mass for x, y in xy])
        targets = np.array([[query_mass, x, y] for x, y in query_xy])
        pixels = images.reshape(-1, 9)
    else:
        coordinates, targets = xy, query_xy
        pixels = RegularGridInterpolator((mass, waves), images)(
            [[query_mass, query_wave.value]]
        )[0].reshape(len(xy), 9)
    mean, scale = coordinates.mean(axis=0), coordinates.std(axis=0)
    expected = RBFInterpolator(
        (coordinates - mean) / scale,
        pixels,
        smoothing=0,
        kernel="thin_plate_spline",
        degree=1,
    )((targets - mean) / scale).reshape(-1, 3, 3)

    model = build_psf_interpolator(
        samples, method=method, dtype=np.float64, full_flux=3.0
    )
    path = tmp_path / "psfs.pkl"
    save_psf_interpolator(model, path)
    with pytest.raises(FileExistsError):
        save_psf_interpolator(model, path)
    query = {
        "x": query_xy[:, 0] * u.arcsec,
        "y": query_xy[:, 1] * u.arcsec,
        "zenith_angle": query_za,
        "wavelength": query_wave,
    }
    loaded = load_psf_interpolator(path)
    prediction = loaded.evaluate(**query)
    assert loaded.method == method
    np.testing.assert_allclose(prediction.psfs, expected, rtol=1e-13)
    np.testing.assert_array_equal(prediction.psfs, model.evaluate(**query).psfs)
    assert prediction.full_flux == 3.0
    assert prediction.pixel_scale.value == pytest.approx(
        5 * query_wave.value + query_mass
    )
    single = load_psf_interpolator(path, dtype=np.float32).evaluate(**query)
    assert single.psfs.dtype == np.float32
    assert single.full_flux == 3.0
    np.testing.assert_allclose(single.psfs, expected, rtol=2e-7)
    with pytest.raises(ValueError, match="x range"):
        loaded.evaluate(**dict(query, x=np.full(3, 2.0) * u.arcsec))

    with path.open("rb") as handle:
        contents = pickle.load(handle)
    contents["version"] = 999
    with path.open("wb") as handle:
        pickle.dump(contents, handle)
    with pytest.raises(ValueError, match="Unsupported file version"):
        load_psf_interpolator(path)
