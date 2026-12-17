"""Independent response measurements and native-free coma law calibration."""

import json
from dataclasses import replace

import numpy as np
import pytest
from astropy import units as u

from hybrid_ao_psf import (
    CalibrationPhotometry,
    ComaCalibrationMeasurements,
    ComaCalibrationSettings,
    ComaResponseMeasurements,
    build_coma_calibration,
    load_coma_calibration,
    load_coma_measurements,
    save_coma_calibration,
    save_coma_measurements,
)
from hybrid_ao_psf.fitted.coma import GriddedComaResponse


def test_gridded_coma_round_trips_a_single_response_per_position(tmp_path):
    responses = np.arange(1.0, 13.0).reshape(1, 2, 1, 2, 3)
    model = GriddedComaResponse.from_samples(
        zenith=[20.0], x=[0.0, 10.0], y=[0.0], magnitude=[15.0, 17.0],
        response=responses,
        photometry=CalibrationPhotometry(photons_per_frame_zeropoint=1e8 * u.photon),
    )
    path = tmp_path / "coma.json"
    save_coma_calibration(model, path)
    loaded = load_coma_calibration(path)
    np.testing.assert_array_equal(loaded.arrays["response_mas_per_nm"], responses)
    for count in (1, 2):
        actual = loaded.predict(
            magnitude=np.full(count, 16.0) * u.mag,
            positions=np.array([[5.0, 0.0], [10.0, 0.0]])[:count] * u.arcsec,
            zenith_angle=20 * u.deg,
        )
        expected = [[5.5, 6.5, 7.5], [8.5, 9.5, 10.5]][:count]
        np.testing.assert_array_equal(actual.to_value(u.mas / u.nm), expected)
    header = json.loads(path.read_text())
    header["version"] = 4
    path.write_text(json.dumps(header))
    with pytest.raises(ValueError, match="unsupported .* product schema"):
        load_coma_calibration(path)


def measurement(angle):
    rng = np.random.default_rng(501 + angle)
    coma = rng.normal(size=(32, 2)) * 30 + 4
    magnitudes = np.arange(8.0, 21.0, 2.0)
    response = (0.1 + 0.04 * (1 / np.cos(np.deg2rad(angle)) - 1)) / (
        1 + 10 ** (0.4 * (magnitudes - 18.5))
    )
    tilt = coma[:, None, :] * response[None, :, None]
    noise = rng.normal(size=(32, len(magnitudes), 4, 2)) * 0.02
    noise -= noise.mean(axis=2, keepdims=True)
    return ComaCalibrationMeasurements(
        zenith_angle=angle * u.deg,
        response=ComaResponseMeasurements(
            coma=coma * u.nm,
            magnitudes=magnitudes * u.mag,
            tilt_mean=tilt * u.mas,
            tilt_batches=(tilt[:, :, None, :] + noise) * u.mas,
            tilt_noiseless=tilt * u.mas,
            dtype=np.float64,
        ),
        sensing_wavelength=710e-9 * u.m,
        photometry=CalibrationPhotometry(
            photons_per_frame_zeropoint=1e8 * u.photon,
            dtype=np.float64,
        ),
        settings=ComaCalibrationSettings(samples=32, noise_draws=16),
        dtype=np.float64,
    )


def test_coma_measurements_reject_mismatched_response_precision():
    with pytest.raises(ValueError, match="response precision must match"):
        replace(measurement(20), dtype=np.float32)


def test_offline_coma_build_preserves_scalar_matrix_and_noise_diagnostics(tmp_path):
    planes = []
    for angle in (0, 20, 30, 40):
        original = measurement(angle)
        path = tmp_path / f"za{angle}.npz"
        save_coma_measurements(original, path)
        loaded = load_coma_measurements(path)
        np.testing.assert_array_equal(
            loaded.response.tilt_batches, original.response.tilt_batches
        )
        planes.append(loaded)
    result = build_coma_calibration(planes, dtype=np.float64)
    np.testing.assert_allclose(
        [result.model.a0.value, result.model.b.value, result.model.m_half.value],
        [0.1, 0.04, 18.5],
        rtol=1e-8,
        atol=1e-9,
    )
    np.testing.assert_array_equal(result.diagnostics["joint"]["zenithAngles"], [0, 20, 30, 40])
    assert "heldout" not in result.diagnostics["joint"]
    for fit in result.diagnostics["planes"].values():
        np.testing.assert_allclose(
            np.asarray(fit["jacobian"]),
            np.asarray(fit["h"])[:, None, None] * np.eye(2),
            rtol=1e-12,
            atol=1e-12,
        )
        assert fit["diagnostics"]["bootstrapReplicates"] == 200
        assert fit["diagnostics"]["noiseAveraging"]["numberOfBatches"] == 4
    model_path = tmp_path / "model.json"
    save_coma_calibration(result.model, model_path)
    model = load_coma_calibration(model_path)
    magnitude = np.array([8, 18, 20]) * u.mag
    actual = model.predict(magnitude=magnitude, zenith_angle=20 * u.deg)
    expected = (0.1 + 0.04 * (1 / np.cos(np.deg2rad(20)) - 1)) / (
        1 + 10 ** (0.4 * (magnitude.value - 18.5))
    )
    np.testing.assert_allclose(actual.to_value(u.mas / u.nm), expected, rtol=1e-8)
    with pytest.raises(ValueError, match="range"):
        model.predict(magnitude=21 * u.mag, zenith_angle=20 * u.deg)
    with pytest.raises(ValueError, match="range"):
        model.predict(magnitude=10 * u.mag, zenith_angle=41 * u.deg)
    with pytest.raises(ValueError):
        model.a0.value.flags.writeable = True
    view = model.a0
    with pytest.raises(ValueError):
        view <<= u.arcsec / u.nm
    assert model.a0.unit == u.mas / u.nm


def test_measured_range_is_not_expanded():
    planes = [measurement(angle) for angle in (10, 20, 30)]
    result = build_coma_calibration(planes, dtype=np.float64)
    np.testing.assert_array_equal(result.model.zenith_range.value, [10, 30])
    with pytest.raises(ValueError, match="range"):
        result.model.predict(magnitude=10 * u.mag, zenith_angle=0 * u.deg)


@pytest.mark.parametrize("samples,dtype", [(32, np.float64), (4, np.float32)])
def test_joint_response_fits_correlated_orders_and_round_trips(tmp_path, samples, dtype):
    planes = []
    for angle in (0, 20, 40):
        primary = measurement(angle)
        response = primary.response
        rng = np.random.default_rng(316 + angle)
        c3 = response.coma.value[:samples]
        c5 = 0.6 * c3 + rng.normal(0, 12, size=c3.shape)
        c7 = 0.3 * c3 + rng.normal(0, 12, size=c3.shape)
        magnitudes = response.magnitudes.value
        h5, h7 = 0.03 - 0.001 * (magnitudes - 8), -0.012
        tilts = response.tilt_mean.value[:samples] + c5[:, None] * h5[None, :, None] + c7[:, None] * h7
        measurements = replace(
            response,
            coma=np.column_stack((c3, c5, c7)) * u.nm,
            tilt_mean=tilts * u.mas,
            tilt_batches=np.repeat(tilts[:, :, None, :], 4, axis=2) * u.mas,
            tilt_noiseless=tilts * u.mas,
        )
        plane = replace(primary, response=measurements, settings=replace(primary.settings, samples=samples))
        measurement_path = tmp_path / f"za{angle}.npz"
        save_coma_measurements(plane, measurement_path)
        planes.append(load_coma_measurements(measurement_path))
    result = build_coma_calibration(planes, dtype=dtype)
    if samples == 4:
        for plane in result.diagnostics["planes"].values():
            assert 2 <= plane["bootstrapReplicates"] < 200
            assert np.asarray(plane["halves"], dtype=object).ravel().tolist() == [None] * (2 * 7 * 3)
    model = result.model
    path = tmp_path / "coma.json"
    save_coma_calibration(model, path)
    loaded = load_coma_calibration(path)
    assert loaded.num_orders == 3
    assert isinstance(loaded, GriddedComaResponse)
    np.testing.assert_array_equal(loaded.arrays["x_arcsec"], [0])
    np.testing.assert_array_equal(loaded.arrays["y_arcsec"], [0])
    positions = [[0, 0], [-30, 50]] * u.arcsec
    response = loaded.predict(
        magnitude=15 * u.mag, zenith_angle=30 * u.deg, positions=positions,
    )
    primary = (0.1 + 0.04 * (1 / np.cos(np.deg2rad(30)) - 1)) / (
        1 + 10 ** (0.4 * (15 - 18.5))
    )
    np.testing.assert_allclose(response.value, [[primary, 0.023, -0.012]] * 2, rtol=3e-6)
    arrays = dict(loaded.arrays, zenith_deg=np.array([0, 0.01, 0.02]))
    narrow = replace(loaded.prepare(dtype=np.float32), arrays=arrays)
    response = narrow.predict(
        magnitude=15 * u.mag, zenith_angle=0.02 * u.deg, positions=positions,
    )
    np.testing.assert_allclose(response.value[:, 1:], [[0.023, -0.012]] * 2, rtol=3e-6)
    header = json.loads(path.read_text())
    header["version"] = 2
    path.write_text(json.dumps(header))
    with pytest.raises(ValueError, match="invalid coma model"):
        load_coma_calibration(path)
    with pytest.raises(ValueError, match="three"):
        build_coma_calibration(planes[:2], dtype=np.float64)


def test_coma_build_uses_each_saved_bootstrap_seed(tmp_path):
    planes = []
    for angle, seed in zip((0, 20, 40), (0, 57, 901732), strict=True):
        path = tmp_path / f"za{angle}.npz"
        save_coma_measurements(replace(measurement(angle), bootstrap_seed=seed), path)
        planes.append(load_coma_measurements(path))

    result = build_coma_calibration(planes, dtype=np.float64)
    assert result.diagnostics["bootstrap_seeds"] == (0, 57, 901732)
    assert result.diagnostics["joint"]["accepted"]
    with pytest.raises(ValueError, match="bootstrap_seed"):
        replace(planes[0], bootstrap_seed=-1)
