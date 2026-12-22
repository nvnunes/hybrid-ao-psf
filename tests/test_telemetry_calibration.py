"""Check the file-backed calibration interface with independent HDF5 inputs."""

from pathlib import Path

import h5py
import numpy as np
import pytest
from astropy import units as u

from hybrid_ao_psf import (
    CalibrationPhotometry,
    E2ECalibrationConfiguration,
    FixedGainIntegrator,
    SensingCalibrationSettings,
    TelemetryCalibration,
    ZenithTelemetry,
    fit_calibrated_fourier,
    load_coma_calibration,
    load_e2e_calibration_configuration,
    load_reconstructor_measurements,
    load_sensing_measurements,
    load_telemetry_calibration,
    save_reconstructor_measurements,
    save_sensing_measurements,
)


def _calibration(
    directory: Path,
    planes: list[ZenithTelemetry],
    *,
    dtype=np.float64,
    block_draws=4,
    asterism_counts=None,
    fourier_frequency_spacing=0.05,
    sensing_amplitudes=(10, 10, 10),
) -> TelemetryCalibration:
    return TelemetryCalibration(
        E2ECalibrationConfiguration(
            source=directory / "calibrate.ini",
            covariance_model="covariance/model.json",
            reconstructor_model="reconstructor/model.json",
            coma_model="coma/model.json",
            sensing_model="sensing/model.json",
            sensing=SensingCalibrationSettings(
                block_draws=block_draws,
                gain_displacement_mas=sensing_amplitudes[0],
                variance_displacement_mas=sensing_amplitudes[1],
                fourier_displacement_mas=sensing_amplitudes[2],
            ),
            fourier_frequency_spacing=fourier_frequency_spacing,
            dtype=dtype,
        ),
        reconstructor_path=directory / "centroid-noise.h5",
        planes=planes,
        controller=FixedGainIntegrator(gain=0.3, delay=2, frame_rate=500 * u.Hz),
        photometry=CalibrationPhotometry(
            photons_per_frame_zeropoint=1e8 * u.photon
        ),
        sensing_wavelength=710 * u.nm,
        field_radius=60 * u.arcsec,
        obscuration_ratio=0.16,
        asterism_counts=asterism_counts,
    )


def test_fit_coma_requires_zenith_planes(tmp_path):
    calibration = _calibration(tmp_path, [])
    with pytest.raises(ValueError, match="No coma telemetry planes"):
        calibration.fit_coma()


def test_field_coma_fits_one_spatial_and_magnitude_model_across_zeniths(tmp_path):
    positions = np.array([[-10, -10], [-10, 10], [10, -10], [10, 10]], dtype=float)
    magnitudes = np.array([8, 14, 17, 19, 20], dtype=float)
    half = 19.6
    scale = 1 / (1 + 10 ** (0.4 * (magnitudes - half)))
    modes = np.random.default_rng(17).normal(size=(4, 16, 3, 2))
    planes = []
    for index, angle in enumerate((0, 20, 30, 40)):
        plateaus = np.column_stack((
            0.12 + 0.001 * positions[:, 0] + 0.002 * index,
            np.full(4, 0.11),
            np.full(4, 0.10),
        ))
        tilt = np.einsum("fsna,fn,m->fsma", modes, plateaus, scale) + index
        tilt[:, :, -1] *= 2  # The R = 20 measurement is outside the fit range.
        path = tmp_path / f"coma-za{angle}.h5"
        with h5py.File(path, "w") as data:
            data.attrs.update(schema="hybrid-ao-psf-coma-telemetry-reduced/1", zenith_deg=angle, noise_draws=4)
            data["positions"] = positions
            data["phase_numbers"] = np.arange(1, 17)
            data["magnitudes"] = magnitudes
            data["coma"] = modes.reshape(4, 16, 6) + index
            data["tilt_batches"] = np.repeat(tilt[:, :, :, None, :], 4, axis=3)
            data["tilt_noiseless"] = tilt
        planes.append(ZenithTelemetry(
            zenith_angle=angle * u.deg,
            coma_path=path,
            covariance_path=tmp_path / f"covariance-za{angle}.h5",
            sensing_path=tmp_path / f"sensing-za{angle}.h5",
        ))

    calibration = _calibration(tmp_path, planes)
    result = calibration.fit_coma(magnitude_range=[8, 19] * u.mag)
    path = calibration.save_coma(result, output=tmp_path / "models")
    loaded = load_coma_calibration(path)
    query = np.array([[0, 0], [10, 10]]) * u.arcsec
    prediction = loaded.predict(positions=query, magnitude=[14, 19] * u.mag)
    expected = np.array([[0.123, 0.11, 0.10], [0.133, 0.11, 0.10]]) * scale[[1, 3], None]
    np.testing.assert_allclose(prediction.to_value(u.mas / u.nm), expected, rtol=1e-8)
    assert loaded.m_half.value == pytest.approx(half)
    assert tuple(result.diagnostics["zenith_deg"]) == (0, 20, 30, 40)
    prepared = loaded.prepare(dtype=np.float32)
    assert prepared.producer_dtype == np.float64
    assert prepared.predict(positions=query, magnitude=14 * u.mag).dtype == np.float32
    with pytest.raises(ValueError, match="outside the calibrated range"):
        loaded.predict(positions=query, magnitude=20 * u.mag)
    with pytest.raises(TypeError, match="zenith_angle"):
        loaded.predict(positions=query, magnitude=14 * u.mag, zenith_angle=20 * u.deg)


def test_coma_reads_each_files_sampling_without_opening_other_families(tmp_path):
    planes = []
    for angle, samples, draws in ((20, 4, 8), (30, 8, 12)):
        path = tmp_path / f"probe-{angle}.h5"
        with h5py.File(path, "w") as telemetry:
            telemetry["wavefront"] = np.zeros((samples, 5, 5))
            telemetry["coma"] = np.zeros((samples, 2))
            telemetry["magnitudes"] = [14.0, 16.0]
            telemetry["tilt"] = np.full((samples, 2, draws, 2), angle)
            telemetry["tilt_noiseless"] = np.zeros((samples, 2, 2))
        planes.append(
            ZenithTelemetry(
                zenith_angle=angle * u.deg,
                covariance_path=tmp_path / f"unavailable-covariance-{angle}.h5",
                coma_path=path,
                sensing_path=tmp_path / f"unavailable-sensing-{angle}.h5",
            )
        )

    first, second = _calibration(tmp_path, planes).measure_coma()
    assert (first.settings.samples, first.settings.noise_draws) == (4, 8)
    assert (second.settings.samples, second.settings.noise_draws) == (8, 12)
    np.testing.assert_array_equal(first.response.tilt_batches.value, 20)
    np.testing.assert_array_equal(second.response.tilt_batches.value, 30)


def test_reduced_coma_preserves_field_pairing_and_rejects_other_versions(tmp_path):
    path = tmp_path / "coma-za20.h5"
    with h5py.File(path, "w") as telemetry:
        telemetry.attrs.update({
            "schema": "hybrid-ao-psf-coma-telemetry-reduced/1",
            "zenith_deg": 20,
            "noise_draws": 12,
        })
        telemetry["positions"] = [[0, 0], [30, 60]]
        telemetry["phase_numbers"] = np.arange(1, 5)
        telemetry["magnitudes"] = [14.0, 16.0]
        telemetry["coma"] = coma = np.arange(48.0).reshape(2, 4, 6)
        telemetry["tilt_batches"] = batches = np.arange(128.0).reshape(2, 4, 2, 4, 2)
        telemetry["tilt_noiseless"] = batches.mean(axis=3)
    plane = ZenithTelemetry(
        zenith_angle=20 * u.deg,
        covariance_path=tmp_path / "covariance.h5",
        coma_path=path,
        sensing_path=tmp_path / "sensing.h5",
    )
    calibration = _calibration(tmp_path, [plane])
    np.testing.assert_array_equal(calibration.coma_positions(), [[0, 0], [30, 60]])
    [response] = calibration.measure_coma(position=(30, 60))
    assert response.settings.noise_draws == 12
    np.testing.assert_array_equal(response.response.coma.value, coma[1])
    np.testing.assert_array_equal(response.response.tilt_batches.value, batches[1])
    np.testing.assert_array_equal(response.response.tilt_mean.value, batches[1].mean(axis=2))
    with pytest.raises(ValueError, match="position .* is absent"):
        next(calibration.measure_coma(position=(60, 30)))

    with h5py.File(path, "r+") as telemetry:
        telemetry.attrs["schema"] = "hybrid-ao-psf-coma-telemetry-reduced/2"
    with pytest.raises(ValueError, match="Unsupported coma telemetry schema"):
        next(calibration.measure_coma())


@pytest.mark.parametrize("wide", [False, True], ids=["local", "wide"])
def test_sensing_infers_draws_and_orders_shifts_from_the_file(tmp_path, wide):
    path = tmp_path / "detector-draws.h5"
    shifts = [[0, -7], [7, 0], [0, 7], [-7, 0]]
    shifts += [[0, -20], [20, 0], [-20, 0], [0, 20]] if wide else [[3, 3]]
    with h5py.File(path, "w") as telemetry:
        telemetry["positions"] = [[0, 0]]
        telemetry["magnitudes"] = [14.0]
        telemetry["ee"] = [0.5]
        telemetry["fwhm"] = [100.0]
        telemetry["shifts"] = shifts
        telemetry["tilt_unshifted"] = np.zeros((1, 1, 8, 2))
        telemetry["tilt_shifted"] = np.broadcast_to(
            np.array(shifts)[None, None, :, None, :], (1, 1, len(shifts), 16, 2)
        )
    plane = ZenithTelemetry(
        zenith_angle=20 * u.deg,
        covariance_path=tmp_path / "unavailable-covariance.h5",
        coma_path=tmp_path / "unavailable-coma.h5",
        sensing_path=path,
    )

    [measurement] = _calibration(tmp_path, [plane]).read_sensing()
    expected = [7, 20] if wide else 7
    np.testing.assert_array_equal(measurement.displacement.value, expected)
    assert measurement.sampling.zero_draws == 8
    assert measurement.sampling.gain_draws == 16
    ordered = [[7, 0], [-7, 0], [0, 7], [0, -7]]
    if wide:
        ordered += [[20, 0], [-20, 0], [0, 20], [0, -20]]
    np.testing.assert_array_equal(measurement.samples.shifted.value[:, 0], ordered)


@pytest.mark.parametrize(("spacing", "shape"), [(0.05, (2, 74, 147)), (0.10, (2, 39, 77))])
def test_calibrated_fourier_blends_normalized_tables_on_the_output_grid(tmp_path, spacing, shape):
    from hybrid_ao_psf.fitted.fourier import _packed_centroid_table

    rng = np.random.default_rng(22)
    shifts = np.concatenate([
        [[r, 0], [-r, 0], [0, r], [0, -r]] for r in (10, 20, 30, 40, 50, 70)
    ])
    path = tmp_path / "detector-draws.h5"
    with h5py.File(path, "w") as telemetry:
        telemetry["positions"] = [[-12, -12], [-12, 12], [12, -12], [12, 12]]
        telemetry["magnitudes"] = [14.0]
        telemetry["ee"] = [0.5] * 4
        telemetry["fwhm"] = [100.0] * 4
        telemetry["shifts"] = shifts
        telemetry["tilt_unshifted"] = rng.normal(size=(4, 1, 16, 2))
        telemetry["tilt_shifted"] = shifts[None, None, :, None, :] + rng.normal(size=(4, 1, 24, 32, 2))
    plane = ZenithTelemetry(
        zenith_angle=20 * u.deg,
        covariance_path=tmp_path / "covariance.h5",
        coma_path=tmp_path / "coma.h5",
        sensing_path=path,
    )
    calibration = _calibration(
        tmp_path, [plane], fourier_frequency_spacing=spacing, sensing_amplitudes=(10, 20, 40),
    )
    band = 3.5
    native = fit_calibrated_fourier(calibration, tmp_path / "native", field=[-12, 12], frequency_band=band)
    coarse = fit_calibrated_fourier(calibration, tmp_path / "coarse", field=[0], frequency_band=band)
    with (
        h5py.File(native, "r") as reference,
        h5py.File(coarse, "r") as fitted,
        h5py.File(path, "r") as draws,
    ):
        shifts_40 = np.max(np.abs(shifts), axis=1) == 40
        measured = draws["tilt_shifted"][0, 0, shifts_40]
        centred = (measured - measured.mean(axis=1, keepdims=True)).reshape(-1, 2)
        lower = np.linalg.cholesky(centred.T @ centred / len(centred))
        white = np.linalg.solve(lower, centred.T).T
        expected_corner = _packed_centroid_table(white, band, spacing)
        np.testing.assert_allclose(
            reference["coefficients"][0, 0, 0, 0, 0], expected_corner, atol=2e-7,
        )
        expected = reference["coefficients"][:, 0, :, :, 0].astype(np.complex128).mean(axis=(1, 2))
        actual = fitted["coefficients"][:, 0, 0, 0, 0]
        assert reference.attrs["frequency_band"] == fitted.attrs["frequency_band"] == band
        assert reference.attrs["frequency_spacing"] == fitted.attrs["frequency_spacing"] == spacing
        assert actual.shape == shape
        np.testing.assert_array_equal(expected[0], expected[1])
        np.testing.assert_array_equal(actual, expected.astype(np.complex64))


def test_ini_loader_discovers_matching_zenith_files_and_optional_pupil(tmp_path, monkeypatch):
    from hybrid_ao_psf.e2e_calibrated.calibration import covariance_joint_fit

    fits = []

    def record_fit(planes, controller, **options):
        fits.append((planes, options))

    monkeypatch.setattr(covariance_joint_fit, "fit_covariance_planes", record_fit)
    telemetry_dir = tmp_path / "captures"
    telemetry_dir.mkdir()
    for name in ("reconstructor.h5", "covariance-za22.5.h5", "sensing-za22.5.h5"):
        (telemetry_dir / name).touch()
    pupil_path = telemetry_dir / "coma-pupil.h5"
    pupil = np.eye(5, dtype=bool)
    with h5py.File(pupil_path, "w") as saved:
        saved["pupil"] = pupil
    with h5py.File(telemetry_dir / "coma-za22.5.h5", "w") as telemetry:
        telemetry["wavefront"] = np.broadcast_to(pupil.astype(float), (4, 5, 5))
        telemetry["coma"] = np.zeros((4, 2))
        telemetry["magnitudes"] = [14.0, 16.0]
        telemetry["tilt"] = np.ones((4, 2, 8, 2))
        telemetry["tilt_noiseless"] = np.zeros((4, 2, 2))
    ini = tmp_path / "hybrid.ini"
    ini.write_text(
        "[telescope]\n"
        "TelescopeDiameter = 8.0\n"
        "ObscurationRatio = 0.1625\n"
        "TechnicalFoV = 120\n"
        "[sources_LO]\n"
        "Wavelength = [710e-9]\n"
        "MagnitudeZeropoint = 1021697596.4814337\n"
        "[RTC]\n"
        "LoopGain_LO = 0.3\n"
        "LoopDelaySteps_LO = 2\n"
        "SensorFrameRate_LO = 500\n"
        "[covariance]\n"
        "Feedback = (0.1, 0.5)\n"
        "FieldArcsec = (-12, 0, 12)\n"
        "SeparationArcsec = (-24, -12, 0, 12, 24)\n"
        "DiscardFrames = 285\n"
        "MaximumIterations = 250\n"
        "RelativeGap = 0.02\n"
        "ComaRankCutoff = 1e-6\n"
        "[fourier]\n"
        "FrequencySpacing = 0.10\n"
    )

    calibration = load_telemetry_calibration(ini, telemetry_dir, dtype=np.float64)
    calibration.fit_covariance(checkpoints=tmp_path)
    calibration.fit_covariance(checkpoints=tmp_path, discard=0)
    assert fits[0][0] == {22.5: telemetry_dir / "covariance-za22.5.h5"}
    assert fits[0][1]["field"] == (-12, 0, 12)
    assert fits[0][1]["separation"] == (-24, -12, 0, 12, 24)
    assert fits[0][1]["feedback"] == (0.1, 0.5)
    assert fits[0][1]["discard"] == 285
    solver = fits[0][1]["solver"]
    assert solver.maximum_iterations == 250
    assert solver.relative_gap == 0.02
    assert solver.coma_rank_cutoff == 1e-6
    assert calibration.configuration.fourier_frequency_spacing == 0.10
    assert fits[1][1]["discard"] == 0
    assert calibration.configuration.coma_model is None
    assert calibration.configuration.dtype == np.dtype("float64")
    [measurement] = calibration.measure_coma()
    assert measurement.zenith_angle == 22.5 * u.deg
    assert measurement.sensing_wavelength == 710e-9 * u.m
    assert measurement.photometry.photons_per_frame_zeropoint == 1e8 * u.photon

    pupil_path.unlink()
    annulus_calibration = load_telemetry_calibration(ini, telemetry_dir, dtype=np.float64)
    with pytest.raises(ValueError, match="wavefront, coma and pupil must be aligned"):
        next(annulus_calibration.measure_coma())

    (telemetry_dir / "sensing-za22.5.h5").unlink()
    with pytest.raises(ValueError, match="zenith angles must match"):
        load_telemetry_calibration(ini, telemetry_dir)


def test_covariance_configuration_selects_the_requested_family(tmp_path):
    ini = tmp_path / "hybrid.ini"
    legacy = "[covariance]\nFeedback = (0.1, 0.8)\nDiscardFrames = 285\n"
    calibrated = "[covariance.calibrated]\nFeedback = (0.08, 0.94)\nDiscardFrames = 0\n"
    analytical = "[covariance.analytical]\nFeedback = (0.08, 1.4)\n"
    ini.write_text(legacy + calibrated)
    assert load_e2e_calibration_configuration(ini).covariance.discard_frames == 0
    analytical_fallback = load_e2e_calibration_configuration(
        ini, covariance_family="analytical"
    ).covariance
    assert analytical_fallback.feedback == (0.1, 0.8)

    ini.write_text(legacy + calibrated + analytical)
    calibrated_settings = load_e2e_calibration_configuration(ini).covariance
    analytical_settings = load_e2e_calibration_configuration(
        ini, covariance_family="analytical"
    ).covariance
    assert calibrated_settings.feedback == (0.08, 0.94)
    assert calibrated_settings.discard_frames == 0
    assert analytical_settings.feedback == (0.08, 1.4)
    assert analytical_settings.discard_frames is None


@pytest.mark.parametrize(
    "producer_dtype, calculation_dtype",
    [
        (np.float64, np.float32),
        (np.float32, np.float64),
    ],
)
def test_reconstructor_uses_captured_probes(
    tmp_path, producer_dtype, calculation_dtype
):
    path = tmp_path / "centroid-noise.h5"
    signal, width, fraction = np.meshgrid(
        np.geomspace(10, 100, 6),
        np.geomspace(60, 140, 4),
        [0.3, 0.65, 0.9],
        indexing="ij",
    )
    with h5py.File(path, "w") as file:
        grid = file.create_group("grid")
        grid["signal"] = np.asarray([10, 100], dtype=producer_dtype)
        grid["fwhm"] = np.asarray([60, 140], dtype=producer_dtype)
        grid["covariance"] = np.broadcast_to(
            np.eye(2, dtype=producer_dtype), (2, 2, 2, 2)
        )
        checks = file.create_group("checks")
        checks["flux"] = np.r_[32, (signal / fraction).ravel()].astype(producer_dtype)
        checks["ee"] = np.r_[0.7, fraction.ravel()].astype(producer_dtype)
        checks["fwhm"] = np.r_[93, width.ravel()].astype(producer_dtype)
        checks["covariance"] = np.broadcast_to(
            np.eye(2, dtype=producer_dtype), (73, 2, 2)
        )

    calibration = _calibration(tmp_path, [], dtype=calculation_dtype)
    measurements = calibration.read_reconstructor_measurements()
    assert measurements.dtype == producer_dtype
    assert measurements.seed is None
    np.testing.assert_array_equal(measurements.inputs.fwhm.value[4], 93)
    retained = tmp_path / "reconstructor-measurements.npz"
    save_reconstructor_measurements(measurements, retained)
    result = calibration.build_reconstructor(load_reconstructor_measurements(retained))
    assert result.model.dtype == calculation_dtype
    assert result.diagnostics["interpolation_check_count"] == 1
    np.testing.assert_array_equal(result.model.variance.value, 1)

    if producer_dtype == np.float32:
        with h5py.File(path, "a") as file:
            del file["grid/covariance"]
            captured = np.diag([1, 1 + 2e-8])
            file["grid/covariance"] = np.broadcast_to(captured, (2, 2, 2, 2))
        mixed = calibration.read_reconstructor_measurements()
        assert mixed.dtype == np.float64
        assert mixed.grid_precision == np.float32
        save_reconstructor_measurements(mixed, retained)
        mixed = load_reconstructor_measurements(retained)
        assert mixed.grid_precision == np.float32
        with pytest.raises(ValueError, match="anisotropic noise"):
            calibration.build_reconstructor(mixed)

        with h5py.File(path, "a") as file:
            del file["grid/signal"]
            del file["grid/fwhm"]
            file["grid/signal"] = [10.0, 100.0]
            file["grid/fwhm"] = [60.0, 140.0]
        assert (
            calibration.read_reconstructor_measurements().grid_precision == np.float64
        )

    with h5py.File(path, "a") as file:
        file["checks/flux"][1] *= 1.1
    with pytest.raises(ValueError, match="equal-signal check"):
        calibration.read_reconstructor_measurements()


def test_rejects_one_file_for_different_zeniths(tmp_path):
    path = tmp_path / "covariance.h5"
    path.touch()
    alias = tmp_path / "covariance-copy.h5"
    alias.symlink_to(path)
    with pytest.raises(ValueError, match="different covariance telemetry file"):
        _calibration(
            tmp_path,
            [
                ZenithTelemetry(
                    zenith_angle=angle * u.deg,
                    covariance_path=source,
                    coma_path=tmp_path / f"coma-{angle}.h5",
                    sensing_path=tmp_path / f"sensing-{angle}.h5",
                )
                for angle, source in ((20, path), (30, alias))
            ],
        )


def test_sensing_uses_measured_directions_and_retained_spot_metrics(tmp_path):
    rng = np.random.default_rng(17)
    planes = []
    positions_by_angle = {
        20: [(0, 0), (2, 3), (5, 4)],
        30: [(3, 2), (6, 4), (8, 7)],
    }
    axes = np.array([[1, 0], [-1, 0], [0, 1], [0, -1]])
    shifts = np.concatenate((8 * axes, 15 * axes))
    for angle, positions in positions_by_angle.items():
        path = tmp_path / f"sensing-{angle}.h5"
        with h5py.File(path, "w") as file:
            file["positions"] = positions
            file["magnitudes"] = [14.0, 16.0]
            file["ee"] = [0.3, 0.4, 0.5]
            file["fwhm"] = [100.0, 200.0, 300.0]
            file["shifts"] = shifts
            noise = rng.standard_normal((3, 2, 120, 2))
            file["tilt_unshifted"] = noise
            file["tilt_shifted"] = np.concatenate((
                2 * noise[:, :, None] + 0.5 * shifts[None, None, :4, None, :],
                noise[:, :, None] + 0.9 * shifts[None, None, 4:, None, :],
            ), axis=2)
        planes.append(
            ZenithTelemetry(
                zenith_angle=angle * u.deg,
                covariance_path=tmp_path / f"covariance-{angle}.h5",
                coma_path=tmp_path / f"coma-{angle}.h5",
                sensing_path=path,
            )
        )
    calibration = _calibration(
        tmp_path, planes, block_draws=6, asterism_counts=(1, 1, 0), sensing_amplitudes=(15, 8, 15),
    )
    measurements = list(calibration.read_sensing())
    saved = tmp_path / "sensing-measurements.npz"
    save_sensing_measurements(measurements[0], saved)
    measurements[0] = load_sensing_measurements(saved)
    response = calibration.build_sensing_response(measurements)
    point = measurements[0]
    for family in ("single", "multi"):
        prediction = response.model.predict(
            positions=point.position[None, :],
            magnitudes=point.magnitude,
            zenith_angle=point.zenith_angle,
            family=family,
        )
        np.testing.assert_allclose(prediction.gain.value, 0.9)
        expected_variance = np.var(point.samples.shifted.value[:4], axis=1).mean()
        np.testing.assert_allclose(prediction.variance.value, expected_variance)
    for plane in planes:
        plane.sensing_path.unlink()

    cases = list(calibration.sensing_noise_requests(response))
    assert len(cases) == 4
    for case in cases:
        positions = positions_by_angle[int(case.zenith_angle.to_value(u.deg))]
        idx = [positions.index(tuple(point)) for point in case.positions.value]
        np.testing.assert_array_equal(case.ee.value, np.array([0.3, 0.4, 0.5])[idx])
        np.testing.assert_array_equal(
            case.fwhm.value, np.array([100.0, 200.0, 300.0])[idx]
        )
