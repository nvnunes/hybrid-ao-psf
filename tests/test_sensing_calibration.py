"""Independent known-displacement gain and conditional-noise checks."""

from dataclasses import replace

import numpy as np
import pytest
from astropy import units as u

from hybrid_ao_psf import (
    CalibrationPhotometry,
    FixedGainIntegrator,
    SensingCalibrationMeasurements,
    SensingWfsMeasurements,
    SensingWfsSampling,
    load_sensing_measurements,
    save_sensing_measurements,
)
from hybrid_ao_psf.e2e_calibrated.calibration.sensing_measurements import (
    _estimate_sensing_statistics,
)


def samples():
    rng = np.random.default_rng(19)
    zero = rng.normal(size=(128, 2)) @ np.array([[2.0, 0.3], [0.1, 1.0]]) + [
        31.0,
        -23.0,
    ]
    matrix = np.array([[0.8, 0.05], [-0.03, 1.2]])
    common = rng.normal(size=(64, 2))
    shifted = np.stack(
        [
            common + 10 * matrix[:, 0],
            common - 10 * matrix[:, 0],
            common + 10 * matrix[:, 1],
            common - 10 * matrix[:, 1],
        ]
    )
    return SensingWfsMeasurements(
        zero=zero * u.mas, shifted=shifted * u.mas, dtype=np.float64
    ), matrix


def test_paired_gain_and_population_covariance_known_inputs():
    measured, expected = samples()
    stats = _estimate_sensing_statistics(
        measured, displacement=10 * u.mas, block_draws=8, dtype=np.float64
    )
    np.testing.assert_allclose(
        stats.gain_matrix.value, expected, rtol=1e-14, atol=1e-14
    )
    assert stats.gain == pytest.approx(1.0)
    np.testing.assert_allclose(
        stats.mean.value, measured.zero.value.mean(0), rtol=1e-14
    )
    np.testing.assert_allclose(
        stats.covariance.value, np.cov(measured.zero.value.T, ddof=0), rtol=1e-14
    )
    assert stats.variance.to_value(u.mas**2) == pytest.approx(
        np.trace(np.cov(measured.zero.value.T, ddof=0)) / 2
    )
    white = stats.white.value
    np.testing.assert_allclose(white.mean(0), 0, atol=1e-8)
    np.testing.assert_allclose(
        white.T @ white / len(white), np.eye(2), rtol=1e-7, atol=1e-8
    )
    assert np.linalg.norm(measured.zero.value.mean(0)) > 30


def test_reusable_sensing_measurements_preserve_raw_means_pairing_and_statistics(
    tmp_path,
):
    measured, _ = samples()
    point = SensingCalibrationMeasurements(
        zenith_angle=20 * u.deg,
        position=[12, -24] * u.arcsec,
        magnitude=16 * u.mag,
        samples=measured,
        displacement=10 * u.mas,
        sampling=SensingWfsSampling(
            zero_draws=128, gain_draws=64, block_draws=8, seed=77
        ),
        controller=FixedGainIntegrator(
            gain=0.3, delay=2, frame_rate=500 * u.Hz, dtype=np.float64
        ),
        photometry=CalibrationPhotometry(
            photons_per_frame_zeropoint=1e8 * u.photon,
            dtype=np.float64,
        ),
        dtype=np.float64,
    )
    with pytest.raises(ValueError, match="samples precision must match"):
        replace(point, dtype=np.float32)
    path = tmp_path / "measured.npz"
    save_sensing_measurements(point, path)
    restored = load_sensing_measurements(path)
    np.testing.assert_array_equal(restored.samples.zero, point.samples.zero)
    np.testing.assert_array_equal(restored.samples.shifted, point.samples.shifted)
    np.testing.assert_array_equal(
        restored.statistics().gain_matrix, point.statistics().gain_matrix
    )
    assert restored.sampling.seed == 77
    with pytest.raises(ValueError):
        restored.samples.zero.value.flags.writeable = True


@pytest.mark.parametrize("wide", [False, True], ids=["local", "wide"])
def test_complete_sensing_noise_simulation_shape_fit_and_roundtrip(tmp_path, wide):
    from hybrid_ao_psf import (
        CovarianceCalibrationSettings,
        CovarianceTelemetry,
        ReconstructorNoiseModel,
        SensingCalibrationSettings,
        SensingNoiseRequest,
        build_covariance_calibration,
        build_sensing_calibration,
        build_sensing_response,
        load_sensing_calibration,
        load_sensing_noise,
        measure_covariance_calibration,
        save_sensing_calibration,
        save_sensing_noise,
        simulate_sensing_noise,
    )

    controller = FixedGainIntegrator(
        gain=0.3, delay=2, frame_rate=500 * u.Hz, dtype=np.float64
    )
    photometry = CalibrationPhotometry(
        photons_per_frame_zeropoint=1e8 * u.photon,
        dtype=np.float64,
    )
    sampling = SensingWfsSampling(zero_draws=128, gain_draws=64, block_draws=8, seed=77)
    measured, _ = samples()
    amplitudes = 10 * u.mas
    displacement_sets = None
    if wide:
        amplitudes = [10, 20.1] * u.mas
        means = measured.shifted.mean(axis=1, keepdims=True)
        second = 3 * (measured.shifted - means) + 1.608 * means
        measured = replace(measured, shifted=np.concatenate((measured.shifted, second)))
        displacement_sets = ((0, 10), (20.1,))
    points = []
    for x in (-1, 1):
        for y in (-1, 1):
            for magnitude in (8, 10):
                points.append(
                    SensingCalibrationMeasurements(
                        zenith_angle=20 * u.deg,
                        position=[x, y] * u.arcsec,
                        magnitude=magnitude * u.mag,
                        samples=measured,
                        displacement=amplitudes,
                        sampling=sampling,
                        controller=controller,
                        photometry=photometry,
                        dtype=np.float64,
                    )
                )
    if wide:
        measurements_path = tmp_path / "wide-measurements.npz"
        save_sensing_measurements(points[0], measurements_path)
        points[0] = load_sensing_measurements(measurements_path)
        np.testing.assert_array_equal(points[0].displacement, amplitudes)
        assert points[0].statistics(amplitude=20.1 * u.mas).gain == pytest.approx(0.8)
        with pytest.raises(ValueError, match="does not cover"):
            build_sensing_response(points, field_radius=2 * u.arcsec)
    response = build_sensing_response(
        points,
        field_radius=2 * u.arcsec,
        magnitude_intervals=[[8, 10]] * u.mag,
        displacement_sets=displacement_sets,
        dtype=np.float64,
    )
    assert response.measured_point_count == len(points)
    assert not hasattr(response, "bank_count")
    prediction = response.model.predict(
        positions=[[0, 0]] * u.arcsec, magnitudes=9 * u.mag, zenith_angle=20 * u.deg
    )
    assert prediction.gain.value[0] == pytest.approx(1.0)
    if wide:
        single_variance = np.r_[measured.zero.var(axis=0).mean().value,
                                measured.shifted[:4].var(axis=1).mean(axis=1).value]
        assert prediction.variance.value[0] == pytest.approx(single_variance.mean())
        multi = response.model.predict(
            positions=[[0, 0], [0, 0.5]] * u.arcsec, magnitudes=9 * u.mag,
            zenith_angle=20 * u.deg,
        )
        np.testing.assert_allclose(multi.gain.value, 0.8)
        np.testing.assert_allclose(multi.variance.value, measured.shifted[4:].var(axis=1).mean().value)
        draw = response._draw_noise(
            position=[0, 0] * u.arcsec, magnitude=9 * u.mag, zenith_angle=20 * u.deg,
            rng=np.random.default_rng(100), count=30_000, ngs_count=2,
        )
        np.testing.assert_allclose(np.cov(draw, rowvar=False), np.eye(2), rtol=0, atol=0.025)
    rng = np.random.default_rng(72)
    positions = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]])
    shared = rng.normal(size=(3, 600, 2))
    tilt = shared[:, :, None, :] + rng.normal(size=(3, 600, 4, 2)) * 0.2
    telemetry = CovarianceTelemetry(
        zenith_angle=20 * u.deg,
        positions=positions * u.arcsec,
        frame_rate=500 * u.Hz,
        tilt=tilt * u.mas,
        coma=(tilt * 2) * u.nm,
        dtype=np.float64,
    )
    covariances = build_covariance_calibration(
        [
            measure_covariance_calibration(
                telemetry,
                controller,
                settings=CovarianceCalibrationSettings(feedback=(0.5, 1, 1.5)),
                dtype=np.float64,
            )
        ],
        dtype=np.float64,
    ).model
    prior = ReconstructorNoiseModel(
        photons_per_frame=[1, 1e6] * u.photon,
        fwhm=[50, 100] * u.mas,
        variance=np.ones((2, 2)) * 0.01 * u.mas**2,
        dtype=np.float64,
    )
    requests = [
        SensingNoiseRequest(
            key=f"case{n}",
            population="fixture",
            zenith_angle=20 * u.deg,
            positions=positions[:n] * 0.5 * u.arcsec,
            magnitudes=np.full(n, 9) * u.mag,
            ee=np.full(n, 0.5) * u.one,
            fwhm=np.full(n, 80) * u.mas,
            seed=901 + n,
            dtype=np.float64,
        )
        for n in (1, 2, 3)
    ]
    settings = SensingCalibrationSettings(
        zero_draws=128,
        gain_draws=64,
        block_draws=8,
        displacement=amplitudes,
        noise_realizations=3,
        noise_frames=256,
        discard_frames=96,
    )
    if wide:
        prepared = build_sensing_response(
            points,
            field_radius=2 * u.arcsec,
            magnitude_intervals=[[8, 10]] * u.mag,
            displacement_sets=displacement_sets,
            dtype=np.float32,
        ).prepare(dtype=np.float64)
        [promoted_history] = simulate_sensing_noise(
            prepared, requests[1:2], covariances, prior,
            settings=replace(settings, displacement=amplitudes.astype(np.float32)),
            dtype=np.float64,
        )
        assert promoted_history.displacement_sets[1] == (float(np.float32(20.1)),)
        roundtrip = response.prepare(dtype=np.float32).prepare(dtype=np.float64)
        [roundtrip_history] = simulate_sensing_noise(
            roundtrip, requests[1:2], covariances, prior, settings=settings, dtype=np.float64,
        )
        assert roundtrip_history.displacement_sets[1] == (20.1,)
    noise_measurements = list(
        simulate_sensing_noise(
            response, requests, covariances, prior, settings=settings, dtype=np.float64
        )
    )
    for measurement in noise_measurements:
        request = measurement.request
        rng = np.random.default_rng(request.seed)
        total = settings.noise_frames + settings.discard_frames
        x = np.zeros((3, total, 2))
        blocks = measurement.reconstructor.value.reshape(
            2, len(request.positions), 2
        ).transpose(1, 0, 2)
        for g in range(len(request.positions)):
            white = response._draw_noise(
                position=request.positions[g],
                magnitude=request.magnitudes[g],
                zenith_angle=request.zenith_angle,
                rng=rng,
                count=3 * total,
                ngs_count=len(request.positions),
            )
            scaled = (white * np.sqrt(measurement.variances.value[g])).reshape(
                3, total, 2
            )
            x += scaled @ blocks[g].T
        output = np.zeros_like(x)
        B = measurement.feedback.value
        for k in range(2, total):
            output[:, k] = (
                output[:, k - 1] - 0.3 * (output[:, k - 2] @ B.T) + 0.3 * x[:, k - 2]
            )
        displacement = -output[:, settings.discard_frames :]
        pooled = displacement.mean(axis=(0, 1))
        centred = displacement - pooled
        np.testing.assert_allclose(
            measurement.displacements.value,
            centred.astype(measurement.dtype),
            rtol=1e-10,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            measurement.pooled_mean.value, pooled, rtol=1e-12, atol=1e-12
        )
        flat = centred.reshape(-1, 2)
        np.testing.assert_allclose(
            measurement.measured_covariance.value,
            flat.T @ flat / len(flat),
            rtol=1e-12,
            atol=1e-12,
        )
        assert np.linalg.norm(centred.mean(axis=1)) > 0
        path = tmp_path / f"{request.key}.npz"
        save_sensing_noise(measurement, path)
        np.testing.assert_array_equal(
            load_sensing_noise(path).displacements, measurement.displacements
        )
    if wide:
        with pytest.raises(ValueError, match="displacement sets differ"):
            build_sensing_calibration(
                response,
                [replace(noise_measurements[0], displacement_sets=((20.1,), (0, 10)))],
                dtype=np.float64,
            )
    with pytest.raises(ValueError, match="response calibration"):
        build_sensing_calibration(
            response,
            [
                replace(
                    noise_measurements[0],
                    variances=noise_measurements[0].variances * 1.1,
                    analytical_covariance=noise_measurements[0].analytical_covariance
                    * 1.1,
                ),
                *noise_measurements[1:],
            ],
            dtype=np.float64,
        )
    with pytest.raises(ValueError, match="positive semidefinite"):
        replace(
            noise_measurements[0], measured_covariance=np.diag([-1.0, 1.0]) * u.mas**2
        )
    # Stored float32 histories need not have an exactly zero pooled mean, and
    # the distinct realization means are part of the calibrated distribution.
    assert (
        np.linalg.norm(noise_measurements[0].displacements.value.mean(axis=(0, 1))) > 0
    )
    changed = noise_measurements[0].displacements.copy()
    changed[0, 0] *= 100
    for updates in (
        {"displacements": changed},
        {"measured_covariance": noise_measurements[0].measured_covariance * 1.1},
        {"pooled_mean": noise_measurements[0].pooled_mean + [1, 0] * u.mas},
        {"realization_means": noise_measurements[0].realization_means + [1, 0] * u.mas},
    ):
        with pytest.raises(ValueError, match="history moments"):
            replace(noise_measurements[0], **updates)
    # The same validation must apply to external retained records on load.
    path = tmp_path / f"{noise_measurements[0].request.key}.npz"
    with np.load(path, allow_pickle=False) as stored:
        arrays = dict(stored)
    import json

    header = json.loads(str(arrays["__header__"]))
    np.savez_compressed(
        path, **(arrays | {"__header__": json.dumps(dict(header, version=1))})
    )
    with pytest.raises(ValueError, match="schema"):
        load_sensing_noise(path)
    arrays["measured_covariance"] = arrays["measured_covariance"] * 1.2
    np.savez_compressed(path, **arrays)
    with pytest.raises(ValueError, match="history moments"):
        load_sensing_noise(path)
    result = build_sensing_calibration(response, noise_measurements, dtype=np.float64)
    lower_precision = build_sensing_calibration(
        response, noise_measurements, dtype=np.float32
    )
    assert lower_precision.model.dtype == np.dtype(np.float32)
    assert lower_precision.diagnostics["asterisms"] == result.diagnostics["asterisms"]
    assert result.diagnostics["asterisms"] == 3
    assert result.diagnostics["final_fit"]["family_weights"] == {
        "single": 0.5,
        "multi": 0.5,
    }
    path = tmp_path / "model.json"
    save_sensing_calibration(result.model, path)
    model = load_sensing_calibration(path)
    header = json.loads(path.read_text())
    assert header["version"] == (4 if wide else 3)
    assert header["centring"] == "pooled"
    for version, error in ((2, "product schema"), (3 if wide else 4, "response layout")):
        path.write_text(json.dumps(dict(header, version=version)))
        with pytest.raises(ValueError, match=error):
            load_sensing_calibration(path)
    path.write_text(json.dumps(header))
    measurement = noise_measurements[2]
    case = measurement.request
    sensing = model.predict(
        positions=case.positions,
        magnitudes=case.magnitudes,
        zenith_angle=case.zenith_angle,
    )
    np.testing.assert_array_equal(sensing.gain, measurement.gains)
    np.testing.assert_array_equal(sensing.variance, measurement.variances)
    assert model.blur.parameters() == result.model.blur.parameters()
    with pytest.raises(ValueError):
        model.response.gain_table.value.flags.writeable = True


def test_empty_noise_asterism_is_rejected_before_loop_work():
    from hybrid_ao_psf import SensingNoiseRequest

    with pytest.raises(ValueError, match="must not be empty"):
        SensingNoiseRequest(
            key="empty",
            population="test",
            zenith_angle=20 * u.deg,
            positions=np.empty((0, 2)) * u.arcsec,
            magnitudes=np.empty(0) * u.mag,
            ee=np.empty(0) * u.one,
            fwhm=np.empty(0) * u.mas,
            seed=7,
            dtype=np.float64,
        )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_shared_controller_cadence_matches_saved_sensing_precision(tmp_path, dtype):
    from ao_core.models.control import FixedGainIntegrator as SharedIntegrator

    measured, _ = samples()
    controller = SharedIntegrator(gain=0.3, delay=2, frame_rate=500.00001 * u.Hz)
    point = SensingCalibrationMeasurements(
        zenith_angle=20 * u.deg,
        position=[12, -24] * u.arcsec,
        magnitude=16 * u.mag,
        samples=replace(measured, dtype=dtype),
        displacement=10 * u.mas,
        sampling=SensingWfsSampling(
            zero_draws=128, gain_draws=64, block_draws=8, seed=77
        ),
        controller=controller,
        photometry=CalibrationPhotometry(
            photons_per_frame_zeropoint=1e8 * u.photon,
            dtype=dtype,
        ),
        dtype=dtype,
    )
    path = tmp_path / "shared-controller.npz"
    save_sensing_measurements(point, path)
    restored = load_sensing_measurements(path)
    assert restored.controller.dtype == point.controller.dtype == np.dtype(dtype)
    assert (
        restored.controller.frame_rate
        == point.controller.frame_rate
        == dtype(500.00001) * u.Hz
    )
    assert controller.frame_rate == 500.00001 * u.Hz
