"""Independent pooled moments and physical six-function interpolation checks."""

import json
from dataclasses import replace

import h5py
import numpy as np
import pytest
from ao_core.models.atmosphere import project_atmosphere
from ao_core.models.config import AtmosphereConfig
from ao_core.models.control import FixedGainIntegrator as SharedFixedGainIntegrator
from astropy import units as u
from scipy.interpolate import RBFInterpolator

from hybrid_ao_psf import (
    CovarianceCalibrationSettings,
    CovarianceTelemetry,
    FixedGainIntegrator,
    build_covariance_calibration,
    load_calibration_data,
    load_covariance_calibration,
    load_covariance_measurements,
    measure_covariance_calibration,
    save_calibration_data,
    save_covariance_calibration,
    save_covariance_measurements,
)
from hybrid_ao_psf.e2e_calibrated.calibration.covariance_joint_fit import (
    fit_covariance_planes,
)
from hybrid_ao_psf.fitted.covariance_packing import PackedCovarianceGrid


def telemetry(zenith=20, realizations=3):
    rng = np.random.default_rng(770 + zenith)
    x, y = np.meshgrid([-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0])
    positions = np.column_stack((x.ravel(), y.ravel()))[1:]
    latent = rng.normal(size=(realizations, 600, 5))
    for k in range(1, 600):
        latent[:, k] += 0.85 * latent[:, k - 1]
    latent += np.arange(realizations)[:, None, None] * 2
    weights = rng.normal(size=(len(positions), 2, 5))
    tilt = np.einsum("rfq,daq->rfda", latent, weights)
    coma = (
        np.einsum(
            "rfq,daq->rfda", latent, weights + 0.1 * rng.normal(size=weights.shape)
        )
        * 3
    )
    return CovarianceTelemetry(
        zenith_angle=zenith * u.deg,
        positions=positions * u.arcsec,
        frame_rate=500 * u.Hz,
        tilt=tilt * u.mas,
        coma=coma * u.nm,
        dtype=np.float64,
    )


def direct_filter(history, b, gain, delay):
    output = np.broadcast_to(history[:, :1] / b, history.shape).copy()
    for k in range(delay, history.shape[1]):
        output[:, k] = (
            output[:, k - 1]
            - gain * b * output[:, k - delay]
            + gain * history[:, k - delay]
        )
    return output


def independent_tables(record, settings, cut):
    t = record.tilt.value[:, cut:]
    ft = np.stack(
        [
            direct_filter(record.tilt.value, b, 0.3, 2)[:, cut:]
            for b in settings.feedback
        ],
        axis=2,
    )
    fc = np.stack(
        [
            direct_filter(record.coma.value, b, 0.3, 2)[:, cut:]
            for b in settings.feedback
        ],
        axis=2,
    )
    t = t.transpose(2, 3, 0, 1).reshape(len(record.positions), 2, -1)
    ft = ft.transpose(3, 2, 4, 0, 1).reshape(
        len(record.positions), len(settings.feedback), 2, -1
    )
    fc = fc.transpose(3, 2, 4, 0, 1).reshape(
        len(record.positions), len(settings.feedback), record.coma.shape[-1], -1
    )
    t -= t.mean(-1, keepdims=True)
    ft -= ft.mean(-1, keepdims=True)
    fc -= fc.mean(-1, keepdims=True)
    n = t.shape[-1]
    return {
        "C_t_t": np.einsum("iak,jdk->ijad", t, t) / n,
        "C_Tc_Tc": np.einsum("ibak,jcdk->ijbcad", fc, fc) / n,
        "C_t_Tc": np.einsum("iak,jbdk->ijbad", t, fc) / n,
        "C_Tt_Tc": np.einsum("ibak,jcdk->ijbcad", ft, fc) / n,
        "C_Tt_Tt": np.einsum("ibak,jcdk->ijbcad", ft, ft) / n,
        "C_t_Tt": np.einsum("iak,jbdk->ijbad", t, ft) / n,
    }


@pytest.fixture
def measured():
    record = telemetry()
    controller = FixedGainIntegrator(
        gain=0.3, delay=2, frame_rate=500 * u.Hz, dtype=np.float64
    )
    settings = CovarianceCalibrationSettings(feedback=(0.5, 1.0, 1.5))
    return record, measure_covariance_calibration(
        record, controller, settings=settings, dtype=np.float64
    )


def test_shared_controller_is_accepted_without_changing_hybrid_defaults(measured):
    from hybrid_ao_psf.fitted.products import (
        controller_header,
        read_controller_header,
    )

    record, legacy = measured
    settings = {"gain": 0.3, "delay": 2, "frame_rate": 500 * u.Hz}
    assert FixedGainIntegrator(**settings).dtype == np.float32
    shared = SharedFixedGainIntegrator(**settings)
    assert shared.dtype == np.float64
    result = measure_covariance_calibration(
        record, shared, settings=legacy.settings, dtype=np.float64
    )
    for name in legacy.tables:
        np.testing.assert_array_equal(result.tables[name], legacy.tables[name])
    header = controller_header(result.controller)
    assert header == controller_header(legacy.controller)
    assert isinstance(read_controller_header(header), FixedGainIntegrator)


def test_six_functions_match_independent_recurrence_and_pooled_mean(measured):
    record, result = measured
    expected = independent_tables(record, result.settings, result.discard)
    for name, values in expected.items():
        np.testing.assert_allclose(
            result.tables[name].value, values, rtol=1e-12, atol=1e-10
        )
    assert result.realizations == 3
    assert result.diagnostics["precision"]["bootstrap_samples"] == 200
    with pytest.raises(ValueError):
        result.tables["C_t_t"].value.flags.writeable = True
    with pytest.raises(ValueError):
        view = result.tables["C_t_t"]
        view *= 100 * u.one


def test_measurement_and_model_roundtrip_unequal_realizations(measured, tmp_path):
    record, first = measured
    other = measure_covariance_calibration(
        telemetry(40, 2), first.controller, settings=first.settings, dtype=np.float64
    )
    path = tmp_path / "measurements.npz"
    save_covariance_measurements(first, path)
    loaded = load_covariance_measurements(path)
    np.testing.assert_array_equal(loaded.tables["C_t_Tc"], first.tables["C_t_Tc"])
    atmosphere = AtmosphereConfig(
        reference_wavelength=500 * u.nm,
        fried_parameter=0.186 * u.m,
        outer_scale=30 * u.m,
        layer_heights=[0, 7000] * u.m,
        layer_weights=[0.6, 0.4] * u.one,
        wind_speeds=[5, 12] * u.m / u.s,
        wind_directions=[0, 90] * u.deg,
    )
    seeing = 0.541 * u.arcsec
    atmosphere = replace(atmosphere, fried_parameter=None, seeing=seeing)
    atmosphere, _ = project_atmosphere(atmosphere, None)
    built = build_covariance_calibration(
        [other, loaded], dtype=np.float64, atmosphere=atmosphere
    )
    with pytest.raises(ValueError, match="seeing implies.*supplied Fried parameter"):
        build_covariance_calibration(
            [other, loaded], atmosphere=replace(atmosphere, seeing=1 * u.arcsec)
        )
    model_path = tmp_path / "model.json"
    save_covariance_calibration(built.model, model_path)
    manifest = json.loads(model_path.read_text())
    assert manifest["version"] == 4
    assert manifest["coma_components"] == 2
    measured_axes = 2 * len(record.positions)
    with np.load(tmp_path / manifest["array_file"]) as packed:
        assert packed["C_t_t"].shape == (2, measured_axes * (measured_axes + 1) // 2)
        assert packed["C_t_Tc"].shape == (2, measured_axes, 3 * measured_axes)
    model = load_covariance_calibration(model_path)
    np.testing.assert_array_equal(model.zenith_angles.value, [20, 40])
    assert model.atmosphere.reference_wavelength == atmosphere.reference_wavelength
    assert model.prepare(dtype=np.float32).atmosphere.fried_parameter == atmosphere.fried_parameter
    np.testing.assert_array_equal(model.atmosphere.wind_directions, atmosphere.wind_directions)
    args = [
        record.positions[0, 0],
        record.positions[0, 1],
        record.positions[1, 0],
        record.positions[1, 1],
    ]
    np.testing.assert_allclose(
        model.C_Tt_Tc(*args, 0.5, 1.5, zenith_angle=20 * u.deg).value,
        first.tables["C_Tt_Tc"][0, 1, 0, 2].value,
        rtol=1e-12,
        atol=1e-10,
    )
    with pytest.raises(ValueError, match="range"):
        model.C_t_Tt(*args, 0.1, zenith_angle=20 * u.deg)
    with pytest.raises(ValueError, match="range"):
        model.C_t_t(*args, zenith_angle=50 * u.deg)
    with pytest.raises(ValueError):
        model.feedback.flags.writeable = True
    with pytest.raises(TypeError):
        model.C_t_t(*[float(x.value) for x in args], zenith_angle=20 * u.deg)

    x1, y1, x2, y2 = np.array([[-1, 0.25], [-1, 0.5], [1, -0.5], [1, -0.25]]) * u.arcsec
    zenith = [20, 37] * u.deg
    for name, feedback in {
        "C_t_t": (),
        "C_t_Tt": (1.25,),
        "C_t_Tc": (1.25,),
        "C_Tt_Tt": (0.7, 1.25),
        "C_Tt_Tc": (0.7, 1.25),
        "C_Tc_Tc": (0.7, 1.25),
    }.items():
        actual = getattr(model, name)(x1, y1, x2, y2, *feedback, zenith_angle=zenith)
        expected = getattr(built.model, name)(x1, y1, x2, y2, *feedback, zenith_angle=zenith)
        np.testing.assert_allclose(actual.value, expected.value, rtol=1e-14, atol=1e-14)
        table = model.normalized_tables[name]
        np.testing.assert_allclose(table.value, built.model.normalized_tables[name].value)
        assert not table.value.flags.writeable

    malformed = model_path.with_name("malformed.json")
    malformed.write_text(json.dumps(dict(manifest, coma_components=6)))
    with pytest.raises(ValueError, match="invalid normalized covariance table"):
        load_covariance_calibration(malformed)


def test_packed_covariance_reads_only_matching_zenith_planes(monkeypatch):
    airmass = np.array([1.0, 1.25, 1.5])
    field = np.array([0.0, 1.0])
    axes = (airmass, field, field, field, field)
    grid = PackedCovarianceGrid("C_t_t", axes, np.arange(4).reshape(2, 2), 2)
    plane_values = np.array([1.0, 2.0, 3.0])[:, None]
    packed = np.broadcast_to(plane_values, grid.shape)
    points = np.column_stack((airmass, np.full((3, 4), 0.5)))
    read_values = grid._values

    def read_matching_planes(packed, plane, row, column):
        np.testing.assert_array_equal(plane[:, 0, 0], [0, 1, 2])
        return read_values(packed, plane, row, column)

    monkeypatch.setattr(grid, "_values", read_matching_planes)
    expected = np.broadcast_to(plane_values[:, None], (3, 2, 2))
    np.testing.assert_array_equal(grid.evaluate(packed, points), expected)


def test_cadence_and_insufficient_settled_window_rejected():
    record = telemetry()
    with pytest.raises(ValueError, match="frame rates"):
        measure_covariance_calibration(
            record,
            FixedGainIntegrator(
                gain=0.3, delay=2, frame_rate=100 * u.Hz, dtype=np.float64
            ),
            dtype=np.float64,
        )
    short = CovarianceTelemetry(
        zenith_angle=record.zenith_angle,
        positions=record.positions,
        frame_rate=record.frame_rate,
        tilt=record.tilt[:, :20],
        coma=record.coma[:, :20],
        dtype=np.float64,
    )
    with pytest.raises(ValueError, match="insufficient frames"):
        measure_covariance_calibration(
            short,
            FixedGainIntegrator(
                gain=0.3, delay=2, frame_rate=500 * u.Hz, dtype=np.float64
            ),
            dtype=np.float64,
        )


def test_rectangular_corner_fill_uses_angular_distance():
    from hybrid_ao_psf.fitted.covariance_grid import (
        rectangular_mapping,
    )

    positions = np.asarray([(0, 0), (10, 2), (100, 1)])
    x, y, nearest, measured = rectangular_mapping(positions)
    ix, iy = np.searchsorted(x, 10), np.searchsorted(y, 1)
    assert not measured[ix, iy]
    np.testing.assert_array_equal(positions[nearest[ix, iy]], [10, 2])


def test_order_resolved_covariances_match_independent_recurrence_and_round_trip(tmp_path):
    primary = telemetry()
    c3 = primary.coma.to_value(u.nm)
    c5 = 0.3 * c3 - 0.1 * np.roll(c3, 1, axis=1)
    c7 = 0.2 * c3 + 0.5 * np.roll(c3, 1, axis=2)
    record = replace(primary, coma=np.concatenate((c3, c5, c7), axis=-1) * u.nm)
    record_path = tmp_path / "covariance-telemetry.npz"
    save_calibration_data(record, record_path)
    np.testing.assert_array_equal(load_calibration_data(record_path).coma, record.coma)
    controller = FixedGainIntegrator(gain=0.3, delay=2, frame_rate=500 * u.Hz, dtype=np.float64)
    settings = CovarianceCalibrationSettings(feedback=(0.5, 1.0, 1.5))
    plane = measure_covariance_calibration(record, controller, settings=settings, dtype=np.float64)
    measurement_path = tmp_path / "covariance-measurements.npz"
    save_covariance_measurements(plane, measurement_path)
    plane = load_covariance_measurements(measurement_path)
    expected = independent_tables(record, settings, plane.discard)
    for family, table in plane.tables.items():
        np.testing.assert_allclose(table.value, expected[family], rtol=1e-11, atol=1e-10)

    path = tmp_path / "covariance.json"
    save_covariance_calibration(build_covariance_calibration([plane], dtype=np.float64), path)
    model = load_covariance_calibration(path)
    assert model.coma_components == 6
    x, y = record.positions[[0, -1]].T
    actual = model.C_Tc_Tc(x[0], y[0], x[1], y[1], 0.5, 1.5, zenith_angle=record.zenith_angle)
    np.testing.assert_allclose(actual.value, expected["C_Tc_Tc"][0, -1, 0, -1], rtol=1e-11)


def test_calibrated_joint_fit_and_interpolation_round_trip(tmp_path):
    planes = {}
    for za in (0, 40):
        record = telemetry(zenith=za)
        planes[za] = tmp_path / f"covariance-za{za}.h5"
        with h5py.File(planes[za], "w") as saved:
            saved["positions"] = record.positions.value
            saved["tilt"] = record.tilt.value
            saved["coma"] = np.concatenate(
                (record.coma.value, record.coma.value**2, record.coma.value**3), axis=-1
            )
    controller = FixedGainIntegrator(gain=0.3, delay=2, frame_rate=500 * u.Hz, dtype=np.float64)
    settings = {
        "atmosphere": None,
        "field": (-1, 0, 1),
        "separation": (-2, -1, 0, 1, 2),
        "feedback": (0.5, 1.0),
        "discard": 0,
        "checkpoints": tmp_path / "checkpoints",
    }
    result = fit_covariance_planes(planes, controller, **settings)
    assert result.diagnostics["joint_query"]["joint_correlation_min_eigenvalue"] >= -1e-12
    assert all(
        diagnostics["max_relative_zero_variance_error"] < 1e-12
        for diagnostics in result.diagnostics["joint_fit"].values()
    )
    model_path = tmp_path / "covariance.json"
    save_covariance_calibration(result.model, model_path)
    assert json.loads(model_path.read_text())["version"] == 7
    loaded = load_covariance_calibration(model_path)
    resumed = fit_covariance_planes(planes, controller, **settings).model

    nodes = np.array([(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1)])[1:]
    table = loaded.normalized_tables["C_Tt_Tc"].value.reshape(2, 9, 9, 2, 2, 2, 6)[:, 1:, 1:]
    model = loaded._interpolator
    left, right = nodes[0], nodes[-1]
    np.testing.assert_allclose(
        model.C_Tt_Tc(*left, *right, 0.5, 1.0, zenith_deg=0), table[0, 0, -1, 0, 1] / 0.5,
        rtol=1e-13,
    )
    locations = np.array([[-0.4, 0.1], [0.2, -0.3]])
    center, scale = nodes.mean(axis=0), nodes.std(axis=0)
    spline = RBFInterpolator(
        (nodes - center) / scale, np.eye(len(nodes)),
        kernel="thin_plate_spline", smoothing=0, degree=1,
    )
    w1, w2 = spline((locations - center) / scale)
    za_weight = (1 / np.cos(np.deg2rad(20)) - 1) / (1 / np.cos(np.deg2rad(40)) - 1)
    expected = np.einsum(
        "z,i,j,a,b,zijabkl->kl",
        [1 - za_weight, za_weight], w1, w2, [0.5, 0.5], [0.25, 0.75], table,
    ) / (0.75 * 0.875)
    for candidate in (result.model, loaded, resumed):
        interpolator = candidate._interpolator
        for name, strengths in (
            ("C_t_t", ()),
            ("C_t_Tt", (0.75,)),
            ("C_Tt_Tt", (0.75, 0.875)),
        ):
            evaluate = getattr(interpolator, name)
            first = evaluate(0.0, -0.5, 0.5, 0.0, *strengths, zenith_deg=20)
            shifted = evaluate(-0.5, 0.0, 0.0, 0.5, *strengths, zenith_deg=20)
            np.testing.assert_array_equal(first, shifted)
        actual = candidate._interpolator.C_Tt_Tc(
            *locations.ravel(), 0.75, 0.875, zenith_deg=20
        )
        np.testing.assert_allclose(actual, expected, rtol=1e-11, atol=1e-11)

    header = json.loads(model_path.read_text())
    model_path.write_text(json.dumps({**header, "version": 6}))
    with pytest.raises(ValueError, match="unsupported .* product schema"):
        load_covariance_calibration(model_path)
