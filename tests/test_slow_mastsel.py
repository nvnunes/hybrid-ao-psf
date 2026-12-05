from __future__ import annotations

import json
from configparser import ConfigParser
from dataclasses import replace
from io import StringIO
from pathlib import Path

import h5py
import numpy as np
import pytest
from ao_core.io.ini import parse_ini
from astropy import units as u

from hybrid_ao_psf import (
    HybridCtotCorrection,
    HybridRequest,
    MastselPsfModel,
    PsfMetricPrediction,
    PsfMetricSamples,
    PsfSamples,
    build_psf_interpolator,
    build_psf_metric_interpolator,
    cli,
    load_configuration,
    load_psf_interpolator,
    load_psf_metric_interpolator,
    load_result,
    run_configuration,
    save_psf_interpolator,
    save_psf_metric_interpolator,
    simulate,
)
from hybrid_ao_psf.mastsel import model as mastsel_model

DATA = Path(__file__).parent / "data"
SCIENCE_X_ARCSEC = np.array([0.0, 36.0, 60.0])
SCIENCE_Y_ARCSEC = np.zeros(3)
NGS_RADIUS_ARCSEC = 30.0
NGS_THETA_DEG = np.array([0.0, 120.0, 240.0])
WAVELENGTH_UM = 1.654
PIXEL_SCALE_MAS = 10.796265491541053
TELESCOPE_DIAMETER_M = 7.9
PSF_SIZE = 17


@pytest.mark.slow_mastsel
def test_real_mastsel_engine_matches_retained_hybrid_golden(tmp_path: Path) -> None:
    pytest.importorskip("mastsel")
    products = tmp_path / "products"
    products.mkdir()
    science_path = products / "science.pkl"
    ngs_path = products / "ngs-metrics.pkl"
    save_psf_interpolator(
        build_psf_interpolator(
            PsfSamples(
                zenith_angle=20.0 * u.deg,
                wavelength=WAVELENGTH_UM * u.um,
                x=SCIENCE_X_ARCSEC * u.arcsec,
                y=SCIENCE_Y_ARCSEC * u.arcsec,
                psfs=_base_psfs(),
                pixel_scale=PIXEL_SCALE_MAS * u.mas,
                tel_diameter=TELESCOPE_DIAMETER_M * u.m,
                tel_pupil=np.ones((PSF_SIZE, PSF_SIZE), dtype=np.float32) * u.one,
            )
        ),
        science_path,
    )
    ngs_x, ngs_y = _ngs_cartesian()
    save_psf_metric_interpolator(
        build_psf_metric_interpolator(
            PsfMetricSamples(
                zenith_angle=20.0 * u.deg,
                x=ngs_x * u.arcsec,
                y=ngs_y * u.arcsec,
                ee=np.array([0.42, 0.40, 0.38]) * u.one,
                fwhm=np.array([76.0, 80.0, 84.0]) * u.mas,
                sr=np.array([0.24, 0.22, 0.20]) * u.one,
            ),
            dtype=np.float64,
        ),
        ngs_path,
    )
    configuration_path = tmp_path / "hybrid.ini"
    configuration_path.write_text(_reference_ini(), encoding="utf-8")
    result_path = tmp_path / "results" / "hybrid.h5"
    result = run_configuration(
        configuration_path, lo_model="mastsel", output=result_path, diagnostics="debug"
    )
    persisted = load_result(result_path)
    cli_output = tmp_path / "results" / "cli.h5"
    assert (
        cli.main(
            [
                str(configuration_path), "--lo-model", "mastsel",
                "--output",
                str(cli_output),
                "--precision",
                "float64",
                "--diagnostics",
                "debug",
            ]
        )
        == 0
    )
    cli_result = load_result(cli_output)
    golden = json.loads(
        (DATA / "mastsel_reference_golden.json").read_text(encoding="utf-8")
    )

    assert result.psfs.shape == (3, PSF_SIZE, PSF_SIZE)
    assert result.psfs.dtype == np.float64
    assert result.diagnostics is not None
    assert not np.any(result.diagnostics.covariance.psd_clipped)
    with h5py.File(result_path) as saved:
        settings = saved["simulation"]
        assert settings["name"].asstr()[()] == "mastsel"
        assert settings["base_config"].asstr()[()] == configuration_path.read_text()
        assert settings["science_ho_psf_interpolator_path"].asstr()[()] == str(science_path)
        assert settings["ngs_ho_metric_interpolator_path"].asstr()[()] == str(ngs_path)
        assert saved["setup/ngs_magnitude_zeropoint"][()] == 1e10
        assert saved["options/ngs_magnitude"].shape == (3,)
        assert saved["options/ngs_r"].shape == (3,)
        flux_shape = settings["diagnostic_fields/mastsel/ngs_flux/shape"].asstr()[...]
        np.testing.assert_array_equal(flux_shape, ["num_ngs"])
    np.testing.assert_array_equal(persisted.psfs, result.psfs)
    np.testing.assert_array_equal(cli_result.psfs, result.psfs)
    np.testing.assert_allclose(
        result.diagnostics.mastsel.ngs_metrics.ee.to_value(u.one),
        np.array([0.42, 0.40, 0.38], dtype=result.diagnostics.mastsel.ngs_metrics.dtype),
        rtol=0.0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        result.diagnostics.covariance.ctot.to_value(u.mas**2), golden["ctot_mas2"], rtol=1e-5, atol=1e-7
    )
    np.testing.assert_allclose(
        result.jitter.to_value(u.mas), golden["jitter"], rtol=1e-5, atol=1e-7
    )
    np.testing.assert_allclose(
        np.sum(result.psfs, axis=(1, 2)), golden["psf_flux"], rtol=1e-5, atol=1e-7
    )
    center = PSF_SIZE // 2
    np.testing.assert_allclose(
        result.psfs[:, center - 3 : center + 4, center - 3 : center + 4],
        golden["psf_core"],
        rtol=1e-5,
        atol=1e-7,
    )

    # Compare the compatibility conversion against a direct effective rate.
    configuration = load_configuration(configuration_path, lo_model="mastsel", dtype=np.float64)
    science = load_psf_interpolator(science_path)
    model = MastselPsfModel(
        mastsel_ini=configuration.mastsel_ini,
        ngs_metrics=load_psf_metric_interpolator(ngs_path),
        ngs_magnitude_zeropoint=configuration.ngs_magnitude_zeropoint,
        non_psd_policy=configuration.non_psd_policy,
        dtype=configuration.dtype,
    )
    direct_flux_result = simulate(
        replace(
            configuration.request,
            ngs_flux=np.full(3, 7.744945e7) * u.photon / u.s,
            ngs_magnitude=None,
        ),
        science,
        lo_model=model,
        diagnostics="debug",
    )
    np.testing.assert_allclose(
        direct_flux_result.diagnostics.mastsel.ngs_flux.value, result.diagnostics.mastsel.ngs_flux.value, rtol=1e-14
    )
    np.testing.assert_allclose(
        direct_flux_result.diagnostics.covariance.ctot.value, result.diagnostics.covariance.ctot.value, rtol=1e-12
    )
    np.testing.assert_allclose(direct_flux_result.psfs, result.psfs, rtol=1e-6, atol=1e-7)

    observed = []

    def noop(ctot, context):
        observed.append(context.mastsel_statistics)

    no_op = simulate(
        configuration.request,
        science,
        lo_model=replace(model, ctot_correction=HybridCtotCorrection(noop)),
        diagnostics="debug",
    )
    np.testing.assert_array_equal(no_op.diagnostics.covariance.ctot, result.diagnostics.covariance.ctot)
    np.testing.assert_array_equal(no_op.psfs, result.psfs)
    assert len(observed) == 1
    assert observed[0].measurement_noise is not None


@pytest.mark.slow_mastsel
@pytest.mark.parametrize(("count", "frame_rate"), [(1, 500), (2, 450), (3, 400)])
def test_capture_noise_matches_native_fixed_gain_expression(count, frame_rate):
    """Compare recovered noise with native zero-atmosphere expressions per NGS."""
    ngs_x, ngs_y = _ngs_cartesian()
    flux = np.array([25000, 16000, 10000])[:count] * u.photon / u.s
    request = HybridRequest(
        science_positions=[[0, 0], [30, 0], [0, 30]] * u.arcsec,
        ngs_positions=np.column_stack((ngs_x[:count], ngs_y[:count])) * u.arcsec,
        ngs_flux=flux,
        wavelength=WAVELENGTH_UM * u.um,
        zenith_angle=20 * u.deg,
    )
    metrics = PsfMetricPrediction(
        np.array([0.42, 0.40, 0.38])[:count] * u.one,
        np.array([76, 80, 84])[:count] * u.mas,
        np.full(count, 0.24) * u.one,
    )
    ini = _reference_ini()
    with mastsel_model._open_mastsel(parse_ini(ini), ini) as model:
        scale = mastsel_model._mastsel_angle_to_wavefront_scale(model)
        lo_frame_rate = frame_rate * u.Hz
        native = model.computeNoiseResidual
        expected = []

        def record_native(fmin, fmax, samples, variance, bias):
            result = native(fmin, fmax, samples, variance, bias)
            f = np.linspace(fmin, fmax, samples)
            gain = bias * model.LoopGain_LO
            expected.extend(
                (
                    float(abs(np.sum(model.fTipS_lambda1(gain, f, np.zeros(samples))))),
                    float(
                        abs(np.sum(model.fTiltS_lambda1(gain, f, np.zeros(samples))))
                    ),
                )
            )
            return result

        model.computeNoiseResidual = record_native
        baseline = mastsel_model._compute_mastsel_ctot(
            model, request, metrics, lo_frame_rate, flux
        )
        expected.clear()
        with mastsel_model._capture_mastsel(model) as captured:
            repeated = mastsel_model._compute_mastsel_ctot(
                model, request, metrics, lo_frame_rate, flux
            )
        statistics = mastsel_model._collect_mastsel_statistics(
            model, captured, request, lo_frame_rate, scale
        )
        np.testing.assert_array_equal(repeated, baseline)
        np.testing.assert_allclose(
            np.diag(statistics.measurement_noise.value),
            expected,
            rtol=2e-13,
            atol=1e-13,
        )
        assert "computeCovMatrices" not in model.__dict__
        assert "buildReconstuctor2" not in model.__dict__


def _reference_ini() -> str:
    """Use the observing settings of the retained golden result."""
    config = ConfigParser(interpolation=None)
    config.optionxform = str
    config.read(DATA / "mastsel_reference.ini", encoding="utf-8")
    config["telescope"]["ZenithAngle"] = "20.0"
    config["sources_LO"]["Zenith"] = str([NGS_RADIUS_ARCSEC] * len(NGS_THETA_DEG))
    config["sources_LO"]["Azimuth"] = str(NGS_THETA_DEG.tolist())
    config["sources_science"] = {
        "Wavelength": str([WAVELENGTH_UM * 1e-6]),
        "Zenith": str(SCIENCE_X_ARCSEC.tolist()),
        "Azimuth": str(SCIENCE_Y_ARCSEC.tolist()),
    }
    config["hybrid"] = {
        "science_psf_file": "products/science.pkl",
        "ngs_metric_file": "products/ngs-metrics.pkl",
        "ngs_flux_photon_per_s": "[7.744945e7, 7.744945e7, 7.744945e7]",
        "non_psd_policy": "error",
    }
    stream = StringIO()
    config.write(stream)
    return stream.getvalue()


def _ngs_cartesian() -> tuple[np.ndarray, np.ndarray]:
    theta = np.deg2rad(NGS_THETA_DEG)
    return NGS_RADIUS_ARCSEC * np.cos(theta), NGS_RADIUS_ARCSEC * np.sin(theta)


def _base_psfs() -> np.ndarray:
    axis = np.arange(PSF_SIZE, dtype=float) - PSF_SIZE // 2
    x, y = np.meshgrid(axis, axis)
    psfs = []
    for sigma_x, sigma_y, angle_deg in (
        (1.4, 1.6, 0.0),
        (1.6, 1.9, 25.0),
        (1.8, 1.5, -35.0),
    ):
        angle = np.deg2rad(angle_deg)
        xr = np.cos(angle) * x + np.sin(angle) * y
        yr = -np.sin(angle) * x + np.cos(angle) * y
        psf = np.exp(-0.5 * ((xr / sigma_x) ** 2 + (yr / sigma_y) ** 2))
        psfs.append(psf / np.sum(psf))
    return np.asarray(psfs, dtype=np.float32)
