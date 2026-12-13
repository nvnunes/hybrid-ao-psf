"""Peer-model execution, independent Gaussian convolution and offline results."""

import json
import subprocess
import sys
from dataclasses import replace
from hashlib import sha256

import h5py
import numpy as np
import pytest
from ao_core.models import DiskCache, DiskCachePath, FullPsfModel, RamCache
from ao_core.models.config import AtmosphereConfig
from ao_core.models.lo import (
    CentroidErrorFourierTable,
    FourierCentroidErrorDistribution,
)
from ao_core.stats import PsfMetadata
from astropy import units as u

from hybrid_ao_psf import (
    HybridRequest,
    LowOrderDistribution,
    LowOrderModel,
    MastselPsfModel,
    PsfPrediction,
    PsfSamples,
    _revisions,
    build_psf_interpolator,
    diagnostic_values,
    load_configuration,
    load_model,
    load_model_configuration,
    load_psf_interpolator,
    load_psf_metric_interpolator,
    load_result,
    run_configuration,
    save_coma_calibration,
    save_covariance_calibration,
    save_psf_interpolator,
    save_psf_metric_interpolator,
    save_reconstructor_calibration,
    save_result,
    save_sensing_calibration,
    simulate,
    simulate_batch,
    simulate_configuration,
)
from hybrid_ao_psf.fitted.fourier import save_fourier_tables

from .test_e2e_model import _load_lo_only
from .test_e2e_model import synthetic as _synthetic
from .test_result_io import save_simulation

synthetic = _synthetic


class Science:
    psf_shape = (11, 13)

    def __init__(self, dtype):
        y, x = np.mgrid[-5:6, -6:7]
        self.image = np.asarray(
            np.exp(-((x - 0.5) ** 2 + 1.3 * (y + 0.4) ** 2) / 4), dtype=dtype
        )
        self.image *= dtype(0.7) / self.image.sum()
        self.dtype = dtype

    def evaluate(self, *, x, **kwargs):
        return PsfPrediction(
            np.repeat(self.image[None], len(x), axis=0),
            1 * u.mas,
            PsfMetadata(
                wavelength=1.65 * u.um,
                pixel_scale=1 * u.mas,
                tel_diameter=8 * u.m,
                tel_pupil=np.ones((4, 4)) * u.one,
            ),
            dtype=self.dtype,
        )


def request(record, indices):
    return HybridRequest(
        science_positions=record.positions[[4, 5]],
        ngs_positions=record.positions[indices],
        ngs_magnitude=np.full(len(indices), 9) * u.mag,
        wavelength=1.65 * u.um,
        zenith_angle=20 * u.deg,
    )


def independent_blur(images, weights, covariances, pixel):
    y, x = images.shape[-2:]
    fx, fy = np.meshgrid(np.fft.fftfreq(2 * x), np.fft.fftfreq(2 * y))
    result = []
    for image, components in zip(images, covariances, strict=True):
        otf = np.zeros((2 * y, 2 * x))
        for weight, c in zip(weights, components, strict=True):
            otf += weight * np.exp(
                -2
                * np.pi**2
                * (c[0, 0] * fx**2 + 2 * c[0, 1] * fx * fy + c[1, 1] * fy**2)
                / pixel**2
            )
        padded = np.pad(
            image.astype(np.float64), ((y // 2, y - y // 2), (x // 2, x - x // 2))
        )
        result.append(
            np.maximum(
                np.fft.ifft2(np.fft.fft2(padded) * otf).real[
                    y // 2 : y // 2 + y, x // 2 : x // 2 + x
                ],
                0,
            )
        )
    return np.array(result)


def test_calibrated_model_rejects_observation_atmosphere(synthetic):
    model, record = synthetic
    observation = replace(request(record, [0]), atmosphere=AtmosphereConfig(fried_parameter=0.2 * u.m))
    with pytest.raises(ValueError, match="does not accept a per-observation atmosphere"):
        simulate(observation, lo_model=model)


@pytest.mark.parametrize("indices", [[4], [4, 8]])
def test_precomputed_exposes_requested_science_outputs_without_debug(synthetic, indices):
    model, record = synthetic
    observation = request(record, indices)
    science = Science(np.float64)
    baseline = simulate(observation, science, lo_model=model, diagnostics="debug")
    result = simulate(
        observation, science, lo_model=model,
        requested_outputs=("psfs_ho", "displacement_distribution", "error_breakdown"),
    )

    assert result.diagnostics is None
    assert baseline.error_breakdown is baseline.psfs_ho is baseline.displacement_distribution is None
    np.testing.assert_array_equal(result.psfs, baseline.psfs)
    np.testing.assert_array_equal(result.jitter, baseline.jitter)
    np.testing.assert_array_equal(result.psfs_ho, baseline.diagnostics.psfs_ho)
    np.testing.assert_array_equal(
        result.displacement_distribution.covariance, baseline.diagnostics.covariance.ctot,
    )
    breakdown = result.error_breakdown
    if len(indices) == 1:
        assert breakdown.tilt_anisoplanatism[0] == 0 * u.mas**2
    terms = baseline.diagnostics.e2e_calibrated.diagnostics.covariances
    np.testing.assert_allclose(
        breakdown.tilt_anisoplanatism + breakdown.temporal_tilt,
        terms.atmospheric_residual.trace(axis1=-2, axis2=-1),
    )
    np.testing.assert_allclose(
        breakdown.tilt_anisoplanatism + breakdown.temporal_tilt + breakdown.ho_tilt + breakdown.wfs_noise,
        result.jitter**2,
    )


def test_simulate_rejects_unknown_output_from_iterable(synthetic):
    model, record = synthetic
    outputs = iter(("psfs_ho", "unknown"))
    with pytest.raises(ValueError, match="Unknown simulation outputs.*unknown"):
        simulate(request(record, [4]), Science(np.float64), lo_model=model, requested_outputs=outputs)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("indices", [[0], [0, 8], [0, 8, 2]])
def test_calibrated_engine_matches_independent_gaussian_and_roundtrip(
    synthetic, dtype, indices, tmp_path, monkeypatch
):
    model, record = synthetic
    source = Science(np.float64)

    def forbidden(*args, **kwargs):
        raise AssertionError("MASTSEL forbidden")

    monkeypatch.setattr("hybrid_ao_psf.engine._open_mastsel", forbidden)
    path = tmp_path / "result.h5"
    result = save_simulation(
        path,
        request(record, indices),
        source,
        lo_model=model.prepare(dtype=dtype),
        diagnostics="debug",
    )
    prediction = result.diagnostics.e2e_calibrated
    np.testing.assert_array_equal(
        prediction.displacement_distribution.covariance,
        result.diagnostics.covariance.ctot,
    )
    assert not hasattr(result, "lo_distribution")
    assert result.diagnostics.psfs_ho.dtype == dtype
    np.testing.assert_array_equal(
        result.diagnostics.psfs_ho,
        np.repeat(source.image.astype(dtype)[None], len(result.psfs), axis=0),
    )
    expected = independent_blur(
        result.diagnostics.psfs_ho,
        [1.0],
        result.diagnostics.covariance.ctot.value[:, None],
        1.0,
    )
    np.testing.assert_allclose(
        result.psfs,
        expected,
        rtol=2e-6 if dtype == np.float32 else 2e-13,
        atol=1e-9 if dtype == np.float32 else 1e-15,
    )
    assert result.diagnostics.mastsel is None
    assert result.diagnostics.covariance.psd_clipped is None
    assert result.psfs.dtype == dtype
    assert np.all(result.psfs.sum((1, 2)) < source.image.sum())
    np.testing.assert_array_equal(
        source.image, source.evaluate(x=[0] * u.arcsec).psfs[0]
    )
    with h5py.File(path) as root:
        assert "diagnostics/mastsel" not in root
        assert set(root["diagnostics"]) == {"covariance", "e2e_calibrated", "psfs_ho"}
        stored_prediction = root["diagnostics/e2e_calibrated"]
        assert "_total" not in stored_prediction
        assert set(stored_prediction["displacement_distribution"]) == {"weights", "covariances"}
        assert stored_prediction["sensing_gains"].attrs["units"] == "1"
    loaded = load_result(path)
    np.testing.assert_array_equal(loaded.psfs, result.psfs)
    expected_diagnostics = diagnostic_values(result.diagnostics)
    read_diagnostics = diagnostic_values(loaded.diagnostics)
    assert expected_diagnostics.keys() == read_diagnostics.keys()
    for path, value in expected_diagnostics.items():
        np.testing.assert_equal(read_diagnostics[path], value, err_msg=path)
    np.testing.assert_allclose(
        loaded.positions.to_value(u.arcsec), result.positions.to_value(u.arcsec),
        rtol=0, atol=4 * np.finfo(dtype).eps * np.max(np.abs(result.positions.value)),
    )
    assert result.diagnostics.e2e_calibrated.displacement_distribution.dtype == dtype
    np.testing.assert_array_equal(prediction.displacement_distribution.weights, [1.0])


@pytest.mark.parametrize("indices", [[0], [0, 8], [0, 8, 2]])
def test_calibrated_gaussian_selects_sensing_by_ngs_count(synthetic, indices):
    baseline, record = synthetic
    response = baseline.inputs.sensing.response
    arrays = dict(response._arrays)
    arrays["gain"] = np.stack((arrays["gain"], 0.9 * arrays["gain"]), axis=-1)
    variance = arrays["log_variance_mas2"]
    arrays["log_variance_mas2"] = np.stack((variance, variance + np.log(1.4)), axis=-1)
    wide = type(response)._from_arrays(
        arrays, response.controller, response.photometry, response.field_radius,
        response.magnitude_intervals.value,
    )
    inputs = replace(baseline.inputs, sensing=replace(baseline.inputs.sensing, response=wide))
    model = replace(baseline, inputs=inputs)
    observation = request(record, indices)
    result = simulate(observation, Science(np.float64), lo_model=model, diagnostics="debug")
    debug = result.diagnostics.e2e_calibrated.diagnostics
    old = response.predict(
        positions=observation.ngs_positions, magnitudes=observation.ngs_magnitude,
        zenith_angle=observation.zenith_angle,
    )
    multi = len(indices) > 1
    np.testing.assert_allclose(debug.ngs.sensing.gain, old.gain * (0.9 if multi else 1))
    np.testing.assert_allclose(debug.ngs.sensing.variance, old.variance * (1.4 if multi else 1))
    old_debug = baseline.predict(
        ngs_positions=observation.ngs_positions, ngs_magnitude=observation.ngs_magnitude,
        science_positions=observation.science_positions, zenith_angle=observation.zenith_angle,
        diagnostics_level="debug",
    ).diagnostics
    np.testing.assert_array_equal(debug.control.reconstructor, old_debug.control.reconstructor)
    np.testing.assert_array_equal(debug.ngs.reconstructor_noise_covariance, old_debug.ngs.reconstructor_noise_covariance)
    np.testing.assert_allclose(debug.control.feedback, old_debug.control.feedback * (0.9 if multi else 1))
    np.testing.assert_allclose(
        result.diagnostics.covariance.ctot, debug.covariances.noiseless + debug.covariances.noise_command,
    )
    expected = independent_blur(
        result.diagnostics.psfs_ho, [1.0], result.diagnostics.covariance.ctot.value[:, None], 1.0,
    )
    np.testing.assert_allclose(result.psfs, expected, atol=1e-14)


def test_precomputed_batch_preserves_single_star_family_and_field_order(
    synthetic, monkeypatch,
):
    from hybrid_ao_psf.ao_core.precomputed import _FittedLoLookup

    baseline, record = synthetic
    response = baseline.inputs.sensing.response
    arrays = dict(response._arrays)
    shape = (*arrays["gain"].shape, 2)
    arrays["gain"] = np.broadcast_to([0.75, 0.95], shape)
    arrays["log_variance_mas2"] = np.broadcast_to(np.log([0.5, 2.0]), shape)
    fitted = type(response)._from_arrays(
        arrays, response.controller, response.photometry, response.field_radius,
        response.magnitude_intervals.value,
    )
    model = replace(
        baseline,
        inputs=replace(baseline.inputs, sensing=replace(baseline.inputs.sensing, response=fitted)),
    )
    observations = (
        *(request(record, [index]) for index in range(9)),
        request(record, [0, 8]),
        replace(request(record, [0]), science_positions=record.positions[[1, 0]]),
    )
    options = {"lo_model": model, "requested_outputs": ("psfs_ho", "error_breakdown")}
    science = Science(np.float64)
    expected = tuple(simulate(case, science, **options) for case in observations)
    initial = _FittedLoLookup.lookup_lo_inputs
    filtered = _FittedLoLookup.lookup_filtered_lo_covariances
    unfiltered = _FittedLoLookup.lookup_unfiltered_lo_covariances
    families = []
    filtered_calls = []
    unfiltered_calls = []

    def look_up(self, *, family, ngs_positions, ngs_magnitudes):
        families.append((family, len(ngs_positions)))
        return initial(self, family=family, ngs_positions=ngs_positions, ngs_magnitudes=ngs_magnitudes)

    def covariances(self, **kwargs):
        filtered_calls.append((len(kwargs["ngs_positions"]), len(kwargs["science_positions"])))
        return filtered(self, **kwargs)

    def tilt_covariances(self, *, left_positions, right_positions):
        unfiltered_calls.append((left_positions, right_positions))
        return unfiltered(self, left_positions=left_positions, right_positions=right_positions)

    monkeypatch.setattr(_FittedLoLookup, "lookup_lo_inputs", look_up)
    monkeypatch.setattr(_FittedLoLookup, "lookup_filtered_lo_covariances", covariances)
    monkeypatch.setattr(_FittedLoLookup, "lookup_unfiltered_lo_covariances", tilt_covariances)
    actual = simulate_batch(observations, science, **options)
    assert families == [("single", 9), ("multi", 2)]
    assert filtered_calls == [(9, 20), (2, 2)]
    full_field = record.positions[[4, 5, 1, 0]]
    assert sum(
        np.array_equal(left, full_field) and np.array_equal(right, full_field)
        for left, right in unfiltered_calls
    ) == 1
    for batched, single in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(batched.positions, single.positions)
        np.testing.assert_allclose(batched.psfs, single.psfs, rtol=1e-13, atol=1e-16)
        np.testing.assert_allclose(batched.jitter, single.jitter, rtol=1e-13)
        np.testing.assert_array_equal(batched.psfs_ho, single.psfs_ho)
        np.testing.assert_allclose(
            batched.error_breakdown.wfs_noise, single.error_breakdown.wfs_noise
        )


def test_e2e_validation_reports_covariance_and_psd_without_debug(synthetic, tmp_path):
    model, record = synthetic
    path = tmp_path / "validation.h5"
    save_simulation(
        path, request(record, [0]),
        Science(np.float64), lo_model=model,
        diagnostics="validation",
    )
    with h5py.File(path) as root:
        assert set(root["diagnostics"]) == {"covariance"}
    result = load_result(path)
    diagnostics = result.diagnostics
    assert diagnostics.covariance.ctot.shape == (len(result.positions), 2, 2)
    assert diagnostics.covariance.psd_clipped is None
    assert diagnostics.mastsel is None
    assert diagnostics.e2e_calibrated is None
    assert diagnostics.psfs_ho is None


def test_model_selection_is_explicit(synthetic):
    model, record = synthetic
    source = Science(np.float64)
    req = request(record, [0])
    mastsel = MastselPsfModel(mastsel_ini="[telescope]", ngs_metrics=model.inputs.ngs_metrics)

    with pytest.raises(TypeError, match="lo_model"):
        simulate(req, source)
    with pytest.raises(TypeError, match="lo_model"):
        simulate(req, source, lo_model=LowOrderModel.PRECOMPUTED)
    with pytest.raises(ValueError, match="requires ngs_magnitude"):
        simulate(
            replace(req, ngs_magnitude=None, ngs_flux=[1] * u.photon / u.s),
            source,
            lo_model=model,
        )
    with pytest.raises(ValueError, match="require ngs_magnitude_zeropoint"):
        simulate(req, source, lo_model=mastsel)


@pytest.mark.parametrize(
    "corrupt", ["weights", "mixture", "gain", "missing", "precision"]
)
def test_result_rejects_corrupted_calibrated_state(synthetic, tmp_path, corrupt):
    model, record = synthetic
    path = tmp_path / "result.h5"
    save_simulation(
        path,
        request(record, [0]),
        Science(np.float64),
        lo_model=model,
        diagnostics="debug",
    )
    with h5py.File(path, "r+") as root:
        state = root["diagnostics/e2e_calibrated"]
        if corrupt == "weights":
            state["displacement_distribution/weights"][...] = [0.4]
        if corrupt == "mixture":
            state["displacement_distribution/covariances"][...] *= 2
        if corrupt == "gain":
            state["sensing_gains"][...] = [-1]
        if corrupt == "missing":
            del state["reconstructor"]
        if corrupt == "precision":
            root["simulation/precision"][()] = "float32"
    with pytest.raises((ValueError, TypeError)):
        load_result(path)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize(
    "corrupt,error",
    [
        ("feedback_matrix", "feedback_matrix must equal"),
        ("interpolation_feedback_matrix", "effective feedback"),
        ("interpolation_feedback_projectors", "scalar decomposition"),
        ("interpolation_feedback_eigenvalues", "scalar decomposition"),
        (
            "reconstructor_noise_covariance_negative",
            "reconstructor_noise_covariance must be symmetric positive semidefinite",
        ),
        (
            "atmospheric_command_covariance_negative",
            "atmospheric_command_covariance must be symmetric positive semidefinite",
        ),
        (
            "ho_command_covariance_negative",
            "ho_command_covariance must be symmetric positive semidefinite",
        ),
        ("science_atmospheric_command_covariance", "atmospheric residual covariance disagrees"),
        ("science_ho_command_covariance", "HO covariance contribution disagrees"),
        (
            "reconstructor_noise_covariance_asymmetric",
            "reconstructor_noise_covariance must be symmetric positive semidefinite",
        ),
    ],
)
def test_result_rejects_inconsistent_scientific_diagnostics(
    synthetic, tmp_path, dtype, corrupt, error
):
    model, record = synthetic
    path = tmp_path / "diagnostics.h5"
    save_simulation(
        path,
        request(record, [0, 8]),
        Science(dtype),
        lo_model=model.prepare(dtype=dtype),
        diagnostics="debug",
    )
    with h5py.File(path, "r+") as root:
        state = root["diagnostics/e2e_calibrated"]
        if corrupt in ("feedback_matrix", "interpolation_feedback_projectors"):
            state[corrupt][...] = 0
        elif corrupt in ("interpolation_feedback_matrix", "interpolation_feedback_eigenvalues"):
            state[corrupt][...] *= 2
        elif corrupt == "reconstructor_noise_covariance_negative":
            state["reconstructor_noise_covariance"][...] = -0.1 * np.eye(4)
        elif corrupt == "reconstructor_noise_covariance_asymmetric":
            state["reconstructor_noise_covariance"][0, 1] += 0.1
        elif corrupt.endswith("_negative"):
            state[corrupt.removesuffix("_negative")][...] = -100 * np.eye(2)
        elif corrupt.startswith("science_"):
            state[corrupt][0, 0, 0] += 0.1
    with pytest.raises(ValueError, match=error):
        load_result(path)


def test_result_rejects_saved_calibrated_clipping(synthetic, tmp_path):
    path = tmp_path / "result.h5"
    model, record = synthetic
    save_simulation(
        path,
        request(record, [0]),
        Science(np.float64),
        lo_model=model,
        diagnostics="debug",
    )
    with h5py.File(path, "r+") as root:
        root["diagnostics/covariance"].create_dataset("psd_clipped", data=[True, True])
        specs = root["simulation/diagnostic_fields/covariance"].create_group("psd_clipped")
        specs.create_dataset("dtype", data="bool")
        specs.create_dataset("shape", data=["num_sci"], dtype=h5py.string_dtype())

    with pytest.raises(ValueError, match="do not apply covariance clipping"):
        load_result(path)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_result_rejects_nonprojectors_at_repeated_strengths(synthetic, tmp_path, dtype):
    model, record = synthetic
    path = tmp_path / "nonprojectors.h5"
    result = save_simulation(
        path,
        request(record, [0]),
        Science(dtype),
        lo_model=model.prepare(dtype=dtype),
        diagnostics="debug",
    )
    eigenvalues = result.diagnostics.e2e_calibrated.diagnostics.control.scalar_feedback.strengths
    np.testing.assert_array_equal(eigenvalues, np.repeat(eigenvalues[0], 2))
    with h5py.File(path, "r+") as root:
        root["diagnostics/e2e_calibrated/interpolation_feedback_projectors"][...] = [2 * np.eye(2), -np.eye(2)]
    with pytest.raises(ValueError, match="idempotent projectors"):
        load_result(path)


@pytest.fixture
def configured(synthetic, tmp_path):
    model, record = synthetic
    for name, save in (
        ("covariance", save_covariance_calibration),
        ("coma", save_coma_calibration),
        ("sensing", save_sensing_calibration),
        ("reconstructor", save_reconstructor_calibration),
    ):
        save(getattr(model.inputs, name), tmp_path / "models" / f"{name}.json")
    save_psf_metric_interpolator(model.inputs.ngs_metrics, tmp_path / "metrics.h5")
    provider = Science(np.float64)
    image = provider.image
    xy = record.positions.value
    save_psf_interpolator(
        build_psf_interpolator(
            PsfSamples(
                x=xy[:, 0] * u.arcsec,
                y=xy[:, 1] * u.arcsec,
                psfs=np.repeat(image[None], len(xy), axis=0),
                wavelength=1.65 * u.um,
                pixel_scale=1 * u.mas,
                tel_diameter=8 * u.m,
                tel_pupil=np.ones((4, 4)) * u.one,
                zenith_angle=20 * u.deg,
            ),
            dtype=np.float64,
        ),
        tmp_path / "science.h5",
    )
    ini = tmp_path / "prediction.ini"
    ini.write_text(
        "[settings]\nPrecision = float64\n"
        "[inputs]\n"
        "CovarianceModelPath = models/covariance.json\n"
        "ComaModelPath = models/coma.json\n"
        "SensingModelPath = models/sensing.json\n"
        "ReconstructorModelPath = models/reconstructor.json\n"
        "SciencePSFPath = science.h5\nNGSMetricsPath = metrics.h5\n"
        "[native]\nsource = unavailable\n"
        "[telescope]\nZenithAngle = 20\n"
        "[sources_science]\nWavelength = [1.65e-6]\nZenith = [0,1]\nAzimuth = [0,90]\n"
        "[sources_LO]\nZenith = [1.4142135623730951,1.4142135623730951]\nAzimuth = [225,45]\n"
        "Magnitude = [9,9]\n[hybrid]\n"
    )
    return ini


def test_ao_core_uses_science_full_flux_from_artifact(configured):
    config = load_configuration(configured, lo_model="precomputed")
    baseline = simulate_configuration(config, requested_outputs=("psfs_ho",))
    science_path = config.science_psf_file
    science = load_psf_interpolator(science_path)
    save_psf_interpolator(
        replace(science, full_flux=4.0), science_path, overwrite=True
    )

    result = simulate_configuration(config, requested_outputs=("psfs_ho",))
    assert result.full_flux == 4.0
    np.testing.assert_array_equal(result.psfs, baseline.psfs)
    np.testing.assert_array_equal(result.psfs_ho, baseline.psfs_ho)
    np.testing.assert_array_equal(result.jitter, baseline.jitter)


def test_e2e_prediction_uses_shared_science_library(configured):
    original = load_configuration(configured, lo_model="precomputed")
    settings, paths_and_observation = configured.read_text().split("[inputs]\n")
    _, observation = paths_and_observation.split("[native]\n")
    observation = "[native]\n" + observation
    shared_paths = (
        "ScienceHOPSFPath = science.h5\n"
        "NGSMetricsPath = metrics.h5\n"
        "PrecomputedModelPath = models\n"
    )
    observation = observation.replace("[sources_LO]\n", "[sources_LO]\nMagnitudeZeropoint = 1e10\n")
    configured.write_text(settings + observation.replace(
        "[hybrid]\n",
        "[hybrid]\n" + shared_paths + "NGSHOPSFPath = ngs.h5\nLOActuationGain = 1.2\n",
    ))

    batch = load_model_configuration(configured, lo_model="precomputed")
    standalone = load_configuration(configured, lo_model="precomputed")
    assert batch.science_psf_file == standalone.science_psf_file == original.science_psf_file
    assert batch.calibrated_inputs.science_psf == batch.science_psf_file
    assert standalone.calibrated_inputs == batch.calibrated_inputs == original.calibrated_inputs
    actual = simulate_configuration(standalone)
    expected = simulate_configuration(original)
    np.testing.assert_array_equal(actual.psfs, expected.psfs)
    np.testing.assert_array_equal(actual.jitter, expected.jitter)


def test_e2e_prediction_rejects_mixed_path_sections(configured):
    with configured.open("a") as stream:
        stream.write("ScienceHOPSFPath = different.h5\n")
    with pytest.raises(ValueError, match="one section for E2E prediction paths"):
        load_model_configuration(configured, lo_model="precomputed")


def test_precomputed_single_gaussian_debug_roundtrip(configured, tmp_path):
    """Use a calibrated product's covariance with an explicit Single Gaussian."""
    with configured.open("a") as stream:
        stream.write("NoiseModel = gaussian\n")
    config = load_configuration(configured, lo_model="precomputed")
    fields = config.diagnostic_fields("debug")
    assert fields["e2e_calibrated/displacement_distribution/weights"]["shape"] == (1,)
    result = simulate_configuration(config, diagnostics="debug")
    restored = load_result(save_result(tmp_path / "single.h5", result))
    saved = restored.diagnostics.e2e_calibrated
    np.testing.assert_array_equal(saved.displacement_distribution.weights, [1.0])
    np.testing.assert_array_equal(saved.diagnostics.noise_covariance_scales, [1.0])
    np.testing.assert_array_equal(restored.psfs, result.psfs)


def test_precomputed_fourier_loads_selected_packed_tables(configured, tmp_path, monkeypatch):
    science_path = tmp_path / "science.h5"
    science = load_psf_interpolator(science_path)
    save_psf_interpolator(
        replace(science, path=None, psf_shape=(11, 11), psf_grid=science.psf_grid[..., 1:-1]),
        science_path, overwrite=True,
    )
    gaussian = replace(load_configuration(configured, lo_model="precomputed"), noise_model="gaussian")
    gaussian_checksum = gaussian.prediction_inputs_checksum()
    original_ini = configured.read_text()
    with configured.open("a") as stream:
        stream.write("NoiseModel = fourier\n")
    config = load_configuration(configured, lo_model="precomputed")
    path = config.calibrated_inputs.fourier_tables
    output = tmp_path / "fourier-result.h5"
    with pytest.raises(ValueError, match="Saved Fourier results"):
        run_configuration(configured, lo_model="precomputed", output=output, diagnostics="debug")
    with pytest.raises(FileNotFoundError, match="fourier.h5"):
        load_model(config)

    errors = np.random.default_rng(9).normal(size=(4096, 2))
    coefficients = [
        CentroidErrorFourierTable.from_samples(
            scale * errors * u.mas, fft_side=1024, frequency_band=4.5 / u.mas,
            frequency_spacing=0.05 / u.mas,
        ).coefficients
        for scale in (0.8, 1.2)
    ]
    centre = len(coefficients[0]) // 2
    narrow, wide = (table[centre:] for table in coefficients)
    grid_shape = (2, 1, 2, 2, 2)
    packed = np.empty((*grid_shape, *narrow.shape), dtype=np.complex64)
    for number, index in enumerate(np.ndindex(grid_shape)):
        fraction = number / (np.prod(grid_shape) - 1)
        packed[index] = (1 - fraction) * narrow + fraction * wide
    axes = ([20], [-2, 2], [-2, 2], [8, 10])
    save_fourier_tables(
        path, axes, 0.05, 4.5,
        ((index, packed[index]) for index in np.ndindex(grid_shape)),
    )

    configured.write_text(original_ini)
    default = load_configuration(configured, lo_model="precomputed")
    assert default.noise_model == "fourier"
    assert default.prediction_inputs_checksum() == config.prediction_inputs_checksum()
    with pytest.raises(ValueError, match="Saved Fourier results"):
        default.diagnostic_fields("debug")
    result = simulate_configuration(default, diagnostics="debug")
    distribution = result.diagnostics.e2e_calibrated.displacement_distribution
    assert isinstance(distribution, FourierCentroidErrorDistribution)
    assert len(distribution.tables) == 2
    # The stars are at (-1, -1) and (1, 1) arcsec and both have magnitude 9.
    for table, weights in zip(distribution.tables, ([0.75, 0.25], [0.25, 0.75]), strict=True):
        expected = np.einsum("i,j,k,ijkab->ab", weights, weights, [0.5, 0.5], packed[1, 0])
        np.testing.assert_allclose(table.coefficients[centre:], expected, rtol=0, atol=1e-10)
    configured.write_text(original_ini + "NoiseModel = gaussian\n")
    override = load_configuration(configured, lo_model="precomputed")
    assert override.noise_model == "gaussian"
    baseline = simulate_configuration(override, diagnostics="validation")
    configured.write_text(original_ini)
    np.testing.assert_array_equal(result.diagnostics.covariance.ctot, baseline.diagnostics.covariance.ctot)
    assert not np.array_equal(result.psfs, baseline.psfs)
    saved = run_configuration(configured, lo_model="precomputed", output=output, diagnostics="validation")
    np.testing.assert_array_equal(load_result(output).psfs, saved.psfs)
    np.testing.assert_array_equal(saved.psfs, result.psfs)

    working = DiskCachePath(path=tmp_path / "working", retention="lru", max_disk_bytes=1_000_000)
    cache = DiskCache(paths=(working,))
    ordinary = simulate(default.request, lo_model=load_model(default, cache=cache))
    np.testing.assert_array_equal(ordinary.psfs, result.psfs)
    assert cache.size_bytes == cache.disk_size_bytes == 0

    warmup = DiskCachePath(path=tmp_path / "warmup", retention="warmup", max_disk_bytes=1_000_000)
    seed = DiskCache(paths=(warmup,), max_bytes=0)
    simulate(default.request, lo_model=load_model(default, cache=seed))
    assert len(list(warmup.path.rglob("*.prepared"))) == 1

    _, first, *_ = default.request.science_positions
    subset = replace(default.request, science_positions=first[None])
    readonly = replace(warmup, retention="readonly", max_disk_bytes=None)
    reader = DiskCache(paths=(readonly, working))
    model = load_model(default, cache=reader)
    provider = model.inputs.bind(default.request.zenith_angle)
    digest = sha256(path.read_bytes()).hexdigest()
    assert provider.cache_identity == f"{_revisions.PRECOMPUTED_LO_LOOKUP_REVISION}:{digest}"

    def unexpected(*args, **kwargs):
        pytest.fail("a warmed prediction rebuilt the Fourier noise OTF")

    with monkeypatch.context() as patches:
        patches.setattr(FourierCentroidErrorDistribution, "noise_otf", unexpected)
        loaded = simulate(subset, lo_model=model)
        assert reader.size_bytes > 0
        patches.setattr(reader, "_load", unexpected)
        repeated = simulate(subset, lo_model=model)
    np.testing.assert_array_equal(loaded.psfs, result.psfs[1:2])

    same_metrics = load_psf_metric_interpolator(default.ngs_metric_file)
    same_fit = load_model(default, cache=reader, ngs_metrics=same_metrics)
    with monkeypatch.context() as patches:
        patches.setattr(FourierCentroidErrorDistribution, "noise_otf", unexpected)
        np.testing.assert_array_equal(simulate(subset, lo_model=same_fit).psfs, loaded.psfs)

    metric_calls = []
    blur_calls = []
    noise_otf = FourierCentroidErrorDistribution.noise_otf

    class AlternateMetrics:
        def evaluate(self, **coordinates):
            metric_calls.append(coordinates)
            return model.inputs.ngs_metrics.evaluate(**coordinates)

    def record_noise_otf(*args, **kwargs):
        blur_calls.append(True)
        return noise_otf(*args, **kwargs)

    override = load_model(default, cache=reader, ngs_metrics=AlternateMetrics())
    with monkeypatch.context() as patches:
        patches.setattr(FourierCentroidErrorDistribution, "noise_otf", record_noise_otf)
        changed = simulate(subset, lo_model=override)
        np.testing.assert_array_equal(simulate(subset, lo_model=model).psfs, loaded.psfs)
    assert len(metric_calls) == len(blur_calls) == 1
    np.testing.assert_array_equal(changed.psfs, loaded.psfs)
    np.testing.assert_array_equal(repeated.psfs, loaded.psfs)
    assert reader.disk_size_bytes == 0

    original_noise_otf = FourierCentroidErrorDistribution.noise_otf
    rebuilds = []

    def record_rebuild(distribution, **kwargs):
        rebuilds.append(distribution)
        return original_noise_otf(distribution, **kwargs)

    with monkeypatch.context() as patches:
        patches.setattr(FourierCentroidErrorDistribution, "noise_otf", record_rebuild)
        patches.setattr(
            _revisions, "PRECOMPUTED_LO_LOOKUP_REVISION",
            _revisions.PRECOMPUTED_LO_LOOKUP_REVISION + 1,
        )
        revised_model = load_model(default, cache=reader)
        revised = simulate(subset, lo_model=revised_model)
    assert len(rebuilds) == 1
    np.testing.assert_array_equal(revised.psfs, loaded.psfs)
    rebuilds.clear()

    artifacts = config.calibrated_inputs
    checksum = config.prediction_inputs_checksum()
    with monkeypatch.context() as patches:
        patches.setattr(FourierCentroidErrorDistribution, "noise_otf", record_rebuild)
        for expected, artifact in enumerate((
            artifacts.sensing_model,
            artifacts.covariance_model,
            artifacts.coma_model,
            artifacts.reconstructor_model,
            artifacts.ngs_metrics,
            artifacts.fourier_tables,
        ), start=1):
            original = artifact.read_bytes()
            try:
                if artifact.suffix == ".h5":
                    with h5py.File(artifact, "r+") as bank:
                        bank.attrs["tag"] = "changed"
                else:
                    artifact.write_bytes(original + b"\n")
                assert artifact.read_bytes() != original
                changed_model = load_model(default, cache=reader)
                changed = simulate(subset, lo_model=changed_model)
                assert len(rebuilds) == expected, artifact.name
                np.testing.assert_array_equal(changed.psfs, loaded.psfs)
            finally:
                if artifact != artifacts.fourier_tables:
                    artifact.write_bytes(original)

    changed_provider = changed_model.inputs.bind(default.request.zenith_angle)
    assert changed_provider.cache_identity != provider.cache_identity
    assert config.prediction_inputs_checksum() != checksum
    assert gaussian.prediction_inputs_checksum() == gaussian_checksum
    with pytest.raises(TypeError, match="Saved Fourier results"):
        save_result(tmp_path / "fourier-debug.h5", result)

    with pytest.raises(ValueError, match="loading must be"):
        load_model(default, loading="invalid")
    ondemand = load_model(default, loading="ondemand")
    eager = load_model(default, loading="eager")
    path.unlink()
    with pytest.raises(FileNotFoundError, match="fourier.h5"):
        simulate(default.request, lo_model=ondemand)
    loaded = simulate(default.request, lo_model=eager, diagnostics="debug")
    np.testing.assert_array_equal(loaded.psfs, result.psfs)
    loaded_distribution = loaded.diagnostics.e2e_calibrated.displacement_distribution
    for actual, expected in zip(loaded_distribution.tables, distribution.tables, strict=True):
        np.testing.assert_array_equal(actual.coefficients, expected.coefficients)



def test_simulate_passes_backend_and_precision_to_ao_core(configured, monkeypatch):
    config = load_configuration(configured, lo_model="precomputed", dtype=np.float64)
    # This fixture supplies both science HO images and precomputed LO inputs.
    monkeypatch.setattr("ao_core.models.ho._model.require_mps", lambda: None)
    calls = []
    predict = FullPsfModel.predict

    def record_prediction(model, *args, **kwargs):
        calls.append((model.backend, model.precision, model.cache))
        return predict(model, *args, **kwargs)

    monkeypatch.setattr(FullPsfModel, "predict", record_prediction)
    cache = RamCache()
    cpu = simulate(config.request, lo_model=load_model(config, cache=cache))
    mps = simulate(config.request, lo_model=load_model(config, backend="mps"))

    lower_precision = simulate(
        config.request, lo_model=load_model(config, precision="float32")
    )

    assert calls == [("cpu", "float64", cache), ("mps", "float32", None), ("cpu", "float32", None)]
    assert cpu.psfs.dtype == np.float64
    assert mps.psfs.dtype == np.float32
    np.testing.assert_array_equal(lower_precision.psfs, mps.psfs)
    with pytest.raises(ValueError, match="requires precision='float32'"):
        load_model(config, backend="mps", precision="float64")


def test_precomputed_uncertainty_reuses_the_fitted_solve(configured, monkeypatch):
    from types import SimpleNamespace

    from ao_core.models import (
        FullPsfUncertainty,
        _full_psf_batch,
        _joint_sampling,
    )
    from ao_core.models.config import LoopConfig, Pupil
    from ao_core.models.lo import LoBlurModel, _analytical

    config = load_configuration(configured, lo_model="precomputed")
    loop = LoopConfig(frame_rate=500 * u.Hz, gain=0.3 * u.one, delay_frames=2)
    config = replace(
        config,
        base_config=config.base_config + "\n[sensor_HO]\nTipTiltRemoval = pupil_fit\n",
        telescope=replace(config.telescope, diameter=8 * u.m),
        atmosphere=AtmosphereConfig(
            reference_wavelength=500 * u.nm,
            fried_parameter=0.18 * u.m,
            outer_scale=25 * u.m,
            layer_weights=[1] * u.one,
            layer_heights=[0] * u.m,
            wind_speeds=[8] * u.m / u.s,
            wind_directions=[0] * u.deg,
        ),
        pupil=Pupil(amplitude=np.ones((8, 8)), pitch=1 * u.m),
        high_order_loop=loop,
        low_order_loop=loop,
    )
    model = load_model(config)
    solved = []
    prepared = []
    measured = []
    responses = []
    solve_control = LoBlurModel.solve_control
    temporal_coma = object()
    expected = FullPsfUncertainty(metrics={})

    def record_solve(**inputs):
        control = solve_control(**inputs)
        solved.append(control)
        return control

    def prepare_coma(physical, controller, atmosphere, pupil):
        assert physical.pupil is config.pupil
        assert controller is solved[-1].controller
        prepared.append(controller)
        return temporal_coma

    def prepare_response(lo, kx, ky):
        response = SimpleNamespace(state=lo)
        responses.append(response)
        return response

    def measure(_config, durations, psfs, *, lo_response, **options):
        assert lo_response is responses[0]
        lo = lo_response.state
        row = len(measured)
        np.testing.assert_array_equal(psfs, mean.psfs[row : row + 1])
        measured.append(row)
        np.testing.assert_array_equal(durations, [0.002, 0.004] * u.s)
        assert lo.control is solved[0]
        assert lo.coma is temporal_coma
        assert lo.coma_responses.shape == (len(config.request.ngs_positions), 1)
        return expected

    monkeypatch.setattr(LoBlurModel, "solve_control", staticmethod(record_solve))
    monkeypatch.setattr(_analytical, "_residual_coma_model", prepare_coma)
    monkeypatch.setattr(
        _full_psf_batch,
        "PupilSampling",
        lambda *args, **kwargs: SimpleNamespace(
            atmospheric_lags=None,
            field=lambda position: None,
            correction=SimpleNamespace(fx=None, fy=None),
        ),
    )
    monkeypatch.setattr(_full_psf_batch, "_LoResponse", prepare_response)
    monkeypatch.setattr(_joint_sampling, "full_uncertainty", measure)

    mean = simulate(config.request, lo_model=model)
    assert mean.uncertainty is None
    assert not prepared
    solved.clear()
    prediction = simulate(config.request, lo_model=model, exposures=[0.002, 0.004] * u.s)
    assert prediction.uncertainty.metrics == expected.metrics
    assert measured == list(range(len(config.request.science_positions)))
    assert len(solved) == len(prepared) == len(responses) == 1

    mismatched = replace(config, telescope=replace(config.telescope, diameter=7 * u.m))
    with pytest.raises(ValueError, match="Science PSF telescope diameter"):
        simulate(
            config.request,
            lo_model=load_model(mismatched),
            exposures=[0.002, 0.004] * u.s,
        )


    wrong_loop = replace(loop, frame_rate=500.004 * u.Hz)
    mismatched = replace(config, high_order_loop=wrong_loop, low_order_loop=wrong_loop)
    with pytest.raises(ValueError, match="fitted LO controller frame rate"):
        simulate(
            config.request,
            lo_model=load_model(mismatched),
            exposures=np.array([1, 2]) * wrong_loop.frame_interval,
        )


def test_precomputed_defaults_to_single_gaussian_without_fourier(configured):
    config = load_configuration(configured, lo_model="precomputed")
    assert config.noise_model == "gaussian"
    result = simulate_configuration(
        config, diagnostics="debug", requested_outputs=("psfs_ho",)
    )
    np.testing.assert_array_equal(result.psfs_ho, result.diagnostics.psfs_ho)
    np.testing.assert_array_equal(
        result.diagnostics.e2e_calibrated.displacement_distribution.weights,
        [1.0],
    )


def test_precomputed_rejects_dual_gaussian_selector(configured):
    config = load_configuration(configured, lo_model="precomputed")
    with pytest.raises(ValueError, match="must be gaussian or fourier"):
        replace(config, noise_model="dual-gaussian")
    with pytest.raises(ValueError, match="must be gaussian or fourier"):
        replace(load_model(config).inputs, noise_model="dual-gaussian")
    with configured.open("a") as stream:
        stream.write("NoiseModel = dual-gaussian\n")
    with pytest.raises(ValueError, match="must be gaussian or fourier"):
        load_configuration(configured, lo_model="precomputed")


def test_e2e_configuration_rejects_divergent_metric_paths(configured):
    config = load_model_configuration(configured, lo_model="precomputed")
    with pytest.raises(ValueError, match=r"must match calibrated_inputs\.ngs_metrics"):
        replace(config, ngs_metric_file=config.ngs_metric_file.with_name("other.h5"))


def test_prediction_inputs_checksum_checks_calibrated_manifest_and_arrays(configured):
    config = load_model_configuration(configured, lo_model="precomputed")
    baseline = config.prediction_inputs_checksum()
    manifest = config.calibrated_inputs.covariance_model
    with manifest.open("ab") as stream:
        stream.write(b"\n")
    assert config.prediction_inputs_checksum() != baseline

    array_file = next(manifest.parent.glob("*.npz"))
    with array_file.open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="Calibration file content changed"):
        config.prediction_inputs_checksum()


def test_calibration_rejects_array_replacement_during_load(configured, monkeypatch):
    config = load_model_configuration(configured, lo_model="precomputed")
    manifest = config.calibrated_inputs.covariance_model
    array_file = manifest.parent / json.loads(manifest.read_text())["array_file"]
    original_load = np.load

    def replace_array(stream, **kwargs):
        loaded = original_load(stream, **kwargs)
        if stream.name == str(array_file):
            replacement = array_file.with_suffix(".new")
            replacement.write_bytes(array_file.read_bytes() + b"changed")
            replacement.replace(array_file)
        return loaded

    monkeypatch.setattr(np, "load", replace_array)
    with pytest.raises(ValueError, match="Calibration file content changed"):
        load_model(config)


def test_saved_configuration_builds_calibrated_model_after_original_ini_is_removed(configured):
    from ao_core.io.ini import read_ini_source

    standalone = load_configuration(configured, lo_model="precomputed")
    expected = simulate_configuration(standalone)
    source = read_ini_source(configured)
    configured.unlink()
    batch = load_model_configuration(source, lo_model="precomputed")
    assert batch.request is None
    actual = simulate(standalone.request, lo_model=load_model(batch))
    np.testing.assert_array_equal(actual.psfs, expected.psfs)
    np.testing.assert_array_equal(actual.jitter, expected.jitter)


@pytest.mark.parametrize("entrypoint", ("hybrid", "lo-only"))
def test_calibrated_model_checks_nominal_atmosphere(configured, entrypoint):
    manifest = configured.parent / "models/covariance.json"
    header = json.loads(manifest.read_text())
    header["atmosphere"] = {
        "reference_wavelength": 500e-9,
        "fried_parameter": 0.186,
        "outer_scale": 30,
        "layer_heights": [0, 500],
        "layer_weights": [0.6, 0.4],
        "wind_directions": [0, 90],
        "wind_speeds": [5, 10],
    }
    manifest.write_text(json.dumps(header))
    def load(path):
        if entrypoint == "lo-only":
            return _load_lo_only(path)
        return load_model(load_model_configuration(path, lo_model="precomputed"))

    assert load(configured).nominal_atmosphere.fried_parameter == 0.186 * u.m
    text = configured.read_text()
    equivalent_r0 = 0.186 * (700 / 500) ** 1.2
    configured.write_text(
        text + f"\n[atmosphere]\nWavelength = 700e-9\nr0_Value = {equivalent_r0}\n"
        "WindDirection = [360, -270]\n"
    )
    assert load(configured).nominal_atmosphere.reference_wavelength == 500e-9 * u.m
    configured.write_text(text + "\n[atmosphere]\nWavelength = 500e-9\nr0_Value = 0.1\n")
    with pytest.raises(ValueError, match="fried_parameter.*calibration expects"):
        load(configured)
    configured.write_text(text + "\n[atmosphere]\nWindDirection = [0, 120]\n")
    with pytest.raises(ValueError, match="wind_directions.*calibration expects"):
        load(configured)


def test_standalone_and_cli_are_native_free_and_analysis_is_self_contained(
    configured, tmp_path
):
    config = load_configuration(configured, lo_model="precomputed")
    assert config.dtype == np.float64 and config.mastsel_ini is None
    np.testing.assert_allclose(
        config.request.science_positions.to_value(u.arcsec), [[0, 0], [0, 1]], atol=1e-14
    )
    np.testing.assert_allclose(
        config.request.ngs_positions.to_value(u.arcsec), [[-1, -1], [1, 1]], atol=1e-14
    )
    assert load_configuration(configured, lo_model="precomputed", dtype=np.float32).dtype == np.float32
    memory_result = simulate_configuration(config, diagnostics="validation")
    result_path = tmp_path / "standalone.h5"
    assert not result_path.exists()
    direct = run_configuration(configured, lo_model="precomputed", output=result_path)
    np.testing.assert_array_equal(memory_result.psfs, direct.psfs)
    assert memory_result.diagnostics is not None
    assert memory_result.diagnostics.psfs_ho is None
    saved = load_result(result_path)
    np.testing.assert_array_equal(direct.jitter, saved.jitter)
    expected_files = {
        "science_ho_psf_interpolator_path": str(tmp_path / "science.h5"),
        "ngs_ho_metric_interpolator_path": str(tmp_path / "metrics.h5"),
        **{
            f"{family}_model_path": str(tmp_path / "models" / f"{family}.json")
            for family in ("covariance", "coma", "sensing", "reconstructor")
        },
    }
    with h5py.File(result_path) as output:
        assert output["simulation/name"].asstr()[()] == "precomputed"
        assert output["simulation/base_config"].asstr()[()] == configured.read_text()
        assert output["simulation/diagnostics_level"].asstr()[()] == "none"
        assert "diagnostics" not in output
        assert {
            key: output["simulation"][key].asstr()[()] for key in expected_files
        } == expected_files
        assert output["options/zenith_angle"][()] == 20.0
        np.testing.assert_allclose(output["options/ngs_r"], [np.sqrt(2), np.sqrt(2)])
        np.testing.assert_allclose(output["options/ngs_theta"], [225.0, 45.0], rtol=0, atol=1e-12)
        np.testing.assert_array_equal(output["options/ngs_magnitude"], [9.0, 9.0])
        assert "ngs_flux" not in output["options"]
    code = """
import builtins,sys
original=builtins.__import__
def guarded(name, globals=None, locals=None, fromlist=(), level=0):
    if level == 0 and name.partition(".")[0] in {"mastsel", "girmos_oomao", "ao_tools", "oomao"}:
        raise AssertionError(name)
    return original(name, globals, locals, fromlist, level)
builtins.__import__=guarded
from hybrid_ao_psf.cli import main
main([sys.argv[1], '--lo-model', 'precomputed','--output',sys.argv[2],'--diagnostics','debug'])
"""
    run_directory = tmp_path / "run"
    run_directory.mkdir()
    cli_result_path = run_directory / "cli.h5"
    subprocess.run(
        [sys.executable, "-c", code, str(configured), cli_result_path.name],
        cwd=run_directory,
        check=True,
        capture_output=True,
        text=True,
    )
    loaded = load_result(cli_result_path)
    assert loaded.diagnostics.psfs_ho is not None
    with h5py.File(cli_result_path) as output:
        assert output["simulation/diagnostics_level"].asstr()[()] == "debug"
    np.testing.assert_array_equal(direct.psfs, loaded.psfs)
    for path in (tmp_path / "models").glob("*.json"):
        path.unlink()
    (tmp_path / "science.h5").unlink()
    (tmp_path / "metrics.h5").unlink()
    np.testing.assert_array_equal(
        load_result(cli_result_path).psfs,
        loaded.psfs,
    )


def test_cli_requires_explicit_output(configured, capsys):
    from hybrid_ao_psf.cli import main

    with pytest.raises(SystemExit) as raised:
        main([str(configured), "--lo-model", "precomputed"])
    assert raised.value.code == 2
    assert "--output" in capsys.readouterr().err


@pytest.mark.parametrize("cache_flag", ["--disk-cache-bytes", "--disk-cache-path"])
def test_cli_requires_both_disk_cache_flags(cache_flag, tmp_path, monkeypatch, capsys):
    from hybrid_ao_psf.cli import main

    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as raised:
        main(["simulation.ini", "--output", "result.h5", cache_flag, "1000"])
    assert raised.value.code == 2
    assert "--disk-cache-path and --disk-cache-bytes must be supplied together" in capsys.readouterr().err


def test_cli_uses_only_nearest_cache_defaults(tmp_path, monkeypatch):
    from hybrid_ao_psf import cli

    parent = tmp_path / ".hybrid-ao-psf.toml"
    parent.write_text('[cache]\ndisk_path = "cache"\ndisk_bytes = 2000\n')
    run_directory = tmp_path / "run"
    run_directory.mkdir()
    (run_directory / parent.name).write_text("[cache]\nram_bytes = 1000\n")
    monkeypatch.chdir(run_directory)
    caches = []
    monkeypatch.setattr(cli, "run_configuration", lambda *args, cache, **kwargs: caches.append(cache))

    arguments = ["simulation.ini", "--output", "result.h5"]
    assert cli.main(arguments) == 0
    assert cli.main([*arguments, "--ram-cache-bytes", "0"]) == 0
    assert all(type(cache) is RamCache for cache in caches)
    assert [cache.max_bytes for cache in caches] == [1000, 0]
    assert not (tmp_path / "cache").exists()


def test_cli_disk_cache_flags_override_defaults(tmp_path, monkeypatch):
    from hybrid_ao_psf import cli

    (tmp_path / ".hybrid-ao-psf.toml").write_text(
        '[cache]\nram_bytes = 1000\ndisk_path = "cache"\ndisk_bytes = 2000\n'
    )
    run_directory = tmp_path / "run"
    run_directory.mkdir()
    monkeypatch.chdir(run_directory)
    caches = []
    monkeypatch.setattr(cli, "run_configuration", lambda *args, cache, **kwargs: caches.append(cache))

    assert cli.main([
        "simulation.ini", "--output", "result.h5",
        "--disk-cache-path", "override", "--disk-cache-bytes", "3000",
    ]) == 0
    (cache,) = caches
    assert cache.directory == run_directory / "override"
    assert cache.max_disk_bytes == 3000
    assert cache.max_bytes == 1000


def test_cli_disk_cache_list_replaces_toml_and_preserves_lookup_order(tmp_path, monkeypatch):
    from hybrid_ao_psf import cli

    (tmp_path / ".hybrid-ao-psf.toml").write_text(
        """
[cache]
ram_bytes = 5000

[[cache.paths]]
path = "toml-first"
retention = "readonly"

[[cache.paths]]
path = "toml-second"
retention = "readonly"
"""
    )
    run_directory = tmp_path / "run"
    run_directory.mkdir()
    entries = {
        tmp_path / "toml-first": "toml-first",
        tmp_path / "toml-second": "toml-second",
        run_directory / "cli-first": "cli-first",
        run_directory / "cli-second": "cli-second",
    }

    def lookup(cache, entry_name, value):
        return cache.get_or_compute(entry_name, (), lambda: value, policy="ram_and_disk")

    for path, value in entries.items():
        seed = DiskCache(path=path, max_disk_bytes=2000, max_bytes=0)
        lookup(seed, "priority", value)
        if value == "toml-first":
            lookup(seed, "only-in-toml", "toml")

    monkeypatch.chdir(run_directory)
    caches = []
    monkeypatch.setattr(cli, "run_configuration", lambda *args, cache, **kwargs: caches.append(cache))
    arguments = ["simulation.ini", "--output", "result.h5"]

    assert cli.main(arguments) == 0
    assert cli.main([
        *arguments,
        "--disk-cache", "cli-second", "readonly",
        "--disk-cache", "output-cache", "lru", "2000",
        "--disk-cache", "cli-first", "readonly",
        "--ram-cache-bytes", "8000",
    ]) == 0

    settings = cli.read_cache_settings(tmp_path / ".hybrid-ao-psf.toml")
    assert settings == {
        "ram_bytes": 5000,
        "paths": [
            {"path": tmp_path / "toml-first", "retention": "readonly"},
            {"path": tmp_path / "toml-second", "retention": "readonly"},
        ],
    }

    toml, overridden = caches
    assert toml.max_bytes == 5000
    assert lookup(toml, "priority", "miss") == "toml-first"
    assert lookup(toml, "only-in-toml", "miss") == "toml"
    assert overridden.max_bytes == 8000
    assert overridden.directory == run_directory / "output-cache"
    assert lookup(overridden, "priority", "miss") == "cli-second"
    assert lookup(overridden, "only-in-toml", "miss") == "miss"


def test_cli_mastsel_skips_cache_defaults(tmp_path, monkeypatch):
    from hybrid_ao_psf import cli

    (tmp_path / ".hybrid-ao-psf.toml").write_text('[cache]\ndisk_path = "cache"\ndisk_bytes = 2000\n')
    monkeypatch.chdir(tmp_path)
    caches = []
    monkeypatch.setattr(cli, "run_configuration", lambda *args, cache, **kwargs: caches.append(cache))

    arguments = ["simulation.ini", "--lo-model", "mastsel", "--output", "result.h5"]
    assert cli.main(arguments) == 0
    assert caches == [None]
    assert not (tmp_path / "cache").exists()


@pytest.mark.parametrize(
    ("flags", "message"),
    [
        (["--disk-cache", "cache"], "expects PATH RETENTION [MAX_BYTES]"),
        (["--disk-cache", "cache", "warmup", "large"], "MAX_BYTES must be an integer"),
        (["--disk-cache", "cache", "lru"], "max_disk_bytes must be a positive integer"),
        (["--disk-cache", "cache", "unknown"], "retention must be"),
        (
            ["--disk-cache", "cache", "lru", "1000", "--disk-cache-path", "legacy"],
            "cannot be combined",
        ),
    ],
)
def test_cli_rejects_invalid_ordered_disk_cache_flags(tmp_path, monkeypatch, capsys, flags, message):
    from hybrid_ao_psf.cli import main

    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit):
        main(["simulation.ini", "--output", "result.h5", *flags])
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("precision_setting", ["", 'precision = "float32"\n'])
def test_cli_execution_defaults_and_flag_overrides(
    configured, tmp_path, monkeypatch, capsys, precision_setting,
):
    from hybrid_ao_psf.cli import main

    (tmp_path / ".hybrid-ao-psf.toml").write_text(
        '[execution]\nbackend = "mps"\ndiagnostics = "validation"\n' + precision_setting
    )
    run_directory = tmp_path / "run"
    run_directory.mkdir()
    monkeypatch.chdir(run_directory)
    # This fixture provides science images and fitted LO inputs, so it can
    # exercise the MPS selector without an installed MPS runtime.
    monkeypatch.setattr("ao_core.models.ho._model.require_mps", lambda: None)
    calls = []
    predict = FullPsfModel.predict

    def record_prediction(model, *args, **kwargs):
        calls.append((model.backend, model.precision))
        return predict(model, *args, **kwargs)

    monkeypatch.setattr(FullPsfModel, "predict", record_prediction)
    arguments = [str(configured), "--lo-model", "precomputed"]
    assert main([*arguments, "--output", "defaults.h5"]) == 0
    assert main([
        *arguments, "--output", "overrides.h5",
        "--backend", "cpu", "--precision", "float64", "--diagnostics", "none",
    ]) == 0
    assert calls == [("mps", "float32"), ("cpu", "float64")]
    with h5py.File("defaults.h5") as output:
        assert output["simulation/precision"].asstr()[()] == "float32"
        assert output["simulation/diagnostics_level"].asstr()[()] == "validation"
    with h5py.File("overrides.h5") as output:
        assert output["simulation/precision"].asstr()[()] == "float64"
        assert output["simulation/diagnostics_level"].asstr()[()] == "none"

    with pytest.raises(SystemExit) as raised:
        main([*arguments, "--output", "invalid.h5", "--precision", "float64"])
    assert raised.value.code == 1
    assert "requires precision='float32'" in capsys.readouterr().err


@pytest.mark.parametrize(
    "contents",
    ["[cache", "cache = true", "[cache]\ndisk_byte = 1000\n", '[execution]\nbackend = "gpu"\n'],
)
def test_cli_reports_invalid_defaults_file(tmp_path, monkeypatch, capsys, contents):
    from hybrid_ao_psf.cli import main

    defaults_path = tmp_path / ".hybrid-ao-psf.toml"
    defaults_path.write_text(contents)
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as raised:
        main(["simulation.ini", "--output", "result.h5"])
    assert raised.value.code == 1
    assert str(defaults_path) in capsys.readouterr().err


def test_distribution_owns_values_and_units():
    law = LowOrderDistribution(
        weights=[0.7, 0.3], covariances=np.ones((1, 2, 2, 2)) * u.mas**2
    )
    for q in (law.covariances, law.weights):
        value = q
        while isinstance(value, np.ndarray):
            with pytest.raises(ValueError):
                value.flags.writeable = True
            if isinstance(value, u.Quantity):
                value *= u.s
                assert law.covariances.unit == u.mas**2
            value = value.base


@pytest.mark.parametrize(
    "field", ["precision", "ngs_flux_photon_per_s", "ngs_metric_file"]
)
def test_e2e_configuration_rejects_foreign_hybrid_fields(configured, field):
    with configured.open("a") as stream:
        stream.write(f"{field} = ignored\n")
    with pytest.raises(ValueError, match="unsupported E2E"):
        load_configuration(configured, lo_model="precomputed")


@pytest.mark.parametrize("key", ["SciencePSFPath", "NGSMetricsPath", "CovarianceModelPath"])
def test_e2e_prediction_requires_its_input_paths(configured, key):
    lines = configured.read_text().splitlines(keepends=True)
    configured.write_text("".join(line for line in lines if not line.startswith(f"{key} = ")))
    with pytest.raises(ValueError, match=key):
        load_configuration(configured, ho_model="interpolated", lo_model="precomputed")


def test_engine_result_owned_backing_and_unit_metadata(synthetic):
    model, record = synthetic
    result = simulate(
        request(record, [0]),
        Science(np.float64),
        lo_model=model,
        diagnostics="debug",
    )
    for owner, name in (
        (result, "psfs"),
        (result.diagnostics.covariance, "ctot"),
        (result, "positions"),
        (result.diagnostics, "psfs_ho"),
    ):
        original = getattr(owner, name)
        expected = original.copy()
        value = original
        while isinstance(value, np.ndarray):
            with pytest.raises(ValueError):
                value.flags.writeable = True
            if isinstance(value, u.Quantity):
                value *= u.s
                assert getattr(owner, name).unit == expected.unit
            value = value.base
        np.testing.assert_array_equal(getattr(owner, name), expected)


def test_buffer_budget_rejects_batch_before_science_lookup(synthetic):
    model, record = synthetic

    class RecordedScience(Science):
        def __init__(self):
            super().__init__(np.float64)
            self.fields = []

        def evaluate(self, *, x, **kwargs):
            self.fields.append(x.copy())
            return super().evaluate(x=x, **kwargs)

    science = RecordedScience()
    positions = record.positions
    cases = tuple(
        replace(request(record, [star]), science_positions=positions[rows])
        for star, rows in [(3, [4, 0]), (0, [2, 1]), (2, [5, 4]), (1, [1, 3])]
    )
    options = {"lo_model": model, "requested_outputs": ("psfs_ho", "error_breakdown")}
    expected = simulate_batch(cases, science, **options)
    assert len(science.fields) == 1

    science.fields.clear()
    with pytest.raises(MemoryError, match=r"Batch requires.*max_buffer_bytes=92000"):
        simulate_batch(cases, science, max_buffer_bytes=92_000, **options)
    assert not science.fields

    actual = simulate_batch(cases, science, max_buffer_bytes=1_000_000, **options)
    assert len(science.fields) == 1
    for limited, default in zip(actual, expected, strict=True):
        np.testing.assert_array_equal(limited.positions, default.positions)
        np.testing.assert_array_equal(limited.psfs, default.psfs)
        np.testing.assert_array_equal(limited.psfs_ho, default.psfs_ho)
        np.testing.assert_array_equal(limited.jitter, default.jitter)

    science.fields.clear()
    with pytest.raises(TypeError, match="max_buffer_bytes"):
        simulate(cases[0], science, max_buffer_bytes=1000, **options)
    assert not science.fields
