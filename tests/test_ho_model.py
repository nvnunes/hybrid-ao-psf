"""Calculated prediction from physical inputs and independent synthetic PSF files."""

from dataclasses import replace
from functools import partial

import h5py
import numpy as np
import pytest
from ao_core.models.config import (
    AtmosphereConfig,
    Configuration,
    DeformableMirrorConfig,
    DetectorConfig,
    FittingConfig,
    LensletConfig,
    LoopConfig,
    Pupil,
    SourceConfig,
    TelescopeConfig,
)
from ao_core.models.lo._optics import prepare_pupil_modes
from astropy import units as u

from hybrid_ao_psf import (
    ClosedLoopModel,
    HybridConfiguration,
    HybridRequest,
    LowOrderModel,
    PsfSamples,
    build_psf_interpolator,
    diagnostic_values,
    load_model_configuration,
    load_result,
    save_psf_interpolator,
    save_result,
    simulate,
)
from hybrid_ao_psf.analytical._preparation_cache import _PreparationCache
from hybrid_ao_psf.closed_loop.analytical import AnalyticalInputs


def analytical_model(configuration, *, dtype=None, science_psfs=None, cache_dir=None):
    dtype = configuration.dtype if dtype is None else dtype
    return ClosedLoopModel(
        inputs=AnalyticalInputs(configuration, dtype=dtype, cache_dir=cache_dir),
        science_psfs=science_psfs,
        dtype=dtype,
    )


def load_analytical_model(path, *, dtype=None):
    configuration = load_model_configuration("analytical", path, dtype=dtype)
    return analytical_model(configuration)


@pytest.fixture
def physical_model(tmp_path, monkeypatch):
    # Resolve the same physical integrals on a smaller numerical grid. No native
    # modes, telemetry, model coefficients or software enter this fixture.
    from ao_core.models.lo import _covariance as covariance

    monkeypatch.setattr(covariance, "_COMA_GRID_SIDE", 128)
    monkeypatch.setattr(covariance, "_COMA_GRID_WIDTH", 32.0)
    monkeypatch.setattr(covariance, "_COMA_FREQUENCY_CUTOFF", 1.2)
    monkeypatch.setattr(covariance, "_TILT_FOURIER_SIDE", 256)
    monkeypatch.setattr(covariance, "_TILT_FREQUENCY_ORDER", 12)
    monkeypatch.setattr(covariance, "_TILT_TRANSVERSE_ORDER", 8)
    monkeypatch.setattr(covariance, "_TILT_TRANSVERSE_LIMIT", 0.6)
    monkeypatch.setattr(
        covariance,
        "wind_aligned_tilt_covariance",
        partial(covariance.wind_aligned_tilt_covariance, frequency_max=4),
    )
    y, x = np.mgrid[:24, :24] - 11.5
    pupil = ((x * x + y * y <= 12**2) & (x * x + y * y >= 2**2)).astype(float)
    y, x = np.mgrid[-20:21, -20:21]
    image = np.exp(-(x * x + y * y) / (2 * 4**2))
    image *= 0.8 / image.sum()
    field = np.array([[-20, -20], [-20, 20], [20, -20], [20, 20]])
    samples = PsfSamples(
        x=field[:, 0] * u.arcsec,
        y=field[:, 1] * u.arcsec,
        psfs=np.repeat(image[None], 4, axis=0),
        wavelength=710 * u.nm,
        zenith_angle=20 * u.deg,
        pixel_scale=10 * u.mas,
        tel_diameter=8 * u.m,
        tel_pupil=pupil * u.one,
    )
    provider = build_psf_interpolator(samples, dtype=np.float64)
    path = tmp_path / "ngs.pkl"
    save_psf_interpolator(provider, path)
    physical = Configuration(
        telescope=TelescopeConfig(diameter=8 * u.m, zenith_angle=20 * u.deg),
        atmosphere=AtmosphereConfig(
            reference_wavelength=500 * u.nm,
            fried_parameter=0.18 * u.m,
            outer_scale=25 * u.m,
            layer_heights=[0, 5000] * u.m,
            layer_weights=[0.7, 0.3] * u.one,
            wind_speeds=[8, 15] * u.m / u.s,
            wind_directions=[0, 45] * u.deg,
        ),
        pupil=Pupil(amplitude=pupil, pitch=(8 / 24) * u.m),
        high_order_sources=SourceConfig(
            directions=[[0, 0], [20, -10]] * u.arcsec,
            height=90000 * u.m, wavelengths=[589] * u.nm,
        ),
        high_order_lenslets=LensletConfig(
            pitches=[1] * u.m, counts=(8, 8),
            grid_offsets=[[0.1, 0.2], [-0.2, 0.3]] * u.m,
        ),
        mirrors=(DeformableMirrorConfig(
            pitch=1 * u.m, actuator_count=9,
            influence_model="gaussian", influence_coupling=0.25 * u.one,
        ),),
        low_order_sources=SourceConfig(wavelengths=[710] * u.nm),
        fitting=FittingConfig(
            directions=[[0, 0], [5, 10]] * u.arcsec, weights=[0.4, 0.6] * u.one
        ),
        low_order_detector=DetectorConfig(
            pixel_scale=(710e-9 / ((8 / 24) * 96) * 6 * u.rad.to(u.mas))
            * u.mas
            / u.pix,
            field_of_view=5 * u.pix,
            read_noise=0.5 * u.electron,
            threshold=0 * u.electron,
            lenslet_counts=[1] * u.one,
        ),
        low_order_loop=LoopConfig(
            gain=0.3 * u.one, frame_rate=500 * u.Hz, delay_frames=2
        ),
        high_order_loop=LoopConfig(
            gain=0.4 * u.one, frame_rate=1000 * u.Hz, delay_frames=1
        ),
    )
    request = HybridRequest(
        science_positions=[[0, 0], [5, 10]] * u.arcsec,
        ngs_positions=[[-10, 0], [10, 0]] * u.arcsec,
        ngs_magnitude=[12, 13] * u.mag,
        wavelength=710 * u.nm,
        zenith_angle=20 * u.deg,
    )
    config = HybridConfiguration.from_config(
        physical,
        request=request,
        dtype="float64",
        science_psf_file=path,
        ngs_psf_file=path,
        ngs_metric_file=None,
        source=tmp_path / "test.ini",
        base_config="",
        lo_model=LowOrderModel.ANALYTICAL,
        noise_model="gaussian",
        ngs_magnitude_zeropoint=1e10 * u.photon / (u.m**2 * u.s),
    )
    return config, provider


def test_bound_zeropoint_is_independent_of_caller_quantities(physical_model):
    config, provider = physical_model
    supplied = config.ngs_magnitude_zeropoint.copy()
    model = analytical_model(replace(config, ngs_magnitude_zeropoint=supplied), science_psfs=provider)

    def predicted_photons():
        result = simulate(config.request, lo_model=model, diagnostics="debug")
        return result.diagnostics.analytical.diagnostics.ngs.photons_per_frame

    baseline = predicted_photons()
    supplied *= 2
    exposed = model.fixed_ngs_magnitude_zeropoint
    exposed *= 3
    assert model.fixed_ngs_magnitude_zeropoint == config.ngs_magnitude_zeropoint
    np.testing.assert_array_equal(predicted_photons(), baseline)


def test_physical_model_rejects_observation_atmosphere(physical_model):
    config, provider = physical_model
    model = analytical_model(config, science_psfs=provider)
    request = replace(config.request, atmosphere=config.atmosphere)
    with pytest.raises(ValueError, match="does not accept a per-observation atmosphere"):
        simulate(request, lo_model=model, diagnostics="debug")


def _prepare_requests(model, *rows):
    return model.prepare_requests(
        science_positions=[row.science_positions for row in rows],
        ngs_positions=[row.ngs_positions for row in rows],
        ngs_magnitude=[row.ngs_magnitude for row in rows],
        ngs_photons_per_frame=[row.ngs_photons_per_frame for row in rows],
        wavelength=[row.wavelength for row in rows],
        zenith_angle=[row.zenith_angle for row in rows],
        atmosphere=[row.atmosphere for row in rows],
    )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
@pytest.mark.parametrize("indices", [[0], [0, 1]])
def test_prediction_is_physical_and_self_contained(
    physical_model, dtype, indices, tmp_path
):
    config, provider = physical_model
    request = replace(
        config.request,
        ngs_positions=config.request.ngs_positions[indices],
        ngs_magnitude=config.request.ngs_magnitude[indices],
    )
    model = analytical_model(config, dtype=dtype, science_psfs=provider)
    result = simulate(request, lo_model=model, diagnostics="debug")
    prediction = result.diagnostics.analytical
    diagnostic = prediction.diagnostics
    assert result.psfs.dtype == dtype
    assert prediction.displacement_distribution.dtype == dtype
    assert diagnostic.ngs.sensing_gains.dtype == np.float64
    area_m2 = np.count_nonzero(config.pupil.amplitude) * config.pupil.pitch.to_value(u.m) ** 2
    expected_photons = 1e10 * area_m2 / 500 * 10 ** (-0.4 * request.ngs_magnitude.value)
    np.testing.assert_allclose(
        diagnostic.ngs.photons_per_frame.to_value(u.photon), expected_photons, rtol=1e-15
    )
    assert diagnostic.control.reconstructor.dtype == np.float64
    np.testing.assert_allclose(
        result.jitter.value**2,
        np.trace(
            prediction.displacement_distribution.covariance.value, axis1=-2, axis2=-1
        ),
        rtol=2e-6,
    )
    if len(indices) == 1:
        np.testing.assert_array_equal(diagnostic.control.reconstructor, np.eye(2))
    assert model.inputs._zenith_states.get(20.0) is None
    photons = model.inputs._photons_per_frame(request.ngs_magnitude)
    assert all(model.inputs._centroid_tables.get(count) is None for count in photons)
    path = tmp_path / "result.h5"
    save_result(path, result)
    config.ngs_psf_file.unlink()
    loaded = load_result(path)
    np.testing.assert_array_equal(loaded.psfs, result.psfs)
    np.testing.assert_array_equal(
        loaded.diagnostics.analytical.displacement_distribution.covariance,
        prediction.displacement_distribution.covariance,
    )
    with h5py.File(path) as saved:
        assert "diagnostics/analytical/ngs/psfs" in saved


def test_physical_calculation_and_cached_state_retain_reference_precision(
    physical_model, monkeypatch
):
    from ao_core.models.ho import _components

    config, _ = physical_model
    solve = _components.solve_commands
    observed = []

    def capture(factor, target_slope_covariance):
        observed.append((factor[0].dtype, target_slope_covariance.dtype))
        return solve(factor, target_slope_covariance)

    monkeypatch.setattr(_components, "solve_commands", capture)
    model = analytical_model(config, dtype="float32")
    _prepare_requests(model, config.request, config.request)
    state = model.inputs._zenith_states.get(20.0)
    assert observed == [(np.dtype("float64"), np.dtype("float64"))]
    assert state.coma.tilt.dtype == np.complex128
    assert all(layer.weight.dtype == np.float64 for layer in state.coma.layers)
    assert state.coma.coma.dtype == np.complex128
    assert all(layer.correction.dtype == np.complex128 for layer in state.coma.layers)


@pytest.mark.parametrize(
    "amplitude,match",
    [
        (np.ones((24, 24)) * 0.5, "binary"),
        (np.pad(np.ones((20, 20)), ((0, 4), (2, 2))), "centred"),
    ],
)
def test_unsupported_pupils_are_rejected(amplitude, match):
    with pytest.raises(ValueError, match=match):
        prepare_pupil_modes(
            Pupil(amplitude=amplitude, pitch=(8 / 24) * u.m), 8 * u.m, 500 * u.nm
        )


def test_zero_read_noise_is_rejected_before_loading(physical_model):
    config, _ = physical_model
    config = replace(
        config,
        low_order_detector=replace(
            config.low_order_detector, read_noise=0 * u.electron
        ),
    )
    with pytest.raises(ValueError, match="positive read noise"):
        analytical_model(config)


def test_precision_conversion_reuses_loaded_inputs_without_reopening(physical_model):
    config, _ = physical_model
    model = analytical_model(config, dtype="float64")
    _prepare_requests(model, config.request, config.request)
    config.ngs_psf_file.unlink()
    prepared = model.prepare(dtype="float32")
    assert prepared.dtype == np.dtype("float32")
    assert prepared.inputs._ngs_psfs is model.inputs._ngs_psfs
    assert prepared.inputs._at_zenith(20 * u.deg) is model.inputs._at_zenith(20 * u.deg)
    assert model.dtype == np.dtype("float64")
    assert ClosedLoopModel(inputs=prepared.inputs).dtype == np.dtype("float64")


def test_zenith_states_share_fixed_coma_fourier_response(physical_model):
    config, _ = physical_model
    model = analytical_model(config)
    first = config.request
    second = replace(first, zenith_angle=30 * u.deg)
    _prepare_requests(model, first, second, first, second)

    za20 = model.inputs._at_zenith(20 * u.deg)
    za30 = model.inputs._at_zenith(30 * u.deg)

    assert za20.coma.tilt is za30.coma.tilt
    assert za20.coma.coma is za30.coma.coma
    assert za20.coma.layers[1].frequency is za30.coma.layers[1].frequency
    assert za20.coma.layers[1].height != za30.coma.layers[1].height
    assert za20.tilt.atmosphere.fried_parameter != za30.tilt.atmosphere.fried_parameter
    assert model.inputs._at_zenith(20 * u.deg) is za20


@pytest.mark.parametrize("noise_mode", ["gaussian", "sampled"])
@pytest.mark.parametrize("photometry", ["magnitude", "photon_counts"])
def test_prediction_reuses_prepared_zenith_and_centroid_tables(
    physical_model, noise_mode, photometry, monkeypatch
):
    config, provider = physical_model
    config = replace(config, noise_model=noise_mode)
    request = replace(config.request, ngs_magnitude=[14, 15] * u.mag)
    lazy_model = analytical_model(config, science_psfs=provider)
    photons = lazy_model.inputs._photons_per_frame(request.ngs_magnitude)
    if photometry == "photon_counts":
        request = replace(request, ngs_magnitude=None, ngs_photons_per_frame=photons * u.photon)
    expected = simulate(request, lo_model=lazy_model, diagnostics="debug")

    model = analytical_model(config, science_psfs=provider)
    _prepare_requests(model, request)
    assert model.inputs._zenith_states.get(20.0) is None
    prepared = _prepare_requests(model, request)[0]
    assert model.inputs._zenith_states.get(20.0) is not None
    assert all(model.inputs._centroid_tables.get(count) is not None for count in photons)

    def unexpected_build(key):
        pytest.fail(f"Prediction rebuilt the prepared entry for {key}.")

    monkeypatch.setattr(AnalyticalInputs, "_build_zenith_state", lambda _, key: unexpected_build(key))
    monkeypatch.setattr(model.inputs._sensing, "prepare_centroid_table", unexpected_build)
    actual = simulate(prepared, lo_model=model, diagnostics="debug")

    np.testing.assert_array_equal(actual.psfs, expected.psfs)
    np.testing.assert_array_equal(actual.jitter, expected.jitter)
    expected_values = diagnostic_values(expected.diagnostics)
    actual_values = diagnostic_values(actual.diagnostics)
    assert actual_values.keys() == expected_values.keys()
    for name, value in expected_values.items():
        np.testing.assert_array_equal(actual_values[name], value, err_msg=name)


def test_disk_cache_reuses_preparation_and_solution_across_noise_modes(
    physical_model, tmp_path, monkeypatch
):
    from ao_core.models.lo import ResidualComaCovarianceModel

    config, provider = physical_model
    request = config.request
    cache = tmp_path / "cache"
    gaussian = analytical_model(config, science_psfs=provider, cache_dir=cache)
    gaussian_reference = simulate(request, lo_model=gaussian)
    assert len(list(cache.glob("zenith-*.npz"))) == 1
    assert len(list(cache.glob("low-order-*.npz"))) == 1
    with_breakdown = simulate(request, lo_model=gaussian, outputs=("error_breakdown",))
    np.testing.assert_array_equal(with_breakdown.psfs, gaussian_reference.psfs)
    assert with_breakdown.diagnostics is with_breakdown.psfs_ho is with_breakdown.displacement_distribution is None
    breakdown = with_breakdown.error_breakdown
    np.testing.assert_allclose(
        breakdown.tilt_anisoplanatism + breakdown.temporal_tilt + breakdown.ho_tilt + breakdown.wfs_noise,
        with_breakdown.jitter**2,
    )

    numerical = replace(config, noise_model="sampled")
    reference = simulate(
        request, lo_model=analytical_model(numerical, science_psfs=provider)
    )

    def unexpected_calculation(*args, **kwargs):
        pytest.fail("The calculation should have been loaded from the cache.")

    monkeypatch.setattr(ResidualComaCovarianceModel, "_prepare_layers", unexpected_calculation)
    monkeypatch.setattr(AnalyticalInputs, "_measure_ngs", unexpected_calculation)
    model = analytical_model(numerical, science_psfs=provider, cache_dir=cache)
    prepared = _prepare_requests(model, request, request)
    cached = simulate(prepared[0], lo_model=model)
    np.testing.assert_array_equal(cached.psfs, reference.psfs)
    np.testing.assert_array_equal(cached.jitter, reference.jitter)


def test_prepare_cache_preserves_reused_keys_in_mixed_batches():
    cache = _PreparationCache[float](2)
    built = []

    def build(key):
        built.append(key)
        return key

    cache.prepare([10, 10, 20, 20, 31], build)
    cache.prepare([20, 32, 33], build)
    assert built == [10, 20]
    assert cache.get(20) == 20
    assert cache.get(31) is None
    assert cache.get(10) == 10

    # 31 qualifies on its second preparation. Reads leave eviction order intact.
    cache.prepare([31, 34], build)
    assert built == [10, 20, 31]
    assert cache.get(10) is None
    assert cache.get(20) == 20
    assert cache.get(31) == 31


def test_prepare_cache_skips_entries_that_cannot_fit_with_requested_entries():
    cache = _PreparationCache[float](5)
    cache.prepare([3, 3, 2, 2], float, size=int)
    cache.prepare([3, 4, 4, 6, 6], float, size=int)

    assert cache.get(3) == 3
    assert cache.get(2) == 2
    assert cache.get(4) is None
    assert cache.get(6) is None

    cache.prepare([4], float, size=int)
    assert cache.get(4) == 4
    assert cache.get(3) is None
    assert cache.get(2) is None


def test_preparation_skips_a_centroid_table_larger_than_its_cache(physical_model, monkeypatch):
    config, _ = physical_model
    model = analytical_model(config)
    photons = model.inputs._photons_per_frame([12] * u.mag)[0]

    def unexpected_build(count):
        pytest.fail(f"Preparation tried to build an oversized table for {count} photons.")

    monkeypatch.setattr(model.inputs._sensing, "prepare_centroid_table", unexpected_build)
    model.inputs._centroid_tables.prepare(
        [photons, photons], model.inputs._sensing.prepare_centroid_table,
        size=model.inputs._sensing.centroid_table_bytes,
    )
    assert model.inputs._centroid_tables.get(photons) is None


def test_centroid_table_budget_matches_retained_arrays(physical_model):
    config, _ = physical_model
    sensing = analytical_model(config).inputs._sensing
    photons = 300.0
    table = sensing.prepare_centroid_table(photons)
    buffers = {}
    for array in (
        table.conversion, table.coordinates, table.times, table.weights,
        table.counts, *table.conditional, *table.differences,
    ):
        while isinstance(array.base, np.ndarray):
            array = array.base
        buffers[id(array)] = array.nbytes
    assert sensing.centroid_table_bytes(photons) == sum(buffers.values())


def test_actuation_gain_changes_controller_once_and_leaves_optical_sensing_unchanged(
    physical_model,
):
    config, _ = physical_model
    with_actuation = replace(config, lo_actuation_gain=1.2)
    with_gain = replace(
        config, low_order_loop=replace(config.low_order_loop, gain=0.36 * u.one)
    )
    predictions = []
    for settings in (with_actuation, with_gain):
        model = analytical_model(settings)
        request = settings.request
        predictions.append(
            model.predict(
                ngs_positions=request.ngs_positions,
                ngs_magnitude=request.ngs_magnitude,
                science_positions=request.science_positions,
                zenith_angle=request.zenith_angle,
                diagnostics_level="debug",
            )
        )
    a, b = predictions
    for key in (
        "sensing_gains",
        "wfs_noise_variances",
        "coma_response_coefficients",
        "reconstructor_noise_covariance",
    ):
        np.testing.assert_array_equal(
            getattr(a.diagnostics.ngs, key), getattr(b.diagnostics.ngs, key)
        )
    np.testing.assert_array_equal(
        a.displacement_distribution.covariance, b.displacement_distribution.covariance
    )


def test_explicit_prior_is_separate_from_actual_noise_variance(physical_model):
    config, _ = physical_model
    model = analytical_model(config)
    request = config.request

    def predict(prior):
        return model.predict(
            ngs_positions=request.ngs_positions,
            ngs_magnitude=request.ngs_magnitude,
            science_positions=request.science_positions,
            zenith_angle=request.zenith_angle,
            reconstructor_noise_covariance=prior,
            diagnostics_level="debug",
        )

    default = predict(None)
    explicit = predict(np.eye(4) * 1e5 * u.mas**2)
    np.testing.assert_array_equal(
        default.diagnostics.ngs.wfs_noise_variances,
        explicit.diagnostics.ngs.wfs_noise_variances,
    )
    assert not np.allclose(
        default.diagnostics.control.reconstructor,
        explicit.diagnostics.control.reconstructor,
    )


def test_physical_geometry_and_ho_timing_come_from_configuration(physical_model):
    config, _ = physical_model
    model = analytical_model(config)
    original = model.inputs._at_zenith(20 * u.deg).coma
    changed = replace(
        config,
        high_order_sources=replace(
            config.high_order_sources, directions=[[0, 0], [-15, 30]] * u.arcsec
        ),
        high_order_loop=replace(config.high_order_loop, delay_frames=2),
    )
    other = analytical_model(changed).inputs._at_zenith(20 * u.deg).coma
    assert not np.allclose(original.layers[1].correction, other.layers[1].correction)
    assert model.inputs._controller.frame_rate == config.low_order_loop.frame_rate
    np.testing.assert_array_equal(
        config.high_order_lenslets.grid_offsets.value, [[0.1, 0.2], [-0.2, 0.3]]
    )


@pytest.fixture
def physical_ini(physical_model, tmp_path):
    """Complete standalone INI using the independent synthetic physical inputs."""
    from astropy.io import fits

    config, _ = physical_model
    fits.writeto(tmp_path / "pupil.fits", config.pupil.amplitude)
    ini = tmp_path / "hybrid.ini"
    ini.write_text("""[telescope]
TelescopeDiameter = 8
Resolution = 24
ZenithAngle = 20
PathPupil = pupil.fits
[atmosphere]
Wavelength = 5e-7
r0_Value = .18
L0 = 25
Cn2Heights = [0, 5000]
Cn2Weights = [.7, .3]
WindSpeed = [8, 15]
WindDirection = [0, 45]
[sources_HO]
Wavelength = [589e-9]
Zenith = [0, 22.360679775]
Azimuth = [0, 333.434948823]
Height = 90000
[sensor_HO]
NumberLenslets = [8, 8]
GridOffsets = [[.1,.2],[-.2,.3]]
[sources_LO]
Zenith = [10, 10]
Azimuth = [180, 0]
Wavelength = [7.1e-7]
Magnitude = [12, 13]
MagnitudeZeropoint = 1e10
[sources_science]
Zenith = [0, 11.180339887]
Azimuth = [0, 63.434948823]
Wavelength = [7.1e-7]
[sensor_LO]
PixelScale = 60
FieldOfView = 5
SigmaRON = .5
ThresholdWCoG = 0
NumberLenslets = [1]
[DM]
DmPitchs = [1.0]
NumberActuators = [9]
InfModel = 'gaussian'
InfCoupling = [0.25]
OptimizationZenith = [0, 11.180339887]
OptimizationAzimuth = [0, 63.434948823]
OptimizationWeight = [.4,.6]
[RTC]
LoopGain_LO = .3
SensorFrameRate_LO = 500
LoopDelaySteps_LO = 2
LoopGain_HO = .4
SensorFrameRate_HO = 1000
LoopDelaySteps_HO = 1
[hybrid]
ScienceHOPSFPath = ngs.pkl
NGSHOPSFPath = ngs.pkl
Precision = float32
""")
    ini.write_text(
        ini.read_text().replace(
            "PixelScale = 60",
            f"PixelScale = {config.low_order_detector.pixel_scale.to_value(u.mas / u.pix):.17g}",
        )
    )
    return ini


def test_prediction_inputs_checksum_tracks_the_pupil_at_the_same_path(physical_ini, tmp_path):
    from astropy.io import fits

    from hybrid_ao_psf import load_model_configuration

    def checksum():
        return load_model_configuration("analytical", physical_ini).prediction_inputs_checksum()

    original = checksum()
    pupil_path = tmp_path / "pupil.fits"
    pupil_path.touch()
    assert checksum() == original
    with fits.open(pupil_path, mode="update") as hdus:
        amplitude = hdus[0].data
        assert amplitude[5, 10] == amplitude[-6, -11] == 1
        amplitude[5, 10] = amplitude[-6, -11] = 0
    assert checksum() != original


@pytest.mark.parametrize("noise_mode", ["gaussian", "sampled"])
def test_ini_runs_with_standard_physical_sections_and_no_calibration_files(
    physical_ini, tmp_path, monkeypatch, noise_mode
):
    from hybrid_ao_psf import load_configuration, run_configuration

    ini = physical_ini
    if noise_mode == "sampled":
        from hybrid_ao_psf.analytical import noise

        monkeypatch.setattr(noise, "_MULTI_NGS_NOISE_FRAMES", 4096)
    assert load_configuration("analytical", ini).noise_model == "sampled"
    ini.write_text(ini.read_text() + f"NoiseModel = {noise_mode}\n")
    parsed = load_configuration("analytical", ini)
    assert parsed.noise_model == noise_mode
    assert load_model_configuration("analytical", ini).noise_model == noise_mode
    assert replace(parsed, noise_model=None).noise_model == "sampled"
    assert parsed.reconstructor_noise_variance_multiplier == 1
    ini_text = ini.read_text()
    for invalid in ("0", "-1", "nan", "inf"):
        ini.write_text(ini_text + f"ReconstructorNoiseVarianceMultiplier = {invalid}\n")
        with pytest.raises(ValueError, match="positive and finite|finite"):
            load_configuration("analytical", ini)
    ini.write_text(ini_text + "ReconstructorNoiseVarianceMultiplier = 1.25\n")
    parsed = load_configuration("analytical", ini)
    assert parsed.reconstructor_noise_variance_multiplier == 1.25
    assert parsed.one_ngs_displacements == (0, 10, 30, 50, 70)
    result_path = tmp_path / "result.h5"
    result = run_configuration("analytical", ini, output=result_path, diagnostics="debug")
    loaded = load_result(result_path)
    np.testing.assert_array_equal(result.psfs, loaded.psfs)
    assert (
        loaded.diagnostics.analytical.diagnostics.optical.reconstructor_noise_variance_multiplier
        == 1.25
    )
    with h5py.File(result_path) as saved:
        assert saved["simulation/name"].asstr()[()] == "analytical"
        assert saved["simulation/precision"].asstr()[()] == "float64"

    photons = result.diagnostics.analytical.diagnostics.ngs.photons_per_frame
    ini.write_text(
        ini.read_text()
        .replace("Magnitude = [12, 13]\n", "")
        .replace("[sensor_LO]\n", f"[sensor_LO]\nNumberPhotons = {photons.value.tolist()}\n")
    )

    def reject_magnitude_conversion(*args, **kwargs):
        pytest.fail("Explicit photon counts must reach the model directly")

    monkeypatch.setattr(AnalyticalInputs, "_photons_per_frame", reject_magnitude_conversion)
    counted_path = tmp_path / "counts.h5"
    counted = run_configuration("analytical", ini, output=counted_path, diagnostics="debug")
    loaded = load_result(counted_path)
    np.testing.assert_array_equal(
        loaded.diagnostics.analytical.diagnostics.ngs.photons_per_frame.value,
        photons.value,
    )
    np.testing.assert_array_equal(loaded.psfs, result.psfs)
    np.testing.assert_array_equal(counted.jitter.value, result.jitter.value)
    with h5py.File(counted_path) as saved:
        np.testing.assert_allclose(saved["options/ngs_magnitude"][()], [12, 13])


def test_fourier_noise_from_ini_predicts_in_memory(physical_ini, monkeypatch):
    from ao_core.models.lo import FourierCentroidErrorDistribution

    from hybrid_ao_psf import load_configuration, simulate_configuration
    from hybrid_ao_psf.analytical import noise

    monkeypatch.setattr(noise, "_MULTI_NGS_NOISE_FRAMES", 4096)
    physical_ini.write_text(physical_ini.read_text() + "NoiseModel = fourier\n")
    configuration = load_configuration("analytical", physical_ini)
    assert configuration.noise_model == "fourier"
    result = simulate_configuration(configuration, diagnostics="debug")
    distribution = result.diagnostics.analytical.displacement_distribution
    assert isinstance(distribution, FourierCentroidErrorDistribution)
    assert len(distribution.tables) == len(configuration.request.ngs_positions)
    assert np.isfinite(result.psfs).all()


def test_standalone_uses_psf_libraries_for_both_image_sources(physical_ini, tmp_path):
    from hybrid_ao_psf import (
        load_configuration,
        load_psf_interpolator,
        run_configuration,
        save_psf_library,
    )

    configuration = load_configuration("analytical", physical_ini, dtype=np.float64)
    request = configuration.request
    provider = load_psf_interpolator(configuration.science_psf_file, dtype=np.float64)
    for role, positions in (
        ("science", request.science_positions),
        ("ngs", request.ngs_positions),
    ):
        source = provider.evaluate(
            x=positions[:, 0], y=positions[:, 1],
            zenith_angle=request.zenith_angle, wavelength=request.wavelength,
        )
        save_psf_library(
            PsfSamples(
                x=positions[:, 0], y=positions[:, 1],
                zenith_angle=request.zenith_angle, wavelength=request.wavelength,
                psfs=source.psfs, pixel_scale=source.pixel_scale,
                tel_diameter=source.metadata.tel_diameter,
                tel_pupil=source.metadata.tel_pupil,
            ),
            tmp_path / f"{role}.h5",
        )
    expected = run_configuration(
        "analytical", physical_ini, output=tmp_path / "interpolated.h5",
        dtype=np.float64, diagnostics="debug",
    )
    physical_ini.write_text(
        physical_ini.read_text()
        .replace("ScienceHOPSFPath = ngs.pkl", "ScienceHOPSFPath = science.h5")
        .replace("NGSHOPSFPath = ngs.pkl", "NGSHOPSFPath = ngs.h5")
    )
    libraries = load_configuration("analytical", physical_ini, dtype=np.float64)
    libraries.validate_prediction_inputs()
    assert libraries.diagnostic_fields("debug") == configuration.diagnostic_fields("debug")
    result_file = tmp_path / "exact.h5"
    result = run_configuration(
        "analytical", physical_ini, output=result_file, dtype=np.float64,
        diagnostics="debug",
    )
    np.testing.assert_array_equal(result.psfs, expected.psfs)
    np.testing.assert_array_equal(result.diagnostics.covariance.ctot, expected.diagnostics.covariance.ctot)
    np.testing.assert_array_equal(load_result(result_file).psfs, result.psfs)
    with h5py.File(result_file) as saved:
        assert saved["simulation/science_ho_psf_library_path"].asstr()[()] == str(tmp_path / "science.h5")
        assert saved["simulation/ngs_ho_psf_library_path"].asstr()[()] == str(tmp_path / "ngs.h5")


def test_asymmetric_lgs_directions_and_offsets_reach_physical_geometry_unchanged(
    physical_model, monkeypatch
):
    from ao_core.models.ho import PreparedWfs

    config, _ = physical_model
    original = PreparedWfs.layer_response
    calls = []

    def capture(self, *, layer_height, fx, fy):
        result = original(self, layer_height=layer_height, fx=fx, fy=fy)
        calls.append((layer_height, self.layout, result.cone_scale))
        return result

    monkeypatch.setattr(PreparedWfs, "layer_response", capture)
    model = analytical_model(config)
    state = model.inputs._at_zenith(20 * u.deg)
    airmass = 1 / np.cos((20 * u.deg).to_value(u.rad))
    heights = state.tilt.atmosphere.layer_heights
    assert len(calls) == 2 * len(heights)
    for (height, layout, cone), expected_height in zip(
        calls, (*heights, *heights), strict=True
    ):
        np.testing.assert_array_equal(
            layout.guide_directions, config.high_order_sources.directions
        )
        np.testing.assert_array_equal(
            layout.grid_offsets, config.high_order_lenslets.grid_offsets
        )
        assert height == expected_height
        assert cone == 1 - height / (config.high_order_sources.height * airmass)


def test_output_precision_does_not_round_physical_ho_observations(physical_model):
    config, provider = physical_model
    model = analytical_model(config)
    source = {
        "science_positions": [[0.123456789, 0.987654321], [5.123456789, 9.876543219]]
        * u.arcsec,
        "ngs_positions": [[-10.123456789, 1.234567891], [9.987654321, -0.987654321]]
        * u.arcsec,
        "ngs_magnitude": [12.123456789, 13.234567891] * u.mag,
    }
    predictions = []
    for dtype in (np.float32, np.float64):
        request = replace(config.request, **source)
        result = simulate(
            request,
            provider,
            lo_model=model.prepare(dtype=dtype),
            diagnostics="debug",
        )
        predictions.append(result.diagnostics.analytical)
        assert result.psfs.dtype == dtype
    a, b = predictions
    for name in (
        "photons_per_frame",
        "sensing_gains",
        "wfs_noise_variances",
        "coma_response_coefficients",
        "reconstructor_noise_covariance",
    ):
        np.testing.assert_array_equal(
            getattr(a.diagnostics.ngs, name), getattr(b.diagnostics.ngs, name)
        )
    np.testing.assert_array_equal(
        a.diagnostics.control.reconstructor, b.diagnostics.control.reconstructor
    )
    for name in ("atmospheric_residual", "ho_correction", "noiseless", "noise_command"):
        np.testing.assert_array_equal(
            getattr(a.diagnostics.covariances, name),
            getattr(b.diagnostics.covariances, name),
        )


@pytest.mark.parametrize("invalid", ["negative", "asymmetric"])
def test_explicit_prior_matches_reference_acceptance_before_wfs_work(
    physical_model, monkeypatch, invalid
):
    config, _ = physical_model
    model = analytical_model(config)
    prior = np.eye(4)
    if invalid == "negative":
        prior[0, 0] = -5e-9
    else:
        prior[0, 1] = 5e-9

    def unexpected(*args):
        raise AssertionError("Invalid prior must fail before measuring the WFS")

    monkeypatch.setattr(model.inputs._sensing, "measure", unexpected)
    with pytest.raises(ValueError, match="symmetric|positive semidefinite"):
        model.predict(
            ngs_positions=config.request.ngs_positions,
            science_positions=config.request.science_positions,
            ngs_magnitude=config.request.ngs_magnitude,
            zenith_angle=config.request.zenith_angle,
            reconstructor_noise_covariance=prior * u.mas**2,
        )


def test_debug_covariances_are_immutable_in_generated_and_loaded_records(
    physical_model, tmp_path
):
    config, provider = physical_model
    model = analytical_model(config)
    result = simulate(config.request, provider, lo_model=model, diagnostics="debug")
    path = save_result(tmp_path / "immutable.h5", result)
    for saved in (result, load_result(path)):
        cov = saved.diagnostics.analytical.diagnostics.covariances
        for name in (
            "atmospheric_residual",
            "ho_correction",
            "noiseless",
            "noise_command",
        ):
            values = getattr(cov, name).value
            assert values.dtype == np.float64
            assert not values.flags.writeable
            with pytest.raises(ValueError):
                values.flat[0] = 0
            with pytest.raises(ValueError):
                values.setflags(write=True)


@pytest.mark.parametrize("mode", ["gaussian", "sampled"])
@pytest.mark.parametrize("stars", [1, 3])
def test_debug_fields_before_prediction(physical_model, monkeypatch, mode, stars):
    from hybrid_ao_psf.analytical import noise

    monkeypatch.setattr(noise, "_ONE_NGS_NOISE_FRAMES", 8192)
    monkeypatch.setattr(noise, "_MULTI_NGS_NOISE_FRAMES", 4096)
    config, provider = physical_model
    config = replace(config, noise_model=mode)
    fields = config.diagnostic_fields("debug")
    assert fields["analytical/ngs/psfs"]["shape"] == ("num_ngs", 41, 41)
    request = replace(
        config.request, ngs_positions=[[-10, 0], [10, 0], [0, 15]][:stars] * u.arcsec,
        ngs_magnitude=[12, 13, 14][:stars] * u.mag,
    )
    result = simulate(request, provider, lo_model=analytical_model(config), diagnostics="debug")
    values = diagnostic_values(result.diagnostics, fields=fields)
    assert values.keys() == fields.keys()
    for path, value in values.items():
        if isinstance(value, u.Quantity):
            assert value.unit == u.Unit(fields[path]["unit"])
            assert value.dtype.name == fields[path]["dtype"]
    if mode == "sampled":
        path = "analytical/displacement_distribution/noise_displacements"
        retained = diagnostic_values(result.diagnostics)[path]
        assert len(retained) == (8192 if stars == 1 else 4096)
        assert values[path].shape == (8192, 2)
        np.testing.assert_array_equal(values[path][:len(retained)], retained)
        assert np.isnan(values[path][len(retained):]).all()


@pytest.mark.parametrize(
    "multiplier",
    [0, -1, np.nan, np.inf, [1.25], [1, 2], np.array([1.25]), np.array([1, 2])],
)
def test_invalid_prior_multiplier_fails_before_loading(physical_model, multiplier):
    config, _ = physical_model
    config.ngs_psf_file.unlink()
    with pytest.raises(ValueError, match="ReconstructorNoiseVarianceMultiplier"):
        analytical_model(
            replace(config, reconstructor_noise_variance_multiplier=multiplier)
        )


@pytest.mark.parametrize("noise_mode", ["gaussian", "sampled"])
@pytest.mark.parametrize("num_ngs", [1, 2, 3])
def test_prior_multiplier_scales_only_calculated_prior(
    physical_model, monkeypatch, tmp_path, noise_mode, num_ngs
):
    from hybrid_ao_psf.analytical import noise

    monkeypatch.setattr(noise, "_ONE_NGS_NOISE_FRAMES", 4096)
    monkeypatch.setattr(noise, "_MULTI_NGS_NOISE_FRAMES", 4096)
    config, provider = physical_model
    request = replace(
        config.request,
        ngs_positions=[[-10, 0], [10, 0], [0, 15]][:num_ngs] * u.arcsec,
        ngs_magnitude=[12, 13, 14][:num_ngs] * u.mag,
    )
    config = replace(config, request=request, noise_model=noise_mode)
    model = analytical_model(config)
    adjusted = analytical_model(
        replace(config, reconstructor_noise_variance_multiplier=1.25)
    )
    args = {
        "ngs_positions": request.ngs_positions,
        "ngs_magnitude": request.ngs_magnitude,
        "science_positions": request.science_positions,
        "zenith_angle": request.zenith_angle,
        "diagnostics_level": "debug",
    }
    original = model.predict(**args)
    scaled = adjusted.predict(**args)
    prior = original.diagnostics.ngs.reconstructor_noise_covariance
    np.testing.assert_array_equal(
        scaled.diagnostics.ngs.reconstructor_noise_covariance, 1.25 * prior
    )
    for field in (
        "photons_per_frame",
        "sensing_gains",
        "wfs_noise_variances",
        "coma_response_coefficients",
    ):
        np.testing.assert_array_equal(
            getattr(original.diagnostics.ngs, field),
            getattr(scaled.diagnostics.ngs, field),
        )
    assert (
        original.diagnostics.control.effective_gain
        == scaled.diagnostics.control.effective_gain
    )
    if num_ngs > 1:
        assert not np.array_equal(
            original.diagnostics.control.reconstructor,
            scaled.diagnostics.control.reconstructor,
        )

    # The same explicit prior gives exactly the same prediction, independent
    # of the configured multiplier, including the seeded numerical blur.
    explicit = model.predict(**args, reconstructor_noise_covariance=1.25 * prior)
    override = adjusted.predict(**args, reconstructor_noise_covariance=1.25 * prior)
    for prediction in (explicit, override):
        np.testing.assert_array_equal(
            prediction.displacement_distribution.covariance,
            scaled.displacement_distribution.covariance,
        )
        assert (
            prediction.diagnostics.optical.reconstructor_noise_variance_multiplier == 1
        )
        if noise_mode == "sampled":
            np.testing.assert_array_equal(
                prediction.displacement_distribution.noise_displacements,
                scaled.displacement_distribution.noise_displacements,
            )
    assert scaled.diagnostics.optical.reconstructor_noise_variance_multiplier == 1.25
    result = simulate(request, provider, lo_model=adjusted, diagnostics="debug")
    loaded = load_result(save_result(tmp_path / "scaled-prior.h5", result))
    assert (
        loaded.diagnostics.analytical.diagnostics.optical.reconstructor_noise_variance_multiplier
        == 1.25
    )
    np.testing.assert_array_equal(loaded.psfs, result.psfs)


def test_missing_required_optical_diagnostic_is_rejected_clearly(
    physical_model, tmp_path, monkeypatch
):
    from hybrid_ao_psf import result_io

    config, provider = physical_model
    result = simulate(
        config.request,
        provider,
        lo_model=analytical_model(config),
        diagnostics="debug",
    )
    field = "analytical/optical/reconstructor_noise_variance_multiplier"
    path = tmp_path / "missing-prior-multiplier.h5"
    # Omit both the value and its declaration, so AO Core can read the file
    # and Hybrid validates the required model-specific diagnostic family.
    with monkeypatch.context() as saving:
        for name in ("diagnostic_values", "diagnostic_fields"):
            original = getattr(result_io, name)

            def omit_field(*args, _function=original, **kwargs):
                values = _function(*args, **kwargs)
                values.pop(field)
                return values

            saving.setattr(result_io, name, omit_field)
        save_result(path, result)
    with pytest.raises(ValueError, match="require.*multiplier; regenerate"):
        load_result(path)


@pytest.mark.parametrize("noise_mode", ["gaussian", "sampled"])
def test_model_only_loader_matches_standalone_without_observation_inputs(
    physical_ini, monkeypatch, noise_mode
):
    from ao_core.io.ini import parse_ini

    from hybrid_ao_psf import load_configuration, simulate_configuration
    from hybrid_ao_psf.analytical import noise

    monkeypatch.setattr(noise, "_MULTI_NGS_NOISE_FRAMES", 4096)
    physical_ini.write_text(physical_ini.read_text() + f"NoiseModel = {noise_mode}\n")
    complete = load_configuration("analytical", physical_ini)
    standalone = analytical_model(complete)
    parser = parse_ini(physical_ini.read_text())
    parser.remove_section("sources_science")
    parser.remove_option("telescope", "ZenithAngle")
    for key in ("Zenith", "Azimuth", "Magnitude"):
        parser.remove_option("sources_LO", key)
    for key in (
        "ScienceHOPSFPath",
    ):
        parser.remove_option("hybrid", key)
    with physical_ini.open("w") as stream:
        parser.write(stream)
    loaded = load_analytical_model(physical_ini)
    assert loaded.inputs.configuration.request is None
    assert loaded.inputs.configuration.science_psf_file is None
    assert loaded.dtype == complete.dtype
    request = complete.request
    args = {
        "ngs_positions": request.ngs_positions,
        "ngs_magnitude": request.ngs_magnitude,
        "science_positions": request.science_positions,
        "zenith_angle": request.zenith_angle,
        "diagnostics_level": "debug",
    }
    expected = standalone.predict(**args)
    actual = loaded.predict(**args)
    np.testing.assert_array_equal(
        actual.displacement_distribution.covariance,
        expected.displacement_distribution.covariance,
    )
    for field in (
        "sensing_gains",
        "wfs_noise_variances",
        "coma_response_coefficients",
        "reconstructor_noise_covariance",
    ):
        np.testing.assert_array_equal(
            getattr(actual.diagnostics.ngs, field),
            getattr(expected.diagnostics.ngs, field),
        )
    np.testing.assert_array_equal(
        actual.diagnostics.control.reconstructor,
        expected.diagnostics.control.reconstructor,
    )
    if noise_mode == "sampled":
        np.testing.assert_array_equal(
            actual.displacement_distribution.noise_displacements,
            expected.displacement_distribution.noise_displacements,
        )
    assert loaded.inputs._zenith_states.get(request.zenith_angle.to_value(u.deg)) is None
    with pytest.raises(ValueError, match="observation request and science PSF path"):
        simulate_configuration(loaded.inputs.configuration)


@pytest.mark.parametrize(
    "configured,override,expected",
    [
        (None, None, np.float64),
        ("float32", None, np.float64),
        ("float64", np.float32, np.float32),
        ("float32", np.float64, np.float64),
    ],
)
def test_analytical_configuration_precision(
    physical_ini, configured, override, expected
):
    from ao_core.io.ini import parse_ini

    parser = parse_ini(physical_ini.read_text())
    parser.remove_option("hybrid", "Precision")
    if configured is not None:
        parser["hybrid"]["Precision"] = configured
    with physical_ini.open("w") as stream:
        parser.write(stream)
    model = load_analytical_model(physical_ini, dtype=override)
    assert model.dtype == np.dtype(expected)
    assert model.inputs.configuration.dtype == model.dtype
    assert model.inputs._ngs_psfs.dtype == np.dtype(np.float64)
    assert analytical_model(model.inputs.configuration).dtype == model.dtype


@pytest.mark.parametrize(
    "field,value,match",
    [
        ("NoiseModel", "invalid", "gaussian, sampled or fourier"),
        ("NoiseModel", "numerical", "gaussian, sampled or fourier"),
        ("Unexpected", "1", "Unsupported"),
    ],
)
def test_model_only_loader_rejects_invalid_model_settings(
    physical_ini, field, value, match
):
    from ao_core.io.ini import parse_ini

    parser = parse_ini(physical_ini.read_text())
    parser["hybrid"][field] = value
    with physical_ini.open("w") as stream:
        parser.write(stream)
    with pytest.raises(ValueError, match=match):
        load_analytical_model(physical_ini)


def test_model_only_loader_requires_native_independent_input_files(physical_ini):
    from ao_core.io.ini import parse_ini

    parser = parse_ini(physical_ini.read_text())
    parser["hybrid"]["NGSHOPSFPath"] = "missing-ngs.pkl"
    with physical_ini.open("w") as stream:
        parser.write(stream)
    with pytest.raises(FileNotFoundError, match="NGSHOPSFPath"):
        load_analytical_model(physical_ini)
    with pytest.raises(FileNotFoundError):
        load_analytical_model(physical_ini.parent / "absent.ini")
