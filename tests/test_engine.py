from __future__ import annotations

from ast import literal_eval
from contextlib import nullcontext
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pytest
from ao_core.models.config import AtmosphereConfig
from ao_core.photometry import (
    WFSPhotometryConfig,
    magnitudes_to_effective_photons_per_second,
)
from ao_core.stats import PsfMetadata
from astropy import units as u

from hybrid_ao_psf import (
    HybridCtotCorrection,
    HybridRequest,
    MastselPsfModel,
    NonPsdPolicy,
    PsfMetricPrediction,
    PsfPrediction,
    apply_finite_fov_otfs,
    blur_psfs_with_ctot,
    engine,
    image_plane_gaussian_otf,
    load_result,
)

from .test_result_io import save_simulation


def _wavefront_covariance(result):
    diagnostics = result.diagnostics
    return diagnostics.covariance.ctot * diagnostics.mastsel.angle_to_wavefront_scale**2


@dataclass(frozen=True)
class _ScienceProvider:
    prediction: PsfPrediction

    def evaluate(self, **_: object) -> PsfPrediction:
        return self.prediction


@dataclass(frozen=True)
class _NgsProvider:
    prediction: PsfMetricPrediction

    def evaluate(self, **_: object) -> PsfMetricPrediction:
        return self.prediction


def _request() -> HybridRequest:
    return HybridRequest(
        science_positions=[[0.0, 0.0], [1.0, 0.0]] * u.arcsec,
        ngs_positions=[[10.0, 0.0], [-5.0, 5.0 * np.sqrt(3.0)]] * u.arcsec,
        ngs_flux=np.array([1000.0, 2000.0]) * u.photon / u.s,
        wavelength=1.65 * u.um,
        zenith_angle=30.0 * u.deg,
    )


def _model(
    ngs_metrics, *, frame_rate="500.0", loop_gain="0.3", **model_options
) -> MastselPsfModel:
    return MastselPsfModel(
        ngs_metrics=ngs_metrics,
        **model_options,
        mastsel_ini=f"""[telescope]
ZenithAngle = 0.0

[sources_science]
Wavelength = [1e-6]
Zenith = [0.0]
Azimuth = [0.0]

[sources_LO]
Wavelength = [710e-9]
Zenith = [1.0]
Azimuth = [0.0]

[sensor_LO]
NumberLenslets = [1]

[RTC]
SensorFrameRate_LO = {frame_rate}
LoopGain_LO = {loop_gain}
LoopDelaySteps_LO = 2
""",
    )


def _providers() -> tuple[_ScienceProvider, _NgsProvider]:
    psfs = np.zeros((2, 9, 9), dtype=np.float32)
    psfs[:, 4, 4] = 1.0
    metadata = PsfMetadata(
        wavelength=1.65 * u.um,
        pixel_scale=8.0 * u.mas,
        tel_diameter=8.0 * u.m,
        tel_pupil=np.ones((8, 8)) * u.one,
    )
    science = _ScienceProvider(
        PsfPrediction(
            psfs=psfs,
            pixel_scale=8.0 * u.mas,
            metadata=metadata,
        )
    )
    ngs = _NgsProvider(
        PsfMetricPrediction(
            ee=np.array([0.4, 0.5]) * u.one,
            fwhm=np.array([100.0, 110.0]) * u.mas,
            sr=np.array([0.1, 0.2]) * u.one,
        )
    )
    return science, ngs


def test_simulate_requires_a_science_source():
    _, ngs = _providers()
    with pytest.raises(ValueError, match="Science PSFs are required"):
        engine.simulate(_request(), lo_model=_model(ngs), diagnostics="debug")


def test_explicit_science_provider_overrides_model_default(hook_runtime):
    science, ngs = _providers()
    model = _model(ngs, science_psfs=science)
    alternate_psfs = np.roll(science.prediction.psfs, 1, axis=-1)
    alternate = _ScienceProvider(replace(science.prediction, psfs=alternate_psfs))
    options = {"lo_model": model, "requested_outputs": ("psfs_ho",)}

    overridden = engine.simulate(_request(), science_psfs=alternate, **options)
    default = engine.simulate(_request(), **options)

    np.testing.assert_array_equal(overridden.psfs_ho, alternate_psfs)
    np.testing.assert_array_equal(default.psfs_ho, science.prediction.psfs)


@pytest.fixture
def hook_runtime(stub_mastsel):
    """A deterministic runtime exposing the same baseline method boundaries."""
    instances = []

    class Runtime:
        error = False
        mas2nm = 2.0
        LoopGain_LO = 0.3
        loopDelaySteps_LO = 2
        noNoise = False
        NumberLenslets = (1, 1)
        PixelScale_LO = (270.0, 280.0)
        N_sa_tot_LO = (1, 1)

        def __init__(self, *, config_dict, verbose):
            self.config = config_dict
            self.calls = {"total": 0, "covariance": 0, "reconstructor": 0}
            self.bias = [0.7, 0.8]
            self.avar = [(0.01, 0.02), (0.02, 0.03)]
            instances.append(self)

        def computeCovMatrices(self, science, ngs):
            self.calls["covariance"] += 1
            cas = np.tile(np.arange(2 * len(ngs)), (2 * len(science), 1)) + 10
            return np.eye(2), cas, np.eye(2 * len(ngs)) * 100

        def buildReconstuctor2(self, science, ngs, **kwargs):
            self.calls["reconstructor"] += 1
            r = (
                np.arange(4 * len(science) * len(ngs)).reshape(
                    2 * len(science), 2 * len(ngs)
                )
                / 100
            )
            return r, r.T

        def computeTotalResidualMatrix(self, science, ngs, *args, **kwargs):
            self.calls["total"] += 1
            self.computeCovMatrices(science, ngs)
            self.buildReconstuctor2(science, ngs)
            return np.array([[[100, 20], [20, 400]], [[200, -30], [-30, 500]]])

    stub_mastsel(Runtime)
    return Runtime, instances


def test_noop_preserves_complete_result_and_runtime_lifetime(hook_runtime, tmp_path):
    _, instances = hook_runtime
    science, ngs = _providers()
    baseline = engine.simulate(_request(), science, lo_model=_model(ngs), diagnostics="debug")
    calls = []

    def noop(ctot, context):
        calls.append(context)
        assert instances[-1].config["telescope"]["ZenithAngle"] == 30
        assert context.loop_gain == 0.3
        assert context.loop_delay == 2
        assert not ctot.flags.writeable
        statistics = context.mastsel_statistics
        np.testing.assert_array_equal(
            statistics.reconstructor, np.arange(16).reshape(2, 2, 4) / 100
        )
        np.testing.assert_array_equal(
            statistics.centre_ngs_covariance, statistics.science_ngs_covariance[0]
        )
        assert statistics.measurement_noise.shape == (4, 4)
        assert "computeCovMatrices" not in instances[-1].__dict__

    path = tmp_path / "noop.h5"
    actual = save_simulation(
        path,
        _request(),
        science,
        lo_model=_model(
            ngs, ctot_correction=HybridCtotCorrection(noop, {"fit": "fit.json"})
        ),
        diagnostics="debug",
    )
    assert len(calls) == 1 and len(instances) == 2
    assert "ZenithAngle = 30" in actual.diagnostics.mastsel.effective_ini
    np.testing.assert_array_equal(actual.psfs, baseline.psfs)
    np.testing.assert_array_equal(actual.jitter, baseline.jitter)
    for name in ("ctot", "psd_clipped"):
        np.testing.assert_array_equal(
            getattr(actual.diagnostics.covariance, name),
            getattr(baseline.diagnostics.covariance, name),
        )
    np.testing.assert_array_equal(load_result(path).psfs, actual.psfs)
    assert instances[-1].calls == {"total": 1, "covariance": 1, "reconstructor": 1}


@pytest.mark.parametrize("fail", [False, True])
def test_legacy_mastsel_keeps_ini_during_correction_and_cleans_up(
    hook_runtime, stub_mastsel, fail
):
    runtime, instances = hook_runtime

    class FileRuntime(runtime):
        def __init__(self, directory, name, *, verbose):
            self.ini_path = Path(directory) / f"{name}.ini"
            assert self.ini_path.is_file()
            super().__init__(config_dict=None, verbose=verbose)

    stub_mastsel(FileRuntime, decoder=None)
    observed_paths = []

    def correct(ctot, context):
        path = instances[-1].ini_path
        assert "ZenithAngle = 30" in path.read_text(encoding="utf-8")
        observed_paths.append(path)
        if fail:
            raise RuntimeError("legacy correction failed")

    expected = pytest.raises(RuntimeError, match="legacy correction failed")
    science, ngs = _providers()
    with expected if fail else nullcontext():
        engine.simulate(
            _request(),
            science,
            lo_model=_model(ngs, ctot_correction=HybridCtotCorrection(correct)),
            diagnostics="debug",
        )

    assert observed_paths == [instances[0].ini_path]
    assert not observed_paths[0].parent.exists()


def test_doubling_uses_one_effective_covariance_for_blur_and_diagnostics(hook_runtime):
    _, instances = hook_runtime
    science, ngs = _providers()
    baseline = engine.simulate(
        _request(), science, lo_model=_model(ngs, dtype=np.float64),
        diagnostics="debug",
    )
    actual = engine.simulate(
        _request(),
        science,
        lo_model=_model(
            ngs,
            dtype=np.float64,
            ctot_correction=HybridCtotCorrection(
                lambda ctot, context: (2 * ctot).to(u.um**2)
            ),
        ),
        diagnostics="debug",
    )
    np.testing.assert_allclose(_wavefront_covariance(actual), 2 * _wavefront_covariance(baseline))
    np.testing.assert_allclose(actual.jitter, np.sqrt(2) * baseline.jitter)
    np.testing.assert_allclose(
        actual.diagnostics.covariance.ctot.to_value(u.mas**2).trace(axis1=1, axis2=2), [250, 350]
    )
    expected = blur_psfs_with_ctot(
        science.prediction.psfs,
        _wavefront_covariance(actual),
        pixel_scale=science.prediction.pixel_scale,
        angle_to_wavefront_scale=baseline.diagnostics.mastsel.angle_to_wavefront_scale,
        dtype=np.float64,
    )
    np.testing.assert_array_equal(actual.psfs, expected)
    assert np.trace(actual.diagnostics.covariance.ctot, axis1=1, axis2=2).mean() == 300 * u.mas**2
    assert instances[-1].calls["total"] == 1


@pytest.mark.parametrize(
    "replacement, error",
    [
        (np.eye(2), TypeError),
        (np.zeros((1, 2, 2)) * u.nm**2, ValueError),
        (np.zeros((2, 2, 2)) * u.mas**2, u.UnitConversionError),
        (np.full((2, 2, 2), np.nan) * u.nm**2, ValueError),
    ],
)
def test_invalid_correction_rejects_and_cleans_up(hook_runtime, replacement, error):
    _, instances = hook_runtime
    science, ngs = _providers()
    with pytest.raises(error):
        engine.simulate(
            _request(),
            science,
            lo_model=_model(
                ngs,
                ctot_correction=HybridCtotCorrection(lambda ctot, context: replacement),
            ),
            diagnostics="debug",
        )
    assert "computeCovMatrices" not in instances[-1].__dict__


@pytest.mark.parametrize("policy", [NonPsdPolicy.ERROR, NonPsdPolicy.CLIP])
def test_corrected_covariance_obeys_existing_psd_policy(hook_runtime, policy):
    corrected = np.array([[[-1, 0], [0, 100]]] * 2) * u.nm**2
    science, ngs = _providers()
    model = _model(
        ngs,
        non_psd_policy=policy,
        ctot_correction=HybridCtotCorrection(lambda ctot, context: corrected),
    )
    if policy is NonPsdPolicy.ERROR:
        with pytest.raises(ValueError, match="materially"):
            engine.simulate(_request(), science, lo_model=model, diagnostics="debug")
    else:
        result = engine.simulate(_request(), science, lo_model=model, diagnostics="debug")
        np.testing.assert_array_equal(result.diagnostics.covariance.psd_clipped, [True, True])
        np.testing.assert_array_equal(_wavefront_covariance(result).value[:, 0, 0], [0, 0])


@pytest.mark.parametrize("stage", ["baseline", "correction"])
def test_failures_restore_instance_bindings_and_configuration(hook_runtime, stage):
    runtime, instances = hook_runtime
    original_init = runtime.__init__

    def initialize(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        self.computeCovMatrices = self.computeCovMatrices
        self.original_covariance = self.computeCovMatrices

    runtime.__init__ = initialize

    def fail(*args, **kwargs):
        raise RuntimeError("intentional failure")

    if stage == "baseline":
        runtime.computeTotalResidualMatrix = fail
    science, ngs = _providers()
    with pytest.raises(RuntimeError, match="intentional"):
        engine.simulate(
            _request(),
            science,
            lo_model=_model(ngs, ctot_correction=HybridCtotCorrection(fail)),
            diagnostics="debug",
        )
    model = instances[-1]
    assert model.computeCovMatrices is model.original_covariance
    assert "buildReconstuctor2" not in model.__dict__


@pytest.mark.parametrize("count", [1, 2])
def test_centre_missing_adds_only_required_covariance(hook_runtime, count):
    _, instances = hook_runtime
    base_request = _request()
    request = replace(
        base_request,
        science_positions=[[3, 0], [4, 0]] * u.arcsec,
        ngs_positions=base_request.ngs_positions[:count],
        ngs_flux=base_request.ngs_flux[:count],
    )
    science, ngs = _providers()
    ngs = _NgsProvider(
        PsfMetricPrediction(
            ngs.prediction.ee[:count],
            ngs.prediction.fwhm[:count],
            ngs.prediction.sr[:count],
        )
    )

    def noop(ctot, context):
        assert (context.mastsel_statistics.centre_ngs_covariance is None) == (
            count == 1
        )

    engine.simulate(
        request,
        science,
        lo_model=_model(ngs, ctot_correction=HybridCtotCorrection(noop)),
        diagnostics="debug",
    )
    assert instances[-1].calls == {"total": 1, "covariance": count, "reconstructor": 1}


def test_nonfixed_gain_does_not_disable_generic_hook(hook_runtime):
    runtime, _ = hook_runtime
    runtime.LoopGain_LO = "optimize"

    def double(ctot, context):
        assert context.loop_gain is None
        assert context.loop_delay == 2
        assert context.mastsel_statistics.measurement_noise is None
        return 2 * ctot

    science, ngs = _providers()
    result = engine.simulate(
        _request(),
        science,
        lo_model=_model(
            ngs, loop_gain="'optimize'", ctot_correction=HybridCtotCorrection(double)
        ),
        diagnostics="debug",
    )
    np.testing.assert_array_equal(_wavefront_covariance(result).value[:, 0, 0], [200, 400])


def test_invalid_hook_fails_before_runtime(hook_runtime):
    _, instances = hook_runtime
    _, ngs = _providers()
    with pytest.raises(TypeError, match="ctot_correction"):
        _model(ngs, ctot_correction=lambda ctot, context: None)
    assert not instances


def test_atmosphere_validation_follows_model_capability(monkeypatch):
    _, ngs = _providers()
    model = _model(ngs)
    request = replace(_request(), atmosphere=AtmosphereConfig(fried_parameter=0.2 * u.m))
    engine._validate_simulation_inputs(request, model)

    monkeypatch.setattr(MastselPsfModel, "accepts_observation_atmosphere", False)
    with pytest.raises(ValueError, match="does not accept a per-observation atmosphere"):
        engine.simulate(request, lo_model=model, diagnostics="debug")


def test_simulate_builds_owned_result_and_passes_resolved_mastsel_inputs(
    stub_mastsel,
) -> None:
    calls: dict[str, object] = {}

    class FakeMavisLO:
        error = False
        mas2nm = 2.0

        def __init__(self, *, config_dict, verbose: bool) -> None:
            calls["constructor"] = config_dict

        def computeTotalResidualMatrix(
            self, *args: object, **kwargs: object
        ) -> np.ndarray:
            calls["args"] = args
            calls["kwargs"] = kwargs
            return np.stack([400.0 * np.eye(2), 800.0 * np.eye(2)])

    def decode(raw):
        if raw == "500 * 1e-9":
            calls["decoded_expression"] = raw
            return 500e-9
        return literal_eval(raw)

    stub_mastsel(FakeMavisLO, decoder=decode)
    science, ngs = _providers()
    request = _request()
    model = _model(ngs)
    model = replace(
        model,
        mastsel_ini=model.mastsel_ini
        + """
[atmosphere]
Reference = 1e-9
Wavelength = 500 * %(Reference)s

[pass_through]
Label = 50% transmission
""",
    )
    result = engine.simulate(request, science, lo_model=model, diagnostics="debug")

    config = calls["constructor"]
    assert config["atmosphere"]["Wavelength"] == pytest.approx(500e-9)
    assert calls["decoded_expression"] == "500 * 1e-9"
    assert "Label" in config["pass_through"]
    config["sources_science"]["Zenith"][0] = 99
    np.testing.assert_array_equal(config["sources_science"]["Zenith"], [0, 1])
    np.testing.assert_allclose(config["sources_LO"]["Zenith"], [10, 10])
    args = calls["args"]
    np.testing.assert_allclose(args[0], [[0.0, 0.0], [1.0, 0.0]])
    np.testing.assert_allclose(args[1], [[10.0, 0.0], [-5.0, 5.0 * np.sqrt(3.0)]])
    np.testing.assert_allclose(args[2], [1000.0, 2000.0])
    np.testing.assert_allclose(args[3], [500.0, 500.0])
    assert result.diagnostics.mastsel.frame_rate.isscalar
    assert result.diagnostics.mastsel.frame_rate == 500.0 * u.Hz
    assert calls["kwargs"] == {"aNGS_FWHM_DL_mas": None, "doAll": True}
    assert result.psfs.dtype == np.float64
    assert result.psfs.shape == (2, 9, 9)
    assert np.all(np.sum(result.psfs, axis=(-2, -1)) < 1.0)
    expected_psfs = science.prediction.psfs.astype(np.float64)
    engine.apply_ctot_blur(
        expected_psfs,
        np.stack([400.0 * np.eye(2), 800.0 * np.eye(2)]) * u.nm**2,
        pixel_scale=science.prediction.pixel_scale,
        angle_to_wavefront_scale=2.0 * u.nm / u.mas,
    )
    np.testing.assert_allclose(result.psfs, expected_psfs)
    assert result.metadata is not science.prediction.metadata
    assert result.metadata.pixel_scale == 8.0 * u.mas
    np.testing.assert_allclose(result.jitter.to_value(u.mas), [np.sqrt(200.0), 20.0])
    assert result.diagnostics is not None
    np.testing.assert_array_equal(
        result.diagnostics.psfs_ho, science.prediction.psfs
    )
    np.testing.assert_array_equal(result.diagnostics.covariance.psd_valid_mask, [True, True])
    assert result.diagnostics.covariance.psd_valid_count == 2
    ctot = result.diagnostics.covariance.ctot.to_value(u.mas**2)
    np.testing.assert_array_equal(np.trace(ctot, axis1=1, axis2=2), [200, 400])
    np.testing.assert_allclose(np.linalg.det(ctot), [1e4, 4e4], rtol=1e-6)
    assert not np.any(result.diagnostics.covariance.psd_clipped)
    assert "zenithangle = 30" in result.diagnostics.mastsel.effective_ini.lower()
    assert "zenith = [0, 1]" in result.diagnostics.mastsel.effective_ini.lower()


def test_simulate_skips_blur_for_zero_mastsel_covariance(stub_mastsel) -> None:
    class FakeMavisLO:
        error = False
        mas2nm = 2.0

        def __init__(self, *, config_dict, verbose):
            pass

        def computeTotalResidualMatrix(self, *args, **kwargs):
            return np.stack([400 * np.eye(2), np.zeros((2, 2))])

    stub_mastsel(FakeMavisLO)
    science, ngs = _providers()
    result = engine.simulate(_request(), science, lo_model=_model(ngs), diagnostics="validation")

    np.testing.assert_array_equal(result.diagnostics.covariance.psd_valid_mask, [True, False])
    np.testing.assert_array_equal(result.psfs[1], science.prediction.psfs[1])
    assert result.psfs[0, 4, 4] < science.prediction.psfs[0, 4, 4]


def test_magnitude_request_resolves_the_same_flux_and_psf_as_direct_flux(stub_mastsel) -> None:
    calls: list[np.ndarray] = []

    class FakeMavisLO:
        error = False
        mas2nm = 2.0

        def __init__(self, *, config_dict, verbose: bool) -> None:
            pass

        def computeTotalResidualMatrix(
            self, *args: object, **kwargs: object
        ) -> np.ndarray:
            calls.append(np.asarray(args[2]))
            return np.stack([400.0 * np.eye(2), 800.0 * np.eye(2)])

    stub_mastsel(FakeMavisLO)
    zeropoint = 6_277_173_913.043478 * u.photon / (u.m**2 * u.s)
    magnitudes = np.array([12.0, 15.0]) * u.mag
    photometry = WFSPhotometryConfig(
        collecting_area=64 * u.m**2,
        n_channels=1.0,
        frame_rate=500.0 * u.Hz,
        zeropoint=zeropoint,
    )
    expected_flux = magnitudes_to_effective_photons_per_second(magnitudes, photometry)
    base = _request()
    science, ngs = _providers()
    model = _model(ngs, dtype=np.float64)
    ini = model.mastsel_ini.replace(
        "ZenithAngle = 0.0", "ZenithAngle = 0.0\nTelescopeDiameter = 8.0"
    )
    magnitude_request = replace(
        base,
        ngs_flux=None,
        ngs_magnitude=magnitudes,
    )
    model = replace(
        model, mastsel_ini=ini,
        ngs_magnitude_zeropoint=zeropoint,
    )
    magnitude_result = engine.simulate(
        magnitude_request,
        science,
        lo_model=model,
        diagnostics="debug",
    )
    direct_result = engine.simulate(
        replace(base, ngs_flux=expected_flux), science, lo_model=model,
        diagnostics="debug",
    )
    np.testing.assert_allclose(calls[0], expected_flux.to_value(u.photon / u.s))
    np.testing.assert_array_equal(calls[0], calls[1])
    np.testing.assert_array_equal(
        _wavefront_covariance(magnitude_result).value, _wavefront_covariance(direct_result).value
    )
    np.testing.assert_array_equal(magnitude_result.psfs, direct_result.psfs)


def test_directional_field_pairs_and_covariance_axes_reach_mastsel(
    stub_mastsel,
) -> None:
    calls: dict[str, np.ndarray] = {}
    ctot = np.array(
        [
            [[100.0, 20.0], [20.0, 400.0]],
            [[200.0, -30.0], [-30.0, 500.0]],
        ]
    )

    class FakeMavisLO:
        error = False
        mas2nm = 2.0

        def __init__(self, *_: object, **__: object) -> None:
            pass

        def computeTotalResidualMatrix(
            self, science, ngs, *_: object, **__: object
        ) -> np.ndarray:
            calls["science"] = np.asarray(science)
            calls["ngs"] = np.asarray(ngs)
            return ctot

    stub_mastsel(FakeMavisLO)
    request = replace(
        _request(),
        science_positions=[[12.0, -3.0], [-4.0, 8.0]] * u.arcsec,
        ngs_positions=[[9.0, 2.0], [-7.0, -6.0]] * u.arcsec,
    )
    science, ngs = _providers()
    directional_psfs = np.zeros((2, 33, 33), dtype=np.float32)
    directional_psfs[:, 15, 18] = 1.0
    directional_psfs[:, 21, 12] = 0.2
    science = _ScienceProvider(replace(science.prediction, psfs=directional_psfs))

    result = engine.simulate(request, science, lo_model=_model(ngs), diagnostics="debug")

    np.testing.assert_array_equal(calls["science"], [[12.0, -3.0], [-4.0, 8.0]])
    np.testing.assert_array_equal(calls["ngs"], [[9.0, 2.0], [-7.0, -6.0]])
    np.testing.assert_array_equal(_wavefront_covariance(result).to_value(u.nm**2), ctot)
    expected = blur_psfs_with_ctot(
        directional_psfs,
        ctot * u.nm**2,
        pixel_scale=8.0 * u.mas,
        angle_to_wavefront_scale=2.0 * u.nm / u.mas,
        dtype=np.float64,
    )
    np.testing.assert_array_equal(result.psfs, expected)


def test_simulate_uses_frame_rate_from_ini(stub_mastsel) -> None:
    calls: dict[str, np.ndarray] = {}

    class FakeMavisLO:
        error = False
        mas2nm = 2.0

        def __init__(self, *_: object, **__: object) -> None:
            pass

        def computeTotalResidualMatrix(self, *args: object, **__: object) -> np.ndarray:
            calls["frame_rate"] = np.asarray(args[3], dtype=float)
            return np.stack([400.0 * np.eye(2), 800.0 * np.eye(2)])

    stub_mastsel(FakeMavisLO)
    science, ngs = _providers()
    result = engine.simulate(
        _request(), science, lo_model=_model(ngs, frame_rate="250.0"),
        diagnostics="debug",
    )

    np.testing.assert_allclose(calls["frame_rate"], [250.0, 250.0])
    assert result.diagnostics.mastsel.frame_rate == 250.0 * u.Hz


@pytest.mark.parametrize("frame_rate", ["0", "-1", "nan", "invalid"])
def test_simulate_rejects_invalid_ini_frame_rate(frame_rate: str) -> None:
    science, ngs = _providers()
    with pytest.raises(ValueError, match="RTC.SensorFrameRate_LO"):
        engine.simulate(
            _request(), science, lo_model=_model(ngs, frame_rate=frame_rate),
            diagnostics="debug",
        )


def test_simulate_requires_ini_frame_rate() -> None:
    science, ngs = _providers()
    model = _model(ngs)
    model = replace(
        model,
        mastsel_ini=model.mastsel_ini.replace("SensorFrameRate_LO = 500.0\n", ""),
    )
    with pytest.raises(ValueError, match="RTC.SensorFrameRate_LO"):
        engine.simulate(_request(), science, lo_model=model, diagnostics="debug")


def test_validation_diagnostics_omit_pre_blur_psfs(
    stub_mastsel,
) -> None:
    class FakeMavisLO:
        error = False
        mas2nm = 2.0

        def __init__(self, *_: object, **__: object) -> None:
            pass

        def computeTotalResidualMatrix(self, *_: object, **__: object) -> np.ndarray:
            return np.stack([400.0 * np.eye(2), 800.0 * np.eye(2)])

    stub_mastsel(FakeMavisLO)
    science, ngs = _providers()

    result = engine.simulate(
        _request(), science, lo_model=_model(ngs),
        diagnostics="validation",
    )

    assert result.diagnostics is not None
    assert result.diagnostics.psfs_ho is None
    np.testing.assert_array_equal(result.diagnostics.covariance.psd_valid_mask, [True, True])


def test_none_diagnostics_omits_diagnostics(
    stub_mastsel,
) -> None:
    class FakeMavisLO:
        error = False
        mas2nm = 2.0

        def __init__(self, *_: object, **__: object) -> None:
            pass

        def computeTotalResidualMatrix(self, *_: object, **__: object) -> np.ndarray:
            return np.stack([400.0 * np.eye(2), 800.0 * np.eye(2)])

    stub_mastsel(FakeMavisLO)
    science, ngs = _providers()

    result = engine.simulate(
        _request(), science, lo_model=_model(ngs),
        requested_outputs=("psfs_ho", "displacement_distribution"),
    )

    assert result.diagnostics is None
    assert not result.psfs_ho.flags.writeable
    np.testing.assert_allclose(
        result.displacement_distribution.covariance.trace(axis1=-2, axis2=-1), result.jitter**2,
    )
    with pytest.raises(ValueError, match="error_breakdown requires an AOCorePsfModel"):
        engine.simulate(
            _request(), science, lo_model=_model(ngs),
            requested_outputs=("error_breakdown",),
        )


def test_rotated_roundoff_ctot_remains_active_after_conditioning(
    stub_mastsel,
) -> None:
    angle = 0.01
    rotation = np.array(
        [
            [np.cos(angle), -np.sin(angle)],
            [np.sin(angle), np.cos(angle)],
        ]
    )
    raw_ctot = rotation @ np.diag([-0.5e-9, 20000.0]) @ rotation.T

    class FakeMavisLO:
        error = False
        mas2nm = 2.0

        def __init__(self, *_: object, **__: object) -> None:
            pass

        def computeTotalResidualMatrix(self, *_: object, **__: object) -> np.ndarray:
            return np.stack([raw_ctot, raw_ctot])

    stub_mastsel(FakeMavisLO)
    science, ngs = _providers()

    result = engine.simulate(
        _request(),
        science,
        lo_model=_model(ngs, dtype=np.float64),
        diagnostics="validation",
    )

    np.testing.assert_array_equal(result.diagnostics.covariance.psd_clipped, [True, True])
    assert result.diagnostics is not None
    np.testing.assert_array_equal(result.diagnostics.covariance.psd_valid_mask, [True, True])
    assert not np.array_equal(result.psfs, science.prediction.psfs)


def test_condition_ctot_distinguishes_numerical_and_material_negative_eigenvalues() -> (
    None
):
    numerical = np.array([[[-0.5e-9, 0.0], [0.0, 2.0]]]) * u.nm**2
    conditioned, clipped = engine.condition_ctot(numerical)
    np.testing.assert_allclose(
        conditioned.to_value(u.nm**2), [[[0.0, 0.0], [0.0, 2.0]]]
    )
    np.testing.assert_array_equal(clipped, [True])

    material = np.array([[[-1.0, 0.0], [0.0, 2.0]]]) * u.nm**2
    with pytest.raises(ValueError, match="materially non-positive-semidefinite"):
        engine.condition_ctot(material, policy="error")
    conditioned, clipped = engine.condition_ctot(material, policy="clip")
    np.testing.assert_allclose(
        conditioned.to_value(u.nm**2), [[[0.0, 0.0], [0.0, 2.0]]]
    )
    np.testing.assert_array_equal(clipped, [True])


def test_ctot_blur_preserves_zero_and_allows_finite_field_spill() -> None:
    psfs = np.zeros((2, 9, 9), dtype=np.float32)
    psfs[:, 0, 0] = np.array([2.0, 5.0], dtype=np.float32)
    original = psfs.copy()
    engine.apply_ctot_blur(
        psfs,
        np.zeros((2, 2, 2)) * u.nm**2,
        pixel_scale=4.0 * u.mas,
        angle_to_wavefront_scale=2.0 * u.nm / u.mas,
    )
    np.testing.assert_allclose(psfs, original)

    engine.apply_ctot_blur(
        psfs,
        np.stack([400.0 * np.eye(2), 800.0 * np.eye(2)]) * u.nm**2,
        pixel_scale=4.0 * u.mas,
        angle_to_wavefront_scale=2.0 * u.nm / u.mas,
    )
    flux = np.sum(psfs, axis=(-2, -1))
    assert np.all(flux > 0.0)
    assert np.all(flux < np.array([2.0, 5.0]))


def test_public_blur_matches_engine_without_mutating_external_psfs() -> None:
    psfs = np.zeros((2, 9, 9), dtype=np.float32)
    psfs[:, 0, 0] = [2.0, 5.0]
    original = psfs.copy()
    ctot = np.stack([400.0 * np.eye(2), np.zeros((2, 2))]) * u.nm**2
    expected = psfs.copy()
    engine.apply_ctot_blur(
        expected,
        ctot,
        pixel_scale=4.0 * u.mas,
        angle_to_wavefront_scale=2.0 * u.nm / u.mas,
    )

    actual = blur_psfs_with_ctot(
        psfs,
        ctot,
        pixel_scale=4.0 * u.mas,
        angle_to_wavefront_scale=2.0 * u.nm / u.mas,
    )

    np.testing.assert_array_equal(actual, expected)
    np.testing.assert_array_equal(psfs, original)
    assert actual.dtype == psfs.dtype


def test_public_blur_rejects_unconditioned_ctot() -> None:
    psfs = np.ones((1, 9, 9), dtype=np.float32)
    with pytest.raises(ValueError, match="already be positive semidefinite"):
        blur_psfs_with_ctot(
            psfs,
            np.array([[[-1.0, 0.0], [0.0, 2.0]]]) * u.nm**2,
            pixel_scale=4.0 * u.mas,
            angle_to_wavefront_scale=2.0 * u.nm / u.mas,
        )
    with pytest.raises(ValueError, match="symmetric"):
        blur_psfs_with_ctot(
            psfs,
            np.array([[[2.0, 1.0], [0.0, 2.0]]]) * u.nm**2,
            pixel_scale=4.0 * u.mas,
            angle_to_wavefront_scale=2.0 * u.nm / u.mas,
        )


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_gaussian_otf_rejects_invalid_covariances_and_has_unit_dc(dtype):
    with pytest.raises(ValueError, match="positive semidefinite"):
        image_plane_gaussian_otf(np.diag([-1.0, 1.0]), (18, 18), dtype=dtype)
    with pytest.raises(ValueError, match="symmetric"):
        image_plane_gaussian_otf(
            np.array([[1.0, 0.4], [0.0, 1.0]]), (18, 18), dtype=dtype
        )
    with pytest.raises(ValueError, match="real"):
        image_plane_gaussian_otf(np.eye(2) * 1j, (18, 18), dtype=dtype)

    covariance = np.array([[1.0, 0.4], [0.4, 2.0]])
    transfer = image_plane_gaussian_otf(covariance, (18, 18), dtype=dtype)
    assert transfer[0, 0] == 1
    assert np.max(np.abs(transfer)) <= 1


def test_finite_field_otf_applies_mean_shift_without_renormalizing() -> None:
    psfs = np.zeros((1, 9, 9), dtype=np.float64)
    psfs[0, 4, 4] = 2.0
    psfs[0, 2, 5] = 0.5
    psfs[0, 6, 3] = 0.25
    otf = image_plane_gaussian_otf(
        np.zeros((2, 2)),
        (18, 18),
        mean_shift_pix=np.array([2.0, -1.0]),
        dtype=np.float64,
    )
    apply_finite_fov_otfs(psfs, otf[None])

    expected = np.zeros_like(psfs)
    expected[0, 3, 6] = 2.0
    expected[0, 1, 7] = 0.5
    expected[0, 5, 5] = 0.25
    np.testing.assert_allclose(psfs, expected, rtol=0.0, atol=2.0e-7)


def test_directional_covariance_blurs_x_columns_and_y_rows() -> None:
    yy, xx = np.indices((65, 65), dtype=float)
    psfs = np.zeros((1, 65, 65), dtype=np.float32)
    psfs[0] = np.exp(
        -((xx - 34.0) ** 2 + (yy - 29.0) ** 2) / (2.0 * 1.7**2)
    ) + 0.2 * np.exp(-((xx - 28.0) ** 2 + (yy - 36.0) ** 2) / (2.0 * 1.7**2))
    ctot_xy = np.array([[[4.0, 1.2], [1.2, 1.0]]])

    blurred = blur_psfs_with_ctot(
        psfs,
        ctot_xy * u.nm**2,
        pixel_scale=1.0 * u.mas,
        angle_to_wavefront_scale=1.0 * u.nm / u.mas,
    )

    def moments(image: np.ndarray) -> np.ndarray:
        weights = image / image.sum()
        dx = xx - np.sum(weights * xx)
        dy = yy - np.sum(weights * yy)
        return np.array(
            [
                [np.sum(weights * dx * dx), np.sum(weights * dx * dy)],
                [np.sum(weights * dx * dy), np.sum(weights * dy * dy)],
            ]
        )

    np.testing.assert_allclose(
        moments(blurred[0]) - moments(psfs[0]), ctot_xy[0], atol=2.0e-4
    )
