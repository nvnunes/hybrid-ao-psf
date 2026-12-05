import ast
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from ao_core.io.ini import IniSource, parse_ini
from ao_core.models.config import AtmosphereConfig
from astropy import units as u

from hybrid_ao_psf import (
    MastselPsfModel,
    NonPsdPolicy,
    load_configuration,
    load_model_configuration,
)
from hybrid_ao_psf.mastsel import model as mastsel_model


def _write_config(
    path: Path,
    *,
    flux: str = "[1000, 2000]",
    hybrid_extra: str = "",
) -> None:
    (path.parent / "science.pkl").touch()
    (path.parent / "ngs.pkl").touch()
    path.write_text(
        f"""[telescope]
TelescopeDiameter = 8.0
ZenithAngle = 30.0

[sources_science]
Wavelength = [1.65e-6]
Zenith = [0.0, 2.0]
Azimuth = [0.0, 90.0]

[sources_LO]
Wavelength = [710e-9]
Zenith = [10.0, 20.0]
Azimuth = [0.0, 180.0]

[sensor_LO]
NumberLenslets = [1, 1]

[RTC]
SensorFrameRate_LO = 500.0

[hybrid]
science_psf_file = science.pkl
ngs_metric_file = ngs.pkl
ngs_flux_photon_per_s = {flux}
non_psd_policy = clip
{hybrid_extra}
""",
        encoding="utf-8",
    )


@pytest.mark.parametrize(
    ("science_path", "bank_path", "expected_ho", "expected_lo"),
    [
        (True, True, "interpolated", "precomputed"),
        (False, True, "analytical", "precomputed"),
        (True, False, "interpolated", "analytical"),
        (False, False, "analytical", "analytical"),
    ],
)
def test_infers_ho_and_lo_independently(tmp_path, science_path, bank_path, expected_ho, expected_lo):
    ini = tmp_path / "hybrid.ini"
    lines = ["[hybrid]", "[sources_LO]", "MagnitudeZeropoint = 1e10"]
    if science_path:
        (tmp_path / "science.pkl").touch()
        lines.insert(1, "ScienceHOPSFPath = science.pkl")
    if bank_path:
        lines.insert(1, "PrecomputedModelPath = fits")
    ini.write_text("\n".join(lines))
    configuration = load_model_configuration(ini)
    assert (configuration.ho_model, configuration.lo_model) == (expected_ho, expected_lo)
    if science_path:
        overridden = load_model_configuration(ini, ho_model="analytical")
        assert overridden.science_psf_file is None
        assert overridden.ho_model == "analytical"
        assert overridden.lo_model == expected_lo


@pytest.mark.parametrize("lo_model", ["analytical", "precomputed", "mastsel"])
def test_p3_science_selects_native_optics_independently_of_lo(tmp_path, lo_model):
    path = tmp_path / "hybrid.ini"
    (tmp_path / "ngs.pkl").touch()
    path.write_text(
        "[sensor_science]\nPixelScale = 7\nFieldOfView = 192\n"
        "[sources_LO]\nMagnitudeZeropoint = 1e10\n"
        "[hybrid]\nScienceHOPSFPath = unused.pkl\n"
        "NGSHOPSFPath = ngs.pkl\nNGSMetricsPath = ngs.pkl\n"
        "PrecomputedModelPath = fits\n"
    )

    configuration = load_model_configuration(path, ho_model="p3", lo_model=lo_model)

    assert configuration.ho_model == "p3"
    assert configuration.lo_model == lo_model
    assert configuration.science_psf_file is None
    assert configuration.ho_configuration is None
    assert parse_ini(configuration.p3_ini).getint("sensor_science", "FieldOfView") == 192


@pytest.mark.parametrize("section", ["DM_science", "RTC_science"])
def test_p3_science_rejects_a_second_correction_stage(tmp_path, section):
    path = tmp_path / "hybrid.ini"
    path.write_text(f"[sensor_science]\nFieldOfView = 192\n[{section}]\n")
    with pytest.raises(ValueError, match="single-stage"):
        load_model_configuration(path, ho_model="p3", lo_model="mastsel")


@pytest.mark.parametrize("retain_text", [False, True])
def test_model_configuration_uses_resolved_native_settings(retain_text):
    text = "[telescope]\nTelescopeDiameter=8\n"
    parser = parse_ini(text)
    parser["telescope"]["TelescopeDiameter"] = "9"
    source = IniSource(parser=parser, text=text if retain_text else None)
    configuration = load_model_configuration(source, lo_model="mastsel")
    assert parse_ini(configuration.mastsel_ini).getfloat("telescope", "TelescopeDiameter") == 9
    if retain_text:
        assert configuration.base_config == text


@pytest.mark.parametrize("shared_library_keys", [False, True])
def test_load_configuration_resolves_paths_and_cartesian_coordinates(
    tmp_path: Path, shared_library_keys: bool,
) -> None:
    path = tmp_path / "case" / "simulation.ini"
    path.parent.mkdir()
    _write_config(path)
    if shared_library_keys:
        path.write_text(
            path.read_text()
            .replace("science_psf_file", "ScienceHOPSFPath")
            .replace("ngs_metric_file", "NGSMetricsPath")
        )

    configuration = load_configuration(path, lo_model="mastsel")

    assert configuration.source == path.resolve()
    assert configuration.science_psf_file == (path.parent / "science.pkl").resolve()
    assert configuration.ngs_metric_file == (path.parent / "ngs.pkl").resolve()
    np.testing.assert_allclose(
        configuration.request.science_positions.to_value(u.arcsec),
        [[0.0, 0.0], [0.0, 2.0]],
        atol=1e-14,
    )
    np.testing.assert_allclose(
        configuration.request.ngs_positions.to_value(u.arcsec),
        [[10.0, 0.0], [-20.0, 0.0]],
        atol=1e-14,
    )
    assert configuration.request.wavelength.to_value(u.um) == pytest.approx(1.65)
    assert configuration.non_psd_policy is NonPsdPolicy.CLIP
    assert "[hybrid]" not in configuration.mastsel_ini.lower()
    assert "[telescope]" in configuration.mastsel_ini
    assert "SensorFrameRate_LO = 500.0" in configuration.mastsel_ini
    assert not hasattr(configuration.request, "lo_frame_rate")


def test_library_paths_use_the_embedded_ini_directory(tmp_path):
    ini = tmp_path / "hybrid.ini"
    _write_config(ini)
    science = tmp_path / "science.pkl"
    source = IniSource(parser=parse_ini(ini.read_text()), path=ini)
    ini.unlink()

    config = load_model_configuration(source, lo_model="mastsel")
    assert config.science_psf_file == science
    assert config.ngs_metric_file == tmp_path / "ngs.pkl"
    config.ngs_metric_file.unlink()
    with pytest.raises(FileNotFoundError, match="ngs_metric_file"):
        load_model_configuration(source, lo_model="mastsel")


def test_load_mastsel_magnitudes_with_supplied_zeropoint(tmp_path):
    path = tmp_path / "simulation.ini"
    _write_config(path)
    text = path.read_text().replace(
        "ngs_flux_photon_per_s = [1000, 2000]",
        "",
    ).replace(
        "[sensor_LO]",
        "Magnitude = [12, 15]\nMagnitudeZeropoint = 2e10\n\n[sensor_LO]",
    )
    path.write_text(text)
    configuration = load_configuration(path, lo_model="mastsel")
    batch = load_model_configuration(path, lo_model="mastsel")
    assert batch.mastsel_ini == configuration.mastsel_ini
    assert batch.ngs_magnitude_zeropoint == configuration.ngs_magnitude_zeropoint
    assert configuration.base_config == text
    assert configuration.ngs_magnitude_zeropoint == 2e10 * u.photon / (u.m**2 * u.s)
    np.testing.assert_array_equal(configuration.request.ngs_magnitude.value, [12.0, 15.0])


def test_checksum_follows_native_wind_psd_path(tmp_path, monkeypatch):
    from mastsel import mavisLO

    _write_config(tmp_path / "simulation.ini")
    monkeypatch.setattr(mavisLO, "PATH_P3", str(tmp_path))
    path = tmp_path / "aoSystem" / "wind.fits"
    path.parent.mkdir()
    path.write_bytes(b"first")
    ini = tmp_path / "simulation.ini"
    ini.write_text(ini.read_text().replace("[telescope]", "[telescope]\nwindPsdFile = 'aoSystem/wind.fits'"))
    config = load_model_configuration(ini, lo_model="mastsel")
    standalone = load_configuration(ini, lo_model="mastsel")
    assert standalone.mastsel_ini == config.mastsel_ini
    assert ast.literal_eval(parse_ini(config.mastsel_ini)["telescope"]["windPsdFile"]) == str(path)
    original = config.prediction_inputs_checksum()
    path.write_bytes(b"other")
    assert config.prediction_inputs_checksum() != original
    path.unlink()
    with pytest.raises(FileNotFoundError):
        config.prediction_inputs_checksum()


def test_load_configuration_rejects_ngs_flux_shape(tmp_path: Path) -> None:
    path = tmp_path / "simulation.ini"
    _write_config(path, flux="[1000]")

    with pytest.raises(ValueError, match="must match sources_LO"):
        load_configuration(path, lo_model="mastsel")


def test_load_configuration_rejects_independent_pixel_scale(tmp_path: Path) -> None:
    path = tmp_path / "simulation.ini"
    _write_config(path, hybrid_extra="pixel_scale_mas = 4.0")

    with pytest.raises(ValueError, match="science PSF file owns the pixel scale"):
        load_configuration(path, lo_model="mastsel")


def test_previous_interpolator_path_keys_still_load(tmp_path: Path) -> None:
    path = tmp_path / "simulation.ini"
    _write_config(path)
    text = path.read_text().replace("science_psf_file", "science_psf_artifact")
    path.write_text(text.replace("ngs_metric_file", "ngs_metric_artifact"))
    configuration = load_configuration(path, lo_model="mastsel")
    assert configuration.science_psf_file == (tmp_path / "science.pkl").resolve()
    assert configuration.ngs_metric_file == (tmp_path / "ngs.pkl").resolve()


@pytest.mark.parametrize(("key", "error_key"), [
    ("science_psf_artifact", "science_psf_file"),
    ("ScienceHOPSFPath", "ScienceHOPSFPath"),
    ("NGSMetricsPath", "NGSMetricsPath"),
])
def test_conflicting_interpolator_path_is_rejected(
    tmp_path: Path, key: str, error_key: str,
) -> None:
    path = tmp_path / "simulation.ini"
    _write_config(path, hybrid_extra=f"{key} = other.pkl")
    with pytest.raises(ValueError, match=rf"Conflicting hybrid\.{error_key}"):
        load_configuration(path, lo_model="mastsel")


def test_mastsel_model_parses_once_and_isolates_each_run(tmp_path, monkeypatch):
    path = tmp_path / "simulation.ini"
    _write_config(path)
    configuration = load_configuration(path, lo_model="mastsel")
    parse = mastsel_model.parse_ini
    parsed = []

    def record_parse(text):
        parsed.append(text)
        return parse(text)

    monkeypatch.setattr(mastsel_model, "parse_ini", record_parse)
    model = MastselPsfModel(
        mastsel_ini=configuration.mastsel_ini + "\n[atmosphere]\nSeeing = 0.6\n",
        ngs_magnitude_zeropoint=configuration.ngs_magnitude_zeropoint,
        ngs_metrics=SimpleNamespace(evaluate=lambda **kwargs: None),
    )
    request = configuration.request
    atmosphere = AtmosphereConfig(fried_parameter=17.3456789 * u.cm, wind_speeds=[7, 13] * u.m / u.s)
    first = model._observation_ini(replace(request, atmosphere=atmosphere))
    assert first["atmosphere"]["r0_Value"] == "0.173457"
    assert first["atmosphere"]["WindSpeed"] == "[7,13]"
    assert "Seeing" not in first["atmosphere"]
    first["RTC"]["SensorFrameRate_LO"] = "100"
    second = model._observation_ini(request)
    rate, _, _ = model._observation_photometry(request, second)
    assert dict(second["atmosphere"]) == {"Seeing": "0.6"}
    assert parsed == [model.mastsel_ini]
    assert second["RTC"]["SensorFrameRate_LO"] == "500.0"
    assert rate == 500 * u.Hz

    override = configuration.mastsel_ini.replace(
        "SensorFrameRate_LO = 500.0", "SensorFrameRate_LO = 200"
    )
    edited = replace(model, mastsel_ini=override)
    rate, _, _ = edited._observation_photometry(request, edited._observation_ini(request))
    assert rate == 200 * u.Hz
    assert parsed == [model.mastsel_ini, edited.mastsel_ini]
