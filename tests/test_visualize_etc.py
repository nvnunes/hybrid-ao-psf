"""Exercise the optional ETC capability and its aperture plot reductions."""

import base64
import importlib
import json
import sys
from io import BytesIO
from pathlib import Path
from runpy import run_path
from types import SimpleNamespace
from wsgiref.util import setup_testing_defaults
from zipfile import ZipFile

import numpy as np
import pytest
from astropy import units as u


@pytest.fixture
def backend(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).parents[1] / "visualize/backend"))
    return importlib.import_module("server"), importlib.import_module("exposure")


@pytest.mark.parametrize("selected", ["mps", "cpu"])
def test_etc_backend_passes_only_cubesim_backends_to_dispatch(
    backend, monkeypatch, selected
):
    _, exposure = backend

    def fastest_backend(supported):
        assert supported == ("simple", "cpu", "mps")
        return selected

    monkeypatch.setattr(exposure, "fastest_backend", fastest_backend)
    etc = SimpleNamespace(supported_backends=("simple", "cpu", "mps"))
    assert exposure._etc_backend(etc) == selected
    assert exposure._etc_backend(SimpleNamespace()) is None


def test_server_requires_ao_core_dispatch_without_cubesim(backend, monkeypatch):
    server, _ = backend
    monkeypatch.setitem(sys.modules, "cubesim", None)
    monkeypatch.setitem(sys.modules, "ao_core.dispatch", None)
    monkeypatch.delitem(sys.modules, "exposure")

    with pytest.raises(ModuleNotFoundError, match=r"ao_core\.dispatch"):
        run_path(server.__file__)


def test_catalog_advertises_etc_only_when_installed(backend, tmp_path, monkeypatch):
    server, _ = backend
    profile = tmp_path / "Demo/Median"
    profile.mkdir(parents=True)
    (profile / "hybrid.ini").touch()
    instrument = tmp_path / "Demo/etc"
    instrument.mkdir()
    (instrument / "etc.ini").write_text(
        "[scale.50mas]\nspaxels_x=4\nspaxels_y=3\nspaxel_scale=50\n"
        "[disperser.r3000]\nresolving_power=3000\npixels_per_resolution_element=2\n"
        "[disperser.r3000.hk]\nwavelength_min=1.6\nwavelength_max=2.4\n"
        "[atmosphere.standard]\nairmass=1.0\npwv=1.6\n",
        encoding="utf-8",
    )

    def catalog():
        app = server.create_app(tmp_path)
        environ = {}
        setup_testing_defaults(environ)
        environ["PATH_INFO"] = "/api/catalog"
        status = []
        result = json.loads(
            b"".join(app(environ, lambda value, headers: status.append(value)))
        )
        assert status == ["200 OK"]
        return result["systems"][0]

    monkeypatch.setitem(sys.modules, "cubesim", None)
    assert catalog() == {"id": "Demo", "profiles": ["Median"]}
    monkeypatch.setitem(sys.modules, "cubesim", SimpleNamespace())
    etc = catalog()["etc"]
    assert etc == {
        "scales": [{"id": "50mas", "spaxel_mas": 50, "width": 4, "height": 3}],
        "dispersers": [
            {
                "id": "r3000.hk",
                "resolving_power": 3000,
                "wavelength_um": [1.6, 2.4],
                "channel_width_nm": pytest.approx(1 / 3),
            }
        ],
        "atmospheres": [{"id": "standard", "airmass": 1.0, "pwv_mm": 1.6}],
    }
    (instrument / "etc.ini").unlink()
    assert catalog() == {"id": "Demo", "profiles": ["Median"]}


@pytest.mark.parametrize("supports_new", [True, False])
def test_etc_templates_are_reused_by_configuration(
    backend, tmp_path, monkeypatch, supports_new
):
    server, exposure = backend
    for system in ("Demo", "Other"):
        root = tmp_path / system
        (root / "Median").mkdir(parents=True)
        (root / "Median/hybrid.ini").touch()
        (root / "etc").mkdir()
        (root / "etc/etc.ini").touch()
    monkeypatch.setattr(exposure, "instrument_options", lambda ini: {})
    monkeypatch.setattr(
        server.Profile,
        "load",
        lambda path: SimpleNamespace(simulate=lambda request: None),
    )
    configurations = []

    class LegacyEtc:
        def __init__(self, root):
            self.system = root.parent.name
            self.targets = []

        def configure(self, *, scale, disperser, atmosphere):
            self.configuration = (self.system, scale, disperser, atmosphere)
            configurations.append(self.configuration)

    class Etc(LegacyEtc):
        def new(self):
            return SimpleNamespace(configuration=self.configuration, targets=[])

    monkeypatch.setitem(
        sys.modules, "cubesim", SimpleNamespace(Etc=Etc if supports_new else LegacyEtc)
    )

    def calculate(cubesim, new_etc, options, observation, science, *, remember):
        etc = new_etc(*observation["configuration"])
        assert not etc.targets
        etc.targets.append(observation)
        return {"configuration": etc.configuration}

    monkeypatch.setattr(exposure, "calculate", calculate)
    app = server.create_app(tmp_path)

    def request(system, scale, disperser, atmosphere):
        body = json.dumps(
            {
                "system": system,
                "profile": "Median",
                "configuration": [scale, disperser, atmosphere],
            }
        ).encode()
        environ = {}
        setup_testing_defaults(environ)
        environ.update(
            PATH_INFO="/api/etc", REQUEST_METHOD="POST", CONTENT_LENGTH=str(len(body))
        )
        environ["wsgi.input"] = BytesIO(body)
        statuses = []
        result = json.loads(
            b"".join(app(environ, lambda value, headers: statuses.append(value)))
        )
        assert statuses == ["200 OK"]
        assert result["configuration"] == [system, scale, disperser, atmosphere]

    first = ("Demo", "50mas", "r3000.hk", "standard")
    request(*first)
    request(*first)
    assert configurations == [first] * (1 if supports_new else 2)
    request("Demo", "100mas", "r3000.hk", "standard")
    request("Demo", "50mas", "r8000.h", "standard")
    request("Demo", "50mas", "r3000.hk", "high")
    request("Other", "50mas", "r3000.hk", "standard")
    request(*first)
    assert configurations.count(first) == (2 if supports_new else 3)
    assert len(configurations) == (6 if supports_new else 7)


@pytest.mark.parametrize(
    ("api", "stamp_flux", "expected"),
    [
        ("legacy", 0.8, ()),
        ("full_flux", 0.8, (1.0,)),
        ("halo", 0.8, (1.0, True)),
        ("halo", 1 - 1e-7, (1.0, False)),
        ("halo", 1.0, (1.0, False)),
    ],
)
def test_etc_expands_halo_when_supported_and_flux_is_missing(
    backend, api, stamp_flux, expected
):
    _, exposure = backend
    psf = np.array([[stamp_flux]])
    scale = 10 * u.mas
    calls = []

    def legacy(data, *, pixel_scale):
        calls.append((data, pixel_scale, ()))

    def full_flux(data, *, pixel_scale, full_flux):
        calls.append((data, pixel_scale, (full_flux,)))

    def halo(data, *, pixel_scale, full_flux, extrapolate_halo=False):
        calls.append((data, pixel_scale, (full_flux, extrapolate_halo)))

    setters = {"legacy": legacy, "full_flux": full_flux, "halo": halo}
    etc = SimpleNamespace(set_psf=setters[api])
    exposure._set_psf(etc, psf, pixel_scale=scale, full_flux=1.0)

    [(data, pixel_scale, options)] = calls
    assert data is psf
    assert pixel_scale == scale
    assert options == expected


def test_download_registry_isolates_calculations_and_expires_idle_entries(
    backend, monkeypatch
):
    server, _ = backend
    downloads = importlib.import_module("downloads")
    clock = [0]
    monkeypatch.setattr(downloads, "monotonic", lambda: clock[0])
    registry = server.CalculationDownloads(limit=2, idle_seconds=10)
    first = registry.remember("first result", "first sample")
    second = registry.remember("second result", "second sample")
    assert first != second
    assert registry.get(second) == ("second result", "second sample")

    clock[0] = 2
    assert registry.get(first) == ("first result", "first sample")
    third = registry.remember("third result", "third sample")
    assert registry.get(second) is None
    assert registry.get(third) == ("third result", "third sample")

    clock[0] = 12
    assert registry.get(first) is None
    assert registry.get(third) is None


@pytest.mark.parametrize("disconnect", [False, True])
def test_download_streams_two_native_files_and_closes_temporary_archive(
    backend, tmp_path, monkeypatch, disconnect
):
    server, _ = backend
    downloads = importlib.import_module("downloads")
    staging = tmp_path / "staging"
    staging.mkdir()
    monkeypatch.setattr(downloads, "_TEMP_ROOT", staging)
    profile = tmp_path / "Demo/Median"
    profile.mkdir(parents=True)
    (profile / "hybrid.ini").touch()
    monkeypatch.setitem(sys.modules, "cubesim", None)

    files = {
        "signals.fits": b"calculation" * 500_000,
        "mock.fits": b"sample" * 700_000,
    }
    saved = []

    def save(path):
        assert path.parent.parent == staging
        path.write_bytes(files[path.name])
        saved.append(path)

    registry = server.CalculationDownloads()
    token = registry.remember(SimpleNamespace(save=save), SimpleNamespace(save=save))
    monkeypatch.setattr(server, "CalculationDownloads", lambda: registry)
    app = server.create_app(tmp_path)

    def request(query):
        environ = {}
        setup_testing_defaults(environ)
        environ.update(PATH_INFO="/api/etc/download", QUERY_STRING=query)
        responses = []
        body = app(
            environ, lambda status, headers: responses.append((status, dict(headers)))
        )
        return *responses[0], body

    status, _, body = request("calculation=unknown")
    assert status == "404 Not Found"
    assert "Calculate" in json.loads(b"".join(body))["error"]
    status, _, body = request(f"calculation={token}&check=1")
    assert status == "200 OK"
    assert json.loads(b"".join(body)) == {"available": True}
    assert saved == []

    status, headers, body = request(f"calculation={token}")
    assert status == "200 OK"
    assert headers["Content-Type"] == "application/zip"
    assert headers["Content-Disposition"] == 'attachment; filename="data.zip"'
    assert [path.name for path in saved] == list(files)
    assert not any(path.exists() for path in saved)
    assert not body.filelike.closed
    try:
        if disconnect:
            assert next(iter(body)).startswith(b"PK")
        else:
            archive_bytes = b"".join(body)
            assert len(archive_bytes) == int(headers["Content-Length"])
            with ZipFile(BytesIO(archive_bytes)) as archive:
                assert archive.namelist() == list(files)
                for name, contents in files.items():
                    assert archive.read(name) == contents
    finally:
        body.close()
    assert body.filelike.closed
    assert list(staging.iterdir()) == []


def test_select_disperser_maps_resolving_power_to_band(backend):
    _, exposure = backend
    bands = [
        {"id": "r3000.jh", "resolving_power": 3000, "wavelength_um": [1.25, 1.8]},
        {"id": "r3000.hk", "resolving_power": 3000, "wavelength_um": [1.63, 2.35]},
        {"id": "r8000.h", "resolving_power": 8000, "wavelength_um": [1.5, 1.706]},
        {"id": "r8000.k", "resolving_power": 8000, "wavelength_um": [2.11, 2.379]},
    ]
    assert (
        exposure._select_disperser(bands, {"resolving_power": 3000}, 1.65) is bands[0]
    )
    assert (
        exposure._select_disperser(bands, {"resolving_power": 3000}, 1.75) is bands[1]
    )
    assert exposure._select_disperser(bands, {"resolving_power": 8000}, 2.2) is bands[3]
    assert (
        exposure._select_disperser(bands, {"disperser": "r3000.jh"}, 1.75) is bands[0]
    )
    with pytest.raises(ValueError, match="no band that covers"):
        exposure._select_disperser(bands, {"resolving_power": 8000}, 1.9)


@pytest.mark.parametrize(
    ("band", "power", "dispersion", "inclination", "fwhm", "rotation_margin"),
    [
        ([1.63, 2.35], 3000, 40, None, 0.000958020707, 0),
        ([2.11, 2.379], 8000, 40, 0, 0.000745994558, 0),
        ([2.11, 2.379], 8000, 80, 53, 0.001410633040, 0.001054928680),
    ],
)
def test_spectrum_window_uses_instrumental_and_intrinsic_widths(
    backend, band, power, dispersion, inclination, fwhm, rotation_margin
):
    _, exposure = backend
    velocity = (
        None
        if inclination is None
        else SimpleNamespace(
            maximum_velocity=180 * u.km / u.s, inclination=inclination * u.deg
        )
    )
    line = exposure._spectrum_line(
        2.2, dispersion, {"wavelength_um": band, "resolving_power": power}, velocity
    )
    assert line == pytest.approx(
        {"center_um": 2.2, "fwhm_um": fwhm, "rotation_margin_um": rotation_margin}
    )


@pytest.mark.parametrize(
    ("center", "size", "start"),
    [(19.5, 3, 19), (19.5, 4, 18), (19.5, 40, 0), (5.51, 2, 5), (5.51, 3, 5)],
)
def test_aperture_selects_the_closest_whole_pixel_window(backend, center, size, start):
    _, exposure = backend
    assert exposure._aperture_start(center, size) == start


def test_dragged_spatial_origin_uses_display_coordinates_and_fits_field(backend):
    _, exposure = backend
    scale = {"width": 12, "height": 9}
    assert exposure._spatial_aperture_start(None, scale, 3, 4) == (3, 5)
    assert exposure._spatial_aperture_start([2, 1], scale, 3, 4) == (4, 2)
    with pytest.raises(ValueError, match="fit inside the IFU"):
        exposure._spatial_aperture_start([10, 1], scale, 3, 4)
    with pytest.raises(ValueError, match="nonnegative spaxel indices"):
        exposure._spatial_aperture_start([2.5, 1], scale, 3, 4)


@pytest.mark.parametrize(
    ("zenith_deg", "expected"), [(0, "low-dry"), (35, "low-dry"), (40, "mid-dry")]
)
def test_sky_preset_chooses_nearest_airmass_then_lowest_pwv(
    backend, zenith_deg, expected
):
    _, exposure = backend
    presets = [
        {"id": "low-wet", "airmass": 1.0, "pwv_mm": 2.0},
        {"id": "mid-wet", "airmass": 1.5, "pwv_mm": 4.0},
        {"id": "high", "airmass": 2.0, "pwv_mm": 0.5},
        {"id": "low-dry", "airmass": 1.0, "pwv_mm": 1.0},
        {"id": "mid-dry", "airmass": 1.5, "pwv_mm": 3.0},
    ]
    assert exposure._sky_preset(presets, zenith_deg) == expected


@pytest.mark.parametrize(("neighbor_peak", "shared_peak"), [(1, 32), (30, 60)])
def test_plot_reductions_use_the_resolved_aperture(backend, neighbor_peak, shared_peak):
    _, exposure = backend
    signal = np.ones((3, 4, 5))
    signal[0, 2, 2] = 20
    signal[2, 0, 3:5] = [25, 50]
    signal[1, 3, 3:5] = [16, 16]
    signal[1, 2:4, 0] = neighbor_peak
    sky = np.broadcast_to(np.arange(10, 15), signal.shape).copy()
    sky[1, 2, :] = 100
    variance = np.full(signal.shape, 4.0)
    variance[2, 0, 3:5] = 100
    mask = np.zeros(signal.shape, dtype=bool)
    mask[0, 1:3, 1:3] = True
    observation = np.zeros_like(signal)
    observation[0, 2, 1:3] = [-6, -2]
    observation[1, 0, 2] = -20
    observation[2, 0, 1:3] = [2, 3]
    observation[2, 2, 1] = -1
    observation[:, :, 0] = 30
    observation[1, 3, 3:5] = [17, 40]
    sample_calls = []

    def sample():
        sample_calls.append(None)
        return SimpleNamespace(data=observation * u.electron, seed=123)

    result = SimpleNamespace(
        apertures=[SimpleNamespace(mask=mask)],
        signals=SimpleNamespace(
            target=signal * u.electron,
            sky=sky * u.electron,
            thermal=np.full_like(signal, 5.0) * u.electron,
            dark=np.full_like(signal, 0.5) * u.electron,
        ),
        variances=SimpleNamespace(
            target=signal * u.electron**2,
            total=variance * u.electron**2,
            sky=np.broadcast_to([6.75, 0.75, 0.75, 2.75, 8.75], signal.shape)
            * u.electron**2,
            thermal=np.full_like(signal, 0.25) * u.electron**2,
            dark=np.full_like(signal, 0.5) * u.electron**2,
            read=np.full_like(signal, 0.5) * u.electron**2,
        ),
        options=SimpleNamespace(spaxel_scale=50 * u.mas),
        wavelength=np.array([1, 2, 3, 4, 5]) * u.um,
        sample=sample,
    )
    mock_sample = result.sample()
    line = {"center_um": 2.25, "fwhm_um": 0.65, "rotation_margin_um": 0.0}
    plots = exposure._plots(
        result, mock_sample, line, interactive=True, centered_channel=1
    )
    image = plots["snr_map"]
    spectrum = plots["spectrum"]
    assert image["width"] == 4
    assert image["height"] == 3
    assert image["aperture"] == [1, 2, 2, 1]
    assert image["peak_snr"] == pytest.approx(shared_peak / np.sqrt(8))
    assert base64.b64decode(image["pixels"])[2 * 4 + 2] == round(
        255 * (21 / shared_peak) ** 0.32
    )
    assert spectrum["aperture_um"] == [1.5, 3.5]
    assert spectrum["snr"] == pytest.approx(np.array([2, 2, 21, 2, 2]) / np.sqrt(8))
    assert spectrum["signal_electrons"] == {
        "target": [2, 2, 21, 2, 2],
        "sky": [20, 22, 24, 26, 28],
        "thermal": [10, 10, 10, 10, 10],
        "dark": [1, 1, 1, 1, 1],
    }
    assert spectrum["observation_electrons"] == [60, -6, -2, 0, 0]
    noise = spectrum["noise_electrons"]
    assert noise["target"] == pytest.approx(np.sqrt([2, 2, 21, 2, 2]))
    assert noise["sky"] == pytest.approx(np.sqrt([13.5, 1.5, 1.5, 5.5, 17.5]))
    assert noise["thermal"] == pytest.approx([np.sqrt(0.5)] * 5)
    assert noise["dark"] == [1] * 5
    assert noise["read"] == [1] * 5
    assert spectrum["y_limits"]["snr"] == pytest.approx([0, image["peak_snr"]])
    assert spectrum["y_limits"]["signal"] == [np.sqrt(0.5), max(51, 2 * neighbor_peak)]
    assert len(sample_calls) == 1

    assert plots["signal_map"]["peak_electrons"] == 75
    assert base64.b64decode(plots["signal_map"]["pixels"])[2 * 4 + 2] == round(
        255 * (21 / 75) ** 0.32
    )
    observation_map = plots["observation_map"]
    rms = (np.sqrt(6) + np.sqrt(10)) / 2
    minimum = -3 * rms
    span = 60 - minimum
    assert observation_map["min_electrons"] == pytest.approx(minimum)
    assert observation_map["peak_electrons"] == 60
    assert spectrum["y_limits"]["observation"] == pytest.approx([minimum, 60])
    assert observation_map["asinh_scale_electrons"] == pytest.approx(rms)
    observed_pixels = base64.b64decode(observation_map["pixels"])
    assert observed_pixels[0] == round(255 * (5 - minimum) / span)
    assert observed_pixels[1 * 4] == 0
    assert observed_pixels[2 * 4 + 2] == round(255 * (-8 - minimum) / span)
    assert observed_pixels[1] == round(255 * -minimum / span)
    assert observed_pixels[2] == round(255 * (-1 - minimum) / span)
    data = plots["aperture_data"]
    assert (data["first_channel"], data["total_channels"]) == (0, 5)
    assert (data["start_channel"], data["centered_channel"], data["channels"]) == (
        1,
        1,
        2,
    )
    assert spectrum["channel_edges_um"] == [0.5, 1.5, 2.5, 3.5, 4.5, 5.5]
    for key, values in [
        ("signal", signal),
        ("variance", variance),
        ("observation", observation),
    ]:
        decoded = np.frombuffer(base64.b64decode(data[key]), dtype="<f8").reshape(
            values.shape
        )
        np.testing.assert_array_equal(decoded, values[::-1])

    narrow_line = {**line, "fwhm_um": 0.03}
    cropped = exposure._plots(
        result, mock_sample, narrow_line, interactive=True, centered_channel=1
    )
    assert cropped["spectrum"]["channel_edges_um"] == [1.5, 2.5, 3.5]
    assert cropped["aperture_data"]["first_channel"] == 1
    with_clump = {
        **narrow_line,
        "clumps": [{**narrow_line, "center_um": 4.8, "fwhm_um": 0.01}],
    }
    cropped = exposure._plots(
        result, mock_sample, with_clump, interactive=True, centered_channel=1
    )
    assert cropped["spectrum"]["channel_edges_um"] == [1.5, 2.5, 3.5, 4.5, 5.5]

    mask[0, 1:3, 1:3] = False
    mask[1, 2:4, 3:5] = True
    shifted = exposure._plots(
        result, mock_sample, line, interactive=True, centered_channel=1
    )
    assert shifted["spectrum"]["y_limits"] == spectrum["y_limits"]
    shifted_noise = shifted["spectrum"]["noise_electrons"]
    assert shifted_noise["target"] == pytest.approx(
        np.sqrt([2 * neighbor_peak, 2, 2, 17, 17])
    )
    for name in ("sky", "thermal", "dark", "read"):
        assert shifted_noise[name] == noise[name]
    assert shifted["snr_map"]["peak_snr"] == image["peak_snr"]
    assert (
        shifted["signal_map"]["peak_electrons"] == plots["signal_map"]["peak_electrons"]
    )
    assert base64.b64decode(shifted["snr_map"]["pixels"])[1 * 4 + 3] == round(
        255 * (32 / shared_peak) ** 0.32
    )
    assert base64.b64decode(shifted["signal_map"]["pixels"])[0] == 255

    cropped = exposure._plots(
        result, mock_sample, narrow_line, interactive=True, centered_channel=1
    )
    assert cropped["spectrum"]["channel_edges_um"] == [1.5, 2.5, 3.5, 4.5, 5.5]


@pytest.mark.parametrize(
    ("ifu_peak", "mock_peak", "sky_variance", "read_noise"),
    [(22, 24, 50, 0.5), (30, 30, 1000, 2.0), (30, 30, 1000, 100.0)],
)
def test_spectrum_limits_cover_full_band_and_rectangular_apertures(
    backend, ifu_peak, mock_peak, sky_variance, read_noise
):
    _, exposure = backend
    shape = (3, 4, 130)
    target = np.zeros(shape)
    target[1:, 1:, -1] = 4
    sky = np.full(shape[-1], np.sqrt(6))
    sky[100] = np.sqrt(6 * sky_variance)
    variance = np.full(shape, 4.0)
    observation = np.zeros(shape)
    observation[0, 0, 0] = -12
    observation[2, 3, 128] = 20

    limits = exposure._spectrum_limits(
        target,
        target,
        variance,
        observation,
        {
            "sky": sky,
            "thermal": np.full(shape[-1], np.sqrt(0.75)),
            "read": np.full(shape[-1], read_noise),
        },
        (2, 3),
        (-3, ifu_peak),
    )

    assert limits["snr"] == pytest.approx([0, 24 / np.sqrt(24)])
    assert limits["signal"] == pytest.approx(
        [min(np.sqrt(0.75), read_noise), max(24, np.sqrt(6 * sky_variance), read_noise)]
    )
    assert limits["observation"] == [-3, mock_peak]


def test_sersic_source_uses_radius_index_and_ellipticity(backend):
    _, exposure = backend
    cubesim = SimpleNamespace(Point=object, Sersic=SimpleNamespace)
    assert type(exposure._source_model(cubesim, {"source": "point"})) is object

    settings = {"source": "sersic", "half_light_radius_mas": 120, "sersic_index": 1.5}
    model = exposure._source_model(cubesim, settings)
    assert model.effective_radius == 120 * u.mas
    assert model.index == 1.5
    assert model.axis_ratio == 1
    assert model.position_angle == 0 * u.deg
    ellipse = exposure._source_model(
        cubesim, {**settings, "axis_ratio": 0.6, "position_angle_deg": 45}
    )
    assert ellipse.axis_ratio == 0.6
    assert ellipse.position_angle == 45 * u.deg
    with pytest.raises(ValueError, match="Half-light radius must be positive"):
        exposure._source_model(cubesim, {**settings, "half_light_radius_mas": 0})
    with pytest.raises(ValueError, match="Sérsic index must be positive"):
        exposure._source_model(cubesim, {**settings, "sersic_index": -1})
    with pytest.raises(ValueError, match="Axis ratio must be positive"):
        exposure._source_model(cubesim, {**settings, "axis_ratio": 0})
    with pytest.raises(ValueError, match="Axis ratio must be at most 1"):
        exposure._source_model(cubesim, {**settings, "axis_ratio": 1.1})
    with pytest.raises(ValueError, match="Position angle must be a finite number"):
        exposure._source_model(
            cubesim, {**settings, "position_angle_deg": float("nan")}
        )


def test_rotating_sersic_reuses_profile_angle_and_validates_rotation(backend):
    _, exposure = backend
    cubesim = SimpleNamespace(Sersic=SimpleNamespace, RotatingDisk=SimpleNamespace)
    settings = {
        "source": "sersic_rotation",
        "half_light_radius_mas": 100,
        "sersic_index": 1,
        "position_angle_deg": 45,
        "maximum_velocity_kms": 180,
        "turnover_radius_mas": 100,
        "inclination_deg": 53,
    }
    spatial = exposure._source_model(cubesim, settings)
    velocity = exposure._source_velocity(cubesim, settings, spatial)
    assert velocity.maximum_velocity == 180 * u.km / u.s
    assert velocity.turnover_radius == 100 * u.mas
    assert velocity.inclination == 53 * u.deg
    assert velocity.position_angle == spatial.position_angle == 45 * u.deg
    assert exposure._source_velocity(cubesim, {"source": "sersic"}, spatial) is None
    with pytest.raises(
        ValueError, match="Inclination must be at least 0° and less than 90°"
    ):
        exposure._source_velocity(cubesim, {**settings, "inclination_deg": 90}, spatial)


def test_clumps_require_a_sersic_source_and_positive_line_parameters(backend):
    _, exposure = backend
    clump = {
        "x_arcsec": 0.15,
        "y_arcsec": -0.08,
        "velocity_kms": -120,
        "dispersion_kms": 25,
        "line_flux": 2e-17,
    }
    for source in ("sersic", "sersic_rotation"):
        assert exposure._source_clumps({"source": source, "clumps": [clump]}) == [clump]
    with pytest.raises(ValueError, match="Select a Sérsic source"):
        exposure._source_clumps({"source": "point", "clumps": [clump]})
    with pytest.raises(ValueError, match="Clump 1 dispersion must be positive"):
        exposure._source_clumps(
            {"source": "sersic", "clumps": [{**clump, "dispersion_kms": 0}]}
        )


def test_source_previews_share_sampling_center_and_brightness(backend):
    _, exposure = backend
    intrinsic = np.zeros((7, 9))
    intrinsic[3, 4] = 1.0
    convolved = np.zeros_like(intrinsic)
    convolved[3, 3:6] = [0.25, 0.5, 0.25]
    model = SimpleNamespace(spatial=intrinsic, spatial_convolved=convolved)
    result = SimpleNamespace(
        models=SimpleNamespace(targets=[SimpleNamespace(high=model)]),
        psf=SimpleNamespace(pixel_scale=10 * u.mas),
    )
    images = exposure._source_previews(result, [1.0])
    for image in images.values():
        assert (image["width"], image["height"], image["pixel_scale_mas"]) == (9, 7, 10)
    assert base64.b64decode(images["source"]["pixels"])[31] == 255
    expected_peak = int(np.rint(255 * 0.5**0.32))
    assert base64.b64decode(images["convolved"]["pixels"])[31] == expected_peak

    point = exposure._source_previews(result, [1.0], include_intrinsic=False)
    assert set(point) == {"convolved"}
    pixels = base64.b64decode(point["convolved"]["pixels"])
    assert len(pixels) == 7 * 9
    assert pixels[31] == 255
    assert pixels[30] == expected_peak

    clump = SimpleNamespace(
        spatial=np.roll(intrinsic, 2, axis=1),
        spatial_convolved=np.roll(convolved, 2, axis=1),
    )
    result.models.targets.append(SimpleNamespace(high=clump))
    images = exposure._source_previews(result, [1.0, 100.0])
    source_pixels = base64.b64decode(images["source"]["pixels"])
    convolved_pixels = base64.b64decode(images["convolved"]["pixels"])
    upper = np.arcsinh(1000)
    assert source_pixels[31] == round(255 * np.arcsinh(10) / upper)
    assert source_pixels[33] == 255
    assert convolved_pixels[31] == round(255 * np.arcsinh(5) / upper)
    assert convolved_pixels[33] == round(255 * np.arcsinh(500) / upper)
