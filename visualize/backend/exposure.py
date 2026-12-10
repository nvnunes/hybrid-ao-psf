"""Run CubeSim calculations using the viewer's science PSF."""

from base64 import b64encode
from configparser import ConfigParser
from inspect import signature
from math import ceil, cos, floor, isfinite, radians, sqrt
from pathlib import Path

import numpy as np
from ao_core.dispatch import fastest_backend
from astropy import units as u
from prediction import _encode_image, _encode_pixels, _number

SERSIC_MODELS = ("sersic", "sersic_rotation")


def instrument_options(ini: Path) -> dict:
    """Read selectable scale, disperser and atmosphere metadata for the browser."""
    parser = ConfigParser(interpolation=None)
    with ini.open(encoding="utf-8") as stream:
        parser.read_file(stream)

    options = {
        "scales": [
            {
                "id": name.removeprefix("scale."),
                "spaxel_mas": values.getfloat("spaxel_scale"),
                "width": values.getint("spaxels_x"),
                "height": values.getint("spaxels_y"),
            }
            for name, values in parser.items()
            if name.startswith("scale.")
        ],
        "dispersers": _disperser_options(parser),
        "atmospheres": [
            {
                "id": name.removeprefix("atmosphere."),
                "airmass": values.getfloat("airmass"),
                "pwv_mm": values.getfloat("pwv"),
            }
            for name, values in parser.items()
            if name.startswith("atmosphere.")
        ],
    }
    if not all(options.values()):
        raise ValueError("ETC requires scales, dispersers and sky presets.")
    return options


def _disperser_options(parser):
    """Read each CubeSim band with the resolving power inherited from its mode."""
    sections = {
        name.removeprefix("disperser."): parser[name]
        for name in parser.sections()
        if name.startswith("disperser.")
    }
    bands = []
    for name in sections:
        if any(other.startswith(name + ".") for other in sections):
            continue
        settings = {}
        parts = name.split(".")
        try:
            for length in range(1, len(parts) + 1):
                settings.update(sections[".".join(parts[:length])])
            resolving_power = float(settings["resolving_power"])
            sampling = float(settings["pixels_per_resolution_element"])
            low = float(settings["wavelength_min"])
            high = float(settings["wavelength_max"])
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Invalid disperser metadata for {name}.") from exc
        if not (
            isfinite(resolving_power)
            and resolving_power > 0
            and isfinite(sampling)
            and sampling > 0
            and 0 < low < high < float("inf")
        ):
            raise ValueError(f"Invalid disperser metadata for {name}.")
        # CubeSim samples each band at its central wavelength divided by R and sampling.
        channel_width_nm = ((low + high) / 2) * 1000 / resolving_power / sampling
        bands.append(
            {
                "id": name,
                "resolving_power": resolving_power,
                "wavelength_um": [low, high],
                "channel_width_nm": channel_width_nm,
            }
        )
    return bands


def _sky_preset(presets, zenith_deg):
    """Match the geometric airmass, then choose the driest available preset."""
    if not 0 <= zenith_deg < 90:
        raise ValueError("ETC zenith angle must be at least 0° and below 90°.")
    airmass = 1 / cos(radians(zenith_deg))
    return min(
        presets,
        key=lambda preset: (
            abs(preset["airmass"] - airmass),
            preset["airmass"],
            preset["pwv_mm"],
        ),
    )["id"]


def _positive(value, label):
    value = _number(value, label)
    if value <= 0:
        raise ValueError(f"{label} must be positive.")
    return value


def _select_disperser(bands, settings, wavelength):
    """Resolve a requested power to the band with the most room around the line."""
    if "resolving_power" in settings:
        power = _positive(settings["resolving_power"], "Resolving power")
        choices = [band for band in bands if band["resolving_power"] == power]
        if not choices:
            raise ValueError("Select a configured resolving power.")
    else:
        choices = [band for band in bands if band["id"] == settings.get("disperser")]
        if not choices:
            raise ValueError("Select a configured disperser.")

    def margin(band):
        low, high = band["wavelength_um"]
        return min(wavelength - low, high - wavelength)

    selected = max(choices, key=margin)
    if margin(selected) < 0:
        raise ValueError(
            "The selected resolution has no band that covers the line wavelength."
        )
    return selected


def _count(value, label):
    if type(value) is not int or value < 1:
        raise ValueError(f"{label} must be a positive integer.")
    return value


def _aperture_start(center, size):
    """Choose the nearest whole-pixel start, rounding a tie to the higher index."""
    return floor(center - (size - 1) / 2 + 0.5)


def _spatial_aperture_start(origin, scale, width, height):
    if origin is None:
        return (
            _aperture_start((scale["height"] - 1) / 2, height),
            _aperture_start((scale["width"] - 1) / 2, width),
        )
    if (
        not isinstance(origin, list)
        or len(origin) != 2
        or any(type(coordinate) is not int or coordinate < 0 for coordinate in origin)
    ):
        raise ValueError(
            "The aperture origin must be a pair of nonnegative spaxel indices."
        )
    x, y = origin
    if x + width > scale["width"] or y + height > scale["height"]:
        raise ValueError("The spatial aperture must fit inside the IFU.")
    return scale["height"] - y - height, x


def _source_model(cubesim, settings):
    source = settings.get("source")
    if source == "point":
        return cubesim.Point()
    if source in SERSIC_MODELS:
        radius = _positive(settings.get("half_light_radius_mas"), "Half-light radius")
        axis_ratio = _positive(settings.get("axis_ratio", 1), "Axis ratio")
        if axis_ratio > 1:
            raise ValueError("Axis ratio must be at most 1.")
        angle = _number(settings.get("position_angle_deg", 0), "Position angle")
        return cubesim.Sersic(
            effective_radius=radius * u.mas,
            index=_positive(settings.get("sersic_index"), "Sérsic index"),
            axis_ratio=axis_ratio,
            position_angle=angle * u.deg,
        )
    raise ValueError("Select a source model.")


def _source_velocity(cubesim, settings, spatial):
    if settings["source"] != "sersic_rotation":
        return None
    inclination = _number(settings.get("inclination_deg"), "Inclination")
    if not 0 <= inclination < 90:
        raise ValueError("Inclination must be at least 0° and less than 90°.")
    speed = _positive(settings.get("maximum_velocity_kms"), "Maximum rotation speed")
    radius = _positive(settings.get("turnover_radius_mas"), "Turnover radius")
    return cubesim.RotatingDisk(
        maximum_velocity=speed * u.km / u.s,
        turnover_radius=radius * u.mas,
        inclination=inclination * u.deg,
        position_angle=spatial.position_angle,
    )


def _source_previews(result, max_view_pixels):
    """Encode the intrinsic and convolved model on the PSF's angular sampling."""
    model = result.models.targets[0].high
    # Keep the model centered while limiting the payload to the widest PSF view.
    height, width = model.spatial.shape
    top = max(0, (height - max_view_pixels) // 2)
    left = max(0, (width - max_view_pixels) // 2)
    crop = np.s_[top : height - top, left : width - left]
    intrinsic = model.spatial[crop]
    convolved = model.spatial_convolved[crop]
    peak = max(float(intrinsic.max()), float(convolved.max())) or 1
    pixel_scale = result.psf.pixel_scale.to_value(u.mas)
    return {
        "source": _encode_image(intrinsic, pixel_scale, peak),
        "convolved": _encode_image(convolved, pixel_scale, peak),
    }


def _snr(signal, variance):
    return np.divide(
        signal, np.sqrt(variance), out=np.zeros_like(signal), where=variance > 0
    )


def _map_limits(signal, variance, observation, background_variance, channels):
    """Find IFU map limits across all windows of the selected width."""
    window_variances = np.convolve(background_variance, np.ones(channels), mode="valid")
    minimum = -float(np.median(np.sqrt(window_variances)))
    counts = signal[..., :channels].sum(axis=-1)
    noise_variance = variance[..., :channels].sum(axis=-1)
    observed = observation[..., :channels].sum(axis=-1)
    peak_signal = max(0.0, float(counts.max()))
    peak_snr = max(0.0, float(_snr(counts, noise_variance).max()))
    peak_observation = max(0.0, float(observed.max()))
    for stop in range(channels, signal.shape[-1]):
        start = stop - channels
        counts += signal[..., stop] - signal[..., start]
        noise_variance += variance[..., stop] - variance[..., start]
        observed += observation[..., stop] - observation[..., start]
        peak_signal = max(peak_signal, float(counts.max()))
        peak_snr = max(peak_snr, float(_snr(counts, noise_variance).max()))
        peak_observation = max(peak_observation, float(observed.max()))
    return peak_snr, peak_signal, minimum, peak_observation


def _spatial_aperture_sums(cube, shape):
    """Sum over every placement of a rectangular aperture inside the IFU."""
    for axis, size in enumerate(shape):
        if size == 1:
            continue
        cumulative = np.moveaxis(cube, axis, 0).cumsum(axis=0)
        cumulative[size:] -= cumulative[:-size]
        cube = np.moveaxis(cumulative[size - 1 :], 0, axis)
    return cube


def _spectrum_limits(components, variance, observation, aperture_shape):
    """Find the spectrum limits over all spatial placements and wavelengths."""
    peak_snr = 0.0
    minimum_signal = np.inf
    peak_signal = 0.0
    minimum_mock = peak_mock = 0.0
    chunk_size = 128
    for first in range(0, variance.shape[-1], chunk_size):
        channels = slice(first, first + chunk_size)
        spectra = {
            name: _spatial_aperture_sums(cube[..., channels], aperture_shape)
            for name, cube in components.items()
        }
        noise = _spatial_aperture_sums(variance[..., channels], aperture_shape)
        observed = _spatial_aperture_sums(observation[..., channels], aperture_shape)
        target = spectra["target"]
        peak_snr = max(peak_snr, float(_snr(target, noise).max()))
        for values in spectra.values():
            minimum_signal = min(
                minimum_signal,
                float(np.min(values, where=values > 0, initial=np.inf)),
            )
            peak_signal = max(peak_signal, float(values.max()))
        minimum_mock = min(minimum_mock, float(observed.min()), float(target.min()))
        peak_mock = max(peak_mock, float(observed.max()), float(target.max()))
    return {
        "snr": [0.0, peak_snr],
        "signal": [minimum_signal if isfinite(minimum_signal) else 0.0, peak_signal],
        "observation": [minimum_mock, peak_mock],
    }


def _plots(result, sample, *, interactive=False, centered_channel=None):
    aperture = result.apertures[0]
    rows, columns, channels = (
        np.flatnonzero(axis)
        for axis in (
            aperture.mask.any(axis=(1, 2)),
            aperture.mask.any(axis=(0, 2)),
            aperture.mask.any(axis=(0, 1)),
        )
    )
    components = {
        name: getattr(result.signals, name).to_value(u.electron)
        for name in ("target", "sky", "thermal", "dark")
    }
    signal = components["target"]
    variance = result.variances.total.to_value(u.electron**2)
    observed_cube = sample.data.to_value(u.electron)
    # The nodding background variance is uniform across the IFU.
    background_variance = sum(
        getattr(result.variances, component)[0, 0].to_value(u.electron**2)
        for component in ("sky", "thermal", "dark", "read")
    )
    peak_snr, peak_signal, minimum, maximum = _map_limits(
        signal, variance, observed_cube, background_variance, channels.size
    )

    # Nodding has independent voxels. S/N uses summed signal and variance.
    window = slice(channels[0], channels[-1] + 1)
    line_signal = signal[:, :, window].sum(axis=2)
    snr_map = _snr(line_signal, variance[:, :, window].sum(axis=2))
    pixel_scale = result.options.spaxel_scale.to_value(u.mas)
    image = _encode_image(snr_map, pixel_scale, peak_snr or 1)
    image["peak_snr"] = peak_snr
    image["aperture"] = [
        int(columns[0]),
        int(image["height"] - 1 - rows[-1]),
        int(columns.size),
        int(rows.size),
    ]

    signal_map = _encode_image(line_signal, pixel_scale, peak_signal or 1)
    signal_map["peak_electrons"] = peak_signal

    observation = observed_cube[:, :, window].sum(axis=2)
    normalized = (observation[::-1] - minimum) / ((maximum - minimum) or 1)
    pixels = np.rint(255 * np.clip(normalized, 0, 1)).astype(np.uint8)
    observation_map = _encode_pixels(pixels, pixel_scale)
    observation_map["min_electrons"] = minimum
    observation_map["peak_electrons"] = maximum

    wavelengths = result.wavelength.to_value(u.um)
    edges = np.empty(wavelengths.size + 1)
    edges[1:-1] = (wavelengths[1:] + wavelengths[:-1]) / 2
    edges[0] = wavelengths[0] - (edges[1] - wavelengths[0])
    edges[-1] = wavelengths[-1] + (wavelengths[-1] - edges[-2])
    padding = max(12, channels.size)
    context_start, context_stop = channels[0], channels[-1] + 1
    if interactive:
        centered_channel = min(
            max(centered_channel, 0), wavelengths.size - channels.size
        )
        context_start = min(context_start, centered_channel)
        context_stop = max(context_stop, centered_channel + channels.size)
    spectrum_window = slice(
        max(0, context_start - padding), min(wavelengths.size, context_stop + padding)
    )
    spatial = np.ix_(rows, columns)
    spectrum_selection = (*spatial, spectrum_window)
    spectrum_signals = {
        name: cube[spectrum_selection].sum(axis=(0, 1))
        for name, cube in components.items()
    }
    spectrum_snr = _snr(
        spectrum_signals["target"], variance[spectrum_selection].sum(axis=(0, 1))
    )
    spectrum_observation = observed_cube[spectrum_selection].sum(axis=(0, 1))
    plots = {
        "snr_map": image,
        "signal_map": signal_map,
        "observation_map": observation_map,
        "spectrum": {
            "wavelength_um": wavelengths[spectrum_window].tolist(),
            "snr": spectrum_snr.tolist(),
            "signal_electrons": {
                name: values.tolist() for name, values in spectrum_signals.items()
            },
            "observation_electrons": spectrum_observation.tolist(),
            "aperture_um": [float(edges[channels[0]]), float(edges[channels[-1] + 1])],
            "y_limits": _spectrum_limits(
                components, variance, observed_cube, (rows.size, columns.size)
            ),
        },
    }
    if interactive:
        plots["spectrum"]["channel_edges_um"] = edges[
            spectrum_window.start : spectrum_window.stop + 1
        ].tolist()
        plots["aperture_data"] = {
            "seed": str(sample.seed),
            "first_channel": int(spectrum_window.start),
            "total_channels": int(wavelengths.size),
            "start_channel": int(channels[0]),
            "centered_channel": int(centered_channel),
            "channels": int(channels.size),
            **{
                name: b64encode(
                    cube[::-1, :, spectrum_window].astype("<f8").tobytes()
                ).decode("ascii")
                for name, cube in (
                    ("signal", signal),
                    ("variance", variance),
                    ("observation", observed_cube),
                )
            },
        }
    return plots


def _set_psf(etc, psf, *, pixel_scale, full_flux):
    parameters = signature(etc.set_psf).parameters
    options = {}
    if "full_flux" in parameters:
        options["full_flux"] = full_flux
        if "extrapolate_halo" in parameters:
            stamp_flux = psf.sum(dtype=float)
            if stamp_flux < full_flux and not np.isclose(
                stamp_flux, full_flux, rtol=1e-6, atol=0
            ):
                options["extrapolate_halo"] = True
    etc.set_psf(psf, pixel_scale=pixel_scale, **options)


def _etc_backend(etc):
    supported = getattr(etc, "supported_backends", ())
    if not supported:
        return None
    return fastest_backend(supported)


def calculate(
    cubesim,
    new_etc,
    options: dict,
    observation: dict,
    hybrid,
    *,
    remember=None,
):
    """Return aperture S/N and plot data for a centered source with nodding."""
    settings = observation.get("etc")
    if not isinstance(settings, dict):
        raise TypeError("Supply ETC settings.")
    spatial = _source_model(cubesim, settings)
    velocity = _source_velocity(cubesim, settings, spatial)
    include_previews = settings["source"] in SERSIC_MODELS
    scale = next(
        (item for item in options["scales"] if item["id"] == settings.get("scale")),
        None,
    )
    if scale is None:
        raise ValueError("Select a configured scale.")

    wavelength = observation["wavelength_um"]
    disperser = _select_disperser(options["dispersers"], settings, wavelength)
    flux = _positive(settings.get("line_flux"), "Line flux")
    dispersion = _positive(settings.get("dispersion_kms"), "Velocity dispersion")
    duration = _positive(settings.get("frame_seconds"), "Frame time") * u.s
    width = _count(settings.get("aperture_width"), "Aperture width")
    height = _count(settings.get("aperture_height"), "Aperture height")
    channels = _count(settings.get("aperture_channels"), "Spectral channels")
    spatial_start = _spatial_aperture_start(
        settings.get("aperture_origin"), scale, width, height
    )
    first_wavelength = disperser["wavelength_um"][0]
    channel_width = disperser["channel_width_nm"] / 1000
    line_channel = (wavelength - first_wavelength) / channel_width
    centered_channel = _aperture_start(line_channel, channels)
    channel_start = settings.get("aperture_channel_start")
    if channel_start is None:
        channel_start = centered_channel
    elif type(channel_start) is not int or channel_start < 0:
        raise ValueError(
            "The spectral aperture start must be a nonnegative channel index."
        )
    sequence = settings.get("nodding", "AB")
    if sequence not in ("AB", "ABA", "ABBA"):
        raise ValueError("Select AB, ABA or ABBA nodding.")
    targets_per_sequence = sequence.count("A")
    mode = settings.get("exposure_mode")
    if mode == "frames":
        frames = _count(settings.get("target_frames"), "Target frames")
        if frames % targets_per_sequence:
            raise ValueError(
                f"Enter a multiple of {targets_per_sequence} target frames for {sequence}."
            )
    elif mode == "snr":
        goal = _positive(settings.get("target_snr"), "Target S/N")
        frames = targets_per_sequence
    else:
        raise ValueError("Choose an exposure mode.")

    atmosphere = _sky_preset(options["atmospheres"], observation["zenith_deg"])
    etc = new_etc(scale["id"], disperser["id"], atmosphere)
    psf = hybrid.psfs[0]
    _set_psf(
        etc, psf, pixel_scale=hybrid.metadata.pixel_scale, full_flux=hybrid.full_flux
    )
    etc.add_target(
        ifu_offset=(0 * u.arcsec, 0 * u.arcsec),
        spatial=spatial,
        velocity=velocity,
        spectrum=cubesim.GaussianLines(
            wavelength=wavelength * u.um,
            flux=flux * u.erg / (u.s * u.cm**2),
            dispersion=dispersion * u.km / u.s,
        ),
    )
    etc.add_aperture(
        name="line",
        size=(height, width, channels),
        start=(*spatial_start, channel_start),
    )
    etc.set_sky_subtraction(method="nodding", sequence=sequence)
    etc.set_exposure(time=duration, n_target=frames)
    run_options = {"include_models": include_previews}
    backend = _etc_backend(etc)
    if backend is not None:
        run_options["backend"] = backend
    result = etc.run(**run_options)

    if mode == "snr":
        sequence_snr = result.apertures[0].snr
        if not isfinite(sequence_snr) or sequence_snr <= 0:
            raise ValueError("The aperture has no measurable signal for this line.")
        ratio = goal / sequence_snr
        if ratio >= sqrt(np.iinfo(np.int64).max // targets_per_sequence):
            raise ValueError(
                "The target S/N requires more frames than can be calculated."
            )
        repeats = max(1, ceil(ratio**2))
        if repeats > 1:
            # At fixed frame duration, signal and variance scale with sequence repeats.
            etc.set_exposure(time=duration, n_target=repeats * targets_per_sequence)
            result = etc.run(**run_options)

    sample = result.sample()
    interactive = settings.get("interactive_aperture") is True
    exposure = result.options.exposure
    response = {
        "snr": result.apertures[0].snr,
        "target_frames": exposure.n_target,
        "sky_frames": exposure.n_sky,
        "target_seconds": exposure.target_time.to_value(u.s),
        "total_seconds": exposure.total_time.to_value(u.s),
        **_plots(
            result,
            sample,
            interactive=interactive,
            centered_channel=centered_channel,
        ),
    }
    if include_previews:
        response["source_previews"] = _source_previews(result, min(psf.shape))
    if interactive and remember is not None:
        response["download_id"] = remember(result, sample)
    return response
