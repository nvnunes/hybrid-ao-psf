"""Physical model settings and standalone Hybrid observation loading."""

from __future__ import annotations

import ast
import hashlib
from configparser import BasicInterpolation, SectionProxy
from copy import deepcopy
from dataclasses import dataclass, field, replace
from functools import partial
from io import StringIO
from pathlib import Path

import numpy as np
from ao_core.io.ini import (
    IniSource,
    parse_ini,
    read_ini_array,
    read_ini_scalar,
    read_ini_source,
    resolve_ini_path,
)
from ao_core.models.config import Configuration, load_ao_configuration
from ao_core.photometry import WFSPhotometryConfig, photons_per_frame_to_magnitudes
from astropy import units as u
from numpy.typing import DTypeLike

from ._base_model import BaseModel
from ._diagnostic_io import diagnostic_fields
from ._validation import validate_psf_dtype
from .contracts import (
    DiagnosticsLevel,
    HybridRequest,
    LowOrderModel,
    NonPsdPolicy,
    _positive_scalar,
)
from .e2e_calibrated.calibration.config import (
    E2ECalibrationConfiguration,
    _read_e2e_calibration_configuration,
)
from .e2e_calibrated.calibration.io import read_calibration_model_files
from .ho_psf_driven.noise import _noise_frames
from .interpolation import load_psf_interpolator, load_psf_metric_interpolator

_HYBRID_SECTION = "hybrid"

_ZEROPOINT_UNIT = u.photon / (u.m**2 * u.s)
_LEGACY_FLUX_ZEROPOINT = 1e10 * _ZEROPOINT_UNIT

@dataclass(frozen=True)
class HybridConfiguration(Configuration):
    """Shared AO inputs, model settings and optional standalone observation.

    Model-only loading leaves request and output as None.
    Standalone loading resolves all three. A supplied request owns the
    standalone output precision; otherwise dtype specifies model output precision.

    Attributes:
        request: Validated standalone observation, or None for model-only loading.
        lo_model: Selected low-order model.
        mastsel_ini: MASTSEL configuration text for MASTSEL runs.
        non_psd_policy: Covariance conditioning policy for MASTSEL.
        science_psf_file: Optional science PSF file to bind to the model.
        ngs_metric_file: NGS metric library for MASTSEL or E2E-Calibrated.
            HO PSF-Driven uses NGS images instead.
        output: Standalone result path, or None for model-only loading.
        source: Source INI path for resolving relative file references, when available.
        dtype: Float32 or float64 model output precision. A standalone request
            supplies this value when present; physical HO calculations stay float64.
        base_config: Source INI text.
        ngs_magnitude_zeropoint: MASTSEL/HO PSF-Driven zero-magnitude flux
            before WFS area scaling, in photon per square metre per second.
        ngs_mag_standard: Magnitude convention, if supplied in the INI.
        ngs_psf_file: NGS image interpolator path for HO PSF-Driven; None otherwise.
        noise_model: HO PSF-Driven blur mode, gaussian by default or numerical.
        one_ngs_displacements: Signed-axis displacement magnitudes in mas for
            measuring sensing responses with one NGS; a configured zero appears once.
        multi_ngs_displacements: Displacement magnitudes in mas for multiple NGSs.
        calibrated_inputs: Resolved fitted model and metric file settings; None for other models.
            Loading configuration does not acquire native data or load fitted models.
    """

    request: HybridRequest | None
    science_psf_file: Path | None
    ngs_metric_file: Path | None
    output: Path | None
    source: Path | None
    lo_model: LowOrderModel
    base_config: str
    ngs_magnitude_zeropoint: u.Quantity | None = None
    ngs_mag_standard: str | None = None
    calibrated_inputs: E2ECalibrationConfiguration | None = None
    mastsel_ini: str | None = None
    non_psd_policy: NonPsdPolicy = NonPsdPolicy.ERROR
    ngs_psf_file: Path | None = None
    dtype: DTypeLike = np.float32
    noise_model: str = "gaussian"
    one_ngs_displacements: tuple[float, ...] = (0, 10, 30, 50, 70)
    multi_ngs_displacements: tuple[float, ...] = (20, 40)
    lo_actuation_gain: float = 1.0
    reconstructor_noise_variance_multiplier: float = 1.0

    _wind_psd_file: Path | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self):
        super().__post_init__()
        dtype = self.dtype if self.request is None else self.request.dtype
        object.__setattr__(self, "dtype", validate_psf_dtype(dtype))
        if (
            self.lo_model is LowOrderModel.E2E_CALIBRATED
            and self.calibrated_inputs is not None
            and self.ngs_metric_file != self.calibrated_inputs.ngs_metrics
        ):
            raise ValueError("E2E ngs_metric_file must match calibrated_inputs.ngs_metrics.")
        if self.lo_model is LowOrderModel.MASTSEL and self.mastsel_ini:
            native = parse_ini(self.mastsel_ini)
            if native.has_option("telescope", "windPsdFile"):
                path = _mastsel_wind_psd_file(native["telescope"])
                native["telescope"]["windPsdFile"] = repr(str(path)).replace("%", "%%")
                stream = StringIO()
                native.write(stream)
                object.__setattr__(self, "mastsel_ini", stream.getvalue())
                object.__setattr__(self, "_wind_psd_file", path)

    def _check_prediction_paths(self) -> None:
        """Require both science and NGS inputs for predicting a science PSF."""
        if self.science_psf_file is None:
            raise ValueError("PSF prediction requires a science PSF library.")
        if self.lo_model is LowOrderModel.HO_PSF_DRIVEN:
            if self.ngs_psf_file is None:
                raise ValueError("HO PSF-Driven prediction requires an NGS PSF library.")
        elif self.ngs_metric_file is None:
            raise ValueError("PSF prediction requires an NGS metric library.")

    def validate_prediction_inputs(self) -> None:
        """Open the libraries required for PSF prediction and validate their formats."""
        self._check_prediction_paths()
        BaseModel.load_science_psfs(self.science_psf_file, self.dtype)
        match self.lo_model:
            case LowOrderModel.MASTSEL | LowOrderModel.E2E_CALIBRATED:
                load_psf_metric_interpolator(self.ngs_metric_file)
            case LowOrderModel.HO_PSF_DRIVEN:
                load_psf_interpolator(self.ngs_psf_file, dtype=np.float64)
            case _:
                raise ValueError(f"Unknown Hybrid model: {self.lo_model!r}")

    def prediction_inputs_checksum(self) -> str:
        """Return a SHA-256 checksum of the selected model's prediction inputs.

        Hash the configured science and NGS libraries in role order. MASTSEL
        includes its optional native wind PSD file. HO PSF-Driven
        also includes the resolved pupil amplitude and pitch. E2E-Calibrated
        includes its four fitted manifests after verifying their array files.
        Reload the configuration to include changes to the sampled pupil on disk.
        """
        self._check_prediction_paths()
        checksum = hashlib.sha256(self.lo_model.value.encode("ascii"))
        ngs_library = self.ngs_psf_file if self.lo_model is LowOrderModel.HO_PSF_DRIVEN else self.ngs_metric_file
        libraries = [self.science_psf_file, ngs_library]
        if self._wind_psd_file is not None:
            libraries.append(self._wind_psd_file)
        for library in libraries:
            with library.open("rb") as stream:
                checksum.update(hashlib.file_digest(stream, "sha256").digest())

        if self.lo_model is LowOrderModel.HO_PSF_DRIVEN:
            if self.pupil is None:
                raise ValueError("HO PSF-Driven requires the configured sampled pupil")
            checksum.update(np.asarray(self.pupil.pitch.to_value(u.m), dtype="<f8").tobytes())
            checksum.update(np.ascontiguousarray(self.pupil.amplitude, dtype="<f8"))
        elif self.lo_model is LowOrderModel.E2E_CALIBRATED:
            inputs = self.calibrated_inputs
            if inputs is None:
                raise ValueError("E2E-Calibrated requires configured calibration files.")
            for path in (inputs.covariance_model, inputs.coma_model, inputs.sensing_model, inputs.reconstructor_model):
                files = read_calibration_model_files(path)
                checksum.update(bytes.fromhex(files.manifest.sha256))
        return checksum.hexdigest()

    def diagnostic_fields(self, level: DiagnosticsLevel | str) -> dict:
        """Declare one batch row from the configured PSF libraries and noise mode."""
        science_shape = ngs_shape = frames = None
        if DiagnosticsLevel(level) is DiagnosticsLevel.DEBUG:
            self._check_prediction_paths()
            science_shape = BaseModel.load_science_psfs(self.science_psf_file, self.dtype).psf_shape
            if self.lo_model is LowOrderModel.HO_PSF_DRIVEN:
                ngs_shape = load_psf_interpolator(self.ngs_psf_file, dtype=np.float64).psf_shape
                if self.noise_model == "numerical":
                    frames = _noise_frames()
        return diagnostic_fields(
            self.lo_model, level, dtype=self.dtype, psf_shape=science_shape,
            ngs_psf_shape=ngs_shape, noise_frames=frames,
        )

    @property
    def e2e_configuration(self) -> Path | None:
        """Return the source of the resolved E2E calibration inputs, when present."""
        return self.calibrated_inputs.source if self.calibrated_inputs else None


def load_configuration(
    lo_model: LowOrderModel | str, ini: str | Path | IniSource, *, dtype: DTypeLike | None = None
) -> HybridConfiguration:
    """Load the model, observation and output settings for a standalone Hybrid run.

    Args:
        lo_model: Low-order model to run.
        ini: Hybrid INI path or parsed INI source with its original directory.
        dtype: Optional float32 or float64 precision override.

    Returns:
        Configuration with a standalone observation request and output path.

    Raises:
        FileNotFoundError: If the INI or a required path is missing.
        ValueError: If the model or standalone settings are invalid.
    """
    ini = _configuration_ini(ini)
    if not ini.parser.has_section(_HYBRID_SECTION):
        raise ValueError("Configuration requires [hybrid].")
    configuration = load_model_configuration(lo_model, ini, dtype=dtype)
    match configuration.lo_model:
        case LowOrderModel.MASTSEL:
            return _mastsel_observation(ini, configuration)
        case LowOrderModel.E2E_CALIBRATED:
            return _calibrated_observation(ini, configuration)
        case LowOrderModel.HO_PSF_DRIVEN:
            return _ho_observation(ini, configuration)


def load_model_configuration(
    lo_model: LowOrderModel | str, ini: str | Path | IniSource, *, dtype: DTypeLike | None = None
) -> HybridConfiguration:
    """Resolve settings for a selected model independently of any observation.

    Args:
        lo_model: Low-order model selected by the caller.
        ini: INI path or parsed AO Core IniSource. For an embedded INI, its
            original directory resolves relative paths without reopening the file.
        dtype: Precision override, otherwise use the INI setting.

    Returns:
        Model settings and library paths, with request and output unset.

    Raises:
        FileNotFoundError: If the INI or a required path is missing.
        ValueError: If the model selection, settings or precision are invalid.
    """
    source = _configuration_ini(ini)
    kind = LowOrderModel(lo_model)
    if source.text is None:
        stream = StringIO()
        source.parser.write(stream)
        source = replace(source, text=stream.getvalue())
    parser = source.parser
    physical = Configuration.from_ini(
        parser, ini_path=source.path, load_pupil=kind is LowOrderModel.HO_PSF_DRIVEN
    )
    if kind is LowOrderModel.HO_PSF_DRIVEN:
        model = _decode_ho_model_configuration(source, physical, dtype=dtype)
        section = parser["hybrid"]
        if "ScienceHOPSFPath" in section:
            model = replace(model, science_psf_file=_resolved_path(section, "ScienceHOPSFPath", source=source.path))
        return model
    if kind is LowOrderModel.E2E_CALIBRATED:
        return _calibrated_model_configuration(source, physical, dtype)
    return _mastsel_model_configuration(source, physical, dtype)


def _configuration_ini(ini: str | Path | IniSource) -> IniSource:
    """Use an embedded INI directly or read a configuration file once."""
    if isinstance(ini, IniSource):
        return ini
    path = Path(ini).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Hybrid AO PSF configuration not found: {path}")
    return read_ini_source(path)


def _calibrated_model_configuration(source, physical, dtype):
    """Resolve the fitted inputs and prediction libraries from the calibrated INI."""
    parser = source.parser
    if source.path is None:
        raise ValueError("E2E-Calibrated requires the source path to resolve its fitted inputs.")
    if parser.get("hybrid", "NonPSDPolicy", fallback="error") != "error":
        raise ValueError("E2E-calibrated configuration requires NonPSDPolicy = error.")
    inputs = _read_e2e_calibration_configuration(parser, source.path, prediction=True)
    return HybridConfiguration.from_config(
        physical, lo_model=LowOrderModel.E2E_CALIBRATED, source=source.path, base_config=source.text,
        dtype=inputs.dtype if dtype is None else dtype, calibrated_inputs=inputs,
        science_psf_file=inputs.science_psf,
        request=None, output=None, ngs_metric_file=inputs.ngs_metrics,
    )


def _mastsel_model_configuration(source, physical, dtype):
    """Resolve the MASTSEL model inputs from its INI."""
    parser = source.parser
    section = parser["hybrid"] if parser.has_section("hybrid") else {}
    section = dict(section)
    for key in ("science_psf_file", "ngs_metric_file"):
        previous = key.removesuffix("_file") + "_artifact"
        if previous in section:
            if key in section and section[key] != section[previous]:
                raise ValueError(f"Conflicting hybrid.{key} paths.")
            section[key] = section[previous]
    if "pixel_scale_mas" in section:
        raise ValueError("hybrid.pixel_scale_mas is not supported; the science PSF file owns the pixel scale.")
    science_psf_file = None
    if "science_psf_file" in section:
        science_psf_file = _resolved_path(section, "science_psf_file", source=source.path)
    ngs_metric_file = None
    if "ngs_metric_file" in section:
        ngs_metric_file = _resolved_path(section, "ngs_metric_file", source=source.path)
    if dtype is None:
        dtype = section.get("precision", section.get("Precision", "float32"))
    policy = section.get("non_psd_policy", "error")
    try:
        policy = NonPsdPolicy(str(policy).strip().lower())
    except ValueError as exc:
        raise ValueError("non_psd_policy must be 'error' or 'clip'.") from exc
    native = deepcopy(parser)
    native.remove_section(_HYBRID_SECTION)
    native_ini = StringIO()
    native.write(native_ini)
    zeropoint = None
    if "ngs_magnitude_zeropoint" in section:
        value = read_ini_scalar(section, "ngs_magnitude_zeropoint", label="hybrid.ngs_magnitude_zeropoint")
        zeropoint = _positive_scalar(value * _ZEROPOINT_UNIT, _ZEROPOINT_UNIT, "ngs_magnitude_zeropoint", dtype=None)
    return HybridConfiguration.from_config(
        physical, lo_model=LowOrderModel.MASTSEL, source=source.path, base_config=source.text,
        mastsel_ini=native_ini.getvalue(), dtype=dtype, science_psf_file=science_psf_file,
        ngs_metric_file=ngs_metric_file, non_psd_policy=policy, request=None, output=None,
        ngs_magnitude_zeropoint=zeropoint,
    )


def _mastsel_observation(ini_source: IniSource, configuration: HybridConfiguration) -> HybridConfiguration:
    """Complete a MASTSEL configuration with the standalone observation and output."""
    ini_path, parser = ini_source.path, ini_source.parser
    hybrid_section = parser[_HYBRID_SECTION]
    for section in (
        _HYBRID_SECTION,
        "telescope",
        "sources_science",
        "sources_LO",
        "RTC",
    ):
        if not parser.has_section(section):
            raise ValueError(f"Configuration requires [{section}].")

    if configuration.science_psf_file is None or configuration.ngs_metric_file is None:
        raise ValueError("Standalone MASTSEL requires a science PSF file and an NGS metric file.")
    science_sources = configuration.science_sources
    low_order_sources = configuration.low_order_sources
    telescope_config = configuration.telescope
    if science_sources is None or science_sources.directions is None:
        raise ValueError("Configuration requires sources_science.Zenith and Azimuth.")
    if low_order_sources is None or low_order_sources.directions is None:
        raise ValueError("Configuration requires sources_LO.Zenith and Azimuth.")
    science_wavelengths = science_sources.wavelengths
    if science_wavelengths is None:
        raise ValueError("Configuration requires sources_science.Wavelength.")
    if science_wavelengths.size != 1:
        raise ValueError("sources_science.Wavelength must contain exactly one value.")
    if telescope_config is None or telescope_config.zenith_angle is None:
        raise ValueError("Configuration requires telescope.ZenithAngle.")
    magnitudes, zeropoint, mag_standard = _read_mastsel_magnitudes(
        hybrid_section, configuration, (len(low_order_sources.directions),)
    )
    request = HybridRequest(
        dtype=configuration.dtype,
        science_positions=science_sources.directions,
        ngs_positions=low_order_sources.directions,
        ngs_magnitude=magnitudes,
        wavelength=science_wavelengths[0],
        zenith_angle=telescope_config.zenith_angle,
        diagnostics_level=hybrid_section.get(
            "diagnostics_level", DiagnosticsLevel.NONE.value
        ),
    )
    return replace(
        configuration, request=request,
        output=_resolved_path(
            hybrid_section, "output", source=ini_path, must_exist=False
        ),
        ngs_magnitude_zeropoint=zeropoint,
        ngs_mag_standard=mag_standard,
    )


def _read_mastsel_magnitudes(
    hybrid_section: SectionProxy, ao_config: HybridConfiguration, ngs_shape: tuple[int, ...]
) -> tuple[u.Quantity, u.Quantity, str | None]:
    """Resolve magnitudes for current INIs and adapt legacy effective rates."""
    flux_key = "ngs_flux_photon_per_s"
    has_magnitudes = "ngs_magnitude" in hybrid_section
    if has_magnitudes == (flux_key in hybrid_section):
        raise ValueError(
            f"Specify exactly one of hybrid.ngs_magnitude and hybrid.{flux_key}."
        )
    key = "ngs_magnitude" if has_magnitudes else flux_key
    values = read_ini_array(hybrid_section, key, label=f"hybrid.{key}")
    if values.shape != ngs_shape:
        raise ValueError(f"hybrid.{key} must match sources_LO coordinates.")
    if has_magnitudes:
        zeropoint = ao_config.ngs_magnitude_zeropoint
        if zeropoint is None:
            raise ValueError("Configuration requires hybrid.ngs_magnitude_zeropoint.")
        magnitudes = values * u.mag
        standard = _read_mag_standard(hybrid_section)
    else:
        if np.any(values <= 0.0):
            raise ValueError(f"hybrid.{key} must be positive.")
        zeropoint = _LEGACY_FLUX_ZEROPOINT
        telescope_config = ao_config.telescope
        low_order_detector = ao_config.low_order_detector
        low_order_loop = ao_config.low_order_loop
        if low_order_loop is None or low_order_loop.frame_rate is None:
            raise ValueError("MASTSEL configuration requires RTC.SensorFrameRate_LO.")
        if telescope_config is None or telescope_config.diameter is None:
            raise ValueError(
                "MASTSEL configuration requires telescope.TelescopeDiameter for magnitudes."
            )
        if low_order_detector is None or low_order_detector.lenslet_counts is None:
            raise ValueError(
                "MASTSEL configuration requires sensor_LO.NumberLenslets for magnitudes."
            )
        photometry = WFSPhotometryConfig(
            telescope_diameter=telescope_config.diameter,
            n_channels=float(low_order_detector.lenslet_counts[0].value),
            frame_rate=low_order_loop.frame_rate,
            zeropoint=zeropoint,
        )
        magnitudes = photons_per_frame_to_magnitudes(
            values * (u.photon / u.s) / low_order_loop.frame_rate, photometry
        )
        standard = None
    return magnitudes, zeropoint, standard


def _read_mag_standard(
    section: SectionProxy, key: str = "ngs_mag_standard"
) -> str | None:
    standard = section.get(key)
    if standard is not None and not standard.strip():
        raise ValueError(f"hybrid.{key} must be nonempty when supplied.")
    return standard


def _calibrated_observation(ini_source: IniSource, configuration: HybridConfiguration) -> HybridConfiguration:
    """Add the Cartesian observation and result path to the resolved fitted inputs."""
    ini_path, parser = ini_source.path, ini_source.parser
    hybrid_section = parser[_HYBRID_SECTION]
    allowed = {
        "ScienceX",
        "ScienceY",
        "NGSX",
        "NGSY",
        "NGSMagnitude",
        "NGSMagStandard",
        "DiagnosticsLevel",
        "NonPSDPolicy",
    }
    output_section = _HYBRID_SECTION if "e2e" in parser else "outputs"
    output_key = "output" if output_section == _HYBRID_SECTION else "OutputPath"
    if output_section == _HYBRID_SECTION:
        allowed.add(output_key)
    unknown = set(hybrid_section) - allowed
    if unknown:
        raise ValueError(
            f"unsupported E2E [hybrid] keys: {sorted(unknown)}; Precision belongs in [settings]"
        )
    sources = configuration.science_sources
    if sources is None or sources.wavelengths is None or sources.wavelengths.size != 1:
        raise ValueError(
            "[sources_science] Wavelength requires one science wavelength."
        )
    telescope = configuration.telescope
    if telescope is None or telescope.zenith_angle is None:
        raise ValueError("[telescope] requires ZenithAngle.")

    request = HybridRequest(
        dtype=configuration.dtype,
        science_positions=_read_cartesian_positions(hybrid_section, "Science"),
        ngs_positions=_read_cartesian_positions(hybrid_section, "NGS"),
        ngs_magnitude=read_ini_array(
            hybrid_section, "NGSMagnitude", label="hybrid.NGSMagnitude"
        )
        * u.mag,
        wavelength=sources.wavelengths[0],
        zenith_angle=telescope.zenith_angle,
        diagnostics_level=hybrid_section.get(
            "DiagnosticsLevel", DiagnosticsLevel.NONE.value
        ),
    )
    science_psf_path = configuration.science_psf_file
    if science_psf_path is None:
        raise ValueError("[inputs] requires SciencePSFPath for standalone prediction.")
    if configuration.ngs_metric_file is None:
        raise ValueError("[inputs] requires NGSMetricsPath for calibrated prediction.")
    if not science_psf_path.is_file():
        raise FileNotFoundError(f"science PSF file not found: {science_psf_path}")
    return replace(
        configuration,
        request=request,
        output=resolve_ini_path(
            parser.get(output_section, output_key, fallback=""),
            source=ini_path,
            label=f"{output_section}.{output_key}",
            must_exist=False,
        ),
        ngs_mag_standard=_read_mag_standard(hybrid_section, "NGSMagStandard"),
    )


def _read_displacements(section, key, default):
    """Read nonnegative angular magnitudes with at least one nonzero offset."""
    values = (
        np.asarray(default, dtype=float)
        if key not in section
        else read_ini_array(section, key, label=f"hybrid.{key}")
    )
    if (
        values.ndim != 1
        or not len(values)
        or not np.isfinite(values).all()
        or np.any(values < 0)
        or not np.any(values > 0)
    ):
        raise ValueError(
            f"hybrid.{key} requires nonnegative magnitudes including a nonzero displacement"
        )
    return tuple(float(value) for value in values)


def _decode_ho_model_configuration(ini_source, physical, *, dtype):
    """Resolve physical model options without reading standalone observation inputs."""
    path, parser = ini_source.path, ini_source.parser
    if not parser.has_section(_HYBRID_SECTION):
        raise ValueError("Configuration requires [hybrid].")
    section = parser[_HYBRID_SECTION]
    allowed = {
        "NoiseModel",
        "Precision",
        "ScienceHOPSFPath",
        "NGSHOPSFPath",
        "OutputPath",
        "NGSMagnitude",
        "NGSMagZeropoint",
        "NGSMagStandard",
        "DiagnosticsLevel",
        "OneNGSDisplacements",
        "MultiNGSDisplacements",
        "LOActuationGain",
        "ReconstructorNoiseVarianceMultiplier",
    }
    if set(section) - allowed:
        raise ValueError(
            f"Unsupported HO PSF-Driven [hybrid] keys: {sorted(set(section) - allowed)}"
        )
    noise_model = section.get("NoiseModel", "gaussian")
    if noise_model not in ("gaussian", "numerical"):
        raise ValueError("hybrid.NoiseModel must be gaussian or numerical")
    actuation = (
        read_ini_scalar(section, "LOActuationGain", label="hybrid.LOActuationGain")
        if "LOActuationGain" in section
        else 1.0
    )
    if not np.isfinite(actuation) or actuation <= 0:
        raise ValueError("hybrid.LOActuationGain must be positive and finite")
    prior_multiplier = (
        read_ini_scalar(
            section,
            "ReconstructorNoiseVarianceMultiplier",
            label="hybrid.ReconstructorNoiseVarianceMultiplier",
        )
        if "ReconstructorNoiseVarianceMultiplier" in section
        else 1.0
    )
    if not np.isfinite(prior_multiplier) or prior_multiplier <= 0:
        raise ValueError(
            "hybrid.ReconstructorNoiseVarianceMultiplier must be positive and finite"
        )
    return HybridConfiguration.from_config(
        physical,
        request=None,
        science_psf_file=None,
        ngs_metric_file=None,
        output=None,
        ngs_psf_file=_resolved_path(section, "NGSHOPSFPath", source=path),
        source=path,
        base_config=ini_source.text,
        lo_model=LowOrderModel.HO_PSF_DRIVEN,
        dtype=section.get("Precision", "float32") if dtype is None else dtype,
        noise_model=noise_model,
        lo_actuation_gain=float(actuation),
        reconstructor_noise_variance_multiplier=float(prior_multiplier),
        one_ngs_displacements=_read_displacements(
            section, "OneNGSDisplacements", (0, 10, 30, 50, 70)
        ),
        multi_ngs_displacements=_read_displacements(
            section, "MultiNGSDisplacements", (20, 40)
        ),
        ngs_magnitude_zeropoint=read_ini_scalar(
            section, "NGSMagZeropoint", label="hybrid.NGSMagZeropoint"
        )
        * _ZEROPOINT_UNIT,
        ngs_mag_standard=section.get("NGSMagStandard"),
    )


def _load_ho_model_configuration(path, *, dtype):
    """Read shared AO fields and HO model options, including the sampled pupil."""
    return load_ao_configuration(
        path,
        decode=partial(_decode_ho_model_configuration, dtype=dtype),
    )


def _ho_observation(ini_source, configuration):
    """Add a standalone observation and science/output paths to the physical model."""
    path, parser = ini_source.path, ini_source.parser
    section = parser[_HYBRID_SECTION]
    if configuration.science_psf_file is None:
        raise ValueError("Configuration requires hybrid.ScienceHOPSFPath.")
    science, ngs, telescope = (
        configuration.science_sources,
        configuration.low_order_sources,
        configuration.telescope,
    )
    if (
        science is None
        or science.directions is None
        or science.wavelengths is None
        or science.wavelengths.size != 1
    ):
        raise ValueError(
            "HO PSF-Driven requires science directions and one science wavelength"
        )
    if (
        ngs is None
        or ngs.directions is None
        or telescope is None
        or telescope.zenith_angle is None
    ):
        raise ValueError(
            "HO PSF-Driven requires NGS directions and telescope.ZenithAngle"
        )
    request = HybridRequest(
        dtype=configuration.dtype,
        science_positions=science.directions,
        ngs_positions=ngs.directions,
        ngs_magnitude=read_ini_array(
            section, "NGSMagnitude", label="hybrid.NGSMagnitude"
        )
        * u.mag,
        wavelength=science.wavelengths[0],
        zenith_angle=telescope.zenith_angle,
        diagnostics_level=section.get("DiagnosticsLevel", DiagnosticsLevel.NONE.value),
    )
    return replace(
        configuration,
        request=request,
        output=_resolved_path(section, "OutputPath", source=path, must_exist=False),
    )


def _read_cartesian_positions(section, field: str) -> u.Quantity:
    """Read the INI's x and y vectors as a single array of angular pairs."""
    x_key, y_key = f"{field}X", f"{field}Y"
    x = read_ini_array(section, x_key, label=f"hybrid.{x_key}")
    y = read_ini_array(section, y_key, label=f"hybrid.{y_key}")
    if x.shape != y.shape:
        raise ValueError(
            f"hybrid.{x_key} and hybrid.{y_key} must have the same length."
        )
    return np.column_stack((x, y)) * u.arcsec


def _resolved_path(section, option, *, source, must_exist=True) -> Path:
    value = section.get(option, "")
    if source is None and value and not Path(value).expanduser().is_absolute():
        raise ValueError(f"A relative hybrid.{option} requires the source INI path.")
    return resolve_ini_path(
        value,
        source=source,
        label=f"hybrid.{option}",
        must_exist=must_exist,
    )


def _mastsel_wind_psd_file(section: SectionProxy) -> Path:
    """Resolve the native wind input with the installed MASTSEL path rules."""
    from mastsel import mavisLO

    raw = section["windPsdFile"]
    if "%" in raw:
        raw = BasicInterpolation().before_get(section.parser, section.name, "windPsdFile", raw, section)
    decode = getattr(mavisLO, "parse_config_value", ast.literal_eval)
    value = decode(raw)
    if not isinstance(value, str) or not value:
        raise ValueError("telescope.windPsdFile requires a quoted, nonempty path.")
    resolved = mavisLO.resolve_config_path(value, path_root="", path_p3=mavisLO.PATH_P3, path_tiptop=mavisLO.PATH_TIPTOP)
    return Path(resolved).absolute()


__all__ = ["HybridConfiguration", "load_configuration", "load_model_configuration"]
