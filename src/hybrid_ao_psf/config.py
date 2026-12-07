"""Physical model settings and standalone Hybrid observation loading."""

from __future__ import annotations

import ast
import hashlib
from configparser import BasicInterpolation, SectionProxy
from copy import deepcopy
from dataclasses import dataclass, field, fields, replace
from io import StringIO
from pathlib import Path
from typing import get_args

import numpy as np
from ao_core.io.ini import (
    IniSource,
    parse_ini,
    read_ini_array,
    read_ini_scalar,
    read_ini_source,
    resolve_ini_path,
)
from ao_core.models.config import Configuration
from ao_core.models.ho import (
    HoPsfConfiguration,
    decode_ho_psf,
    read_ho_reconstruction_settings,
)
from ao_core.models.lo import centroid_noise_frames
from ao_core.photometry import WFSPhotometryConfig, photons_per_frame_to_magnitudes
from astropy import units as u
from numpy.typing import DTypeLike

from ._base_model import BaseModel
from ._diagnostic_io import diagnostic_fields
from ._p3 import p3_science_paths, validate_p3_science_ini
from ._sensing_offsets import (
    MULTI_NGS_DISPLACEMENTS,
    ONE_NGS_DISPLACEMENTS,
    _read_sensing_displacement_sets,
)
from ._validation import validate_psf_dtype
from .contracts import (
    DiagnosticsLevel,
    HoModel,
    HybridRequest,
    LoModel,
    LowOrderModel,
    NonPsdPolicy,
    _positive_scalar,
)
from .fitted.files import read_calibration_model_files
from .fitted.paths import _PREDICTION_PATHS, FittedModelPaths, read_fitted_paths
from .interpolation import load_psf_metric_interpolator
from .psf_library import _load_psf_source

_HYBRID_SECTION = "hybrid"
_ANALYTICAL_SETTINGS = frozenset({
    "NGSHOPSFPath",
    "NGSMagZeropoint",
    "NoiseModel",
    "FourierFrequencyBand",
    "OneNGSDisplacements",
    "MultiNGSDisplacements",
    "LOActuationGain",
    "ReconstructorNoiseVarianceMultiplier",
})

_ZEROPOINT_UNIT = u.photon / (u.m**2 * u.s)
_LEGACY_FLUX_ZEROPOINT = 1e10 * _ZEROPOINT_UNIT

@dataclass(frozen=True)
class HybridConfiguration(Configuration):
    """Shared AO inputs, model settings and optional standalone observation.

    Model-only loading leaves request as None. Standalone loading sets
    the request from the INI observation. The caller selects the model precision.

    Attributes:
        request: Validated standalone observation, or None for model-only loading.
        ho_model: Selected science high-order model.
        ho_configuration: Physical settings for AO Core HO prediction on demand.
        p3_ini: Resolved INI text when P3 supplies science HO.
        lo_model: Selected low-order model.
        mastsel_ini: MASTSEL configuration text for MASTSEL runs.
        non_psd_policy: Covariance conditioning policy for MASTSEL.
        science_psf_file: Optional science PSF file to bind to the model.
        ngs_metric_file: NGS metric library for MASTSEL or E2E-Calibrated.
            Analytical uses NGS images instead.
        source: Source INI path for resolving relative file references, when available.
        dtype: Prediction precision. Defaults to float64. Analytical physical
            calculations stay float64.
        base_config: Source INI text.
        ngs_magnitude_zeropoint: MASTSEL/Analytical zero-magnitude flux
            before WFS area scaling, in photon per square metre per second.
        ngs_psf_file: NGS PSF library or interpolator path for Analytical.
        inversion_floor: Relative numerical floor for the common HO reconstructor.
        estimator_regularization: Common HO reconstructor's diagonal regularization
            as a fraction of the mean prior slope variance.
        noise_model: Analytical blur uses Sampled Centroid Error by default and also accepts
            gaussian or fourier. Precomputed blur defaults to Fourier when
            a fitted bank is present and to Single Gaussian otherwise.
        fourier_frequency_band: Normalized frequency coverage per axis for
            Direct Fourier and the offline bank builders.
        one_ngs_displacements: Signed-axis displacement magnitudes in mas for
            measuring sensing responses with one NGS; a configured zero appears once.
        multi_ngs_displacements: Displacement magnitudes in mas for multiple NGSs.
        calibrated_inputs: Resolved fitted model and metric file settings; None for other models.
            Loading configuration does not acquire native data or load fitted models.
    """

    request: HybridRequest | None
    science_psf_file: Path | None
    ngs_metric_file: Path | None
    source: Path | None
    lo_model: LowOrderModel
    base_config: str
    ho_model: HoModel | None = None
    ho_configuration: HoPsfConfiguration | None = None
    p3_ini: str | None = None
    ngs_magnitude_zeropoint: u.Quantity | None = None
    calibrated_inputs: FittedModelPaths | None = None
    mastsel_ini: str | None = None
    non_psd_policy: NonPsdPolicy = NonPsdPolicy.ERROR
    ngs_psf_file: Path | None = None
    dtype: DTypeLike = np.float64
    noise_model: str | None = None
    fourier_frequency_band: float | None = None
    one_ngs_displacements: tuple[float, ...] = ONE_NGS_DISPLACEMENTS
    multi_ngs_displacements: tuple[float, ...] = MULTI_NGS_DISPLACEMENTS
    inversion_floor: float = 1e-12
    estimator_regularization: float = 0.0
    lo_actuation_gain: float = 1.0
    reconstructor_noise_variance_multiplier: float = 1.0

    _wind_psd_file: Path | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self):
        super().__post_init__()
        object.__setattr__(self, "dtype", validate_psf_dtype(self.dtype))
        if self.lo_model is LowOrderModel.ANALYTICAL:
            band = self.fourier_frequency_band
            if self.noise_model is None:
                object.__setattr__(self, "noise_model", "sampled")
            if self.noise_model == "fourier" and band is None:
                raise ValueError("Direct Fourier requires [hybrid] FourierFrequencyBand.")
            if band is not None and (not np.isfinite(band) or band <= 0):
                raise ValueError("hybrid.FourierFrequencyBand must be positive and finite.")
        if self.lo_model is LowOrderModel.PRECOMPUTED:
            if self.noise_model not in (None, "gaussian", "fourier"):
                raise ValueError("Precomputed NoiseModel must be gaussian or fourier.")
            inputs = self.calibrated_inputs
            if inputs is not None and self.ngs_metric_file != inputs.ngs_metrics:
                raise ValueError("E2E ngs_metric_file must match calibrated_inputs.ngs_metrics.")
            if self.noise_model is None:
                has_fourier = inputs is not None and inputs.fourier_tables.is_file()
                object.__setattr__(self, "noise_model", "fourier" if has_fourier else "gaussian")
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
        if self.science_psf_file is None and self.p3_ini is None and (
            self.ho_model == "interpolated" or self.ho_configuration is None
        ):
            raise ValueError("PSF prediction requires a science PSF library (ScienceHOPSFPath or SciencePSFPath).")
        if self.lo_model is LowOrderModel.ANALYTICAL:
            if self.ngs_psf_file is None and self.ho_configuration is None:
                raise ValueError("Analytical prediction requires an NGS PSF library.")
        elif self.ngs_metric_file is None:
            raise ValueError("PSF prediction requires an NGS metric library (NGSMetricsPath).")

    def validate_prediction_inputs(self) -> None:
        """Validate the configured science and NGS prediction providers."""
        self._check_prediction_paths()
        BaseModel._configured_science_psfs(self, self.dtype)
        match self.lo_model:
            case LowOrderModel.MASTSEL | LowOrderModel.PRECOMPUTED:
                load_psf_metric_interpolator(self.ngs_metric_file)
            case LowOrderModel.ANALYTICAL:
                if self.ngs_psf_file is not None:
                    _load_psf_source(self.ngs_psf_file, dtype=np.float64)
            case _:
                raise ValueError(f"Unknown Hybrid model: {self.lo_model!r}")

    def prediction_inputs_checksum(self) -> str:
        """Return a SHA-256 checksum of the selected model's prediction inputs.

        Hash the configured science and NGS libraries in role order. MASTSEL
        includes its optional native wind PSD file. Analytical
        also includes the resolved pupil amplitude and pitch. E2E-Calibrated
        includes its fitted manifests after verifying their array files.
        A selected Fourier bank is hashed as a prediction input. P3 includes
        its resolved configuration and optical files.
        Reload the configuration to include changes to the sampled pupil on disk.
        """
        self._check_prediction_paths()
        checksum = hashlib.sha256(self.lo_model.value.encode("ascii"))
        ngs_library = self.ngs_psf_file if self.lo_model is LowOrderModel.ANALYTICAL else self.ngs_metric_file
        libraries = [path for path in (self.science_psf_file, ngs_library) if path is not None]
        if self.p3_ini is not None:
            checksum.update(b"p3 science HO")
            checksum.update(self.p3_ini.encode())
            libraries.extend(p3_science_paths(self.p3_ini, self.source))
        elif self.ho_configuration is not None:
            role = b"analytical science HO" if self.science_psf_file is None else b"analytical NGS HO"
            checksum.update(role)
            checksum.update(self.base_config.encode())
            libraries.extend(_ho_optical_paths(self))
        if self._wind_psd_file is not None:
            libraries.append(self._wind_psd_file)
        for library in libraries:
            with library.open("rb") as stream:
                checksum.update(hashlib.file_digest(stream, "sha256").digest())

        if self.lo_model is LowOrderModel.ANALYTICAL:
            if self.pupil is None:
                raise ValueError("Analytical requires the configured sampled pupil")
            checksum.update(np.asarray(self.pupil.pitch.to_value(u.m), dtype="<f8").tobytes())
            checksum.update(np.ascontiguousarray(self.pupil.amplitude, dtype="<f8"))
        elif self.lo_model is LowOrderModel.PRECOMPUTED:
            inputs = self.calibrated_inputs
            if inputs is None:
                raise ValueError("E2E-Calibrated requires configured calibration files.")
            for path in (inputs.covariance_model, inputs.coma_model, inputs.sensing_model, inputs.reconstructor_model):
                files = read_calibration_model_files(path)
                checksum.update(bytes.fromhex(files.manifest.sha256))
            if self.noise_model == "fourier":
                with inputs.fourier_tables.open("rb") as stream:
                    checksum.update(hashlib.file_digest(stream, "sha256").digest())
        return checksum.hexdigest()

    def _validate_saved_diagnostics(self, level: DiagnosticsLevel) -> None:
        if (
            level is DiagnosticsLevel.DEBUG
            and self.lo_model is LowOrderModel.PRECOMPUTED
            and self.noise_model == "fourier"
        ):
            raise ValueError("Saved Fourier results support diagnostics=none or validation.")

    def diagnostic_fields(self, level: DiagnosticsLevel | str) -> dict:
        """Declare one batch row from the configured PSF libraries and noise mode."""
        level = DiagnosticsLevel(level)
        self._validate_saved_diagnostics(level)
        science_shape = ngs_shape = frames = None
        coma_orders = 1
        if level is DiagnosticsLevel.DEBUG:
            self._check_prediction_paths()
            if self.science_psf_file is None:
                side = int(self.science_detector.field_of_view.to_value(u.pix))
                science_shape = side, side
            else:
                science_shape = BaseModel.load_science_psfs(self.science_psf_file, self.dtype).psf_shape
            if self.lo_model is LowOrderModel.ANALYTICAL:
                if self.ngs_psf_file is not None:
                    ngs_shape = _load_psf_source(self.ngs_psf_file, dtype=np.float64).psf_shape
                else:
                    side = int(self.low_order_detector.field_of_view.to_value(u.pix))
                    ngs_shape = side, side
                if self.noise_model == "sampled":
                    frames = centroid_noise_frames()
            elif self.lo_model is LowOrderModel.PRECOMPUTED:
                from .fitted.coma import load_coma_calibration

                coma_orders = load_coma_calibration(self.calibrated_inputs.coma_model).num_orders
        return diagnostic_fields(
            self.lo_model, level, dtype=self.dtype, psf_shape=science_shape,
            ngs_psf_shape=ngs_shape, noise_frames=frames,
            coma_orders=coma_orders,
        )

    @property
    def e2e_configuration(self) -> Path | None:
        """Return the source of the resolved E2E calibration inputs, when present."""
        return self.calibrated_inputs.source if self.calibrated_inputs else None


def load_configuration(
    ini: str | Path | IniSource,
    *,
    ho_model: HoModel | None = None,
    lo_model: LoModel | None = None,
    dtype: DTypeLike | None = None,
) -> HybridConfiguration:
    """Load the model and observation settings for a standalone Hybrid run.

    Args:
        ini: Hybrid INI path or parsed INI source with its original directory.
        ho_model: Science HO choice. Infer it from the science library when omitted.
        lo_model: LO choice. Infer it from the fitted model bank when omitted.
        dtype: Optional float32 or float64 precision override.

    Returns:
        Configuration with a standalone observation request.

    Raises:
        FileNotFoundError: If the INI or a required path is missing.
        ValueError: If the model or standalone settings are invalid.
    """
    ini = _configuration_ini(ini)
    if not ini.parser.has_section(_HYBRID_SECTION):
        raise ValueError("Configuration requires [hybrid].")
    configuration = load_model_configuration(ini, ho_model=ho_model, lo_model=lo_model, dtype=dtype)
    configuration._check_prediction_paths()
    match configuration.lo_model:
        case LowOrderModel.MASTSEL:
            return _mastsel_observation(ini, configuration)
        case LowOrderModel.PRECOMPUTED:
            return _calibrated_observation(ini, configuration)
        case LowOrderModel.ANALYTICAL:
            return _ho_observation(configuration)


def load_model_configuration(
    ini: str | Path | IniSource,
    *,
    ho_model: HoModel | None = None,
    lo_model: LoModel | None = None,
    dtype: DTypeLike | None = None,
) -> HybridConfiguration:
    """Resolve settings for a selected model independently of any observation.

    Args:
        ini: INI path or parsed AO Core IniSource. For an embedded INI, its
            original directory resolves relative paths without reopening the file.
        ho_model: Science HO choice. Infer it from the science library when omitted.
        lo_model: LO choice. Infer it from the fitted model bank when omitted.
        dtype: Prediction precision override. Defaults to float64.

    Returns:
        Model settings and library paths, with request unset.

    Raises:
        FileNotFoundError: If the INI or a required path is missing.
        ValueError: If the model selection, settings or precision are invalid.
    """
    source = _configuration_ini(ini)
    ho_model, kind = _select_models(source, ho_model, lo_model)
    analytical_ho = ho_model == "analytical"
    interpolate_ho = ho_model == "interpolated"
    dtype = np.float64 if dtype is None else dtype
    p3_ini = None
    if ho_model == "p3" or source.text is None:
        stream = StringIO()
        source.parser.write(stream)
        if ho_model == "p3":
            validate_p3_science_ini(source.parser)
            p3_ini = stream.getvalue()
        if source.text is None:
            source = replace(source, text=stream.getvalue())
    parser = source.parser
    physical = Configuration.from_ini(
        parser, ini_path=source.path, load_pupil=analytical_ho or kind is LowOrderModel.ANALYTICAL
    )
    if kind is LowOrderModel.ANALYTICAL:
        model = _decode_ho_model_configuration(source, physical, dtype=dtype)
        if interpolate_ho:
            model = replace(model, science_psf_file=_resolved_path(parser["hybrid"], "ScienceHOPSFPath", source=source.path))
    elif kind is LowOrderModel.PRECOMPUTED:
        model = _calibrated_model_configuration(source, physical, dtype, include_science=interpolate_ho)
    else:
        model = _mastsel_model_configuration(source, physical, dtype, include_science=interpolate_ho)
    analytical_ngs = kind is LowOrderModel.ANALYTICAL and model.ngs_psf_file is None
    ho_configuration = decode_ho_psf(source, physical) if analytical_ho or analytical_ngs else None
    if ho_model == "interpolated" and model.science_psf_file is None:
        raise ValueError("PSF prediction requires a science PSF library (ScienceHOPSFPath or SciencePSFPath).")
    return replace(model, ho_model=ho_model, ho_configuration=ho_configuration, p3_ini=p3_ini)


def _select_models(source, ho_model, lo_model):
    parser = source.parser
    hybrid = parser["hybrid"] if parser.has_section("hybrid") else {}
    if lo_model is None:
        has_bank = any(hybrid.get(key, "").strip() for key in (
            "PrecomputedModelPath", "E2ECalibratedModelPath",
        )) or any(parser.has_option("inputs", key) for key in (
            "CovarianceModelPath", "ComaModelPath", "SensingModelPath", "ReconstructorModelPath",
        )) or parser.has_section("e2e")
        lo_model = "precomputed" if has_bank else "analytical"
    if lo_model not in get_args(LoModel):
        raise ValueError(f"Invalid lo_model {lo_model!r}. Choose from {', '.join(get_args(LoModel))}.")
    if ho_model is None:
        has_library = bool(hybrid.get("ScienceHOPSFPath", "").strip())
        if lo_model == "mastsel":
            has_library |= any(key in hybrid for key in ("science_psf_file", "science_psf_artifact"))
        elif lo_model == "precomputed":
            has_library |= parser.has_option("inputs", "SciencePSFPath") or parser.has_option("e2e", "science_psf")
        ho_model = "interpolated" if has_library else "analytical"
    if ho_model not in get_args(HoModel):
        raise ValueError(f"Invalid ho_model {ho_model!r}. Choose from {', '.join(get_args(HoModel))}.")
    return ho_model, LowOrderModel(lo_model)


def _ho_optical_paths(configuration):
    parser = parse_ini(configuration.base_config)
    paths = []
    for section, keys in (
        ("telescope", ("PathPupil", "PathApodizer", "PathStaticOn")),
        ("DM", ("SurfaceGeometry", "PathInfGeometry")),
        ("DM_science", ("SurfaceGeometry", "PathInfGeometry")),
    ):
        if section not in parser:
            continue
        if section != "telescope" and "SurfaceGeometry" in parser[section]:
            keys = ("SurfaceGeometry",)
        for key in keys:
            value = parser.get(section, key, fallback="").strip().strip("'\"")
            if value:
                source = configuration.source or Path(value).expanduser()
                paths.append(resolve_ini_path(value, source=source, label=f"{section}.{key}"))
    return paths


def _uncertainty_ho_configuration(configuration: HybridConfiguration) -> HoPsfConfiguration:
    """Resolve the physical inputs used for temporal covariance with fitted LO."""
    parser = parse_ini(configuration.base_config)
    source = IniSource(parser=parser, path=configuration.source)
    physical = Configuration(
        **{item.name: getattr(configuration, item.name) for item in fields(Configuration)}
    )
    if physical.pupil is None:
        pupil = Configuration.from_ini(parser, ini_path=source.path).pupil
        physical = replace(physical, pupil=pupil)
    return replace(decode_ho_psf(source, physical), detector_origin="geometric")


def _configuration_ini(ini: str | Path | IniSource) -> IniSource:
    """Use an embedded INI directly or read a configuration file once."""
    if isinstance(ini, IniSource):
        return ini
    path = Path(ini).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Hybrid AO PSF configuration not found: {path}")
    return read_ini_source(path)


def _calibrated_model_configuration(source, physical, dtype, *, include_science):
    """Resolve the fitted inputs and prediction libraries from the calibrated INI."""
    parser = source.parser
    if source.path is None:
        raise ValueError("E2E-Calibrated requires the source path to resolve its fitted inputs.")
    if parser.get("hybrid", "NonPSDPolicy", fallback="error") != "error":
        raise ValueError("E2E-calibrated configuration requires NonPSDPolicy = error.")
    inputs = read_fitted_paths(parser, source.path, include_science=include_science)
    noise_model = parser.get("hybrid", "NoiseModel", fallback=None)
    return HybridConfiguration.from_config(
        physical, lo_model=LowOrderModel.PRECOMPUTED, source=source.path, base_config=source.text,
        dtype=dtype, calibrated_inputs=inputs,
        science_psf_file=inputs.science_psf,
        request=None, ngs_metric_file=inputs.ngs_metrics, noise_model=noise_model,
    )


def _mastsel_model_configuration(source, physical, dtype, *, include_science):
    """Resolve the MASTSEL model inputs from its INI."""
    parser = source.parser
    section = parser["hybrid"] if parser.has_section("hybrid") else {}
    if "pixel_scale_mas" in section:
        raise ValueError("hybrid.pixel_scale_mas is not supported; the science PSF file owns the pixel scale.")
    science_psf_file = (
        _mastsel_library_path(section, "ScienceHOPSFPath", "science_psf_file", source=source.path)
        if include_science else None
    )
    ngs_metric_file = _mastsel_library_path(
        section, "NGSMetricsPath", "ngs_metric_file", source=source.path,
    )
    policy = section.get("non_psd_policy", "error")
    try:
        policy = NonPsdPolicy(str(policy).strip().lower())
    except ValueError as exc:
        raise ValueError("non_psd_policy must be 'error' or 'clip'.") from exc
    native = deepcopy(parser)
    native.remove_section(_HYBRID_SECTION)
    low_order_sources = physical.low_order_sources
    zeropoint = None
    if low_order_sources is not None:
        zeropoint = low_order_sources.magnitude_zeropoint
        native.remove_option("sources_LO", "Magnitude")
        native.remove_option("sources_LO", "MagnitudeZeropoint")
    native_ini = StringIO()
    native.write(native_ini)
    if zeropoint is None and "ngs_magnitude_zeropoint" in section:
        value = read_ini_scalar(section, "ngs_magnitude_zeropoint", label="hybrid.ngs_magnitude_zeropoint")
        zeropoint = _positive_scalar(value * _ZEROPOINT_UNIT, _ZEROPOINT_UNIT, "ngs_magnitude_zeropoint", dtype=None)
    return HybridConfiguration.from_config(
        physical, lo_model=LowOrderModel.MASTSEL, source=source.path, base_config=source.text,
        mastsel_ini=native_ini.getvalue(), dtype=dtype, science_psf_file=science_psf_file,
        ngs_metric_file=ngs_metric_file, non_psd_policy=policy, request=None,
        ngs_magnitude_zeropoint=zeropoint,
    )


def _mastsel_library_path(section, key, legacy_key, *, source) -> Path | None:
    """Resolve the shared library key and detect conflicts with retained MASTSEL INIs."""
    artifact_key = legacy_key.removesuffix("_file") + "_artifact"
    keys = [name for name in (key, legacy_key, artifact_key) if name in section]
    if not keys:
        return None
    selected = keys[0]
    if any(section[name] != section[selected] for name in keys[1:]):
        raise ValueError(f"Conflicting hybrid.{selected} paths.")
    return _resolved_path(section, selected, source=source)


def _mastsel_observation(ini_source: IniSource, configuration: HybridConfiguration) -> HybridConfiguration:
    """Complete a MASTSEL configuration with the standalone observation."""
    parser = ini_source.parser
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

    if "output" in hybrid_section:
        raise ValueError("Set the result path with --output or the Python output argument.")
    if "diagnostics_level" in hybrid_section:
        raise ValueError("Set diagnostics with --diagnostics or the Python run argument.")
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
    magnitudes, zeropoint = _read_mastsel_magnitudes(
        hybrid_section, configuration, (len(low_order_sources.directions),)
    )
    request = HybridRequest(
        science_positions=science_sources.directions,
        ngs_positions=low_order_sources.directions,
        ngs_magnitude=magnitudes,
        wavelength=science_wavelengths[0],
        zenith_angle=telescope_config.zenith_angle,
    )
    return replace(
        configuration, request=request,
        ngs_magnitude_zeropoint=zeropoint,
    )


def _read_mastsel_magnitudes(
    hybrid_section: SectionProxy, ao_config: HybridConfiguration, ngs_shape: tuple[int, ...]
) -> tuple[u.Quantity, u.Quantity]:
    """Resolve magnitudes for current INIs and adapt legacy effective rates."""
    magnitudes = ao_config.low_order_sources.magnitudes
    flux_key = "ngs_flux_photon_per_s"
    if magnitudes is not None:
        if flux_key in hybrid_section:
            raise ValueError(f"Specify either [sources_LO] Magnitude or hybrid.{flux_key}.")
        zeropoint = ao_config.ngs_magnitude_zeropoint
        if zeropoint is None:
            raise ValueError("Configuration requires [sources_LO] MagnitudeZeropoint.")
        return magnitudes, zeropoint

    if flux_key not in hybrid_section:
        raise ValueError(
            f"Configuration requires [sources_LO] Magnitude or hybrid.{flux_key}."
        )
    values = read_ini_array(hybrid_section, flux_key, label=f"hybrid.{flux_key}")
    if values.shape != ngs_shape:
        raise ValueError(f"hybrid.{flux_key} must match sources_LO coordinates.")
    if np.any(values <= 0.0):
        raise ValueError(f"hybrid.{flux_key} must be positive.")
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
        collecting_area=telescope_config.diameter**2,
        n_channels=float(low_order_detector.lenslet_counts[0].value),
        frame_rate=low_order_loop.frame_rate,
        zeropoint=zeropoint,
    )
    magnitudes = photons_per_frame_to_magnitudes(
        values * (u.photon / u.s) / low_order_loop.frame_rate, photometry
    )
    return magnitudes, zeropoint


def _calibrated_observation(ini_source: IniSource, configuration: HybridConfiguration) -> HybridConfiguration:
    """Add the standalone observation to the resolved fitted inputs."""
    hybrid_section = ini_source.parser[_HYBRID_SECTION]
    allowed = {
        "NonPSDPolicy",
    } | _PREDICTION_PATHS.keys() | _ANALYTICAL_SETTINGS
    unknown = set(hybrid_section) - allowed
    if unknown:
        raise ValueError(
            f"unsupported E2E [hybrid] keys: {sorted(unknown)}"
        )
    science = configuration.science_sources
    ngs = configuration.low_order_sources
    if science is None or science.directions is None:
        raise ValueError("[sources_science] requires Zenith and Azimuth.")
    if ngs is None or ngs.directions is None:
        raise ValueError("[sources_LO] requires Zenith and Azimuth.")
    if ngs.magnitudes is None:
        raise ValueError("[sources_LO] requires Magnitude for standalone prediction.")
    if science.wavelengths is None or science.wavelengths.size != 1:
        raise ValueError(
            "[sources_science] Wavelength requires one science wavelength."
        )
    telescope = configuration.telescope
    if telescope is None or telescope.zenith_angle is None:
        raise ValueError("[telescope] requires ZenithAngle.")

    request = HybridRequest(
        science_positions=science.directions,
        ngs_positions=ngs.directions,
        ngs_magnitude=ngs.magnitudes,
        wavelength=science.wavelengths[0],
        zenith_angle=telescope.zenith_angle,
    )
    science_psf_path = configuration.science_psf_file
    if configuration.ngs_metric_file is None:
        raise ValueError("Calibrated prediction requires NGSMetricsPath.")
    if science_psf_path is not None and not science_psf_path.is_file():
        raise FileNotFoundError(f"science PSF file not found: {science_psf_path}")
    return replace(configuration, request=request)


def _decode_ho_model_configuration(ini_source, physical, *, dtype):
    """Resolve physical model options without reading standalone observation inputs."""
    path, parser = ini_source.path, ini_source.parser
    if not parser.has_section(_HYBRID_SECTION):
        raise ValueError("Configuration requires [hybrid].")
    section = parser[_HYBRID_SECTION]
    one_ngs_displacements, multi_ngs_displacements = _read_sensing_displacement_sets(section)
    allowed = {
        "Precision",
        "ScienceHOPSFPath",
    } | _ANALYTICAL_SETTINGS | _PREDICTION_PATHS.keys()
    if set(section) - allowed:
        raise ValueError(
            f"Unsupported Analytical [hybrid] keys: {sorted(set(section) - allowed)}"
        )
    noise_model = section.get("NoiseModel")
    if noise_model not in (None, "gaussian", "sampled", "fourier"):
        raise ValueError("hybrid.NoiseModel must be gaussian, sampled or fourier")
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
    low_order_sources = physical.low_order_sources
    zeropoint = None if low_order_sources is None else low_order_sources.magnitude_zeropoint
    if zeropoint is None and "NGSMagZeropoint" in section:
        zeropoint = read_ini_scalar(
            section, "NGSMagZeropoint", label="hybrid.NGSMagZeropoint"
        ) * _ZEROPOINT_UNIT
    if zeropoint is None:
        raise ValueError("Analytical requires [sources_LO] MagnitudeZeropoint.")
    inversion_floor, regularization = read_ho_reconstruction_settings(ini_source)
    return HybridConfiguration.from_config(
        physical,
        request=None,
        science_psf_file=None,
        ngs_metric_file=None,
        ngs_psf_file=(
            _resolved_path(section, "NGSHOPSFPath", source=path)
            if "NGSHOPSFPath" in section else None
        ),
        source=path,
        base_config=ini_source.text,
        lo_model=LowOrderModel.ANALYTICAL,
        dtype=dtype,
        noise_model=noise_model,
        fourier_frequency_band=(
            read_ini_scalar(section, "FourierFrequencyBand", label="hybrid.FourierFrequencyBand")
            if "FourierFrequencyBand" in section else None
        ),
        inversion_floor=inversion_floor,
        estimator_regularization=regularization,
        lo_actuation_gain=float(actuation),
        reconstructor_noise_variance_multiplier=float(prior_multiplier),
        one_ngs_displacements=one_ngs_displacements,
        multi_ngs_displacements=multi_ngs_displacements,
        ngs_magnitude_zeropoint=zeropoint,
    )


def _ho_observation(configuration: HybridConfiguration) -> HybridConfiguration:
    """Add a standalone observation to the physical model configuration."""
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
            "Analytical requires science directions and one science wavelength"
        )
    if (
        ngs is None
        or ngs.directions is None
        or telescope is None
        or telescope.zenith_angle is None
    ):
        raise ValueError(
            "Analytical requires NGS directions and telescope.ZenithAngle"
        )
    detector = configuration.low_order_detector
    photons = None if detector is None else detector.photons_per_frame
    if ngs.magnitudes is None and photons is None:
        raise ValueError("Supply [sources_LO] Magnitude or [sensor_LO] NumberPhotons.")
    request = HybridRequest(
        science_positions=science.directions,
        ngs_positions=ngs.directions,
        ngs_magnitude=ngs.magnitudes,
        ngs_photons_per_frame=photons,
        wavelength=science.wavelengths[0],
        zenith_angle=telescope.zenith_angle,
    )
    return replace(configuration, request=request)


def _resolved_path(section, option, *, source) -> Path:
    value = section.get(option, "")
    if source is None and value and not Path(value).expanduser().is_absolute():
        raise ValueError(f"A relative hybrid.{option} requires the source INI path.")
    return resolve_ini_path(
        value,
        source=source,
        label=f"hybrid.{option}",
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
