"""Shared E2E calibration configuration, without native setup interpretation."""

from __future__ import annotations

import ast
from collections.abc import Mapping
from configparser import ConfigParser
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Literal

import numpy as np
from ao_core.io.ini import read_ini, read_ini_scalar
from ao_core.models.config import AtmosphereConfig
from astropy import units as u
from numpy.typing import DTypeLike

from ..._sensing_offsets import (
    MULTI_NGS_DISPLACEMENTS,
    ONE_NGS_DISPLACEMENTS,
    _read_sensing_displacement_sets,
)
from ..._units import _quantity
from ..._validation import validate_psf_dtype
from ...fitted.contracts import _count
from ...fitted.fourier import FOURIER_FREQUENCY_SPACING
from ...fitted.paths import _MODEL_PATHS, _read_path_section
from .contracts import _PhysicalRecord


@dataclass(frozen=True, kw_only=True)
class CovarianceCalibrationSettings:
    """Covariance grid and frame selection controls for calibration.

    Attributes:
        feedback: Increasing positive dimensionless scalar feedback grid points.
        settling_tolerance: Positive bound on retained initial-state propagation.
        maximum_discard: Maximum cut considered when estimating a settled window.
        field_arcsec: Optional Cartesian field knots for the joint fit.
        separation_arcsec: Optional signed separation knots for the joint fit.
        discard_frames: Optional fixed saved-frame discard for the joint fit.
        maximum_iterations: Iteration limit for the joint covariance solver.
        relative_gap: Target relative optimality gap for the joint solver.
        coma_rank_cutoff: Eigenvalue cutoff relative to the largest coma eigenvalue.
    """

    feedback: tuple[float, ...] = tuple(n / 10 for n in range(2, 21))
    settling_tolerance: float = 1e-8
    maximum_discard: int = 500
    field_arcsec: tuple[float, ...] | None = None
    separation_arcsec: tuple[float, ...] | None = None
    discard_frames: int | None = None
    maximum_iterations: int = 500
    relative_gap: float = 0.10
    coma_rank_cutoff: float = 1e-8

    def __post_init__(self):
        values = np.asarray(self.feedback)
        if (
            values.ndim != 1
            or len(values) < 2
            or values.dtype.kind not in "fiu"
            or not np.isfinite(values).all()
            or np.any(values <= 0)
            or np.any(np.diff(values) <= 0)
        ):
            raise ValueError("feedback values must be increasing, positive and finite")
        object.__setattr__(self, "feedback", tuple(map(float, values)))
        if (
            not np.isfinite(self.settling_tolerance)
            or not 0 < self.settling_tolerance < 1
        ):
            raise ValueError("settling_tolerance must lie in (0,1)")
        _count(self.maximum_discard, "maximum_discard")
        for name in ("field_arcsec", "separation_arcsec"):
            axis = getattr(self, name)
            if axis is None:
                continue
            values = np.asarray(axis)
            if (
                values.ndim != 1
                or len(values) < 2
                or values.dtype.kind not in "fiu"
                or not np.isfinite(values).all()
                or np.any(np.diff(values.astype(float)) <= 0)
            ):
                raise ValueError(f"{name} must contain at least two finite, increasing values")
            object.__setattr__(self, name, tuple(map(float, values)))
        if self.discard_frames is not None:
            _count(self.discard_frames, "discard_frames", 0)
        _count(self.maximum_iterations, "maximum_iterations")
        for name in ("relative_gap", "coma_rank_cutoff"):
            value = getattr(self, name)
            if not np.isfinite(value) or not 0 < value < 1:
                raise ValueError(f"{name} must lie in (0, 1)")
            object.__setattr__(self, name, float(value))


@dataclass(frozen=True, kw_only=True)
class ComaCalibrationSettings:
    """Wavefront and detector-noise sampling settings.

    Attributes:
        samples: Independent wavefronts, a positive multiple of four.
        noise_draws: Draws per wavefront/magnitude, a multiple of four.
        noise_seed: Native uint32 seed.
    """

    samples: int = 512
    noise_draws: int = 512
    noise_seed: int = 10003000

    def __post_init__(self):
        for name in ("samples", "noise_draws"):
            _count(getattr(self, name), name, 4)
            if getattr(self, name) % 4:
                raise ValueError(f"{name} must be divisible by four")
        _count(self.noise_seed, "noise_seed", 0)
        if self.noise_seed >= 2**32:
            raise ValueError("noise_seed must fit uint32")


def _sensing_amplitudes(displacement, *, dtype=np.float64):
    """Validate a local shift or the increasing amplitudes of aligned signed pairs."""
    dimension = getattr(displacement, "ndim", 0)
    if dimension not in (0, 1):
        raise ValueError("sensing amplitudes must be scalar or one-dimensional")
    displacement = _quantity(displacement, u.mas, "displacement", dimension, dtype=dtype)
    amplitudes = np.atleast_1d(displacement.value)
    if (
        np.any(amplitudes <= 0) or np.any(np.diff(amplitudes) <= 0)
        or (dimension == 1 and len(amplitudes) < 2)
    ):
        raise ValueError("sensing amplitudes must be positive and increasing")
    return displacement


@dataclass(frozen=True, kw_only=True)
class SensingCalibrationSettings(_PhysicalRecord):
    """Fixed-spot draw and offline command-simulation controls.

    Attributes:
        zero_draws: Draws for conditional noise statistics.
        gain_draws: Draws per signed displacement.
        block_draws: Equal native batch length.
        seed: Native draw/simulation seed, below 2**31.
        noise_realizations: Independent command histories per case.
        noise_frames: Retained simulation frames after settling.
        discard_frames: Initial simulation frames excluded from statistics.
        displacement: Positive angular shift amplitude for live acquisition and
            INI configuration. Offline settings can supply the increasing vector
            of amplitudes recorded in saved telemetry.
    """

    zero_draws: int = 4096
    gain_draws: int = 16384
    block_draws: int = 1024
    seed: int = 261013700
    noise_realizations: int = 8
    noise_frames: int = 8192
    discard_frames: int = 512
    displacement: u.Quantity = field(default_factory=lambda: 10.0 * u.mas)

    def __post_init__(self):
        for name in ("zero_draws", "gain_draws", "block_draws"):
            _count(getattr(self, name), name, 4)
        _count(self.seed, "seed", 0)
        if self.seed >= 2**31:
            raise ValueError("sensing seed must fit uint31")
        for name in ("noise_realizations", "noise_frames", "discard_frames"):
            _count(getattr(self, name), name)
        displacement = _sensing_amplitudes(self.displacement)
        if self.noise_frames < 4:
            raise ValueError(
                "need >=4 simulation frames"
            )
        object.__setattr__(self, "displacement", displacement)


@dataclass(frozen=True, kw_only=True)
class ReconstructorCalibrationSettings:
    """Native-prior table/build controls, without detector configuration.

    Attributes:
        representation: Product P*EE or separate P,EE table axes.
        signal_point_count: Number of points along the photon or P*EE axis.
        fwhm_point_count: Number of points along the FWHM axis.
        ee_point_count: Number of points along the EE axis for the separate representation.
        padding: Fractional range padding, in [0,1).
        interpolation: Linear or log-linear covariance interpolation.
    """

    representation: str = "product"
    signal_point_count: int = 129
    fwhm_point_count: int = 97
    ee_point_count: int = 17
    padding: float = 0.1
    interpolation: str = "log-linear"

    def __post_init__(self):
        if self.representation not in (
            "product",
            "separate",
        ) or self.interpolation not in ("linear", "log-linear"):
            raise ValueError("unsupported noise-prior representation/interpolation")
        for name in ("signal_point_count", "fwhm_point_count", "ee_point_count"):
            _count(getattr(self, name), name, 2)
        if not np.isfinite(self.padding) or not 0 <= self.padding < 1:
            raise ValueError("padding must lie in [0,1)")


@dataclass(frozen=True, kw_only=True)
class E2ECalibrationConfiguration:
    """Shared INI fields and effective controls, with no native dependencies.

    Attributes:
        dtype: Resolved real calculation precision, float32 by default.
        source: Absolute shared INI path.
        covariance_model: Planned or existing covariance JSON manifest path.
        coma_model: Planned or existing response JSON manifest path.
        sensing_model: Planned or existing sensor JSON manifest path.
        reconstructor_model: Planned or existing prior JSON manifest path.
        science_psf: Science HO interpolator path for standalone prediction.
        ngs_psf: NGS HO PSF interpolator path for live fixed-spot measurements.
        ngs_metrics: NGS HO metric interpolator path for calibrated prediction.
        atmosphere: Nominal zenith atmosphere represented by the covariance histories.
        covariance: Effective common interpolator controls.
        covariance_field_pairs: Use the calibrated field-pair fit and spatial spline.
        coma: Effective response controls.
        sensing: Effective fixed-spot/simulation controls.
        sensing_displacement_sets: Signed-axis amplitudes in mas for separate
            one- and multi-NGS fits, from the same INI keys as Analytical.
        reconstructor: Effective prior controls.
        fourier_frequency_spacing: Normalized frequency spacing in inverse mas
            for fitted Fourier tables.

    Paths are resolved relative to the INI, without opening them. Loading this
    configuration does not imply that calibration or source products exist.
    Each workflow requires the provider paths it uses.
    """

    dtype: DTypeLike = np.float32
    source: Path
    covariance_model: Path | None = None
    coma_model: Path | None = None
    sensing_model: Path | None = None
    reconstructor_model: Path | None = None
    science_psf: Path | None = None
    ngs_psf: Path | None = None
    ngs_metrics: Path | None = None
    atmosphere: AtmosphereConfig | None = None
    covariance: CovarianceCalibrationSettings = field(
        default_factory=CovarianceCalibrationSettings
    )
    covariance_field_pairs: bool = False
    coma: ComaCalibrationSettings = field(default_factory=ComaCalibrationSettings)
    sensing: SensingCalibrationSettings = field(
        default_factory=SensingCalibrationSettings
    )
    sensing_displacement_sets: tuple[tuple[float, ...], tuple[float, ...]] = (
        ONE_NGS_DISPLACEMENTS, MULTI_NGS_DISPLACEMENTS,
    )
    reconstructor: ReconstructorCalibrationSettings = field(
        default_factory=ReconstructorCalibrationSettings
    )
    fourier_frequency_spacing: float = FOURIER_FREQUENCY_SPACING

    def __post_init__(self):
        if not np.isfinite(self.fourier_frequency_spacing) or self.fourier_frequency_spacing <= 0:
            raise ValueError("[fourier] FrequencySpacing must be positive and finite.")
        object.__setattr__(self, "dtype", validate_psf_dtype(self.dtype))
        object.__setattr__(self, "source", Path(self.source).expanduser().resolve())
        for name in _MODEL_KEYS + _PROVIDER_KEYS:
            value = getattr(self, name)
            if value is None:
                continue
            path = Path(value).expanduser()
            if not path.is_absolute():
                path = self.source.parent / path
            object.__setattr__(self, name, path.resolve())
        targets = [
            path for name in _MODEL_KEYS if (path := getattr(self, name)) is not None
        ]
        if len(set(targets)) != len(targets):
            raise ValueError("calibration model destinations must be distinct")
        for name, cls in _SETTINGS.items():
            if not isinstance(getattr(self, name), cls):
                raise TypeError(f"{name} must be {cls.__name__}")
        if any(path.suffix != ".json" for path in targets):
            raise ValueError("calibration model paths must name JSON manifests")

    def with_overrides(
        self,
        *,
        dtype: DTypeLike | None = None,
        covariance: Mapping[str, object] | None = None,
        coma: Mapping[str, object] | None = None,
        sensing: Mapping[str, object] | None = None,
        reconstructor: Mapping[str, object] | None = None,
    ) -> E2ECalibrationConfiguration:
        """Apply explicit mapping overrides above INI/defaults, returning a new config.

        Omit an option to retain its existing value. Unknown fields and explicit
        invalid values raise; callers should omit absent CLI options entirely.

        Args:
            dtype: Optional calculation precision override.
            covariance: Overrides for named covariance settings.
            coma: Overrides for named coma settings.
            sensing: Overrides for named sensing settings.
            reconstructor: Overrides for named reconstructor settings.

        Returns:
            A new validated configuration with the same input and output paths.

        Raises:
            ValueError: If an override changes a field to an unsupported value.
            TypeError: If an override names an unsupported setting.
        """
        updates = {} if dtype is None else {"dtype": validate_psf_dtype(dtype)}
        for name, override in [
            ("covariance", covariance),
            ("coma", coma),
            ("sensing", sensing),
            ("reconstructor", reconstructor),
        ]:
            if override is not None:
                updates[name] = replace(getattr(self, name), **override)
        return replace(self, **updates)


_SENSING_ASTERISM_COUNT_KEYS = (
    "OneNGSAsterisms",
    "TwoNGSAsterisms",
    "ThreeNGSAsterisms",
)

_SETTINGS = {
    "covariance": CovarianceCalibrationSettings,
    "coma": ComaCalibrationSettings,
    "sensing": SensingCalibrationSettings,
    "reconstructor": ReconstructorCalibrationSettings,
}
_MODEL_KEYS = (
    "covariance_model",
    "coma_model",
    "sensing_model",
    "reconstructor_model",
)
_PROVIDER_KEYS = ("science_psf", "ngs_psf", "ngs_metrics")


def _ini_key(name: str) -> str:
    """Convert a Python configuration field to its key in the split INIs."""
    acronyms = {"ee", "fwhm", "ngs", "psf"}
    return "".join(
        word.upper() if word in acronyms else word.title() for word in name.split("_")
    )


def load_e2e_calibration_configuration(
    path: str | Path,
    *,
    covariance_family: Literal["calibrated", "analytical"] = "calibrated",
) -> E2ECalibrationConfiguration:
    """Read model paths, precision and calibration settings from one INI.

    Resolve provider paths in [inputs] relative to the INI. Existing native
    workflows can also supply model destinations in [outputs]. Read precision
    from [settings]. The four calibration
    sections use their family names.
    Provider paths can be omitted when the workflow uses saved telemetry.
    The optional [atmosphere] records the nominal zenith profile of the
    covariance histories.
    Existing combined INIs can use [e2e] with [calibration.<family>].
    Parsing opens no model or native files. Unknown keys in owned sections
    raise. Values use Python literals; enum strings may be
    unquoted. Fixed controller and photometry settings are supplied by the
    configured native adapter, then saved with accepted products.

    Args:
        path: Shared calibration INI. Relative file paths resolve from its directory.
        covariance_family: Select the corresponding `[covariance.<family>]`
            section when present. Otherwise use the legacy covariance section.

    Returns:
        Effective settings and resolved file paths for calibration.

    Raises:
        FileNotFoundError: If the INI is missing.
        ValueError: If required keys are missing or owned settings are invalid.
    """
    source, parser = read_ini(path)
    return _read_e2e_calibration_configuration(
        parser, source, covariance_family=covariance_family
    )


def _read_e2e_calibration_configuration(
    parser: ConfigParser,
    source: Path,
    *,
    covariance_family: Literal["calibrated", "analytical"] = "calibrated",
) -> E2ECalibrationConfiguration:
    """Read calibration values and resolve paths from an already parsed INI."""
    unknown_sections = {
        section for section in parser.sections() if section.startswith("calibration.")
    } - {f"calibration.{name}" for name in _SETTINGS}
    if unknown_sections:
        raise ValueError(f"Unknown calibration sections: {sorted(unknown_sections)}")
    if parser.defaults():
        raise ValueError("[DEFAULT] values are not supported in the shared E2E INI")
    if covariance_family not in ("calibrated", "analytical"):
        raise ValueError(f"Unknown covariance family: {covariance_family}")
    combined = parser.has_section("e2e")
    if combined and any(name in parser for name in ("inputs", "outputs", "settings")):
        raise ValueError("Use either [e2e] or separate [inputs] and [outputs].")
    if not combined and any(section.startswith("calibration.") for section in parser):
        raise ValueError(
            "Use short calibration section names with [inputs] and [outputs]."
        )

    if combined:
        names = _MODEL_KEYS + _PROVIDER_KEYS
        values = _read_path_section(
            parser,
            source,
            "e2e",
            {name: name for name in names},
            required=names,
            additional=("precision",),
        )
        values["dtype"] = validate_psf_dtype(parser["e2e"].get("precision", "float32"))
    else:
        values = _read_path_section(
            parser, source, "outputs", _MODEL_PATHS
        )
        inputs = _read_path_section(
            parser,
            source,
            "inputs",
            {"NGSPSFPath": "ngs_psf"},
        )
        values.update(inputs)
        settings = parser["settings"] if parser.has_section("settings") else {}
        if unknown := settings.keys() - {"Precision"}:
            raise ValueError(f"Unknown keys in [settings]: {sorted(unknown)}")
        values["dtype"] = validate_psf_dtype(settings.get("Precision", "float32"))
    for family, cls in _SETTINGS.items():
        legacy_keys = combined
        section = f"calibration.{family}" if legacy_keys else family
        if family == "covariance" and parser.has_section(f"covariance.{covariance_family}"):
            section = f"covariance.{covariance_family}"
            legacy_keys = False
        raw_values = dict(parser[section]) if parser.has_section(section) else {}
        if section == "sensing":
            # The calibration recipe selects the asterisms for the blur fit.
            for key in _SENSING_ASTERISM_COUNT_KEYS:
                raw_values.pop(key, None)
        field_names = {
            field.name if legacy_keys else _ini_key(field.name): field.name
            for field in fields(cls)
        }
        unknown = raw_values.keys() - field_names.keys()
        if unknown:
            raise ValueError(f"Unknown keys in [{section}]: {sorted(unknown)}")
        kwargs = {}
        for key, raw in raw_values.items():
            name = field_names[key]
            default = getattr(cls(), name)
            if isinstance(default, u.Quantity):
                kwargs[name] = (
                    u.Quantity(raw) if legacy_keys else float(raw) * default.unit
                )
                continue
            try:
                kwargs[name] = ast.literal_eval(raw)
            except (ValueError, SyntaxError):
                if isinstance(default, str):
                    kwargs[name] = raw
                else:
                    raise TypeError(f"Invalid [{section}] {key}: {raw}") from None
        values[family] = cls(**kwargs)
    if parser.has_section("fourier"):
        fourier = parser["fourier"]
        if unknown := fourier.keys() - {"FrequencySpacing"}:
            raise ValueError(f"Unknown keys in [fourier]: {sorted(unknown)}")
        if "FrequencySpacing" in fourier:
            values["fourier_frequency_spacing"] = read_ini_scalar(
                fourier, "FrequencySpacing", label="[fourier] FrequencySpacing"
            )
    atmosphere = AtmosphereConfig.from_ini(parser)
    return E2ECalibrationConfiguration(
        source=source,
        atmosphere=atmosphere,
        covariance_field_pairs=(
            covariance_family == "calibrated"
            and parser.has_section("covariance.calibrated")
        ),
        sensing_displacement_sets=_read_sensing_displacement_sets(
            parser["hybrid"] if parser.has_section("hybrid") else {}
        ),
        **values,
    )
