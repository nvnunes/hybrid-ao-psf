"""Resolve the paths used by the shared Precomputed loader."""

from collections.abc import Mapping
from configparser import ConfigParser
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

from ao_core.io.ini import resolve_ini_path

from .fourier import FOURIER_TABLE_FILE

_MODEL_PATHS = {
    "CovarianceModelPath": "covariance_model",
    "ComaModelPath": "coma_model",
    "SensingModelPath": "sensing_model",
    "ReconstructorModelPath": "reconstructor_model",
}
_MODEL_KEYS = tuple(_MODEL_PATHS.values())
_MODEL_DIRECTORY_KEY = "PrecomputedModelPath"
_RECORDED_MODEL_DIRECTORY_KEY = "E2ECalibratedModelPath"
_PREDICTION_PATHS = {
    _MODEL_DIRECTORY_KEY: "model_directory",
    _RECORDED_MODEL_DIRECTORY_KEY: "model_directory",
    "ScienceHOPSFPath": "science_psf",
    "NGSMetricsPath": "ngs_metrics",
}


def _read_path_section(
    parser: ConfigParser,
    source: Path,
    section: str,
    fields: Mapping[str, str],
    *,
    required: tuple[str, ...] = (),
    additional: tuple[str, ...] = (),
    check_unknown: bool = True,
) -> dict[str, Path]:
    """Validate one path section and resolve its shared configuration fields."""
    paths = parser[section] if parser.has_section(section) else {}
    if missing := set(required) - paths.keys():
        raise ValueError(f"[{section}] requires paths: {', '.join(sorted(missing))}")
    if check_unknown and (unknown := paths.keys() - fields.keys() - set(additional)):
        raise ValueError(f"Unknown keys in [{section}]: {sorted(unknown)}")
    return {
        name: resolve_ini_path(
            paths[key], source=source, label=f"[{section}] {key}", must_exist=False
        )
        for key, name in fields.items()
        if key in paths
    }


@dataclass(frozen=True, kw_only=True)
class FittedModelPaths:
    """Resolved product manifests and prediction libraries."""

    source: Path
    covariance_model: Path
    coma_model: Path
    sensing_model: Path
    reconstructor_model: Path
    science_psf: Path | None = None
    ngs_metrics: Path | None = None

    def __post_init__(self):
        if any(getattr(self, key).suffix != ".json" for key in _MODEL_KEYS):
            raise ValueError("fitted model paths must name JSON manifests")


    @property
    def fourier_tables(self) -> Path:
        """Resolve the optional Fourier bank beside the sensing manifest."""
        return self.sensing_model.with_name(FOURIER_TABLE_FILE)


def read_fitted_paths(parser, source, *, include_science=True):
    """Resolve shared fitted-path keys, including recorded calibration INIs."""
    if parser.defaults():
        raise ValueError("[DEFAULT] values are not supported in the shared E2E INI")
    if not include_science:
        parser = _without_science_paths(parser)
    if parser.has_section("e2e"):
        if any(name in parser for name in ("inputs", "outputs", "settings")):
            raise ValueError("Use either [e2e] or separate [inputs] and [outputs].")
        fields = (*_MODEL_KEYS, "science_psf", "ngs_psf", "ngs_metrics")
        values = _read_path_section(
            parser, source, "e2e", {name: name for name in fields},
            required=fields if include_science else tuple(key for key in fields if key != "science_psf"),
            additional=("precision",),
        )
        values.pop("ngs_psf")
    else:
        values = _read_prediction_paths(parser, source)
    return FittedModelPaths(source=source, **values)


def _without_science_paths(parser):
    parser = deepcopy(parser)
    for section, key in (("hybrid", "ScienceHOPSFPath"), ("inputs", "SciencePSFPath"), ("e2e", "science_psf")):
        if parser.has_section(section):
            parser.remove_option(section, key)
    return parser


def _read_prediction_paths(parser: ConfigParser, source: Path) -> dict[str, Path]:
    """Read shared prediction keys or the historical standalone input section."""
    if parser.has_section("inputs"):
        if parser.has_section("hybrid") and parser["hybrid"].keys() & _PREDICTION_PATHS.keys():
            raise ValueError("Use one section for E2E prediction paths: [hybrid] or [inputs].")
        return _read_path_section(
            parser, source, "inputs",
            _MODEL_PATHS | {"SciencePSFPath": "science_psf", "NGSMetricsPath": "ngs_metrics"},
            required=tuple(_MODEL_PATHS),
        )
    keys = parser["hybrid"].keys() if parser.has_section("hybrid") else set()
    directory_keys = keys & {_MODEL_DIRECTORY_KEY, _RECORDED_MODEL_DIRECTORY_KEY}
    if len(directory_keys) != 1:
        raise ValueError(f"[hybrid] requires one {_MODEL_DIRECTORY_KEY}")
    paths = _read_path_section(
        parser, source, "hybrid", _PREDICTION_PATHS,
        check_unknown=False,
    )
    directory = paths.pop("model_directory")
    paths.update({
        name: directory / f"{name.removesuffix('_model')}.json"
        for name in _MODEL_KEYS
    })
    return paths
