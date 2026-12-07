"""Command-line entry point for one standalone Hybrid AO PSF simulation."""

from __future__ import annotations

import argparse
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import get_args

from ao_core.models import DiskCache, RamCache

from .contracts import DiagnosticsLevel, HoModel, LoModel
from .standalone import run_configuration

_DEFAULTS_FILE = ".hybrid-ao-psf.toml"
_EXECUTION_CHOICES = {
    "backend": ("cpu", "mps"),
    "diagnostics": tuple(level.value for level in DiagnosticsLevel),
    "precision": ("float32", "float64"),
}
_DEFAULTS_KEYS = {
    "cache": {"ram_bytes", "disk_bytes", "disk_path", "paths"},
    "execution": _EXECUTION_CHOICES.keys(),
}


def _read_defaults_file(path: Path) -> dict[str, dict[str, object]]:
    try:
        with path.open("rb") as stream:
            settings = tomllib.load(stream)
    except tomllib.TOMLDecodeError as exc:
        raise ValueError(f"{path}: {exc}") from exc

    unknown = settings.keys() - _DEFAULTS_KEYS.keys()
    if unknown:
        raise ValueError(f"{path}: unknown settings: {", ".join(sorted(unknown))}")
    for section, defaults in settings.items():
        if not isinstance(defaults, dict):
            raise TypeError(f"{path}: {section} must be a TOML table")
        unknown = defaults.keys() - _DEFAULTS_KEYS[section]
        if unknown:
            raise ValueError(
                f"{path}: unknown {section} settings: {", ".join(sorted(unknown))}"
            )
    return settings


def _read_defaults() -> tuple[Path, dict[str, dict[str, object]]]:
    working_directory = Path.cwd()
    for directory in (working_directory, *working_directory.parents):
        try:
            return directory, _read_defaults_file(directory / _DEFAULTS_FILE)
        except FileNotFoundError:
            continue
    return working_directory, {}


def read_cache_settings(path: str | Path) -> dict[str, object]:
    """Read the cache section of an explicit Hybrid defaults TOML file.

    Resolve disk paths relative to the file and preserve their lookup order.
    Return settings without opening a cache. A file without a cache section
    returns an empty mapping.
    """
    source = Path(path).expanduser().resolve()
    settings = _read_defaults_file(source).get("cache", {})
    if "paths" in settings:
        if "disk_path" in settings or "disk_bytes" in settings:
            raise ValueError(f"{source}: choose either cache.paths or cache.disk_path and cache.disk_bytes")
        settings["paths"] = _resolve_disk_paths(settings["paths"], source.parent, source)
    elif "disk_path" in settings:
        settings["disk_path"] = _resolve_disk_path(settings["disk_path"], source.parent, source)
    return settings


def _execution_options(arguments, defaults, path):
    options = {}
    for name, choices in _EXECUTION_CHOICES.items():
        value = getattr(arguments, name)
        if value is None:
            value = defaults.get(name)
        if value is not None:
            if value not in choices:
                raise ValueError(f"{path}: execution.{name} must be one of {', '.join(choices)}")
            options[name] = value
    return options


def _cli_disk_paths(arguments, parser):
    paths = []
    for values in arguments.disk_cache:
        if len(values) not in (2, 3):
            parser.error("--disk-cache expects PATH RETENTION [MAX_BYTES]")
        path, retention, *budget = values
        settings = {"path": path, "retention": retention}
        if budget:
            try:
                settings["max_disk_bytes"] = int(budget[0])
            except ValueError:
                parser.error("--disk-cache MAX_BYTES must be an integer")
        paths.append(settings)
    return paths


def _resolve_disk_path(path, base_directory, source):
    if not isinstance(path, str) or not path.strip():
        raise ValueError(f"{source}: disk_path must be a nonempty string")
    return base_directory / Path(path).expanduser()


def _resolve_disk_paths(settings, base_directory, source):
    if not isinstance(settings, list) or not settings:
        raise ValueError(f"{source}: cache.paths must be a nonempty array of tables")
    paths = []
    for index, item in enumerate(settings, start=1):
        path = item.get("path") if isinstance(item, dict) else None
        if not isinstance(path, str) or not path.strip():
            raise ValueError(f"{source}: disk cache path {index} requires a nonempty path string")
        paths.append(dict(item, path=base_directory / Path(path).expanduser()))
    return paths


def _ordered_disk_cache(settings, base_directory, source, ram_options):
    try:
        from ao_core.models import DiskCachePath
    except ImportError as exc:
        raise RuntimeError("Ordered disk cache paths require AO Core's DiskCachePath") from exc

    paths = []
    for index, options in enumerate(_resolve_disk_paths(settings, base_directory, source), start=1):
        try:
            paths.append(DiskCachePath(**options))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"{source}: disk cache path {index}: {exc}") from exc
    return DiskCache(paths=paths, **ram_options)


def _cache_options(arguments, defaults, defaults_directory, parser):
    ram_limit = arguments.ram_cache_bytes
    if ram_limit is None:
        ram_limit = defaults.get("ram_bytes")
    ram_options = {} if ram_limit is None else {"max_bytes": ram_limit}
    single_path_override = arguments.disk_cache_path is not None or arguments.disk_cache_bytes is not None
    if arguments.disk_cache:
        if single_path_override:
            parser.error("--disk-cache cannot be combined with --disk-cache-path or --disk-cache-bytes")
        paths = _cli_disk_paths(arguments, parser)
        return _ordered_disk_cache(paths, Path.cwd(), "--disk-cache", ram_options)

    defaults_path = defaults_directory / _DEFAULTS_FILE
    if "paths" in defaults and not single_path_override:
        if "disk_path" in defaults or "disk_bytes" in defaults:
            raise ValueError(f"{defaults_path}: choose either cache.paths or cache.disk_path and cache.disk_bytes")
        return _ordered_disk_cache(defaults["paths"], defaults_directory, defaults_path, ram_options)

    disk_limit = arguments.disk_cache_bytes
    if disk_limit is None:
        disk_limit = defaults.get("disk_bytes")
    disk_path = arguments.disk_cache_path
    if disk_path is None and "disk_path" in defaults:
        disk_path = _resolve_disk_path(defaults["disk_path"], defaults_directory, defaults_path)
    if (disk_path is None) != (disk_limit is None):
        parser.error("--disk-cache-path and --disk-cache-bytes must be supplied together")
    if disk_path is not None:
        return DiskCache(path=disk_path, max_disk_bytes=disk_limit, **ram_options)
    return None if ram_limit is None else RamCache(**ram_options)


def main(argv: Sequence[str] | None = None) -> int:
    """Run one selected-model INI file and write one HDF5 result."""
    parser = argparse.ArgumentParser(
        prog="hybrid-ao-psf",
        description="Run one Hybrid AO PSF simulation with the selected low-order model.",
    )
    parser.add_argument(
        "configuration",
        type=Path,
        help="Hybrid INI for the selected model and observation",
    )
    parser.add_argument("--ho-model", choices=get_args(HoModel), help="science high-order model")
    parser.add_argument("--lo-model", choices=get_args(LoModel), help="low-order model")
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="HDF5 result path (relative to the working directory)",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="replace an existing result file",
    )
    execution_arguments = parser.add_argument_group(
        "execution options",
        description=f"Flags override execution defaults from the nearest {_DEFAULTS_FILE}.",
    )
    execution_arguments.add_argument(
        "--backend", choices=_EXECUTION_CHOICES["backend"], help="AO Core backend (default: cpu)"
    )
    execution_arguments.add_argument(
        "--precision",
        choices=_EXECUTION_CHOICES["precision"],
        help="prediction precision (default: float64 on CPU, float32 on MPS)",
    )
    execution_arguments.add_argument(
        "--diagnostics",
        choices=_EXECUTION_CHOICES["diagnostics"],
        help="optional diagnostics to save (default: none)",
    )
    cache_arguments = parser.add_argument_group(
        "cache options",
        description=f"Flags override cache defaults from the nearest {_DEFAULTS_FILE}.",
    )
    cache_arguments.add_argument(
        "--ram-cache-bytes",
        type=int,
        help="RAM cache limit in bytes (disk-backed default: 4000000000)",
    )
    cache_arguments.add_argument(
        "--disk-cache-bytes", type=int, help="disk cache limit in bytes"
    )
    cache_arguments.add_argument(
        "--disk-cache-path", type=Path, help="directory for shared disk cache entries"
    )
    cache_arguments.add_argument(
        "--disk-cache", action="append", nargs="+", metavar="SETTING",
        help="PATH RETENTION [MAX_BYTES]. Repeat to set disk lookup order.",
    )
    arguments = parser.parse_args(argv)
    try:
        defaults_directory, defaults = _read_defaults()
        defaults_path = defaults_directory / _DEFAULTS_FILE
        execution = _execution_options(arguments, defaults.get("execution", {}), defaults_path)
        cache_defaults = {} if arguments.lo_model == "mastsel" else defaults.get("cache", {})
        cache = _cache_options(arguments, cache_defaults, defaults_directory, parser)
        run_configuration(
            arguments.configuration,
            ho_model=arguments.ho_model,
            lo_model=arguments.lo_model,
            output=arguments.output,
            overwrite=arguments.overwrite,
            backend=execution.get("backend", "cpu"),
            dtype=execution.get("precision"),
            diagnostics=execution.get("diagnostics", DiagnosticsLevel.NONE),
            cache=cache,
        )
    except (OSError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"hybrid-ao-psf: {type(exc).__name__}: {exc}\n")
    return 0


__all__ = ["main", "read_cache_settings"]
