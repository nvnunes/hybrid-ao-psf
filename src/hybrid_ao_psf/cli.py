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
    "cache": {"ram_bytes", "disk_bytes", "disk_path"},
    "execution": _EXECUTION_CHOICES.keys(),
}


def _read_defaults() -> tuple[Path, dict[str, dict[str, object]]]:
    working_directory = Path.cwd()
    for directory in (working_directory, *working_directory.parents):
        path = directory / _DEFAULTS_FILE
        try:
            with path.open("rb") as stream:
                settings = tomllib.load(stream)
        except FileNotFoundError:
            continue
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
        return directory, settings
    return working_directory, {}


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
    arguments = parser.parse_args(argv)
    try:
        defaults_directory, defaults = _read_defaults()
        defaults_path = defaults_directory / _DEFAULTS_FILE
        execution = _execution_options(arguments, defaults.get("execution", {}), defaults_path)
        cache_defaults = defaults.get("cache", {})
        ram_limit = arguments.ram_cache_bytes
        if ram_limit is None:
            ram_limit = cache_defaults.get("ram_bytes")
        disk_limit = arguments.disk_cache_bytes
        if disk_limit is None:
            disk_limit = cache_defaults.get("disk_bytes")
        disk_path = arguments.disk_cache_path
        if disk_path is None and "disk_path" in cache_defaults:
            path_value = cache_defaults["disk_path"]
            if not isinstance(path_value, str) or not path_value:
                raise ValueError(f"{defaults_path}: disk_path must be a nonempty string")
            disk_path = defaults_directory / Path(path_value).expanduser()
        if (disk_path is None) != (disk_limit is None):
            parser.error("--disk-cache-path and --disk-cache-bytes must be supplied together")

        cache = None
        if disk_path is not None and disk_limit is not None:
            ram_options = {} if ram_limit is None else {"max_bytes": ram_limit}
            cache = DiskCache(path=disk_path, max_disk_bytes=disk_limit, **ram_options)
        elif ram_limit is not None:
            cache = RamCache(max_bytes=ram_limit)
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


__all__ = ["main"]
