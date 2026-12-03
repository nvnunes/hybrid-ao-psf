"""Command-line entry point for one standalone Hybrid AO PSF simulation."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import get_args

from .contracts import DiagnosticsLevel, HoModel, LoModel
from .standalone import run_configuration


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
    parser.add_argument(
        "--precision",
        choices=("float32", "float64"),
        help="prediction precision (default: float64)",
    )
    parser.add_argument(
        "--diagnostics",
        choices=[level.value for level in DiagnosticsLevel],
        default=DiagnosticsLevel.NONE.value,
        help="optional diagnostics to save (default: none)",
    )
    arguments = parser.parse_args(argv)
    try:
        run_configuration(
            arguments.configuration,
            ho_model=arguments.ho_model,
            lo_model=arguments.lo_model,
            output=arguments.output,
            overwrite=arguments.overwrite,
            dtype=arguments.precision,
            diagnostics=arguments.diagnostics,
        )
    except (OSError, TypeError, ValueError, RuntimeError) as exc:
        parser.exit(1, f"hybrid-ao-psf: {type(exc).__name__}: {exc}\n")
    return 0


__all__ = ["main"]
