"""Standalone configuration, file loading, and output workflow."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Literal

import numpy as np
from ao_core.models import RamCache
from ao_core.photometry import photons_per_frame_to_magnitudes
from numpy.typing import DTypeLike

from ._coordinates import _cartesian_to_polar
from ._version import __version__
from .ao_core.model import AOCorePsfModel
from .config import HybridConfiguration, load_configuration
from .contracts import (
    DiagnosticsLevel,
    HoModel,
    HybridOutput,
    HybridResult,
    LoModel,
    LowOrderModel,
)
from .engine import _prepare_observation, simulate
from .interpolation import BasePsfInterpolator
from .mastsel.model import MastselPsfModel
from .model import load_model
from .result_io import _save_result


def simulate_configuration(
    configuration: HybridConfiguration,
    *,
    diagnostics: DiagnosticsLevel | str = DiagnosticsLevel.NONE,
    requested_outputs: Iterable[HybridOutput] = (),
) -> HybridResult:
    """Load the configuration's fitted providers and run one simulation.

    Args:
        configuration: Parsed Hybrid configuration with a model-specific
            request and paths to its PSF providers.
        diagnostics: Optional data to retain. Use "none", "validation" or "debug".
        requested_outputs: Optional in-memory result fields accepted by `simulate()`.

    Returns:
        Final science PSFs, jitter and requested outputs.

    Raises:
        TypeError: If configuration is not a HybridConfiguration.
        ValueError: If model-specific inputs are missing or invalid.
        FileNotFoundError: If a required file is missing.
    """
    if not isinstance(configuration, HybridConfiguration):
        raise TypeError("configuration must be a HybridConfiguration.")
    if configuration.request is None:
        raise ValueError(
            "Standalone simulation requires an observation request. "
            "Use load_configuration() for a complete standalone INI."
        )
    return simulate(
        configuration.request, lo_model=load_model(configuration), diagnostics=diagnostics,
        requested_outputs=requested_outputs,
    )


def _simulation_settings(
    configuration: HybridConfiguration,
    model: MastselPsfModel | AOCorePsfModel,
    diagnostics: DiagnosticsLevel,
) -> dict[str, str]:
    """Record the selected model, original INI and resolved provider paths."""
    settings = {
        "name": configuration.lo_model.value,
        "version": __version__,
        "base_config": configuration.base_config,
        "diagnostics_level": diagnostics.value,
    }
    if configuration.ho_model is not None:
        settings["ho_model"] = configuration.ho_model
    if configuration.science_psf_file is not None:
        science_kind = "interpolator" if isinstance(model.science_psfs, BasePsfInterpolator) else "library"
        settings[f"science_ho_psf_{science_kind}_path"] = str(configuration.science_psf_file)
    if configuration.lo_model is LowOrderModel.ANALYTICAL:
        if configuration.ngs_psf_file is not None:
            ngs_kind = "interpolator" if isinstance(model.inputs._ngs_psfs, BasePsfInterpolator) else "library"
            settings[f"ngs_ho_psf_{ngs_kind}_path"] = str(configuration.ngs_psf_file)
        settings["noise_model"] = configuration.noise_model
        return settings
    if isinstance(model, MastselPsfModel):
        settings["ngs_ho_metric_interpolator_path"] = model._input_files["ngs_metrics"]
        settings["non_psd_policy"] = configuration.non_psd_policy.value
    else:
        inputs = model.inputs
        settings["ngs_ho_metric_interpolator_path"] = inputs._input_files["ngs_metrics"]
        for family in ("covariance", "coma", "sensing", "reconstructor"):
            settings[f"{family}_model_path"] = inputs._input_files[f"{family}_model"]
        if configuration.noise_model == "fourier":
            settings["noise_model"] = "fourier"
            settings["fourier_table_path"] = inputs._input_files["fourier_tables"]
    return settings


def run_configuration(
    ini: str | Path,
    *,
    ho_model: HoModel | None = None,
    lo_model: LoModel | None = None,
    output: str | Path,
    overwrite: bool = False,
    backend: Literal["cpu", "mps"] = "cpu",
    dtype: DTypeLike | None = None,
    diagnostics: DiagnosticsLevel | str = DiagnosticsLevel.NONE,
    cache: RamCache | None = None,
) -> HybridResult:
    """Run a single Hybrid INI and save its standalone HDF5 result.

    Args:
        ini: Hybrid INI containing the model settings and observation.
        ho_model: Science HO choice. Infer it from the science library when omitted.
        lo_model: LO choice. Infer it from the fitted model bank when omitted.
        output: HDF5 destination. Relative paths resolve against the working directory.
        overwrite: Whether an existing result file may be replaced.
        backend: AO Core execution backend. MASTSEL uses CPU.
        dtype: Prediction precision override. Defaults to float64 on CPU
            and float32 on MPS.
        diagnostics: Optional data to retain and save. Use "none", "validation" or "debug".
        cache: Optional caller-owned AO Core cache for Analytical and Precomputed LO.

    Returns:
        The saved simulation result.

    Raises:
        FileNotFoundError: If the INI or a required provider is missing.
        FileExistsError: If the result already exists and overwrite is false.
        ValueError: If configuration or scientific inputs are invalid.
    """
    diagnostics = DiagnosticsLevel(diagnostics)
    if dtype is None and backend == "mps":
        dtype = "float32"
    configuration = load_configuration(ini, ho_model=ho_model, lo_model=lo_model, dtype=dtype)
    configuration._validate_saved_diagnostics(diagnostics)
    destination = Path(output).expanduser().resolve()

    model = load_model(
        configuration, backend=backend, precision=configuration.dtype.name, cache=cache,
    )
    result = simulate(configuration.request, lo_model=model, diagnostics=diagnostics)
    request = _prepare_observation(configuration.request, model)
    ngs_r, ngs_theta = _cartesian_to_polar(request.ngs_positions.astype(np.float64))
    ngs_magnitude = request.ngs_magnitude
    if request.ngs_photons_per_frame is not None:
        # The shared result format describes the asterism in magnitudes.
        ngs_magnitude = photons_per_frame_to_magnitudes(
            request.ngs_photons_per_frame, model.inputs._photometry
        )
    setup = {}
    if configuration.ngs_magnitude_zeropoint is not None:
        setup["ngs_magnitude_zeropoint"] = configuration.ngs_magnitude_zeropoint.astype(
            model.dtype
        )
    _save_result(
        destination,
        result,
        overwrite=overwrite,
        simulation=_simulation_settings(configuration, model, diagnostics),
        setup=setup,
        options={
            "zenith_angle": request.zenith_angle,
            "ngs_r": ngs_r,
            "ngs_theta": ngs_theta,
            "ngs_magnitude": ngs_magnitude,
        },
    )
    return result


__all__ = ["run_configuration", "simulate_configuration"]
