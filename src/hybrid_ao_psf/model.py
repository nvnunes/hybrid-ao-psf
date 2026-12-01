"""Construct the low-order model selected by a resolved Hybrid configuration."""

from pathlib import Path
from typing import Literal

from numpy.typing import DTypeLike

from ._base_model import BaseModel
from ._validation import validate_psf_dtype
from .closed_loop.analytical import AnalyticalInputs
from .closed_loop.model import ClosedLoopModel
from .closed_loop.precomputed import PrecomputedInputs
from .config import HybridConfiguration
from .contracts import LowOrderModel
from .mastsel.model import MastselModel


def load_model(
    configuration: HybridConfiguration,
    *,
    dtype: DTypeLike | None = None,
    cache_dir: str | Path | None = None,
    loading: Literal["eager", "ondemand"] = "ondemand",
) -> MastselModel | ClosedLoopModel:
    """Build the selected model for full PSF prediction across successive observations.

    Args:
        configuration: Resolved Hybrid configuration with the science PSF library
            and the NGS inputs required by the selected model.
        dtype: Optional precision override. Defaults to the configuration precision.
        cache_dir: Optional directory for reusable analytical calculations.
        loading: Read fitted Fourier coefficients during model loading ("eager")
            or during prediction ("ondemand"). Other inputs use the same
            loading behavior in both modes.

    Returns:
        The prepared MASTSEL or closed-loop model.

    Raises:
        ValueError: If the model, precision, loading mode or required inputs are invalid.
        FileNotFoundError: If a required model file or interpolator is missing.
    """
    if not isinstance(configuration, HybridConfiguration):
        raise TypeError("configuration must be a HybridConfiguration.")
    if loading not in ("eager", "ondemand"):
        raise ValueError("loading must be 'eager' or 'ondemand'.")
    configuration._check_prediction_paths()
    precision = validate_psf_dtype(configuration.dtype if dtype is None else dtype)
    kind = configuration.lo_model
    if cache_dir is not None and kind is not LowOrderModel.ANALYTICAL:
        raise ValueError("cache_dir requires analytical inputs.")
    match kind:
        case LowOrderModel.MASTSEL:
            return MastselModel.from_configuration(configuration, dtype=precision)
        case LowOrderModel.ANALYTICAL:
            inputs = AnalyticalInputs(configuration, dtype=precision, cache_dir=cache_dir)
        case LowOrderModel.PRECOMPUTED:
            inputs = PrecomputedInputs.from_configuration(
                configuration, dtype=precision, eager=loading == "eager"
            )
        case _:
            raise ValueError(f"Unknown Hybrid model: {kind!r}")
    return ClosedLoopModel(
        inputs=inputs,
        dtype=precision,
        science_psfs=BaseModel._configured_science_psfs(configuration, precision),
    )
