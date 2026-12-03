"""Construct the low-order model selected by a resolved Hybrid configuration."""

from dataclasses import replace
from typing import Literal

from ao_core.models import RamCache
from ao_core.models.ho import HoPsfConfiguration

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
    backend: Literal["cpu", "mps"] = "cpu",
    precision: Literal["float64", "float32"] | None = None,
    ho_configuration: HoPsfConfiguration | None = None,
    loading: Literal["eager", "ondemand"] = "ondemand",
    cache: RamCache | None = None,
) -> MastselModel | ClosedLoopModel:
    """Build the selected model for full PSF prediction across successive observations.

    Args:
        configuration: Resolved Hybrid configuration and its artifact paths.
            With `ho_configuration`, `HoPsfModel` can supply missing science
            images and missing guide-star images for analytical LO prediction.
        backend: AO Core execution backend for closed-loop prediction.
            MASTSEL uses CPU.
        precision: Optional numerical precision override. Defaults to the
            configuration precision on CPU and to float32 on MPS.
        ho_configuration: Resolved physical AO configuration for closed-loop
            prediction. `HoPsfModel` uses it to calculate missing images.
        loading: Read fitted Fourier coefficients during model loading ("eager")
            or during prediction ("ondemand"). Other inputs use the same
            loading behavior in both modes.
        cache: Optional caller-owned AO Core cache for Analytical and
            Precomputed predictions.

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
    kind = configuration.lo_model
    if kind is LowOrderModel.MASTSEL and cache is not None:
        raise ValueError("The AO Core cache requires Analytical or Precomputed LO.")
    if kind is LowOrderModel.MASTSEL and backend != "cpu":
        raise ValueError("MASTSEL requires backend='cpu'.")
    if precision is None:
        precision = "float32" if backend == "mps" else configuration.dtype.name
    dtype = validate_psf_dtype(precision)
    if ho_configuration is None:
        ho_configuration = configuration.ho_configuration
    if ho_configuration is None:
        configuration._check_prediction_paths()
    match kind:
        case LowOrderModel.MASTSEL:
            model = MastselModel.from_configuration(configuration, dtype=dtype)
            return replace(model, ho_configuration=ho_configuration) if ho_configuration is not None else model
        case LowOrderModel.ANALYTICAL:
            inputs = AnalyticalInputs(configuration, dtype=dtype)
        case LowOrderModel.PRECOMPUTED:
            inputs = PrecomputedInputs.from_configuration(
                configuration, dtype=dtype, eager=loading == "eager"
            )
        case _:
            raise ValueError(f"Unknown Hybrid model: {kind!r}")
    return ClosedLoopModel(
        inputs=inputs,
        dtype=dtype,
        backend=backend,
        cache=cache,
        ho_configuration=ho_configuration,
        science_psfs=BaseModel._configured_science_psfs(configuration, dtype),
        _configuration=configuration if kind is LowOrderModel.PRECOMPUTED else None,
    )
