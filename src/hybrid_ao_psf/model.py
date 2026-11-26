"""Construct the low-order model selected by a resolved Hybrid configuration."""

from pathlib import Path

from numpy.typing import DTypeLike

from ._base_model import BaseModel
from ._validation import validate_psf_dtype
from .config import HybridConfiguration
from .e2e_calibrated.model import E2ECalibratedModel
from .ho_psf_driven.model import HoPsfDrivenModel
from .mastsel.model import MastselModel

_MODEL_CLASSES = {model.kind: model for model in (MastselModel, E2ECalibratedModel, HoPsfDrivenModel)}


def load_model(
    configuration: HybridConfiguration,
    *,
    dtype: DTypeLike | None = None,
    cache_dir: str | Path | None = None,
) -> BaseModel:
    """Build the selected model for full PSF prediction across successive observations.

    Args:
        configuration: Resolved Hybrid configuration with the science PSF library
            and the NGS inputs required by the selected model.
        dtype: Optional precision override. Defaults to the configuration precision.
        cache_dir: Optional directory for reusable HO PSF-Driven calculations.

    Returns:
        The prepared MASTSEL, E2E-Calibrated or HO PSF-Driven model.

    Raises:
        ValueError: If the model, precision or required inputs are invalid.
        FileNotFoundError: If a required model file or interpolator is missing.
    """
    if not isinstance(configuration, HybridConfiguration):
        raise TypeError("configuration must be a HybridConfiguration.")
    try:
        model_class = _MODEL_CLASSES[configuration.lo_model]
    except KeyError as exc:
        raise ValueError(f"Unknown Hybrid model: {configuration.lo_model!r}") from exc
    configuration._check_prediction_paths()
    precision = validate_psf_dtype(configuration.dtype if dtype is None else dtype)
    if cache_dir is not None:
        if model_class is not HoPsfDrivenModel:
            raise ValueError("cache_dir requires the HO PSF-Driven model.")
        return HoPsfDrivenModel.from_configuration(
            configuration, dtype=precision, cache_dir=cache_dir
        )
    return model_class.from_configuration(configuration, dtype=precision)
