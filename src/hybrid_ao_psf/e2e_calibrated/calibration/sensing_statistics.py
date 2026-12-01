"""Native-free WFS moments and pooled displacement statistics."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ..._validation import validate_psf_dtype


def pooled_displacement_moments(
    displacements_mas: NDArray,
    *,
    dtype=None,
) -> tuple[NDArray, NDArray, NDArray]:
    """Centre one case across all retained frames and realizations.

    Accept finite histories of shape (2,realizations,frames), with at least one
    realization and three retained frames. Return centred histories of that
    shape, the two-component pooled mean, and its 2-by-2 population covariance.
    Differences between realization means remain in the centred distribution.
    """
    dtype = validate_psf_dtype(
        np.asarray(displacements_mas).dtype if dtype is None else dtype
    )
    samples = np.asarray(displacements_mas, dtype=dtype)
    if (
        samples.ndim != 3
        or samples.shape[0] != 2
        or samples.shape[1] < 1
        or samples.shape[2] < 3
        or not np.isfinite(samples).all()
    ):
        raise ValueError("Displacement histories must be finite with shape (2,realizations,frames).")
    mean = samples.mean(axis=(1, 2), keepdims=True)
    centred = samples - mean
    flat = centred.reshape(2, -1)
    covariance = flat @ flat.T / flat.shape[1]
    return centred, mean[:, 0, 0], covariance


def measurement_statistics(
    zero_samples: NDArray,
    shifted_samples: NDArray,
    displacement_mas: float,
    block_draws: int,
    *,
    dtype=None,
) -> dict:
    """Calculate full response/noise matrices from paired angular samples.

    Zero samples are (N0,2); shifted samples are (4,N,2), ordered +x,-x,+y,-y.
    Adjacent signed inputs retain paired draw/block identities. Conditional
    mean removal supplies population noise covariance and whitened zero draws.
    Statistics accumulate in the selected dtype, inferred from inputs if omitted.
    """
    dtype = validate_psf_dtype(
        np.asarray(zero_samples).dtype if dtype is None else dtype
    )
    zero = np.asarray(zero_samples, dtype=dtype)
    shifted = np.asarray(shifted_samples, dtype=dtype)
    displacement_mas = dtype.type(displacement_mas)
    if (
        zero.ndim != 2
        or zero.shape[1] != 2
        or len(zero) < 4
        or shifted.ndim != 3
        or shifted.shape[0] != 4
        or shifted.shape[2] != 2
        or not np.isfinite(zero).all()
        or not np.isfinite(shifted).all()
        or type(block_draws) is not int
        or block_draws < 1
        or shifted.shape[1] % block_draws
        or shifted.shape[1] < 2 * block_draws
        or not np.isfinite(displacement_mas)
        or displacement_mas <= 0
    ):
        raise ValueError("Invalid paired samples, displacement or gain blocks.")
    mean = zero.mean(0)
    centred = zero - mean
    covariance = centred.T @ centred / len(zero)
    white = np.linalg.solve(np.linalg.cholesky(covariance), centred.T).T
    blocks = np.stack(
        [
            (shifted[0] - shifted[1]).reshape(-1, block_draws, 2).mean(1),
            (shifted[2] - shifted[3]).reshape(-1, block_draws, 2).mean(1),
        ],
        axis=-1,
    ) / (2 * displacement_mas)
    gain_matrix = blocks.mean(0)
    means = shifted.mean(1).reshape(2, 2, 2).transpose(2, 0, 1)
    return {
        "mean": mean,
        "covariance": covariance,
        "white": white.astype(dtype),
        "gain_matrix": gain_matrix,
        "gain": np.trace(gain_matrix) / 2,
        "gain_se": blocks.std(0, ddof=1) / np.sqrt(dtype.type(len(blocks))),
        "paired_gain_blocks": blocks,
        "shifted_means": means,
    }
