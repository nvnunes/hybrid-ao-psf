"""Reference detector-noise sampling for HO PSF-Driven prediction."""

import numpy as np
from ao_core.models.sensing import sample_centroid_errors
from astropy import units as u

_ONE_NGS_NOISE_FRAMES = 2**20
_MULTI_NGS_NOISE_FRAMES = 2**18
_NOISE_SEED = 0
_NOISE_SEED_NAMESPACE = 20261024


def _noise_frames(num_ngs=None):
    """Retained displacement samples for one observation or a mixed batch."""
    if num_ngs is None:
        return max(_ONE_NGS_NOISE_FRAMES, _MULTI_NGS_NOISE_FRAMES)
    return _ONE_NGS_NOISE_FRAMES if num_ngs == 1 else _MULTI_NGS_NOISE_FRAMES


def _sample_centroid_noise(states, optical, detector, frames):
    """Yield one history of seeded angular centroid errors per guide star."""
    for g, state in enumerate(states):
        rng = np.random.default_rng(
            np.random.SeedSequence([_NOISE_SEED_NAMESPACE, _NOISE_SEED, g])
        )
        yield sample_centroid_errors(
            rng,
            state.photons * state.fractions,
            state.means,
            state.coordinates,
            np.eye(2) * optical.centroid_scale,
            detector.read_noise.to_value(u.electron),
            detector.threshold.to_value(u.electron),
            frames,
        )
