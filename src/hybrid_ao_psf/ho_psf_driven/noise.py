"""Reference detector-noise sampling through the solved physical LO loop."""

import numpy as np
from ao_core.models.control import filter_input, integrator_transition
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


def _sample_noise_displacements(states, control, optical, detector):
    """Retain the reference draws, settling criterion and zero-history filter.

    Samples are angular displacements in mas. Rendering centres and covariance
    matches this retained record using AO Core's existing OTF calculation.
    """
    controller = control.controller
    transition = integrator_transition(
        control.feedback, controller.gain, controller.delay
    )
    discard = 512
    while np.linalg.norm(np.linalg.matrix_power(transition, discard), 2) > 1e-10:
        discard *= 2
    frames = _noise_frames(len(states))
    driving = np.zeros((frames + discard, 2))
    for g, state in enumerate(states):
        rng = np.random.default_rng(
            np.random.SeedSequence([_NOISE_SEED_NAMESPACE, _NOISE_SEED, g])
        )
        error = sample_centroid_errors(
            rng,
            state.photons * state.fractions,
            state.means,
            state.coordinates,
            np.eye(2) * optical.centroid_scale,
            detector.read_noise.to_value(u.electron),
            detector.threshold.to_value(u.electron),
            len(driving),
        )
        driving += error @ control.reconstructor_blocks[g].T
    samples = -filter_input(
        driving.T[:, None], control.feedback, controller.gain, controller.delay
    )[:, 0, discard:].T
    return samples
