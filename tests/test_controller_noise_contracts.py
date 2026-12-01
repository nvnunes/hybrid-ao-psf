"""Standalone controller covariance and noise-blur scientific contracts."""

import subprocess
import sys

import numpy as np
import pytest
from astropy import units as u

from hybrid_ao_psf import FixedGainIntegrator


@pytest.mark.parametrize("delay", [1, 2, 4])
def test_lyapunov_covariance_matches_direct_delayed_impulse_filtering(delay):
    response = np.array([[0.8, 0.15], [-0.05, 1.1]])
    noise = np.array([[4.0, 1.0], [1.0, 2.0]])
    gain = 0.17
    response_before, noise_before = response.copy(), noise.copy()
    # Propagate the stated command recurrence without using its state matrix.
    impulse = np.zeros((2048, 2, 2))
    for k in range(1, len(impulse)):
        impulse[k] = impulse[k - 1]
        if k >= delay:
            impulse[k] -= gain * response @ impulse[k - delay]
        if k == delay:
            impulse[k] += gain * np.eye(2)
    expected = np.sum(impulse @ noise @ impulse.swapaxes(-1, -2), axis=0)
    actual = (
        FixedGainIntegrator(
            dtype=np.float64, gain=gain, delay=delay, frame_rate=500 * u.Hz
        )
        .noise_covariance(response, noise * u.mas**2)
        .value
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-14)
    np.testing.assert_array_equal(response, response_before)
    np.testing.assert_array_equal(noise, noise_before)


def test_transition_matches_newest_first_command_history():
    response = np.array([[0.8, 0.15], [-0.05, 1.1]])
    history = np.array([[1.0, 2.0], [3.0, 5.0], [7.0, 11.0]])
    expected = np.vstack([history[0] - 0.1 * response @ history[-1], history[:-1]])
    transition = FixedGainIntegrator(
        dtype=np.float64, gain=0.1, delay=3, frame_rate=500 * u.Hz
    ).transition(response)
    np.testing.assert_allclose(transition @ history.ravel(), expected.ravel())


@pytest.mark.parametrize("delay", [0, True, 1.5])
def test_invalid_frame_delays_are_rejected(delay):
    with pytest.raises(ValueError, match="delay"):
        FixedGainIntegrator(
            dtype=np.float64, gain=0.3, delay=delay, frame_rate=500 * u.Hz
        ).transition(np.eye(2))


def test_unstable_loop_and_nonphysical_noise_are_rejected():
    with pytest.raises(ValueError, match="Unstable"):
        FixedGainIntegrator(
            dtype=np.float64, gain=3.0, delay=1, frame_rate=500 * u.Hz
        ).noise_covariance(np.eye(2), np.eye(2) * u.mas**2)
    with pytest.raises(ValueError, match="positive semidefinite"):
        FixedGainIntegrator(
            dtype=np.float64, gain=0.3, delay=1, frame_rate=500 * u.Hz
        ).noise_covariance(np.eye(2), np.diag([-1, 2]) * u.mas**2)
    with pytest.raises(ValueError, match="symmetric"):
        FixedGainIntegrator(
            dtype=np.float64, gain=0.3, delay=1, frame_rate=500 * u.Hz
        ).noise_covariance(np.eye(2), np.array([[1, 2], [0, 1]]) * u.mas**2)


def test_kernels_import_without_corrections_or_calibration():
    code = """
import builtins
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.startswith(('ao_tools.hybrid.corrections', 'ao_tools.hybrid.sensing', 'girmos_oomao')):
        raise AssertionError(name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
from hybrid_ao_psf import FixedGainIntegrator
"""
    subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True
    )
