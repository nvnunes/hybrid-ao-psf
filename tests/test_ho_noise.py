"""Numerical noise keeps the reference draws, loop response and physical blur."""

from dataclasses import replace

import numpy as np
import pytest
from ao_core.models.optics import covariance_matched_displacement_otfs
from astropy import units as u

from hybrid_ao_psf import (
    HoPsfDrivenModel,
    LowOrderDistribution,
    NumericalLowOrderDistribution,
    load_result,
    save_result,
    simulate,
)
from hybrid_ao_psf.engine import (
    _apply_displacement_mixture,
    _apply_numerical_displacements,
)

from .test_ho_model import physical_model as _physical_model

physical_model = _physical_model


@pytest.fixture
def short_noise(monkeypatch):
    from hybrid_ao_psf.ho_psf_driven import noise

    monkeypatch.setattr(noise, "_ONE_NGS_NOISE_FRAMES", 32768)
    monkeypatch.setattr(noise, "_MULTI_NGS_NOISE_FRAMES", 32768)


@pytest.mark.parametrize("indices", [[0], [0, 1]])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_numerical_noise_is_repeatable_and_saved_without_inputs(
    physical_model, short_noise, indices, dtype, tmp_path
):
    config, provider = physical_model
    config = replace(config, noise_model="numerical")
    request = replace(
        config.request,
        ngs_positions=config.request.ngs_positions[indices],
        ngs_magnitude=config.request.ngs_magnitude[indices],
        dtype=dtype,
    )
    model = HoPsfDrivenModel(config, dtype=dtype)
    result = simulate(request, provider, lo_model=model)
    prediction = result.diagnostics.ho_psf_driven
    distribution = prediction.displacement_distribution
    assert isinstance(distribution, NumericalLowOrderDistribution)
    assert distribution.noise_displacements.dtype == np.float64
    assert not distribution.noise_displacements.flags.writeable
    assert distribution.covariance.dtype == dtype
    raw = np.cov(distribution.noise_displacements.value.T, bias=True)
    target = distribution.noise_covariance.value
    assert np.linalg.norm(raw - target) / np.linalg.norm(target) < 0.08
    np.testing.assert_allclose(
        distribution.covariance,
        distribution.noiseless_covariance + distribution.noise_covariance,
        rtol=1e-6,
    )
    again = simulate(request, provider, lo_model=model)
    np.testing.assert_array_equal(result.psfs, again.psfs)
    path = tmp_path / "numerical.h5"
    save_result(path, result)
    config.ngs_psf_file.unlink()
    restored = load_result(path)
    saved = restored.diagnostics.ho_psf_driven.displacement_distribution
    np.testing.assert_array_equal(
        distribution.noise_displacements, saved.noise_displacements
    )
    np.testing.assert_array_equal(restored.psfs, result.psfs)
    # The retained distribution can render the same result without model files.
    ho = restored.diagnostics.psfs_ho.copy()
    _apply_numerical_displacements(ho, saved, restored.metadata.pixel_scale)
    np.testing.assert_array_equal(ho, result.psfs)


@pytest.mark.parametrize("side", [21, 22])
def test_numerical_blur_retains_shape_at_equal_total_covariance(side):
    rng = np.random.default_rng(11)
    samples = rng.normal(size=(20000, 2))
    samples[:1000] *= 6
    noise = np.array([[16.0, 2.0], [2.0, 9.0]])
    signal = np.array([[[3.0, 0.2], [0.2, 4.0]]])
    distribution = NumericalLowOrderDistribution(
        noiseless_covariance=signal * u.mas**2,
        noise_covariance=noise * u.mas**2,
        noise_displacements=samples * u.mas,
        dtype=np.float64,
    )
    y, x = np.mgrid[:side, :side] - (side - 1) / 2
    image = np.exp(-(x * x + y * y) / 3)[None]
    image /= image.sum()
    numerical = image.copy()
    gaussian = image.copy()
    _apply_numerical_displacements(numerical, distribution, 1 * u.mas)
    _apply_displacement_mixture(
        gaussian,
        LowOrderDistribution(
            weights=[1], covariances=distribution.covariance[:, None], dtype=np.float64
        ),
        1 * u.mas,
        np.dtype("float64"),
    )
    assert np.max(abs(numerical - gaussian)) / gaussian.max() > 0.1
    # Independent composition on the padded grid uses the reference noise OTF.
    otf, _ = covariance_matched_displacement_otfs(samples, noise, 1, 2 * side)
    fx, fy = np.meshgrid(np.fft.fftfreq(2 * side), np.fft.fftfreq(2 * side))
    c = signal[0]
    signal_otf = np.exp(
        -2 * np.pi**2 * (c[0, 0] * fx**2 + 2 * c[0, 1] * fx * fy + c[1, 1] * fy**2)
    )
    start = side // 2
    padded = np.pad(image[0], ((start, side - start), (start, side - start)))
    expected = np.fft.ifft2(np.fft.fft2(padded) * otf * signal_otf).real
    expected = np.maximum(expected[start : start + side, start : start + side], 0)
    # The reference Gaussian OTF uses the existing float32 image helper.
    # Apply the planned peak-relative PSF gate to this float64 independent FFT.
    np.testing.assert_allclose(
        numerical[0], expected, rtol=0, atol=expected.max() * 1e-6
    )
