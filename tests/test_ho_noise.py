"""Numerical noise keeps the reference draws, loop response and physical blur."""

from dataclasses import replace

import numpy as np
import pytest
from ao_core.models import FullPsfModel
from ao_core.models.lo import DualGaussianBlurModel, GaussianBlurModel
from ao_core.models.optics import covariance_matched_displacement_otfs
from astropy import units as u

from hybrid_ao_psf import (
    LowOrderDistribution,
    NoiseBlurModel,
    NumericalLowOrderDistribution,
    load_result,
    save_result,
    simulate,
)
from hybrid_ao_psf.contracts import _displacement_psd_mask

from .test_ho_model import analytical_model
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
    )
    model = analytical_model(config, dtype=dtype)
    result = simulate(request, provider, lo_model=model, diagnostics="debug")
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
    psfs = FullPsfModel.apply_blur(
        ho_psfs=restored.diagnostics.psfs_ho,
        pixel_scale=restored.metadata.pixel_scale,
        displacement_distribution=saved,
    )
    np.testing.assert_array_equal(psfs, result.psfs)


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
    numerical = FullPsfModel.apply_blur(
        ho_psfs=image, pixel_scale=1 * u.mas, displacement_distribution=distribution,
    )
    gaussian = FullPsfModel.apply_blur(
        ho_psfs=image, pixel_scale=1 * u.mas,
        displacement_distribution=LowOrderDistribution(
            weights=[1], covariances=distribution.covariance[:, None], dtype=np.float64
        ),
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
    # Both the signal OTF and the noise OTF are evaluated in double precision.
    np.testing.assert_allclose(
        numerical[0], expected, rtol=0, atol=expected.max() * 2e-14
    )


@pytest.mark.parametrize("ngs_count", [1, 3])
def test_dual_gaussian_scales_noise_and_preserves_total_covariance(ngs_count):
    # Use the calibrated model's coefficients with a rank-one noiseless term.
    noiseless = np.array([[[4, 2], [2, 1]]]) * u.mas**2
    noise = np.array([[7, -2], [-2, 3]]) * u.mas**2
    blur = NoiseBlurModel(0.4, 0.3, 1.0, dtype=np.float64)
    weights = (blur.mixture_weight, 1 - blur.mixture_weight)
    scales = blur.compute_covariance_scales(ngs_count)
    single = GaussianBlurModel(dtype=np.float64).displacement_distribution(None, noiseless, noise)
    dual = DualGaussianBlurModel(
        weights=weights, noise_scales=scales, dtype=np.float64,
    ).displacement_distribution(None, noiseless, noise)
    for index, scale in enumerate(scales):
        np.testing.assert_array_equal(
            dual.covariances[:, index], noiseless + scale * noise
        )
    np.testing.assert_allclose(dual.covariance, single.covariance, atol=1e-14)
    if ngs_count == 3:
        image = np.zeros((1, 21, 21))
        image[0, 10, 10] = 1
        single_psf = FullPsfModel.apply_blur(
            ho_psfs=image, pixel_scale=1 * u.mas, displacement_distribution=single,
        )
        dual_psf = FullPsfModel.apply_blur(
            ho_psfs=image, pixel_scale=1 * u.mas, displacement_distribution=dual,
        )
        np.testing.assert_allclose(dual_psf, single_psf, atol=1e-15)


def test_numerical_blur_accepts_singular_noiseless_and_requires_full_rank_noise():
    noiseless = np.array([[[4, 2], [2, 1]]]) * u.mas**2
    noise = np.array([[7, -2], [-2, 3]]) * u.mas**2
    samples = np.random.default_rng(41).normal(size=(64, 2))
    distribution = NumericalLowOrderDistribution(
        noiseless_covariance=noiseless,
        noise_covariance=noise,
        noise_displacements=samples * u.mas,
        dtype=np.float64,
    )
    image = np.zeros((1, 21, 21))
    image[0, 10, 10] = 1
    image = FullPsfModel.apply_blur(
        ho_psfs=image, pixel_scale=1 * u.mas, displacement_distribution=distribution,
    )
    assert np.isfinite(image).all()
    assert 0 < image.max() < 1
    # The rotated rank-one target can return a small positive eigenvalue.
    rank_one_target = np.array([[1, 3], [3, 9]]) * u.mas**2
    with pytest.raises(ValueError, match="noise_covariance must be positive definite"):
        replace(distribution, noise_covariance=rank_one_target)
    with pytest.raises(ValueError, match="noiseless_covariance must be positive semidefinite"):
        replace(distribution, noiseless_covariance=np.array([np.diag([4, -1e-12])]) * u.mas**2)
    # Either both histories or just one of the internal halves can be singular.
    shifts = np.random.default_rng(0).integers(-50, 51, size=len(samples))
    for count in (len(samples), len(samples) // 2):
        rank_one = samples.copy()
        rank_one[:count] = np.column_stack((shifts[:count], 2 * shifts[:count]))
        with pytest.raises(ValueError, match="empirical noise covariance must be positive definite"):
            replace(distribution, noise_displacements=rank_one * u.mas)


@pytest.mark.parametrize("scales", [(1.0,), (0.5, 1.5)])
def test_gaussian_blur_renders_singular_noiseless_covariance_in_float32(scales):
    tilt = np.array([5.22, 6.31])
    noiseless = np.outer(tilt, tilt)[None] * u.mas**2
    noise = (1e-10 * np.eye(2)) * u.mas**2
    model = (
        GaussianBlurModel(dtype=np.float32)
        if len(scales) == 1
        else DualGaussianBlurModel(
            weights=(0.5, 0.5), noise_scales=scales, dtype=np.float32,
        )
    )
    blur = model.displacement_distribution(None, noiseless, noise)
    np.testing.assert_array_equal(_displacement_psd_mask(blur.covariance), [True])
    image = np.zeros((1, 21, 21), dtype=np.float32)
    image[0, 10, 10] = 1
    image = FullPsfModel.apply_blur(
        ho_psfs=image, pixel_scale=1 * u.mas, displacement_distribution=blur,
    )
    assert np.isfinite(image).all()
    assert 0 < image.max() < 1
