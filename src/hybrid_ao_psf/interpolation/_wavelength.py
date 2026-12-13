"""Science PSF wavelength interpolation on a common diffraction grid."""

import numpy as np

_NORMALIZED_OTF_FLOOR = 1e-3


def blend_log_otf(lower: np.ndarray, upper: np.ndarray, weight: float) -> np.ndarray:
    """Blend normalized real OTFs in log space where both are reliably positive."""
    axes = (-2, -1)
    lower_otf = np.fft.rfft2(np.fft.ifftshift(lower, axes=axes), axes=axes)
    upper_otf = np.fft.rfft2(np.fft.ifftshift(upper, axes=axes), axes=axes)
    lower_flux = lower_otf[:, :1, :1].real.copy()
    upper_flux = upper_otf[:, :1, :1].real.copy()
    if np.any(lower_flux <= 0) or np.any(upper_flux <= 0):
        raise ValueError("Wavelength interpolation requires positive flux in each PSF.")
    lower_otf /= lower_flux
    upper_otf /= upper_flux
    blended = (1 - weight) * lower_otf + weight * upper_otf
    reliable = (lower_otf.real > _NORMALIZED_OTF_FLOOR) & (
        upper_otf.real > _NORMALIZED_OTF_FLOOR
    )
    blended.real[reliable] = np.exp(
        (1 - weight) * np.log(lower_otf.real[reliable])
        + weight * np.log(upper_otf.real[reliable])
    )
    blended *= (1 - weight) * lower_flux + weight * upper_flux
    return np.fft.fftshift(
        np.fft.irfft2(blended, s=lower.shape[-2:], axes=axes), axes=axes
    )


def project_positive_flux(images: np.ndarray) -> None:
    """Project negative predictions onto nonnegative pixels at their original flux."""
    for image in images:
        if not np.any(image < 0):
            continue
        flux = image.sum(dtype=np.float64)
        if not np.isfinite(flux) or flux <= 0:
            raise ValueError("Interpolated PSFs must have finite positive total flux.")
        ordered = np.sort(image, axis=None)[::-1]
        thresholds = (np.cumsum(ordered) - flux) / np.arange(1, ordered.size + 1)
        active = np.flatnonzero(ordered > thresholds)
        np.maximum(image - thresholds[active[-1]], 0.0, out=image)
