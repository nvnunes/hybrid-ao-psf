"""Translate Visualize observations into physical Hybrid requests."""

from __future__ import annotations

from base64 import b64encode
from dataclasses import dataclass
from math import copysign, hypot, isfinite, sqrt
from pathlib import Path

import contourpy
import numpy as np
from ao_core.io.ini import parse_ini
from ao_core.models.lo import FourierCentroidErrorDistribution
from ao_core.stats import compute_psf_stats
from astropy import units as u
from hybrid_ao_psf import (
    AOCorePsfModel,
    BasePsfInterpolator,
    ComaResponseModel,
    HybridRequest,
    image_plane_gaussian_otf,
    load_model,
    load_model_configuration,
    simulate,
)


def _interval(*axes):
    defined = [np.asarray(axis, dtype=float) for axis in axes if len(axis)]
    lower = max(axis.min() for axis in defined)
    upper = min(axis.max() for axis in defined)
    if lower > upper:
        raise ValueError("Prediction artifacts have no common coverage.")
    return [round(lower, 7), round(upper, 7)]


def _number(value, label):
    if type(value) not in (float, int) or not isfinite(value):
        raise ValueError(f"{label} must be a finite number.")
    return value


def _number_in(value, bounds, label):
    value = _number(value, label)
    if not bounds[0] <= value <= bounds[1]:
        raise ValueError(f"{label} must be between {bounds[0]:g} and {bounds[1]:g}.")
    return value


def _field_point(point, radius):
    if not isinstance(point, list) or len(point) != 2:
        raise ValueError("Supply field positions as [x, y] in arcseconds.")
    x, y = (_number(coord, "Field coordinate") for coord in point)
    if hypot(x, y) > radius + 1e-6:
        raise ValueError(
            f"Field positions must lie within {radius:g} arcseconds of centre."
        )
    return x, y


def _encode_image(image, pixel_scale, peak):
    # Apply one brightness scale to both PSF images. Metrics use the original pixels.
    intensity = np.maximum(image[::-1], 0) / peak
    pixels = np.rint(255 * np.clip(intensity, 0, 1) ** 0.32).astype(np.uint8)
    return _encode_pixels(pixels, pixel_scale)


def _encode_pixels(pixels, pixel_scale):
    """Pack a display-ready byte image in row-major order."""
    height, width = pixels.shape
    return {
        "width": width,
        "height": height,
        "pixel_scale_mas": pixel_scale,
        "pixels": b64encode(pixels).decode("ascii"),
    }


def _contour_lines(image, pixel_scale, levels):
    height, width = image.shape
    x = (np.arange(width) - (width - 1) / 2) * pixel_scale
    y = (np.arange(height) - (height - 1) / 2) * pixel_scale
    generator = contourpy.contour_generator(x=x, y=y, z=image)
    return [
        [line.round(3).tolist() for line in generator.lines(level)] for level in levels
    ]


def _psf_payload(image, pixel_scale, shared_peak):
    fractions = (0.005, 0.01, 0.02, 0.1, 0.5)
    peak = image.max()
    contours = [
        {"peak_fraction": fraction, "lines": lines}
        for fraction, lines in zip(
            fractions,
            _contour_lines(
                image, pixel_scale, [peak * fraction for fraction in fractions]
            ),
            strict=True,
        )
    ]
    return _encode_image(image, pixel_scale, shared_peak) | {"contours": contours}


def _measure(psfs, metadata, dtype):
    sr, ee, fwhm = compute_psf_stats(
        psfs,
        metadata,
        ee_apertures=[100] * u.mas,
        peak_method="fourier_max",
        fwhm_method="fourier_contour",
        ee_center="image",
        preprocess=None,
        dtype=dtype,
    )
    return [
        {"strehl_ratio": float(s), "fwhm_mas": float(w), "ee100": float(e)}
        for s, w, e in zip(sr.value, fwhm.to_value(u.mas), ee.value[:, 0], strict=True)
    ]


def _density(distribution):
    covariance = distribution.covariance[0].to_value(u.mas**2)
    side = 65
    pixel_scale = max(2.5, 10 * np.sqrt(np.linalg.eigvalsh(covariance)[-1]) / side)
    if isinstance(distribution, FourierCentroidErrorDistribution):
        noise_otf = distribution.noise_otf(side=side, pixel_scale=pixel_scale * u.mas)
        covariance = distribution.noiseless_covariance[0].to_value(u.mas**2)
    else:
        noise_otf = 1
    otf = image_plane_gaussian_otf(
        covariance / pixel_scale**2, (side, side), dtype=np.float64
    )
    image = np.fft.fftshift(np.fft.ifft2(otf * noise_otf)).real
    image = np.maximum(image, 0)
    pixels = np.sort(image.ravel())[::-1]
    enclosed = np.cumsum(pixels) / pixels.sum()
    # The highest-density region grows as its threshold decreases.
    probabilities = (0.5, 0.8, 0.95)
    levels = np.interp(probabilities, enclosed, pixels)
    contours = [
        {"probability": probability, "lines": lines}
        for probability, lines in zip(
            probabilities, _contour_lines(image, pixel_scale, levels), strict=True
        )
    ]
    return _encode_image(image, float(pixel_scale), image.max()) | {
        "contours": contours
    }


@dataclass(frozen=True)
class Profile:
    """A loaded precomputed model and the coverage exposed to the browser."""

    model: AOCorePsfModel
    coverage: dict

    @classmethod
    def load(cls, ini: Path) -> Profile:
        """Load one profile whose science PSFs can interpolate across its physical axes."""
        cfg = load_model_configuration(ini, lo_model="precomputed")
        model = load_model(cfg, precision="float64", loading="eager")
        science = model.science_psfs
        inputs = model.inputs
        if not isinstance(science, BasePsfInterpolator):
            raise TypeError("Visualize requires an interpolated science PSF source.")
        parser = parse_ini(cfg.base_config)
        telescope = parser["telescope"]
        response = inputs.sensing.response
        field_axes = [
            axis.to_value(u.arcsec)
            for axis in (
                science.x,
                science.y,
                inputs.covariance.x,
                inputs.covariance.y,
                inputs.ngs_metrics.x,
                inputs.ngs_metrics.y,
                response.x,
                response.y,
            )
        ]
        zenith_axes = [
            science.zenith_angle_axis.to_value(u.deg),
            inputs.covariance.zenith_angles.to_value(u.deg),
            inputs.ngs_metrics.zenith_angle_axis.to_value(u.deg),
            response.zenith_angles.to_value(u.deg),
        ]
        magnitude_axes = [response.magnitudes.to_value(u.mag)]
        coma = inputs.coma
        if isinstance(coma, ComaResponseModel):
            zenith_axes.append(coma.zenith_range.to_value(u.deg))
            magnitude_axes.append(coma.magnitude_range.to_value(u.mag))
        else:
            zenith_axes.append(coma.arrays["zenith_deg"])
            magnitude_axes.append(coma.arrays["magnitude"])
            field_axes.extend(
                coma.arrays[key]
                for key in ("x_arcsec", "y_arcsec")
                if coma.arrays[key].size > 1
            )
        if inputs.fourier_tables is not None and inputs.noise_model == "fourier":
            bank = inputs.fourier_tables
            zenith_axes.append(bank.zenith)
            field_axes.extend(bank.axes[1:3])
            magnitude_axes.append(bank.axes[-1])

        radius = min(min(-axis.min(), axis.max()) for axis in field_axes)
        radius = min(
            radius,
            response.field_radius.to_value(u.arcsec),
            telescope.getfloat("TechnicalFoV", fallback=2 * radius) / 2,
        )
        if radius <= 0:
            raise ValueError(
                "Visualize needs common field coverage around the optical axis."
            )
        ho = cfg.high_order_sources
        coverage = {
            "wavelength_um": _interval(science.wavelength_axis.to_value(u.um)),
            "zenith_deg": _interval(*zenith_axes),
            "magnitude": _interval(*magnitude_axes),
            "field_radius_arcsec": round(float(radius), 6),
            "lgs_arcsec": ho.directions.to_value(u.arcsec).tolist()
            if ho is not None and ho.directions is not None
            else [],
        }
        return cls(model=model, coverage=coverage)

    def request(self, observation: dict) -> HybridRequest:
        """Convert the browser's explicit angular and magnitude units to a request."""
        stars = observation.get("ngs")
        if not isinstance(stars, list) or not 1 <= len(stars) <= 3:
            raise ValueError("Supply one to three NGS.")
        radius = self.coverage["field_radius_arcsec"]
        magnitude_bounds = self.coverage["magnitude"]
        positions = []
        magnitudes = []
        for star in stars:
            if not isinstance(star, dict):
                raise TypeError("Each NGS needs a position and magnitude.")
            positions.append(_field_point(star.get("position_arcsec"), radius))
            magnitudes.append(
                _number_in(star.get("magnitude"), magnitude_bounds, "NGS magnitude")
            )
        science = _field_point(observation.get("science_arcsec"), radius)
        return HybridRequest(
            science_positions=[science] * u.arcsec,
            ngs_positions=positions * u.arcsec,
            ngs_magnitude=magnitudes * u.mag,
            wavelength=_number_in(
                observation.get("wavelength_um"),
                self.coverage["wavelength_um"],
                "Wavelength",
            )
            * u.um,
            zenith_angle=_number_in(
                observation.get("zenith_deg"),
                self.coverage["zenith_deg"],
                "Zenith angle",
            )
            * u.deg,
        )

    def simulate(self, observation: dict, *, requested_outputs=()):
        """Evaluate the physical observation using this profile's loaded model."""
        return simulate(
            self.request(observation),
            lo_model=self.model,
            requested_outputs=requested_outputs,
        )

    def predict(self, observation: dict) -> dict:
        """Return images, measured metrics and low-order motion for one science point."""
        result = self.simulate(
            observation,
            requested_outputs=("psfs_ho", "displacement_distribution", "error_breakdown"),
        )
        psfs = np.stack((result.psfs_ho[0], result.psfs[0]))
        peak = float(psfs.max())
        pixel_scale = float(result.metadata.pixel_scale.to_value(u.mas))
        metrics = _measure(psfs, result.metadata, self.model.dtype)
        distribution = result.displacement_distribution
        breakdown = result.error_breakdown
        aniso_variance = breakdown.tilt_anisoplanatism[0].to_value(u.mas**2)
        finite_variance = breakdown.temporal_tilt[0].to_value(u.mas**2)
        coma_variance = breakdown.ho_tilt[0].to_value(u.mas**2)
        noise_variance = breakdown.wfs_noise[0].to_value(u.mas**2)
        return {
            "ho": _psf_payload(psfs[0], pixel_scale, peak) | metrics[0],
            "full": _psf_payload(psfs[1], pixel_scale, peak) | metrics[1],
            "lo": {
                "covariance_mas2": distribution.covariance[0]
                .to_value(u.mas**2)
                .tolist(),
                "atmospheric_tilt_rms_mas": sqrt(max(0, aniso_variance + finite_variance)),
                "tilt_anisoplanatism_rms_mas": sqrt(aniso_variance),
                "finite_bandwidth_contribution_mas": copysign(
                    sqrt(abs(finite_variance)), finite_variance
                ),
                "coma_contribution_mas": copysign(
                    sqrt(abs(coma_variance)), coma_variance
                ),
                "noise_rms_mas": sqrt(max(0, noise_variance)),
                "total_rms_mas": float(result.jitter[0].to_value(u.mas)),
                "density": _density(distribution),
            },
        }
