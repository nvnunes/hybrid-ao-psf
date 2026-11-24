"""Detector response and reconstruction-design noise from supplied NGS spots."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
from ao_core.models.sensing import DirectCentroid, PixelSpot, centered_measurement_noise
from ao_core.stats import compute_psf_stats
from astropy import units as u

from ._preparation_cache import _PreparationCache
from .optics import _OpticalCalibration

_CENTROID_CACHE_CAPACITY = 64 * 2**20
_CENTROID_NODES = 128


@dataclass(frozen=True)
class _SensorState:
    """One star's responses and conditional noise law at the displacement set."""

    photons: float
    gain: float
    variance: float
    coma_response: np.ndarray
    fractions: np.ndarray
    means: np.ndarray
    coordinates: np.ndarray


def _displacement_offsets(magnitudes):
    """Expand angular magnitudes into signed axial offsets, retaining zero once."""
    offsets = []
    for radius in magnitudes:
        if radius == 0:
            if not any(x == 0 and y == 0 for x, y in offsets):
                offsets.append([0.0, 0.0])
        else:
            offsets.extend(
                ([radius, 0.0], [-radius, 0.0], [0.0, radius], [0.0, -radius])
            )
    return np.asarray(offsets)


def _spot_metrics(images, pixels):
    """Measure each supplied spot without changing its incident normalization."""
    widths, energies = [], []
    for image, pixel in zip(images, pixels, strict=True):
        (width,) = compute_psf_stats(
            image,
            pixel_scale=pixel * u.mas,
            peak_method="gaussian_fit",
            fwhm_summary="geom",
            preprocess=None,
            metrics=("fwhm",),
        )
        width = float(np.asarray(width).item())
        if not np.isfinite(width) or width <= 0:
            raise ValueError("NGS spot must have a measurable positive FWHM")
        (energy,) = compute_psf_stats(
            image,
            pixel_scale=pixel * u.mas,
            peak_method="gaussian_fit",
            ee_apertures=[2 * width] * u.mas,
            ee_geometry="encircled",
            preprocess=None,
            metrics=("ee",),
        )
        widths.append(width)
        energies.append(float(np.asarray(energy).item()))
    return np.asarray(widths), np.asarray(energies)


def _calculate_noise_prior(photons, widths, energies, optical, detector):
    """Use the optical angular calibration for the separate Gaussian prior."""
    prior, _ = centered_measurement_noise(
        photons,
        energies,
        widths,
        pixel_mas=detector.pixel_scale.to_value(u.mas / u.pix),
        angular_scale_mas=optical.centroid_scale,
        read_noise=detector.read_noise.to_value(u.electron),
        threshold=detector.threshold.to_value(u.electron),
        detector_pixels=int(detector.field_of_view.to_value(u.pix)),
    )
    return prior


class _SensingCalculator:
    """Reuse fixed optics and centroid quadrature while evaluating supplied spots."""

    def __init__(
        self, optical: _OpticalCalibration, detector, one_offsets, multi_offsets
    ):
        self.optical, self.detector = optical, detector
        self.one_offsets = _displacement_offsets(one_offsets)
        self.multi_offsets = _displacement_offsets(multi_offsets)
        self._tables = _PreparationCache[DirectCentroid](_CENTROID_CACHE_CAPACITY)

    def prepare_centroid_tables(self, photons: Iterable[float]) -> None:
        """Retain quadrature for repeated incident photon counts per frame."""
        self._tables.prepare(photons, self._build_centroid_table, size=self._centroid_table_bytes)

    def measure(self, images, pixels, photons):
        """Return one conditional detector-response state per NGS."""
        offsets = self.one_offsets if len(images) == 1 else self.multi_offsets
        if not np.any(offsets):
            raise ValueError("Sensing displacement set must contain a nonzero offset")
        return tuple(
            self._measure_spot(image, pixel, count, offsets)
            for image, pixel, count in zip(images, pixels, photons, strict=True)
        )

    def _measure_spot(self, image, pixel, photons, offsets):
        optical, detector = self.optical, self.detector
        spot = PixelSpot(
            image,
            pixel * u.mas / u.pix,
            photons * u.photon,
            detector.pixel_scale,
            detector_pixels=optical.response.detector_side,
        )
        table = self._centroid_table(photons)
        flux = spot.flux(offsets * u.mas)
        moments = table.calculate(flux)
        gain = float(np.sum(moments["mean"].value * offsets) / np.sum(offsets**2))
        variance = float(
            np.trace(moments["covariance"].value, axis1=-2, axis2=-1).mean() / 2
        )
        fractions = spot.flux([[0.0, 0.0]] * u.mas).value[0] / photons
        derivatives = optical.response.image_derivatives(
            image,
            self._kernels,
            pixel_scale=pixel * u.mas / u.pix,
            optical_pixel_scale=optical.fine_pixel_scale * u.mas / u.pix,
        )
        integrated = np.stack(
            [spot.derivative_flux(d).value[0] / photons for d in derivatives], axis=-1
        )
        zero = table.calculate(photons * fractions[None] * u.photon, jacobian=True)
        response = np.einsum(
            "ja,jm->am", zero["jacobian"].value[0], photons * integrated
        )
        coma_response = np.array(
            [np.trace(response[:, 2 * n : 2 * n + 2]) / 2 for n in range(3)]
        )
        return _SensorState(
            float(photons),
            gain,
            variance,
            coma_response,
            flux.value / photons,
            moments["mean"].value,
            table.coordinates,
        )

    def _centroid_table(self, photons: float) -> DirectCentroid:
        """Use retained quadrature or build it for this prediction."""
        photons = float(photons)
        table = self._tables.get(photons)
        return self._build_centroid_table(photons) if table is None else table

    def _build_centroid_table(self, photons: float) -> DirectCentroid:
        return DirectCentroid(
            photons * u.photon,
            np.eye(2) * self.optical.centroid_scale * u.mas / u.pix,
            self.detector.read_noise,
            self.detector.threshold,
            nodes=_CENTROID_NODES,
            bright_quadrature="detected_flux",
            detector_pixels=self.optical.response.detector_side,
        )

    def _centroid_table_bytes(self, photons: float) -> int:
        """Account for AO Core's retained quadrature arrays before building."""
        count_bins = int(np.ceil(photons + 12 * np.sqrt(photons + 1) + 30)) + 1
        # Three conditional moments include one extra count in their backing
        # arrays. The two difference arrays each have count_bins rows.
        moments = (5 * count_bins + 3) * _CENTROID_NODES
        coordinates = 2 * self.optical.response.detector_side**2
        doubles = moments + coordinates + 4 + 2 * _CENTROID_NODES
        return doubles * np.dtype(np.float64).itemsize + count_bins * np.dtype(int).itemsize

    @property
    def _kernels(self):
        """Prepare the fixed optical modal kernels once, independent of NGS sampling."""
        if not hasattr(self, "_modal_kernels"):
            self._modal_kernels = self.optical.response.kernel_otfs()
        return self._modal_kernels
