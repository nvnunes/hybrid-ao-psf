"""Build fitted centroid-error Fourier tables from Analytical detector draws."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from ao_core.models.lo import centroid_noise_frames
from astropy import units as u

from ..fitted.fourier import (
    FOURIER_FREQUENCY_SPACING,
    FOURIER_TABLE_FILE,
    _checked_axes,
    _packed_centroid_table,
    save_fourier_tables,
)
from .analytical import AnalyticalInputs

_provider = None


def _initialize(configuration):
    global _provider
    _provider = AnalyticalInputs(configuration, dtype=np.float64)


def _packed_table(errors, frequency_band, frequency_spacing):
    errors = errors - errors.mean(axis=0)
    values, vectors = np.linalg.eigh(errors.T @ errors / len(errors))
    if values[0] <= 0:
        raise ValueError("A Fourier table requires full-rank centroid errors.")
    normalized = errors @ ((vectors / np.sqrt(values)) @ vectors.T)
    return _packed_centroid_table(normalized, frequency_band, frequency_spacing)


def _sample_worker_job(job):
    return _sample_plane_magnitude(_provider, job)


def _sample_plane_magnitude(provider, job):
    zi, mi, zenith, magnitude, field, frequency_band, frequency_spacing = job
    positions = np.stack(np.meshgrid(field, field, indexing="ij"), axis=-1).reshape(-1, 2)
    images = provider._read_ngs_psfs(positions * u.arcsec, zenith * u.deg)
    sensing = provider._sensing
    count = float(provider._photons_per_frame(np.array([magnitude]) * u.mag)[0])
    quadrature = sensing.prepare_centroid_table(count)
    pixel = images.pixel_scale.to_value(u.mas)
    tables = []
    for position_index, image in enumerate(images.psfs):
        xi, yi = divmod(position_index, len(field))
        for family, offsets in enumerate((sensing.one_offsets, sensing.multi_offsets)):
            state = sensing._measure_spot(image, pixel, count, offsets, quadrature)
            seed = np.random.SeedSequence([20261024, 10000, family, zi, xi, yi, mi])
            errors = sensing.sample_noise(state, np.random.default_rng(seed), centroid_noise_frames(family + 1))
            tables.append((
                (family, zi, xi, yi, mi), _packed_table(errors, frequency_band, frequency_spacing),
            ))
    return tables


def sample_analytical_fourier(
    configuration, output, *, zenith_angles, field, magnitudes, frequency_band,
    frequency_spacing=FOURIER_FREQUENCY_SPACING, workers=1,
):
    """Write fourier.h5 from Analytical detector draws on a rectangular grid.

    Supply zenith degrees, Cartesian field arcseconds for both axes, and
    magnitudes in the configured WFS photometric convention. The positive
    normalized frequency band sets coverage per axis. Frequency spacing is
    in inverse mas on the normalized grid. Each worker
    samples a plane and magnitude using both configured offset sets.
    Publish the product atomically after all grid points finish.
    """
    field = np.asarray(field, dtype=np.float64)
    axes = _checked_axes((zenith_angles, field, field, magnitudes))
    jobs = [
        (zi, mi, zenith, magnitude, field, frequency_band, frequency_spacing)
        for zi, zenith in enumerate(axes[0])
        for mi, magnitude in enumerate(axes[3])
    ]
    path = Path(output) / FOURIER_TABLE_FILE
    grid = (path, axes, frequency_spacing, frequency_band)
    if workers == 1:
        provider = AnalyticalInputs(configuration, dtype=np.float64)
        batches = (_sample_plane_magnitude(provider, job) for job in jobs)
        save_fourier_tables(
            *grid, (table for batch in batches for table in batch),
        )
    else:
        with ProcessPoolExecutor(
            max_workers=workers, initializer=_initialize, initargs=(configuration,),
        ) as pool:
            batches = pool.map(_sample_worker_job, jobs)
            save_fourier_tables(
                *grid, (table for batch in batches for table in batch),
            )
    return path
