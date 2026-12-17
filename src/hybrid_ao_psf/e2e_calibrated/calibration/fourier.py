"""Fit Fourier centroid-error tables from retained sensing telemetry."""

from itertools import product
from pathlib import Path

import h5py
import numpy as np
from astropy import units as u
from numpy.typing import ArrayLike

from ...fitted.fourier import (
    FOURIER_TABLE_FILE,
    _packed_centroid_table,
    save_fourier_tables,
)
from ...fitted.sensing_grid import rectangular_neighbors
from .sensing_response import _displacement_indices, _response_over_displacements
from .telemetry import TelemetryCalibration


def _sensing_axes(plane):
    with h5py.File(plane.sensing_path, "r") as file:
        x, y = file["positions"][:].T
        return np.unique(x), np.unique(y), file["magnitudes"][:]


def _normalized_draws(item, selection):
    _, _, white = _response_over_displacements(item, *selection)
    if not selection[2]:
        return white
    # Each signed offset and the unshifted spot have equal probability.
    zero = item.sampling.zero_draws
    repeats, remainder = divmod(item.sampling.gain_draws, zero)
    if remainder or not repeats:
        raise ValueError("Fourier fitting requires shifted draw counts divisible by unshifted counts.")
    return np.concatenate((np.repeat(white[:zero], repeats, axis=0), white[zero:]))


def _plane_tables(calibration, plane, sensing_axes, field, frequency_band, frequency_spacing):
    x, y, magnitudes = sensing_axes
    corners = {
        (i, j): rectangular_neighbors((xx, yy), (x, y))
        for (i, xx), (j, yy) in product(enumerate(field), repeat=2)
    }
    required = {position for neighbors in corners.values() for position, _ in neighbors}
    magnitude_indices = {value: i for i, value in enumerate(magnitudes)}
    tables = {}
    selections = None
    for item in calibration._read_sensing_measurements(plane):
        position = tuple(item.position.to_value(u.arcsec))
        if position not in required:
            continue
        if selections is None:
            selections = _displacement_indices(
                np.atleast_1d(item.displacement.to_value(u.mas)),
                calibration.configuration.sensing_displacement_sets,
            )
        im = magnitude_indices[item.magnitude.to_value(u.mag)]
        for family, selection in enumerate(selections):
            tables[family, position, im] = _packed_centroid_table(
                _normalized_draws(item, selection), frequency_band, frequency_spacing,
            )

    for (i, j), neighbors in corners.items():
        for family, im in product(range(2), range(len(magnitudes))):
            packed = sum(
                weight * tables[family, position, im].astype(np.complex128)
                for position, weight in neighbors
            )
            yield (family, i, j, im), packed


def fit_calibrated_fourier(
    calibration: TelemetryCalibration, output: str | Path, *, field: ArrayLike,
    frequency_band: float,
) -> Path:
    """Write fitted Fourier tables from paired centroid draws in a telemetry capture.

    Args:
        calibration: Telemetry reader with captured sensing planes on a shared
            rectangular field and magnitude grid.
        output: Directory for the atomically published `fourier.h5` file.
        field: Increasing Cartesian field knots in arcseconds, used on both
            axes. Knots between captured positions blend the normalized tables.
        frequency_band: Positive normalized frequency coverage per axis.

    Returns:
        Path to the fitted bank. Sensing telemetry is processed one zenith
        plane at a time using the configured frequency spacing. Shifted draw
        counts must be divisible by unshifted counts when a family includes
        the unshifted spot.
    """
    field = np.asarray(field, dtype=np.float64)
    planes = sorted(calibration._planes.items())
    if not planes:
        raise ValueError("Fourier fitting requires at least one sensing plane.")
    angles = [angle for angle, _ in planes]
    sensing_axes = _sensing_axes(planes[0][1])
    for _, plane in planes[1:]:
        plane_axes = _sensing_axes(plane)
        if not all(np.array_equal(ref, axis) for ref, axis in zip(sensing_axes, plane_axes, strict=True)):
            raise ValueError("Fourier fitting requires matching sensing axes across zenith planes.")
    spacing = calibration.configuration.fourier_frequency_spacing
    tables = (
        ((family, iz, ix, iy, im), packed)
        for iz, (_, plane) in enumerate(planes)
        for (family, ix, iy, im), packed in _plane_tables(
            calibration, plane, sensing_axes, field, frequency_band, spacing,
        )
    )
    path = Path(output) / FOURIER_TABLE_FILE
    save_fourier_tables(
        path, (angles, field, field, sensing_axes[2]),
        spacing, frequency_band, tables,
    )
    return path
