"""Fit field coma plateaus and one magnitude law from paired WFS measurements."""

from dataclasses import replace

import numpy as np
from astropy import units as u
from scipy.optimize import least_squares

from ..._units import _quantity
from ...fitted.coma import FieldComaResponse, _magnitude_scale
from .coma import ComaCalibrationResult


def _fit_centroid_response(coma, centroids, magnitudes):
    """Fit local h3, field-wide h5 and h7, and one magnitude law to centroid shifts."""
    field_count = len(coma)
    parameter_count = field_count + 2
    field_indices = np.arange(field_count)
    design = np.zeros((*coma.shape[:2], parameter_count))
    design[field_indices, :, field_indices] = coma[..., 0]
    design[..., -2:] = coma[..., 1:]
    design = design.reshape(-1, parameter_count)

    # The residual orthogonal to the design is constant in the fit.
    basis, triangular = np.linalg.qr(design)
    projected_centroids = basis.T @ centroids.reshape(-1, len(magnitudes))
    responses, _, rank, _ = np.linalg.lstsq(
        triangular, projected_centroids, rcond=max(design.shape) * np.finfo(design.dtype).eps,
    )
    if rank != parameter_count:
        raise ValueError("the field coma responses are not identifiable")

    def residual(parameters):
        scale = _magnitude_scale(magnitudes, parameters[-1])
        shifts = (triangular @ parameters[:-1])[:, None] * scale
        return (shifts - projected_centroids).ravel()

    initial_half = magnitudes[-1]
    initial_amplitudes = responses[:, 0] / _magnitude_scale(magnitudes[0], initial_half)
    initial = np.r_[initial_amplitudes, initial_half]
    fit = least_squares(residual, initial, x_scale="jac", ftol=1e-12, xtol=1e-12, gtol=1e-12)
    if not fit.success:
        raise ValueError(f"shared coma centroid fit failed: {fit.message}")
    return fit.x[:-1], fit.x[-1], responses


def build_field_coma_calibration(positions, measurements, *, dtype, magnitude_range=None):
    """Fit the shared model from ordered groups of zenith measurements by field position."""
    first = measurements[0][0]
    magnitudes = first.response.magnitudes.to_value(u.mag)
    if magnitude_range is None:
        included = np.ones(len(magnitudes), dtype=bool)
    else:
        limits = _quantity(magnitude_range, u.mag, "coma fit magnitude range", 1).value
        if limits.shape != (2,) or limits[0] >= limits[1]:
            raise ValueError("coma fit magnitude range requires two increasing limits")
        included = (magnitudes >= limits[0]) & (magnitudes <= limits[1])
    fit_magnitudes = magnitudes[included]
    if len(fit_magnitudes) < 3:
        raise ValueError("coma magnitude fitting requires at least three sampled magnitudes")

    angles = [plane.zenith_angle.to_value(u.deg) for plane in measurements[0]]
    field_coma, field_centroids = [], []
    for planes in measurements:
        if [plane.zenith_angle.to_value(u.deg) for plane in planes] != angles:
            raise ValueError("coma field positions must share the same zenith measurements")
        centred_coma, centred_centroids = [], []
        for plane in planes:
            if (
                not np.array_equal(plane.response.magnitudes.value, magnitudes)
                or plane.sensing_wavelength != first.sensing_wavelength
                or plane.photometry.photons_per_frame_zeropoint
                != first.photometry.photons_per_frame_zeropoint
            ):
                raise ValueError("incompatible field coma magnitudes, wavelength or photometry")
            modes = plane.response.coma.to_value(u.nm)
            if modes.shape[1] != 6:
                raise ValueError("field coma calibration requires both axes of orders 3, 5 and 7")
            modes = modes.reshape(-1, 3, 2).swapaxes(1, 2)
            shifts = plane.response.tilt_mean.to_value(u.mas)[:, included].swapaxes(1, 2)
            # Centre each angle before joining the wavefronts in one regression.
            centred_coma.append((modes - modes.mean(axis=0)).reshape(-1, 3))
            centred_centroids.append((shifts - shifts.mean(axis=0)).reshape(-1, len(fit_magnitudes)))
        field_coma.append(np.concatenate(centred_coma))
        field_centroids.append(np.concatenate(centred_centroids))

    plateaus, m_half, responses = _fit_centroid_response(
        np.stack(field_coma), np.stack(field_centroids), fit_magnitudes,
    )
    return ComaCalibrationResult(
        model=FieldComaResponse(
            positions=positions,
            primary_plateaus=plateaus[:-2] * (u.mas / u.nm),
            higher_plateaus=plateaus[-2:] * (u.mas / u.nm),
            m_half=m_half * u.mag,
            magnitude_range=fit_magnitudes[[0, -1]] * u.mag,
            photometry=replace(first.photometry, dtype=dtype),
            producer_dtype=dtype,
        ),
        diagnostics={
            "zenith_deg": angles,
            "magnitudes": fit_magnitudes,
            "wavefronts_per_position_per_zenith": [
                len(plane.response.coma) for plane in measurements[0]
            ],
            "measured_responses_mas_per_nm": responses,
        },
    )
