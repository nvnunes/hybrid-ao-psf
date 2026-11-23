"""Physical pupil preparation without native files or simulation packages."""

import numpy as np
import pytest
from ao_core.models.config import Pupil
from astropy import units as u

from hybrid_ao_psf.ho_psf_driven.optics import (
    _prepare_optical_calibration,
    _prepare_pupil_modes,
)


def _pupil(border=0):
    y, x = np.mgrid[:24, :24] - 11.5
    amplitude = ((x**2 + y**2 <= 12**2) & (x**2 + y**2 >= 2**2)).astype(float)
    return Pupil(amplitude=np.pad(amplitude, border), pitch=(8 / 24) * u.m)


def test_coma_is_unit_rms_and_has_no_piston_or_tilt():
    modes = _prepare_pupil_modes(_pupil(), 8 * u.m, 500 * u.nm)
    np.testing.assert_allclose(
        modes.coma.T @ modes.coma / len(modes.coma), np.eye(6), atol=1e-13
    )
    low = np.column_stack((np.ones(len(modes.coma)), modes.coordinates))
    np.testing.assert_allclose(low.T @ modes.coma / len(modes.coma), 0, atol=1e-13)
    # An OPD plane with slope theta creates exactly that angular tilt.
    theta = 5 * u.mas.to(u.rad)
    phase = 2 * np.pi / 500e-9 * modes.coordinates[:, 0] * theta
    np.testing.assert_allclose(modes.tilt @ phase, [5, 0], atol=1e-12)


def test_zero_border_preserves_modes_and_optical_centroid_calibration():
    wavelength = 710 * u.nm
    detector_pixel = (710e-9 / ((8 / 24) * 96) * 6 * u.rad.to(u.mas)) * u.mas / u.pix
    prepared = [
        _prepare_pupil_modes(_pupil(border), 8 * u.m, 500 * u.nm) for border in (0, 4)
    ]
    optical = [
        _prepare_optical_calibration(pupil, wavelength, detector_pixel, 5)
        for pupil in prepared
    ]
    np.testing.assert_allclose(prepared[0].coordinates, prepared[1].coordinates)
    np.testing.assert_allclose(prepared[0].coma, prepared[1].coma, atol=1e-12)
    assert optical[0].response.nfft == optical[1].response.nfft
    assert optical[0].centroid_scale == pytest.approx(
        optical[1].centroid_scale, rel=1e-12
    )
    np.testing.assert_allclose(
        optical[0].response.kernel_otfs(),
        optical[1].response.kernel_otfs(),
        rtol=1e-10,
        atol=1e-10,
    )


@pytest.mark.parametrize("detector_pixels", [3, 4, 7])
def test_detector_geometry_is_supplied_instead_of_fixed_to_five_pixels(detector_pixels):
    pupil = _prepare_pupil_modes(_pupil(), 8 * u.m, 500 * u.nm)
    pixel = (710e-9 / ((8 / 24) * 96) * 6 * u.rad.to(u.mas)) * u.mas / u.pix
    optical = _prepare_optical_calibration(pupil, 710 * u.nm, pixel, detector_pixels)
    assert optical.response.detector_side == detector_pixels
    assert optical.centroid_scale > 0


@pytest.mark.parametrize("pixel", [np.sqrt(2), 13.7, 28.1])
def test_unsupported_detector_sampling_is_rejected_without_alternate_recipe(pixel):
    pupil = _prepare_pupil_modes(_pupil(), 8 * u.m, 500 * u.nm)
    with pytest.raises(ValueError, match="reference FFT/bin"):
        _prepare_optical_calibration(pupil, 710 * u.nm, pixel * u.mas / u.pix, 5)


def test_tiny_pitch_perturbation_cannot_select_an_alternate_calibration():
    pupil = _prepare_pupil_modes(_pupil(), 8 * u.m, 500 * u.nm)
    pixel = (710e-9 / ((8 / 24) * 96) * 6 * u.rad.to(u.mas)) * u.mas / u.pix
    reference = _prepare_optical_calibration(pupil, 710 * u.nm, pixel, 5)
    assert reference.response.nfft == 64
    with pytest.raises(ValueError, match="reference FFT/bin"):
        _prepare_optical_calibration(pupil, 710 * u.nm, pixel * (1 + 1e-7), 5)
