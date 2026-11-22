"""Physical observations survive output choices; model preparation owns rounding."""

import numpy as np
import pytest
from astropy import units as u

from hybrid_ao_psf import HybridRequest, MastselModel
from hybrid_ao_psf.engine import _prepare_observation


def _request(dtype):
    return HybridRequest(
        science_positions=[[0.0000123456789, -0.0000234567891]] * u.rad,
        ngs_positions=[[0.0000312345678, -0.0000412345678]] * u.rad,
        ngs_magnitude=[12.123456789] * u.mag,
        wavelength=1.654321987e-6 * u.m,
        zenith_angle=0.3456789123 * u.rad,
        dtype=dtype,
    )


def test_request_retains_supplied_units_values_and_immutable_storage():
    a, b = _request(np.float32), _request(np.float64)
    for name in (
        "science_positions",
        "ngs_positions",
        "ngs_magnitude",
        "wavelength",
        "zenith_angle",
    ):
        left, right = getattr(a, name), getattr(b, name)
        np.testing.assert_array_equal(left, right)
        assert left.unit == right.unit
        assert left.dtype == np.float64
        assert not left.value.flags.writeable
    assert a.science_positions.unit == u.rad
    assert a.wavelength.unit == u.m


@pytest.mark.parametrize(
    "dtype,expected",
    [
        (
            np.float32,
            (
                [2.5464792251586914, -4.838310241699219],
                [6.442592620849609, -8.505240440368652],
                12.123456954956055,
                1.6543220281600952,
                19.805944442749023,
            ),
        ),
        (
            np.float64,
            (
                [2.546479066297366, -4.838310058890502],
                [6.442592075478794, -8.505240137949759],
                12.123456789,
                1.654321987,
                19.80594274146292,
            ),
        ),
    ],
)
def test_existing_model_preparation_preserves_captured_cast_before_conversion(
    dtype, expected
):
    class Metrics:
        def evaluate(self, **kwargs):
            raise AssertionError("Observation preparation must not evaluate providers")

    model = MastselModel(
        mastsel_ini="[telescope]\nTelescopeDiameter = 8", ngs_metrics=Metrics()
    )
    result = _prepare_observation(_request(dtype), model)
    # Captured from the pre-fix request implementation, using noncanonical units.
    for name, value in zip(
        (
            "science_positions",
            "ngs_positions",
            "ngs_magnitude",
            "wavelength",
            "zenith_angle",
        ),
        expected,
        strict=True,
    ):
        actual = getattr(result, name)
        target = np.asarray(value, dtype=dtype)
        if actual.ndim and target.ndim == actual.ndim - 1:
            target = target[None]
        np.testing.assert_array_equal(actual.value, target)
        assert actual.dtype == dtype
