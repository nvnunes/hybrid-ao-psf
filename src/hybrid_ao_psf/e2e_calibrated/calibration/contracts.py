"""Physical calibration input and measurement contracts for native calibration hooks."""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from ao_core.models.control import FixedGainIntegrator as _SharedFixedGainIntegrator
from astropy import units as u
from numpy.typing import DTypeLike

from ..._units import _angle, _PhysicalRecord, _quantity
from ..._validation import validate_psf_dtype


def _count(value, name, minimum=1):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")


@dataclass(frozen=True, kw_only=True, eq=False)
class FixedGainIntegrator(_SharedFixedGainIntegrator):
    """Shared delayed integrator with the Hybrid float32 default."""

    dtype: DTypeLike = field(default=np.float32, kw_only=True)


def _controller_at_precision(controller: _SharedFixedGainIntegrator, dtype: np.dtype):
    """Keep in-memory calibration controllers at their saved record precision."""
    if controller.dtype == dtype:
        return controller
    return replace(controller, dtype=dtype)


@dataclass(frozen=True, kw_only=True, eq=False)
class CalibrationPhotometry(_PhysicalRecord):
    """Numerical magnitude-to-incident-photon conversion supplied downstream.

    Attributes:
        dtype: Real calculation/state precision, float32 by default or float64.
        photons_per_frame_zeropoint: Positive zero-magnitude incident photon
            count per frame, including the native photon budget before cropping.
    """

    photons_per_frame_zeropoint: u.Quantity

    dtype: DTypeLike = field(default=np.float32, kw_only=True)

    def __post_init__(self):
        object.__setattr__(self, "dtype", validate_psf_dtype(self.dtype))
        count = _quantity(
            self.photons_per_frame_zeropoint,
            u.photon,
            "photons_per_frame_zeropoint",
            0,
            dtype=self.dtype,
        )
        if count.value <= 0:
            raise ValueError("photons_per_frame_zeropoint must be positive")
        object.__setattr__(self, "photons_per_frame_zeropoint", count)

    def magnitude_to_photons_per_frame(self, magnitudes: u.Quantity) -> u.Quantity:
        """Return incident counts for finite magnitude values in this convention.

        Args:
            magnitudes: Real finite magnitudes in this convention.

        Returns:
            Incident photon counts per frame, preserving the input shape.

        Raises:
            TypeError: If magnitudes is not an Astropy quantity.
            ValueError: If magnitudes or resulting photon counts are invalid.
        """
        if not isinstance(magnitudes, u.Quantity):
            raise TypeError("magnitudes must be an Astropy Quantity")
        values = np.asarray(magnitudes.to_value(u.mag))
        if values.dtype.kind not in "fiu":
            raise ValueError("magnitudes must be real")
        values = values.astype(self.dtype, copy=False)
        if not np.isfinite(values).all():
            raise ValueError("magnitudes must be finite")
        result = self.photons_per_frame_zeropoint * 10.0 ** (-0.4 * values)
        if not np.isfinite(result.value).all() or np.any(result.value <= 0):
            raise ValueError("magnitude conversion must produce positive finite counts")
        return result


@dataclass(frozen=True, kw_only=True, eq=False)
class CovarianceTelemetry(_PhysicalRecord):
    """Aligned uncentred histories on one zenith plane, with independent resets.

    Attributes:
        dtype: Real calculation/state precision, float32 by default or float64.
        zenith_angle: Scalar viewing angle, in [0,90) degrees.
        positions: Distinct Cartesian field coordinates, (directions,2).
        frame_rate: Positive scalar cadence; every sample is one LO frame.
        tilt: Atmospheric tilt, (realizations,frames,directions,2), angular.
        coma: Aligned OPD coefficients, with the same first three axes as
            tilt and either two primary-coma components or six components
            ordered (3x, 3y, 5x, 5y, 7x, 7y).
            The unit-pupil-RMS basis is orthogonal to piston and tilt, after
            common HO correction and before science-specific correction.

    Means are retained. The native reader verifies wavefront stage/basis and
    frame alignment. No realization labels or native setup are transported.
    """

    zenith_angle: u.Quantity
    positions: u.Quantity
    frame_rate: u.Quantity
    tilt: u.Quantity
    coma: u.Quantity

    dtype: DTypeLike = field(default=np.float32, kw_only=True)

    def __post_init__(self):
        object.__setattr__(self, "dtype", validate_psf_dtype(self.dtype))
        for name, unit, ndim in [
            ("positions", u.arcsec, 2),
            ("frame_rate", u.Hz, 0),
            ("tilt", u.mas, 4),
            ("coma", u.nm, 4),
        ]:
            object.__setattr__(
                self,
                name,
                _quantity(getattr(self, name), unit, name, ndim, dtype=self.dtype),
            )
        object.__setattr__(
            self, "zenith_angle", _angle(self.zenith_angle, dtype=self.dtype)
        )
        if self.positions.shape[1] != 2 or len(
            np.unique(self.positions.value, axis=0)
        ) != len(self.positions):
            raise ValueError("positions must be distinct (directions,2) pairs")
        if self.frame_rate.value <= 0:
            raise ValueError("frame_rate must be positive")
        if (
            self.tilt.shape[1] < 3
            or self.tilt.shape[2:] != self.positions.shape
            or self.coma.shape[:3] != self.tilt.shape[:3]
            or self.coma.shape[-1] not in (2, 6)
        ):
            raise ValueError(
                "tilt and coma must share (realizations,frames,directions), with >=3 "
                "frames and respectively 2 tilt and 2 or 6 coma components"
            )


@dataclass(frozen=True, kw_only=True, eq=False)
class ComaWavefronts(_PhysicalRecord):
    """Paired independent residual-HO samples for native sensor measurement.

    Attributes:
        dtype: Real calculation/state precision, float32 by default or float64.
        wavefront: OPD length, (samples,height,width), piston/TT removed and
            zero outside pupil; after common HO, before science correction.
        coma: OPD coefficients (samples,2) or (samples,6), in telemetry mode order.
        pupil: Nonempty boolean (height,width) mask; rows/columns are +y/+x.
    """

    wavefront: u.Quantity
    coma: u.Quantity
    pupil: np.ndarray

    dtype: DTypeLike = field(default=np.float32, kw_only=True)

    def __post_init__(self):
        object.__setattr__(self, "dtype", validate_psf_dtype(self.dtype))
        wavefront = _quantity(self.wavefront, u.nm, "wavefront", 3, dtype=self.dtype)
        coma = _quantity(self.coma, u.nm, "coma", 2, dtype=self.dtype)
        pupil = np.asarray(self.pupil)
        if pupil.dtype != bool or pupil.ndim != 2 or not pupil.any():
            raise ValueError("pupil must be a nonempty 2D boolean mask")
        if (
            wavefront.shape[1:] != pupil.shape
            or len(coma) != len(wavefront)
            or coma.shape[1] not in (2, 6)
            or np.any(wavefront.value[:, ~pupil] != 0)
        ):
            raise ValueError("wavefront, coma and pupil must be aligned")
        pupil = np.frombuffer(pupil.tobytes(), dtype=bool).reshape(pupil.shape)
        for name, value in [("wavefront", wavefront), ("coma", coma), ("pupil", pupil)]:
            object.__setattr__(self, name, value)


@dataclass(frozen=True, kw_only=True, eq=False)
class ComaWfsSampling(_PhysicalRecord):
    """Magnitude grid and paired noise draws for a native coma measurement.

    Attributes:
        dtype: Real calculation/state precision, float32 by default or float64.
        magnitudes: Strictly increasing magnitude grid with at least two values.
        noise_draws: Draws per wavefront/magnitude, a positive multiple of four.
        seed: Nonnegative uint32 seed for deterministic native draw scheduling.
    """

    magnitudes: u.Quantity
    noise_draws: int = 512
    seed: int = 0

    dtype: DTypeLike = field(default=np.float32, kw_only=True)

    def __post_init__(self):
        object.__setattr__(self, "dtype", validate_psf_dtype(self.dtype))
        values = _quantity(self.magnitudes, u.mag, "magnitudes", 1, dtype=self.dtype)
        if len(values) < 2 or np.any(np.diff(values.value) <= 0):
            raise ValueError("magnitudes must be strictly increasing, with >=2 values")
        _count(self.noise_draws, "noise_draws", 4)
        _count(self.seed, "seed", 0)
        if self.noise_draws % 4 or self.seed >= 2**32:
            raise ValueError(
                "noise_draws must split into four batches; seed must be uint32"
            )
        object.__setattr__(self, "magnitudes", values)


@dataclass(frozen=True, kw_only=True, eq=False)
class ComaWfsMeasurements(_PhysicalRecord):
    """Uncentred angular WFS measurements paired with supplied wavefronts.

    Attributes:
        dtype: Real calculation/state precision, float32 by default or float64.
        measured: Tilt (samples,magnitudes,draws,2), physical x/y.
        noiseless: Comparison tilt (samples,magnitudes,2).
    """

    measured: u.Quantity
    noiseless: u.Quantity

    dtype: DTypeLike = field(default=np.float32, kw_only=True)

    def __post_init__(self):
        object.__setattr__(self, "dtype", validate_psf_dtype(self.dtype))
        measured = _quantity(self.measured, u.mas, "measured", 4, dtype=self.dtype)
        noiseless = _quantity(self.noiseless, u.mas, "noiseless", 3, dtype=self.dtype)
        if measured.shape[-1] != 2 or noiseless.shape != measured.shape[:2] + (2,):
            raise ValueError("measured/noiseless WFS tilt axes must align")
        object.__setattr__(self, "measured", measured)
        object.__setattr__(self, "noiseless", noiseless)


@dataclass(frozen=True, kw_only=True, eq=False)
class SensingSpot(_PhysicalRecord):
    """Known fixed HO spot and signed displacements for native WFS draws.

    Attributes:
        dtype: Real calculation/state precision, float32 by default or float64.
        image: Nonnegative (y,x) fractions per incident photon, positive sum;
            do not recenter or normalize detector cropping.
        pixel_scale: Positive angular scale per image pixel.
        wavelength: Positive scalar sensing wavelength.
        photons_per_frame: Positive incident photon count.
        displacements: Angular (5,2) rows: zero,+x,-x,+y,-y, symmetric
            about zero with the same positive amplitude along both axes.
    """

    image: np.ndarray
    pixel_scale: u.Quantity
    wavelength: u.Quantity
    photons_per_frame: u.Quantity
    displacements: u.Quantity

    dtype: DTypeLike = field(default=np.float32, kw_only=True)

    def __post_init__(self):
        object.__setattr__(self, "dtype", validate_psf_dtype(self.dtype))
        image = np.asarray(self.image)
        if (
            image.dtype.kind not in "fiu"
            or image.ndim != 2
            or min(image.shape) < 2
            or not np.isfinite(image).all()
            or np.any(image < 0)
        ):
            raise ValueError("image must be a positive finite 2D light-fraction image")
        with np.errstate(over="ignore", under="ignore"):
            image = np.asarray(image, dtype=self.dtype, order="C")
            flux = image.sum()
        if not np.isfinite(flux) or flux <= 0:
            raise ValueError(
                "image flux must be positive and finite at the configured precision"
            )
        object.__setattr__(
            self,
            "image",
            np.frombuffer(image.tobytes(), dtype=self.dtype).reshape(image.shape),
        )
        for name, unit in [
            ("pixel_scale", u.mas),
            ("wavelength", u.m),
            ("photons_per_frame", u.photon),
        ]:
            value = _quantity(getattr(self, name), unit, name, 0, dtype=self.dtype)
            if value.value <= 0:
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, value)
        offsets = _quantity(
            self.displacements, u.mas, "displacements", 2, dtype=self.dtype
        )
        if offsets.shape != (5, 2):
            raise ValueError("displacements must have shape (5,2)")
        d = offsets.value[1, 0]
        if d <= 0 or not np.array_equal(
            offsets.value, [[0, 0], [d, 0], [-d, 0], [0, d], [0, -d]]
        ):
            raise ValueError(
                "displacements must be zero,+x,-x,+y,-y with equal amplitudes"
            )
        object.__setattr__(self, "displacements", offsets)


@dataclass(frozen=True, kw_only=True)
class SensingWfsSampling:
    """Counts and reproducibility controls for one fixed-spot measurement.

    Attributes:
        zero_draws: Independent draws at zero imposed displacement.
        gain_draws: Draws at each signed displacement, paired between signs.
        block_draws: Equal batch length, dividing both draw counts.
        seed: Nonnegative uint31-range seed for native scheduling.
    """

    zero_draws: int = 4096
    gain_draws: int = 16384
    block_draws: int = 1024
    seed: int = 261013700

    def __post_init__(self):
        for name in ("zero_draws", "gain_draws", "block_draws"):
            _count(getattr(self, name), name, 4)
        _count(self.seed, "seed", 0)
        if (
            self.zero_draws % self.block_draws
            or self.gain_draws % self.block_draws
            or self.gain_draws < 4 * self.block_draws
            or self.seed >= 2**31
        ):
            raise ValueError(
                "draws must split into complete batches, with >=4 gain batches and uint31 seed"
            )


@dataclass(frozen=True, kw_only=True, eq=False)
class SensingWfsMeasurements(_PhysicalRecord):
    """All native angular samples, retaining means and signed-draw pairing.

    Attributes:
        dtype: Real calculation/state precision, float32 by default or float64.
        zero: Unshifted samples (zero_draws,2).
        shifted: Samples (4 * amplitudes, gain_draws, 2), ordered +x,-x,+y,-y
            for each increasing displacement amplitude.
    """

    zero: u.Quantity
    shifted: u.Quantity

    dtype: DTypeLike = field(default=np.float32, kw_only=True)

    def __post_init__(self):
        object.__setattr__(self, "dtype", validate_psf_dtype(self.dtype))
        zero = _quantity(self.zero, u.mas, "zero", 2, dtype=self.dtype)
        shifted = _quantity(self.shifted, u.mas, "shifted", 3, dtype=self.dtype)
        if (
            zero.shape[1] != 2 or not len(shifted) or len(shifted) % 4 or shifted.shape[-1] != 2
        ):
            raise ValueError("need zero (draws,2), shifted (4 * amplitudes,draws,2)")
        object.__setattr__(self, "zero", zero)
        object.__setattr__(self, "shifted", shifted)


@dataclass(frozen=True, kw_only=True, eq=False)
class ReconstructorNoiseInputs(_PhysicalRecord):
    """Ordered pre-filter noise-query points, without controller settings.

    Attributes:
        dtype: Real calculation/state precision, float32 by default or float64.
        photons_per_frame: Positive photon-count vector.
        ee: Dimensionless fractions, aligned, in (0,1].
        fwhm: Positive angular full widths at half maximum, aligned.
    """

    photons_per_frame: u.Quantity
    ee: u.Quantity
    fwhm: u.Quantity

    dtype: DTypeLike = field(default=np.float32, kw_only=True)

    def __post_init__(self):
        object.__setattr__(self, "dtype", validate_psf_dtype(self.dtype))
        for name, unit in [
            ("photons_per_frame", u.photon),
            ("ee", u.one),
            ("fwhm", u.mas),
        ]:
            value = _quantity(getattr(self, name), unit, name, 1, dtype=self.dtype)
            if np.any(value.value <= 0):
                raise ValueError(f"{name} must be positive")
            object.__setattr__(self, name, value)
        if (
            self.ee.shape != self.fwhm.shape
            or self.ee.shape != self.photons_per_frame.shape
            or np.any(self.ee.value > 1)
        ):
            raise ValueError("noise inputs must align with EE in (0,1]")


@dataclass(frozen=True, kw_only=True, eq=False)
class ReconstructorNoiseMeasurements(_PhysicalRecord):
    """Native pre-filter noise results, distinct from measured WFS variance.

    Attributes:
        dtype: Real calculation/state precision, float32 by default or float64.
        covariance: Ordered (points,2,2) symmetric PSD angular covariances.
    """

    covariance: u.Quantity

    dtype: DTypeLike = field(default=np.float32, kw_only=True)

    def __post_init__(self):
        object.__setattr__(self, "dtype", validate_psf_dtype(self.dtype))
        covariance = _quantity(
            self.covariance, u.mas**2, "covariance", 3, dtype=self.dtype
        )
        if covariance.shape[1:] != (2, 2) or not np.allclose(
            covariance.value, covariance.value.swapaxes(-1, -2), rtol=1e-12, atol=0
        ):
            raise ValueError("covariance must be symmetric (samples,2,2)")
        if np.any(np.linalg.eigvalsh(covariance.value) < 0):
            raise ValueError("covariance must be positive semidefinite")
        object.__setattr__(self, "covariance", covariance)


@dataclass(frozen=True, kw_only=True, eq=False)
class ComaResponseMeasurements(_PhysicalRecord):
    """Sufficient paired measurements for offline response and joint-law fitting.

    Attributes:
        dtype: Real calculation/state precision, float32 by default or float64.
        coma: Uncentred OPD coefficients (samples,2) or (samples,6).
        magnitudes: Increasing grid (magnitudes,).
        tilt_mean: Angular noise means (samples,magnitudes,2).
        tilt_batches: Angular means (samples,magnitudes,batches,2), equal-sized
            independent detector batches whose average is tilt_mean.
        tilt_noiseless: Angular comparisons, same shape as tilt_mean.
    """

    coma: u.Quantity
    magnitudes: u.Quantity
    tilt_mean: u.Quantity
    tilt_batches: u.Quantity
    tilt_noiseless: u.Quantity

    dtype: DTypeLike = field(default=np.float32, kw_only=True)

    def __post_init__(self):
        object.__setattr__(self, "dtype", validate_psf_dtype(self.dtype))
        for name, unit, ndim in [
            ("coma", u.nm, 2),
            ("magnitudes", u.mag, 1),
            ("tilt_mean", u.mas, 3),
            ("tilt_batches", u.mas, 4),
            ("tilt_noiseless", u.mas, 3),
        ]:
            object.__setattr__(
                self,
                name,
                _quantity(getattr(self, name), unit, name, ndim, dtype=self.dtype),
            )
        n, m = len(self.coma), len(self.magnitudes)
        if (
            n < 4
            or n % 2
            or self.coma.shape[1] not in (2, 6)
            or m < 2
            or np.any(np.diff(self.magnitudes.value) <= 0)
            or self.tilt_mean.shape != (n, m, 2)
            or self.tilt_noiseless.shape != (n, m, 2)
            or self.tilt_batches.shape[:2] != (n, m)
            or self.tilt_batches.shape[-1] != 2
            or self.tilt_batches.shape[2] < 2
        ):
            raise ValueError("invalid paired response measurement shapes")
        tolerance = 64 * np.spacing(max(1.0, np.max(np.abs(self.tilt_mean.value))))
        if (
            np.max(np.abs(self.tilt_batches.value.mean(axis=2) - self.tilt_mean.value))
            > tolerance
        ):
            raise ValueError("tilt_batches must average to tilt_mean")
