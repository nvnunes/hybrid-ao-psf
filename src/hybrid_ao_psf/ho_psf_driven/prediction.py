"""Physical prediction records for the HO PSF-Driven low-order model."""

from __future__ import annotations

from dataclasses import dataclass, fields, replace

import numpy as np
from astropy import units as u
from numpy.typing import DTypeLike

from .._lo_model import _ControlSolution, _LowOrderCovariances
from .._units import _PhysicalRecord
from .._validation import validate_psf_dtype
from ..contracts import LowOrderDistribution, _readonly_array, _readonly_quantity


@dataclass(frozen=True, kw_only=True, eq=False)
class _HoNgsDiagnostics(_PhysicalRecord):
    """Per-NGS supplied spots, optical responses and reconstruction-design inputs.

    Images have axes (NGS,y,x); coma coefficients have axes (NGS,order), for
    radial orders 3/5/7. The noise prior interleaves x/y by NGS. EE is the
    incident fraction within diameter twice the measured FWHM.
    """

    psfs: np.ndarray
    pixel_scale: u.Quantity
    photons_per_frame: u.Quantity
    sensing_gains: u.Quantity
    wfs_noise_variances: u.Quantity
    coma_response_coefficients: u.Quantity
    reconstructor_noise_covariance: u.Quantity
    fwhm: u.Quantity
    ee: u.Quantity

    def __post_init__(self):
        dtype = self.sensing_gains.dtype
        object.__setattr__(
            self,
            "psfs",
            _readonly_array(self.psfs, dtype=dtype, label="NGS PSFs", ndim=3),
        )
        for name, unit, ndim in (
            ("pixel_scale", u.mas, 1),
            ("photons_per_frame", u.photon, 1),
            ("sensing_gains", u.one, 1),
            ("wfs_noise_variances", u.mas**2, 1),
            ("coma_response_coefficients", u.mas / u.nm, 2),
            ("reconstructor_noise_covariance", u.mas**2, 2),
            ("fwhm", u.mas, 1),
            ("ee", u.one, 1),
        ):
            object.__setattr__(
                self,
                name,
                _readonly_quantity(
                    getattr(self, name), unit, name, ndim=ndim, dtype=dtype
                ),
            )


@dataclass(frozen=True, kw_only=True, eq=False)
class _HoControlDiagnostics(_ControlSolution, _PhysicalRecord):
    """Solved LO response and its separately identified physical gain factors."""

    gain: float
    actuation_gain: float
    effective_gain: float
    frame_rate: u.Quantity
    delay: int

    def __post_init__(self):
        dtype = self.reconstructor.dtype
        for name, ndim in (("reconstructor", 2), ("feedback", 2)):
            object.__setattr__(
                self,
                name,
                _readonly_array(
                    getattr(self, name), dtype=dtype, label=name, ndim=ndim
                ),
            )
        scalar = self.scalar_feedback
        object.__setattr__(
            self,
            "scalar_feedback",
            replace(
                scalar,
                effective_feedback=_readonly_array(
                    scalar.effective_feedback,
                    dtype=dtype,
                    label="effective_feedback",
                    ndim=2,
                ),
                strengths=_readonly_array(
                    scalar.strengths, dtype=dtype, label="strengths", ndim=1
                ),
                projectors=_readonly_array(
                    scalar.projectors, dtype=dtype, label="projectors", ndim=3
                ),
            ),
        )
        object.__setattr__(
            self,
            "frame_rate",
            _readonly_quantity(
                self.frame_rate, u.Hz, "frame_rate", ndim=0, dtype=dtype
            ),
        )


@dataclass(frozen=True, kw_only=True, eq=False)
class _HoOpticalDiagnostics(_PhysicalRecord):
    """Optical angular calibration and the applied design-prior adjustment.

    The multiplier scales only a calculated noise prior. It is one when an
    explicit prior matrix is supplied; physical WFS noise and LO gain are separate.
    """

    centroid_scale: u.Quantity
    reconstructor_noise_variance_multiplier: float

    def __post_init__(self):
        object.__setattr__(
            self,
            "centroid_scale",
            _readonly_quantity(
                self.centroid_scale,
                u.mas / u.pix,
                "centroid_scale",
                ndim=0,
                dtype=self.centroid_scale.dtype,
            ),
        )
        multiplier = float(self.reconstructor_noise_variance_multiplier)
        if not np.isfinite(multiplier) or multiplier <= 0:
            raise ValueError(
                "Reconstructor noise variance multiplier must be positive and finite"
            )
        object.__setattr__(self, "reconstructor_noise_variance_multiplier", multiplier)


@dataclass(frozen=True, kw_only=True, eq=False)
class HoPsfDrivenDiagnostics:
    """Inputs and composed physical covariances retained at debug level.

    All numerical arrays below use immutable float64 backing. Field axes are
    Cartesian x/y, N is the NGS count, and S is the science-position count.
    Coma order axes follow radial orders 3, 5, 7.

    Attributes:
        optical: ``centroid_scale`` is scalar mas per detector centroid pixel.
            ``reconstructor_noise_variance_multiplier`` is the positive,
            dimensionless factor applied to the calculated design prior, or
            one for an explicitly supplied prior. It does not scale WFS noise.
        ngs: ``psfs`` has shape (N,y,x) and contains incident-photon fractions.
            ``pixel_scale`` is (N,) in mas per image pixel; ``photons_per_frame``
            is (N,) in photons. ``sensing_gains`` is dimensionless (N,);
            ``wfs_noise_variances`` is (N,) in mas squared.
            ``coma_response_coefficients`` is (N,3), in mas per nm of pupil-RMS
            coma. ``reconstructor_noise_covariance`` is (2N,2N) in mas squared,
            with interleaved x/y NGS axes; it is the design prior, not actual
            WFS noise. ``fwhm`` is (N,) in mas. ``ee`` is dimensionless (N,),
            the incident fraction in a circle of diameter twice that FWHM.
        control: ``reconstructor`` is dimensionless (2,2N); ``feedback`` is the
            dimensionless actual (2,2) reconstructed sensing response.
            ``gain``, ``actuation_gain`` and ``effective_gain`` are dimensionless
            scalars; the last is their product. ``frame_rate`` is scalar Hz;
            ``delay`` is a positive integer number of frames. ``scalar_feedback``
            contains ``effective_feedback`` (2,2), ``strengths`` (2,) and
            ``projectors`` (2,2,2), in matching component order. Its remaining
            fields are ``symmetric_fallback`` (bool), and dimensionless scalar
            ``approximation_relative_error`` and ``eigenbasis_condition``.
        covariances: ``terms`` stores six matrices in mas squared:
            ``science_tilt``, ``science_atmospheric_command`` and
            ``science_ho_command`` have shape (S,2,2); ``atmospheric_command``,
            ``ho_command`` and ``atmospheric_ho_command`` have shape (2,2).
            Cross-covariance names order their first and second inputs.
            ``atmospheric_residual``, ``ho_correction`` and ``noiseless`` are
            (S,2,2) in mas squared; ``ho_correction`` is a signed change.
            ``noise_command`` is (2,2) in mas squared, shared across the field.

    These groups describe one observation without requiring its input files.
    """

    optical: _HoOpticalDiagnostics
    ngs: _HoNgsDiagnostics
    control: _HoControlDiagnostics
    covariances: _LowOrderCovariances

    def __post_init__(self):
        covariances = self.covariances
        object.__setattr__(
            self,
            "covariances",
            replace(
                covariances,
                **{
                    field.name: _readonly_quantity(
                        getattr(covariances, field.name),
                        u.mas**2,
                        field.name,
                        ndim=2 if field.name == "noise_command" else 3,
                        dtype=np.float64,
                    )
                    for field in fields(covariances)
                    if field.name != "terms"
                },
            ),
        )


@dataclass(frozen=True, kw_only=True, eq=False)
class NumericalLowOrderDistribution(_PhysicalRecord):
    """Noiseless Gaussian motion plus a sampled angular noise distribution.

    Attributes:
        noiseless_covariance: Physical float64 (science,2,2) angular-squared
            covariance of the noiseless motion. The science axis must be nonempty; each
            matrix must be symmetric and strictly positive definite.
        noise_displacements: Retained float64 (frames,2) angular noise samples,
            with at least six finite samples.
            Science-grid rendering centres and matches them to noise_covariance
            using the reference covariance-matching/empirical-OTF calculation.
        noise_covariance: Analytical float64 (2,2) Lyapunov covariance shared
            across the field, in angular-squared units. It must be symmetric
            and strictly positive definite.
        dtype: Completed total-covariance/output precision, float32 or float64.

    Arrays are immutable. This record retains the applied blur independently
    of the model inputs and science image sampling.
    """

    noiseless_covariance: u.Quantity
    noise_displacements: u.Quantity
    noise_covariance: u.Quantity
    dtype: DTypeLike = np.float32

    def __post_init__(self):
        dtype = validate_psf_dtype(self.dtype)
        for name, unit, ndim in (
            ("noiseless_covariance", u.mas**2, 3),
            ("noise_displacements", u.mas, 2),
            ("noise_covariance", u.mas**2, 2),
        ):
            object.__setattr__(
                self,
                name,
                _readonly_quantity(
                    getattr(self, name), unit, name, ndim=ndim, dtype=np.float64
                ),
            )
        if (
            self.noiseless_covariance.shape[-2:] != (2, 2)
            or not len(self.noiseless_covariance)
            or self.noise_covariance.shape != (2, 2)
            or self.noise_displacements.shape[1] != 2
            or len(self.noise_displacements) < 6
        ):
            raise ValueError(
                "Numerical distribution requires (science,2,2), (frames,2) and (2,2) arrays"
            )
        for name in ("noiseless_covariance", "noise_covariance"):
            values = getattr(self, name).value
            if not np.allclose(values, values.swapaxes(-1, -2), rtol=1e-10, atol=1e-10):
                raise ValueError(f"{name} must be symmetric")
            if np.min(np.linalg.eigvalsh(values)) <= 0:
                raise ValueError(f"{name} must be positive definite")
        object.__setattr__(self, "dtype", dtype)

    @property
    def covariance(self) -> u.Quantity:
        """Return completed (science,2,2) total covariance in output precision."""
        return u.Quantity(
            self.noiseless_covariance.value + self.noise_covariance.value,
            u.mas**2,
            dtype=self.dtype,
        )


@dataclass(frozen=True, kw_only=True, eq=False)
class HoPsfDrivenPrediction:
    """Calculated low-order image-displacement distribution for a science field.

    Attributes:
        displacement_distribution: Applied angular displacement distribution;
            its covariance has shape (science,2,2) in mas squared. Gaussian
            prediction uses one Gaussian component per science point.
        diagnostics: Input and covariance groups at debug level, otherwise None.

    Rendering on a science PSF grid belongs to ``simulate``; prediction itself
    requires neither science pixel scale nor image dimensions.
    """

    displacement_distribution: LowOrderDistribution | NumericalLowOrderDistribution
    diagnostics: HoPsfDrivenDiagnostics | None = None
