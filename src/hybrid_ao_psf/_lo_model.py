"""Physical terms retained in Hybrid's low-order diagnostics."""

from dataclasses import dataclass

from ao_core.models.control import ScalarFeedback
from ao_core.models.residual import TiltCommandCovariances
from astropy import units as u
from numpy.typing import NDArray

from ._units import _PhysicalRecord


@dataclass(frozen=True, kw_only=True, eq=False)
class _ControlSolution:
    """Field-centre reconstructor, actual feedback and scalar filtering response."""

    reconstructor: NDArray
    feedback: NDArray
    scalar_feedback: ScalarFeedback

    @property
    def reconstructor_blocks(self) -> NDArray:
        """View R as (NGS, 2, 2) in interleaved physical x/y order."""
        return self.reconstructor.reshape(2, -1, 2).transpose(1, 0, 2)


@dataclass(frozen=True, kw_only=True, eq=False)
class _LowOrderCovariances(_PhysicalRecord):
    """Angular covariance terms and results retained in debug diagnostics."""

    terms: TiltCommandCovariances
    atmospheric_residual: u.Quantity
    ho_correction: u.Quantity
    noiseless: u.Quantity
    noise_command: u.Quantity

    @property
    def total(self) -> u.Quantity:
        """Total angular covariance from the noiseless and noise terms."""
        return self.noiseless + self.noise_command
