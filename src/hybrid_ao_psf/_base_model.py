"""Science HO PSF sources shared by the Hybrid models."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, ClassVar

import numpy as np
from astropy import units as u
from numpy.typing import DTypeLike

from ._validation import validate_psf_dtype
from .contracts import (
    HybridRequest,
    LowOrderModel,
    PsfPrediction,
    PsfProvider,
)
from .interpolation import PsfInterpolator
from .psf_files import PsfFileProvider
from .psf_library import PsfLibrary, _load_psf_source

if TYPE_CHECKING:
    from ao_core.models.config import AtmosphereConfig

    from .config import HybridConfiguration


@dataclass(frozen=True, kw_only=True, eq=False)
class BaseModel:
    """Persistent Hybrid model with an optional science HO PSF source.

    Attributes:
        science_psfs: Image provider shared across observations. Low-order
            prediction alone requires no science PSFs.
        dtype: Prediction output precision. Defaults to float64.
    """

    kind: ClassVar[LowOrderModel]
    accepts_observation_atmosphere: ClassVar[bool] = False
    science_psfs: PsfProvider | None = field(default=None, repr=False, compare=False)
    dtype: DTypeLike = np.float64

    def __post_init__(self) -> None:
        object.__setattr__(self, "dtype", validate_psf_dtype(self.dtype))
        if self.science_psfs is not None and not isinstance(self.science_psfs, PsfProvider):
            raise TypeError("science_psfs must implement PsfProvider.")

    @property
    def nominal_atmosphere(self) -> AtmosphereConfig | None:
        """Return the model's authoritative zenith atmosphere, if supplied by its inputs."""
        return None

    @property
    def fixed_ngs_magnitude_zeropoint(self) -> u.Quantity | None:
        """Return the fixed flux per area and second used for NGS magnitudes, if prescribed."""
        return None

    @property
    def ngs_collecting_area(self) -> u.Quantity | None:
        """Return the full-aperture area used for NGS photometry, if prescribed by the model."""
        return None

    @classmethod
    def _configured_science_psfs(
        cls, configuration: HybridConfiguration, dtype: DTypeLike
    ) -> PsfProvider | None:
        """Bind the science provider selected by the configuration."""
        if configuration.p3_ini is not None:
            from ._p3 import P3SciencePsfs

            return P3SciencePsfs(configuration.p3_ini, configuration.source, dtype)
        if configuration.science_psf_file is None:
            return None
        return cls.load_science_psfs(configuration.science_psf_file, dtype)

    @staticmethod
    def load_science_psfs(path: Path, dtype: DTypeLike) -> PsfInterpolator | PsfLibrary:
        """Open a science PSF library or interpolator at the specified precision."""
        return _load_psf_source(path, dtype=dtype)

    def prepare_requests(
        self,
        *,
        science_positions: Sequence[u.Quantity],
        ngs_positions: Sequence[u.Quantity],
        wavelength: Sequence[u.Quantity],
        zenith_angle: Sequence[u.Quantity],
        atmosphere: Sequence[AtmosphereConfig | None],
        ngs_magnitude: Sequence[u.Quantity | None] | None = None,
        ngs_photons_per_frame: Sequence[u.Quantity | None] | None = None,
    ) -> list[HybridRequest]:
        """Build one Hybrid request per observation, in input order.

        Supply magnitudes or incident photon counts for each observation.
        Use ``None`` for unused entries when the batch uses both inputs.

        Args:
            science_positions: Cartesian angular science positions for each observation.
            ngs_positions: Cartesian angular positions of active NGSs for each observation.
            ngs_magnitude: Magnitudes in each observation's NGS position order.
            wavelength: Science wavelength for each observation.
            zenith_angle: Zenith angle for each observation.
            atmosphere: Optional atmosphere override for each observation.
            ngs_photons_per_frame: Incident counts in NGS position order for
                each observation using Analytical.

        Returns:
            Validated requests in the same order as the supplied sequences.

        Raises:
            TypeError: If an observation supplies an invalid input type.
            ValueError: If the sequences have different lengths or an input is invalid.
        """
        if ngs_magnitude is None:
            ngs_magnitude = [None] * len(ngs_positions)
        if ngs_photons_per_frame is None:
            ngs_photons_per_frame = [None] * len(ngs_positions)

        requests = []
        for (
            row_science_positions,
            row_ngs_positions,
            row_ngs_magnitude,
            row_ngs_photons_per_frame,
            row_wavelength,
            row_zenith_angle,
            row_atmosphere,
        ) in zip(
            science_positions,
            ngs_positions,
            ngs_magnitude,
            ngs_photons_per_frame,
            wavelength,
            zenith_angle,
            atmosphere,
            strict=True,
        ):
            requests.append(
                HybridRequest(
                    science_positions=row_science_positions,
                    ngs_positions=row_ngs_positions,
                    ngs_magnitude=row_ngs_magnitude,
                    ngs_photons_per_frame=row_ngs_photons_per_frame,
                    wavelength=row_wavelength,
                    zenith_angle=row_zenith_angle,
                    atmosphere=row_atmosphere,
                )
            )
        return requests

    def _evaluate_science_psfs(
        self, request: HybridRequest, provider: PsfProvider | None = None
    ) -> PsfPrediction:
        """Evaluate science images once in observation order and precision."""
        if provider is None:
            provider = self.science_psfs
        elif self.science_psfs is not None:
            raise ValueError("Supply science_psfs on the model or in simulate(), only once.")
        if provider is None:
            raise ValueError("Science PSFs are required for simulation.")
        if not isinstance(provider, PsfProvider):
            raise TypeError("science_psfs must implement PsfProvider.")
        if isinstance(provider, (PsfInterpolator, PsfFileProvider, PsfLibrary)) and provider.dtype != self.dtype:
            provider = provider._with_dtype(self.dtype)
        science = provider.evaluate(
            zenith_angle=request.zenith_angle,
            wavelength=request.wavelength,
            x=request.science_positions[:, 0],
            y=request.science_positions[:, 1],
        )
        if science.psfs.shape[0] != len(request.science_positions):
            raise ValueError("Science provider output length does not match the request.")
        return science
