"""Atmospheric and residual-coma preparation for calculated LO prediction.

Physical pupil coordinates and configured LGS footprints feed the reference
spectral calculation. Preparation is independent of the NGS asterism; the
solved LO response enters only when contracting command covariances.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import factorial

import numpy as np
from ao_core.models.atmosphere import frozen_flow_frequency, von_karman_spectrum
from ao_core.models.config import AtmosphereConfig, Configuration
from ao_core.models.control import (
    FixedGainIntegrator,
    polc_transfer,
    scalar_integrator_transfer,
)
from ao_core.models.pupil import LocalCubicPupilResponse, sampled_pupil_fourier
from ao_core.models.reconstruction import (
    factor_modal_covariance,
    modal_covariance_blocks,
)
from ao_core.models.residual import TiltCommandCovariances, wind_aligned_tilt_covariance
from ao_core.models.sensing import lgs_footprint_phase, modal_lgs_response
from astropy import units as u
from scipy.fft import rfft2

from .optics import _PupilModes

_LGS_MAX_RADIAL_ORDER = 9
_COMA_GRID_SIDE = 1024
_COMA_GRID_WIDTH = 128.0
_COMA_FREQUENCY_CUTOFF = 1.6
_TILT_FOURIER_SIDE = 4096
_TILT_FREQUENCY_ORDER = 24
_TILT_TRANSVERSE_ORDER = 12
_TILT_TRANSVERSE_LIMIT = 2.0
_ARCSEC_TO_RAD = u.arcsec.to(u.rad)


@dataclass(frozen=True)
class _ComaLayer:
    """Prepared frozen-flow frequencies, spectral weights and HO correction."""

    height: float
    frequency: np.ndarray
    weight: np.ndarray
    correction: np.ndarray


@dataclass(frozen=True)
class _ComaFourierResponse:
    """Fixed pupil responses and per-layer wind and HO controller terms."""

    kx: np.ndarray
    ky: np.ndarray
    tilt: np.ndarray
    coma: np.ndarray
    lgs_modes: np.ndarray
    wind_response: tuple[tuple[np.ndarray, np.ndarray], ...]


def _deposit(weights, coordinates, size, width):
    """Deposit sampled modal weights with the reference bilinear convention."""
    positions = coordinates * size / width
    lower = np.floor(positions).astype(int)
    fraction = positions - lower
    result = np.zeros((len(weights), size, size), dtype=weights.dtype)
    for dx in (0, 1):
        for dy in (0, 1):
            factor = (fraction[:, 0] if dx else 1 - fraction[:, 0]) * (
                fraction[:, 1] if dy else 1 - fraction[:, 1]
            )
            index = ((lower[:, 1] + dy) % size) * size + (lower[:, 0] + dx) % size
            for k, row in enumerate(weights):
                result[k] += np.bincount(
                    index, row * factor, minlength=size * size
                ).reshape(size, size)
    return result


def _lgs_modal_weights(pupil, phase_wavelength, diameter):
    """Project phase onto ideal LGS modes, excluding piston and tip/tilt."""
    xy = pupil.coordinates
    radius = np.hypot(xy[:, 0], xy[:, 1]) / (diameter / 2)
    angle = np.arctan2(xy[:, 1], xy[:, 0])
    modes = [np.ones(len(xy)), xy[:, 0], xy[:, 1]]
    for n in range(2, _LGS_MAX_RADIAL_ORDER + 1):
        for m in range(-n, n + 1, 2):
            radial = np.zeros(len(xy))
            for k in range((n - abs(m)) // 2 + 1):
                radial += (
                    (-1) ** k
                    * factorial(n - k)
                    / (
                        factorial(k)
                        * factorial((n + abs(m)) // 2 - k)
                        * factorial((n - abs(m)) // 2 - k)
                    )
                    * radius ** (n - 2 * k)
                )
            modes.append(
                radial * (np.cos(m * angle) if m >= 0 else np.sin(abs(m) * angle))
            )
    basis, _ = np.linalg.qr(np.stack(modes, axis=1), mode="reduced")
    if basis.shape[1] != len(modes):
        raise ValueError("Pupil cannot resolve the retained LGS modal basis")
    return basis[:, 3:].T / np.sqrt(len(xy)) * phase_wavelength / (2 * np.pi) * 1e9


def _tilt_pupil_response(pupil):
    """Prepare angular tilt Fourier weights at the physical pupil pitch."""
    images = np.zeros((2, *pupil.amplitude.shape))
    side = len(pupil.amplitude)
    images[:, pupil.illuminated % side, pupil.illuminated // side] = pupil.tilt
    return LocalCubicPupilResponse(
        images, pitch_m=pupil.pitch, fft_size=_TILT_FOURIER_SIDE
    )


def _prepare_coma_fourier_response(
    pupil: _PupilModes, configuration: Configuration
) -> _ComaFourierResponse:
    """Prepare the Fourier terms shared by all projected zenith profiles."""
    atmosphere = configuration.atmosphere
    phase_wavelength = float(atmosphere.reference_wavelength.to_value(u.m))
    lgs_modes = _lgs_modal_weights(
        pupil,
        phase_wavelength,
        float(configuration.telescope.diameter.to_value(u.m)),
    )
    size, width = _COMA_GRID_SIDE, _COMA_GRID_WIDTH
    fy, fx = np.meshgrid(
        np.fft.fftfreq(size, width / size),
        np.fft.rfftfreq(size, width / size),
        indexing="ij",
    )
    mask = (fx * fx + fy * fy < _COMA_FREQUENCY_CUTOFF**2) & ((fx != 0) | (fy != 0))
    kx, ky = fx[mask], fy[mask]
    tilt = rfft2(
        _deposit(pupil.tilt.astype(np.float64), pupil.coordinates, size, width)
    ).conj()[:, mask]
    coma = pupil.coma.T / len(pupil.coma) * phase_wavelength / (2 * np.pi) * 1e9
    coma = rfft2(
        _deposit(coma.astype(np.float64), pupil.coordinates, size, width)
    ).conj()[:, mask]

    ho = configuration.high_order_loop
    wind_response = []
    for speed, angle in zip(
        atmosphere.wind_speeds.to_value(u.m / u.s),
        atmosphere.wind_directions.to_value(u.rad),
        strict=True,
    ):
        frequency = frozen_flow_frequency(kx, ky, speed, angle)
        transfer = polc_transfer(
            frequency,
            float(ho.gain.value),
            float(ho.frame_interval.to_value(u.s)),
            delay=int(ho.delay_frames),
        )
        wind_response.append((frequency, transfer))
    return _ComaFourierResponse(kx, ky, tilt, coma, lgs_modes, tuple(wind_response))


class _ResidualComa:
    """Prepare the common-HO correction and contract its joint coma statistics."""

    def __init__(
        self,
        pupil: _PupilModes,
        atmosphere: AtmosphereConfig,
        configuration: Configuration,
        airmass: float,
        controller: FixedGainIntegrator,
        fourier: _ComaFourierResponse,
        *,
        prepared_layers: tuple[_ComaLayer, ...] | None = None,
    ):
        # Preserve the reference calculation precision, including cached state.
        self.dtype = np.dtype(np.float64)
        self.controller = controller
        self.kx, self.ky = fourier.kx, fourier.ky
        self.tilt, self.coma = fourier.tilt, fourier.coma
        self.layers = (
            prepared_layers
            if prepared_layers is not None
            else self._prepare_layers(pupil, atmosphere, configuration, airmass, fourier)
        )

    def _prepare_layers(self, pupil, atmosphere, configuration, airmass, fourier):
        dtype = self.dtype
        complex_dtype = np.complex128
        sources, fitting = configuration.high_order_sources, configuration.fitting
        lasers = sources.directions.to_value(u.rad)
        beacon = float(sources.height.to_value(u.m)) * airmass
        heights = atmosphere.layer_heights.to_value(u.m)
        if np.any(heights >= beacon):
            raise ValueError("Atmospheric layers must lie below the LGS beacon")
        lenslets = configuration.high_order_lenslets
        offsets = (
            np.zeros((len(lasers), 2))
            if lenslets is None or lenslets.grid_offsets is None
            else lenslets.grid_offsets.to_value(u.m)
        )
        if offsets.shape != (len(lasers), 2):
            raise ValueError("LGS sensor-grid offsets must match the configured lasers")
        directions = fitting.directions.to_value(u.rad)
        weights = (
            np.full(len(directions), 1 / len(directions))
            if fitting.weights is None
            else fitting.weights.value
        )
        if np.any(weights < 0) or not np.isclose(np.sum(weights), 1):
            raise ValueError("Fitting weights must be nonnegative and sum to one")
        modes = fourier.lgs_modes
        size, width = _COMA_GRID_SIDE, _COMA_GRID_WIDTH
        density = von_karman_spectrum(
            self.kx,
            self.ky,
            float(atmosphere.fried_parameter.to_value(u.m)),
            float(atmosphere.outer_scale.to_value(u.m)),
        )
        density *= np.where(self.kx == 0, 1.0, 2.0) / width**2
        nlaser, nm = len(lasers), len(modes)
        cones = np.unique(1 - heights / beacon)
        images = np.zeros((nm, *pupil.amplitude.shape))
        side = len(pupil.amplitude)
        images[:, pupil.illuminated % side, pupil.illuminated // side] = modes
        evaluated = sampled_pupil_fourier(
            images,
            (side - 1) * pupil.pitch,
            cones[:, None] * self.kx,
            cones[:, None] * self.ky,
            fft_size=size,
        )
        projections = dict(
            zip(cones, evaluated.transpose(1, 0, 2).astype(complex_dtype), strict=True)
        )
        measured = np.zeros((nlaser * nm,) * 2, dtype=dtype)
        target = np.zeros((6, nlaser * nm), dtype=dtype)
        layers = []
        for height, fraction, (frequency, transfer) in zip(
            heights,
            atmosphere.layer_weights.value,
            fourier.wind_response,
            strict=True,
        ):
            cone = 1 - height / beacon
            phase = lgs_footprint_phase(
                self.kx, self.ky, height, lasers, cone=cone, offsets=offsets
            ).astype(complex_dtype)
            sensed = modal_lgs_response(projections[cone], phase)
            field = np.exp(
                2j
                * np.pi
                * height
                * (directions[:, :1] * self.kx + directions[:, 1:] * self.ky)
            ).astype(complex_dtype)
            desired = self.coma * (weights @ field)
            weight = (density * fraction).astype(dtype)
            cc, cross = modal_covariance_blocks(sensed, desired, weight)
            measured += cc
            target += cross
            layers.append((float(height), cone, phase, frequency, transfer, weight))
        inverse, _ = factor_modal_covariance((measured + measured.T) / 2)
        reconstruction = (target @ inverse).astype(dtype)
        prepared = []
        for height, cone, phase, frequency, transfer, weight in layers:
            kernels = reconstruction.reshape(6, nlaser, nm)
            correction = sum(
                kernels[:, g] @ projections[cone] * phase[g] for g in range(nlaser)
            )
            prepared.append(
                _ComaLayer(
                    height,
                    frequency,
                    weight,
                    (correction * transfer).astype(complex_dtype),
                )
            )
        return tuple(prepared)

    def command_covariances(self, stars, science, control, responses):
        """Return HO command, science/HO and atmospheric/HO cross covariances."""
        blocks = control.reconstructor_blocks
        feedback = control.scalar_feedback
        sensing = np.zeros((len(stars), 2, 6), dtype=self.dtype)
        for n in range(3):
            sensing[:, :, 2 * n : 2 * n + 2] = responses[:, n, None, None] * np.eye(
                2, dtype=self.dtype
            )
        command = np.zeros((2, 2), dtype=self.dtype)
        science_cross = np.zeros((len(science), 2, 2), dtype=self.dtype)
        atmospheric_cross = np.zeros((2, 2), dtype=self.dtype)

        def phase(points, height):
            return np.exp(
                2j
                * np.pi
                * height
                * _ARCSEC_TO_RAD
                * (points[:, :1] * self.kx + points[:, 1:] * self.ky)
            )

        for layer in self.layers:
            t = phase(stars, layer.height)[:, None] * self.tilt[None]
            ts = phase(science, layer.height)[:, None] * self.tilt[None]
            c = (
                phase(stars, layer.height)[:, None] * self.coma[None]
                - layer.correction[None]
            )
            z = np.exp(-2j * np.pi * layer.frequency / self.controller.frame_rate.value)
            scalar = np.array(
                [
                    scalar_integrator_transfer(
                        z, b, self.controller.gain, self.controller.delay
                    )
                    for b in feedback.strengths
                ]
            )
            tau = np.einsum("pab,pf->abf", feedback.projectors, scalar)
            ua = np.einsum(
                "abf,bf->af",
                tau,
                np.einsum("g,gab,gbf->af", control.sensing_gains.value, blocks, t),
            )
            uh = np.einsum(
                "abf,bf->af",
                tau,
                np.einsum("gab,gbf->af", blocks, np.einsum("gaj,gjf->gaf", sensing, c)),
            )
            command += np.einsum(
                "af,bf,f->ab", uh, uh.conj(), layer.weight
            ).real.astype(self.dtype)
            science_cross += np.einsum(
                "saf,bf,f->sab", ts, uh.conj(), layer.weight
            ).real.astype(self.dtype)
            atmospheric_cross += np.einsum(
                "af,bf,f->ab", ua, uh.conj(), layer.weight
            ).real.astype(self.dtype)
        return command, science_cross, atmospheric_cross


class _AtmosphericCovariances:
    """Reusable projected profile and common-HO state at one zenith angle."""

    def __init__(
        self, pupil, atmosphere, configuration, airmass, controller, response, coma_fourier,
        *, prepared_layers: tuple[_ComaLayer, ...] | None = None,
    ):
        self.atmosphere, self.controller, self.response, self.dtype = (
            atmosphere,
            controller,
            response,
            np.dtype(np.float64),
        )
        self.coma = _ResidualComa(
            pupil, atmosphere, configuration, airmass, controller, coma_fourier,
            prepared_layers=prepared_layers,
        )

    def joint_tilt(self, positions, strengths):
        return wind_aligned_tilt_covariance(
            self.atmosphere,
            positions * u.arcsec,
            self.response,
            self.controller,
            strengths,
            frequency_order=_TILT_FREQUENCY_ORDER,
            transverse_order=_TILT_TRANSVERSE_ORDER,
            transverse_limit=_TILT_TRANSVERSE_LIMIT,
        ).value.astype(self.dtype)

    def command_covariances(self, stars, science, control, responses):
        """Assemble physical command terms using the solved actual LO response."""
        strengths, projectors = (
            control.scalar_feedback.strengths,
            control.scalar_feedback.projectors,
        )
        points = np.vstack([science, stars])
        joint = self.joint_tilt(points, strengths)
        ids = np.arange(len(points) * 6).reshape(len(points), 3, 2)
        command = np.zeros((2, len(joint)), dtype=self.dtype)
        for g in range(len(stars)):
            for p in range(2):
                command[:, ids[len(science) + g, p + 1]] += (
                    control.sensing_gains.value[g]
                    * projectors[p]
                    @ control.reconstructor_blocks[g]
                )
        cu = command @ joint @ command.T
        cross = (joint[ids[: len(science), 0].ravel()] @ command.T).reshape(
            len(science), 2, 2
        )
        ctt = np.stack(
            [joint[np.ix_(ids[j, 0], ids[j, 0])] for j in range(len(science))]
        )
        ho, science_ho, atmospheric_ho = self.coma.command_covariances(
            stars, science, control, responses
        )
        return TiltCommandCovariances(
            science_tilt=ctt * u.mas**2,
            atmospheric_command=cu * u.mas**2,
            science_atmospheric_command=cross * u.mas**2,
            ho_command=ho * u.mas**2,
            atmospheric_ho_command=atmospheric_ho * u.mas**2,
            science_ho_command=science_ho * u.mas**2,
        )
