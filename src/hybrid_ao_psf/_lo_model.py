"""Shared control, covariance assembly and blur for low-order prediction."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass

import numpy as np
from ao_core.models.control import (
    FixedGainIntegrator,
    ScalarFeedback,
    TipTiltControl,
    filter_input,
    integrator_transition,
)
from ao_core.models.reconstruction import lo_reconstructor
from ao_core.models.residual import (
    TiltCommandCovariances,
    TiltResidualCovariances,
    assemble_tilt_residual_covariances,
)
from astropy import units as u
from numpy.typing import ArrayLike, DTypeLike, NDArray

from ._units import _PhysicalRecord
from .contracts import LowOrderDistribution, NumericalLowOrderDistribution


@dataclass(frozen=True, kw_only=True, eq=False)
class _ReconstructorCovariances:
    """Multi-NGS inputs for R = C_as(C_ss + C_eta)^-1.

    The NGS covariance and pre-filter noise prior are (2N, 2N). The
    field-centre/NGS covariance is (2, 2N). NGS axes interleave x and y.
    """

    ngs_covariance: u.Quantity
    centre_ngs_covariance: u.Quantity
    noise_prior: u.Quantity


@dataclass(frozen=True, kw_only=True, eq=False)
class _FilteredCovariances:
    """The six LO covariance families evaluated at the requested directions.

    Science tilt is (science, 2, 2) in mas². The cross blocks flatten
    unfiltered science tilt as (science, x/y) and filtered NGS signals as
    (star, feedback strength, [coma order,] x/y). Tilt is in mas and coma
    coefficients are in nm OPD. Blocks carry the product of those units.
    """

    science_tilt: NDArray
    filtered_tilt: NDArray
    science_filtered_tilt: NDArray
    filtered_coma: NDArray
    filtered_tilt_coma: NDArray
    science_filtered_coma: NDArray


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


def _check_psd_covariance(matrix: NDArray, name: str) -> None:
    """Require a finite, symmetric covariance with the model's PSD tolerance."""
    tolerance = max(1e-10, 32 * np.finfo(matrix.dtype).eps)
    if (
        not np.isfinite(matrix).all()
        or not np.allclose(matrix, matrix.swapaxes(-1, -2), rtol=tolerance, atol=1e-8)
        or np.linalg.eigvalsh(matrix).min() < -1e-8
    ):
        raise ValueError(f"{name} must be symmetric positive semidefinite")


def _solve_control(
    *,
    reconstruction_covariances: _ReconstructorCovariances | None,
    sensing_gains: u.Quantity,
    controller: FixedGainIntegrator,
    dtype: DTypeLike,
) -> TipTiltControl:
    """Solve the reconstructor and validate both feedback responses.

    Args:
        reconstruction_covariances: Atmospheric covariances and noise prior
            for the reconstructor. One NGS uses identity weights.
        sensing_gains: One dimensionless gain per NGS.
        controller: Integrator used to check the stability of actual and
            effective feedback.
        dtype: Precision of the calibrated reconstruction.

    Returns:
        The reconstructor, actual feedback and scalar feedback response.

    Raises:
        ValueError: If reconstruction inputs or feedback are invalid.
    """
    if sensing_gains.ndim != 1 or not sensing_gains.size:
        raise ValueError("sensing gains must be a nonempty NGS vector")

    ngs_count = len(sensing_gains)
    if ngs_count == 1:
        reconstructor = np.eye(2, dtype=dtype)
    else:
        if reconstruction_covariances is None:
            raise ValueError(
                "multiple NGS require atmospheric reconstruction covariances"
            )
        covariances = reconstruction_covariances
        if covariances.ngs_covariance.shape != (2 * ngs_count, 2 * ngs_count):
            raise ValueError("reconstructor covariance must have two axes per NGS")
        reconstructor = lo_reconstructor(
            covariances.ngs_covariance.to_value(u.mas**2),
            covariances.centre_ngs_covariance.to_value(u.mas**2),
            covariances.noise_prior.to_value(u.mas**2),
            dtype=dtype,
        )
    return TipTiltControl(
        reconstructor=reconstructor * u.one,
        sensing_gains=sensing_gains,
        controller=controller,
    )


def _assemble_prediction_covariances(
    covariance: _FilteredCovariances,
    control: TipTiltControl,
    coma_responses: NDArray,
    sensing_variances: u.Quantity,
) -> tuple[TiltCommandCovariances, TiltResidualCovariances]:
    """Contract the filtered signals and propagate measurement noise."""
    projectors = control.scalar_feedback.projectors
    reconstructors = control.reconstructor_blocks
    tilt = np.einsum("pab,gbc->gpac", projectors, reconstructors).reshape(-1, 2, 2)
    gains = np.repeat(control.sensing_gains.value, len(projectors))
    responses = np.repeat(coma_responses, len(projectors), axis=0)
    signals = len(tilt)
    coma_axes = 2 * coma_responses.shape[1]
    coma = (tilt[:, :, None, :] * responses[:, None, :, None]).reshape(
        signals, 2, coma_axes
    )
    science = len(covariance.science_tilt)
    filtered_tilt = covariance.filtered_tilt.reshape(signals, 2, signals, 2)
    filtered_coma = covariance.filtered_coma.reshape(signals, coma_axes, signals, coma_axes)
    tilt_coma = covariance.filtered_tilt_coma.reshape(signals, 2, signals, coma_axes)
    science_tilt = covariance.science_filtered_tilt.reshape(science, 2, signals, 2)
    science_coma = covariance.science_filtered_coma.reshape(science, 2, signals, coma_axes)

    dtype = control.reconstructor.dtype
    atmospheric_command = np.zeros((2, 2), dtype=dtype)
    ho_command = np.zeros_like(atmospheric_command)
    atmospheric_ho_command = np.zeros_like(atmospheric_command)
    science_atmospheric_command = np.zeros_like(covariance.science_tilt)
    science_ho_command = np.zeros_like(science_atmospheric_command)
    # Apply the gain product before contraction. Reassociating these products
    # can turn a zero atmospheric residual into a negative one in float32.
    for i, left in enumerate(tilt):
        left_coma = coma[i]
        gain = gains[i]
        science_atmospheric_command += gain * science_tilt[:, :, i, :] @ left.T
        science_ho_command += science_coma[:, :, i, :] @ left_coma.T
        for j, right in enumerate(tilt):
            right_coma = coma[j].T
            atmospheric_command += (
                (gain * gains[j]) * left @ filtered_tilt[i, :, j, :] @ right.T
            )
            ho_command += left_coma @ filtered_coma[i, :, j, :] @ right_coma
            atmospheric_ho_command += gain * left @ tilt_coma[i, :, j, :] @ right_coma

    terms = TiltCommandCovariances(
        science_tilt=covariance.science_tilt * u.mas**2,
        atmospheric_command=atmospheric_command * u.mas**2,
        science_atmospheric_command=science_atmospheric_command * u.mas**2,
        ho_command=ho_command * u.mas**2,
        atmospheric_ho_command=atmospheric_ho_command * u.mas**2,
        science_ho_command=science_ho_command * u.mas**2,
    )
    residual = assemble_tilt_residual_covariances(
        terms, command_noise=control.command_noise_covariance(sensing_variances)
    )
    _check_prediction_covariances(terms, residual)
    return terms, residual


def _check_prediction_covariances(
    terms: TiltCommandCovariances, residual: TiltResidualCovariances
) -> None:
    """Apply Hybrid's physical covariance checks at the prediction precision."""
    for name, covariance in (
        ("science_tilt_covariance", terms.science_tilt),
        ("atmospheric_command_covariance", terms.atmospheric_command),
        ("ho_command_covariance", terms.ho_command),
        ("atmospheric_residual_covariance", residual.atmospheric_residual),
    ):
        _check_psd_covariance(covariance.value, name)
    if np.linalg.eigvalsh(residual.noiseless.value).min() < -1e-8:
        raise ValueError("noiseless covariance is not positive semidefinite")
    _check_psd_covariance(residual.command_noise.value, "noise_command_covariance")
    _check_psd_covariance(residual.total.value, "total_covariance")


def _solve_low_order(
    *,
    reconstruction_covariances: _ReconstructorCovariances | None,
    sensing_gains: u.Quantity,
    sensing_variances: u.Quantity,
    coma_responses: NDArray,
    controller: FixedGainIntegrator,
    evaluate_covariances: Callable[[NDArray], _FilteredCovariances],
    dtype: DTypeLike,
) -> tuple[TipTiltControl, TiltCommandCovariances, TiltResidualCovariances]:
    """Solve the loop, then evaluate and assemble covariances at its feedback strengths."""
    control = _solve_control(
        reconstruction_covariances=reconstruction_covariances,
        sensing_gains=sensing_gains,
        controller=controller,
        dtype=dtype,
    )
    covariance = evaluate_covariances(control.scalar_feedback.strengths)
    terms, residual = _assemble_prediction_covariances(
        covariance, control, coma_responses, sensing_variances
    )
    return control, terms, residual


def _check_noise_scales(weights: NDArray, scales: NDArray) -> None:
    """Require positive noise covariance scales whose weighted mean is one."""
    tolerance = max(1e-10, 32 * np.finfo(scales.dtype).eps)
    if np.any(scales <= 0) or not np.isclose(weights @ scales, 1, rtol=tolerance):
        raise ValueError("noise mixture must preserve covariance")


def _build_gaussian_blur(
    noiseless: u.Quantity,
    command_noise: u.Quantity,
    *,
    dtype: DTypeLike,
    weights: ArrayLike = (1.0,),
    noise_scales: ArrayLike = (1.0,),
) -> LowOrderDistribution:
    """Use one Gaussian by default or apply supplied noise mixture coefficients."""
    weights = np.asarray(weights, dtype=dtype)
    scales = np.asarray(noise_scales, dtype=dtype)
    _check_noise_scales(weights, scales)
    return LowOrderDistribution(
        weights=weights,
        covariances=noiseless[:, None] + scales[None, :, None, None] * command_noise,
        dtype=dtype,
    )


def _build_numerical_blur(
    noiseless: u.Quantity,
    command_noise: u.Quantity,
    control: TipTiltControl,
    centroid_noise: Callable[[int], Iterable[NDArray]],
    *,
    frames: int,
    dtype: DTypeLike,
) -> NumericalLowOrderDistribution:
    """Propagate one angular centroid error history per NGS through the loop.

    Request the retained frames plus the initial settling interval. Use the
    actual feedback matrix and discard the initial zero-history transient.
    """
    controller = control.controller
    transition = integrator_transition(
        control.feedback, controller.gain, controller.delay
    )
    discard = 512
    while np.linalg.norm(np.linalg.matrix_power(transition, discard), 2) > 1e-10:
        discard *= 2
    driving = np.zeros((frames + discard, 2))
    for block, error in zip(
        control.reconstructor_blocks, centroid_noise(len(driving)), strict=True
    ):
        driving += error @ block.T
    displacements = -filter_input(
        driving.T[:, None], control.feedback, controller.gain, controller.delay
    )[:, 0, discard:].T
    return NumericalLowOrderDistribution(
        noiseless_covariance=noiseless,
        noise_displacements=displacements * u.mas,
        noise_covariance=command_noise,
        dtype=dtype,
    )
