"""Fit joint covariance planes with pooled tilt targets and fixed tilt variances."""

from __future__ import annotations

import hashlib
import json
import time
from pathlib import Path
from tempfile import TemporaryDirectory

import h5py
import numpy as np
from scipy.interpolate import RegularGridInterpolator
from scipy.linalg import eigh
from scipy.linalg.blas import dsyrk
from scipy.optimize import minimize

from ...fitted.covariance import CovarianceFunctions
from ...fitted.covariance_grid import (
    FilterSettings,
    normalize_feedback,
    rectangular_mapping,
)
from .config import CovarianceCalibrationSettings
from .covariance import CovarianceCalibrationResult
from .covariance_statistics import HistoryArrays, features
from .covariance_validation import joint_query_check

CHECKPOINT_INTERVAL = 100
SOLVER_CONTEXT = "solver-context.npz"
FIELD_PAIR_CHECKPOINT = "field-pair-fit.npz"


def _field_points(x, y):
    return np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1).reshape(-1, 2)


def _measure(path, field, settings):
    """Accumulate native tilt and rectangular-grid joint population covariance."""
    channels = 2 * (1 + len(settings.strengths))
    count = len(field) * (channels + 6 * len(settings.strengths))
    with h5py.File(path) as telemetry:
        positions = telemetry["positions"][:]
        x, y, mapping, _ = rectangular_mapping(positions)
        weights = RegularGridInterpolator((x, y), np.eye(len(positions))[mapping])(
            field
        )
        native = np.zeros((len(positions) * channels,) * 2, order="F")
        joint = np.zeros((count, count), order="F")
        native_mean, joint_mean = np.zeros(len(native)), np.zeros(count)
        tilt, coma = telemetry["tilt"], telemetry["coma"]
        if (
            tilt.ndim != 4
            or tilt.shape[2:] != (len(positions), 2)
            or coma.shape != (*tilt.shape[:3], 6)
            or not len(tilt)
            or tilt.shape[1] - settings.discard < 3
        ):
            raise ValueError(
                f"Expected aligned tilt and three-order coma histories in {path}"
            )
        samples = len(tilt) * (tilt.shape[1] - settings.discard)
        strength = np.asarray(settings.strengths)[None, :, None, None]
        for realization in range(len(tilt)):
            t, filtered_t, filtered_c = features(
                HistoryArrays(
                    tilt[realization].transpose(1, 2, 0),
                    coma[realization].transpose(1, 2, 0),
                    positions,
                ),
                settings,
            )
            # Work in the same feedback-normalized coordinates as the interpolators.
            atmospheric = np.concatenate((t[:, None], filtered_t * strength), axis=1)
            atmospheric = atmospheric.reshape(len(positions), channels, -1)
            opds = (filtered_c * strength).reshape(
                len(positions), 6 * len(settings.strengths), -1
            )
            native_features = np.asfortranarray(atmospheric.reshape(len(native), -1))
            grid_features = np.asfortranarray(
                np.concatenate(
                    (
                        (weights @ atmospheric.reshape(len(positions), -1)).reshape(
                            len(field) * channels, -1
                        ),
                        (weights @ opds.reshape(len(positions), -1)).reshape(
                            count - len(field) * channels, -1
                        ),
                    )
                )
            )
            native = dsyrk(
                1 / samples, native_features, beta=1, c=native, lower=1, overwrite_c=1
            )
            joint = dsyrk(
                1 / samples, grid_features, beta=1, c=joint, lower=1, overwrite_c=1
            )
            native_mean += native_features.sum(axis=1) / samples
            joint_mean += grid_features.sum(axis=1) / samples
            if (realization + 1) % 10 == 0:
                print(f"Measured {realization + 1} PH", flush=True)
    for matrix, mean in ((native, native_mean), (joint, joint_mean)):
        for row in range(len(matrix)):
            matrix[row, : row + 1] -= mean[row] * mean[: row + 1]
            matrix[:row, row] = matrix[row, :row]
    return positions, native, joint


def _tilt_prior(native, positions, axis, channels):
    """Interpolate the native equal-separation averages onto Analytical knots."""
    separation = positions[:, None] - positions[None, :]
    nodes, bins, counts = np.unique(
        separation.reshape(-1, 2), axis=0, return_inverse=True, return_counts=True
    )
    dense_axis = np.unique(nodes[:, 0])
    table = native.reshape(len(positions), channels, len(positions), channels)
    table = table.transpose(1, 3, 0, 2).reshape(channels, channels, -1)
    values = np.stack(
        [
            np.bincount(bins.reshape(-1), weights=entry) / counts
            for entry in table.reshape(channels**2, -1)
        ],
        axis=-1,
    ).reshape(len(nodes), channels, channels)
    grid = _field_points(dense_axis, dense_axis)
    # The circular footprint leaves unused outer corners of the rectangle empty.
    nearest = np.argmin(np.sum((grid[:, None] - nodes[None, :]) ** 2, axis=-1), axis=1)
    values = values[nearest].reshape(
        len(dense_axis), len(dense_axis), channels, channels
    )
    prior = RegularGridInterpolator((dense_axis, dense_axis), values)(
        _field_points(axis, axis)
    )
    prior = prior.reshape(len(axis), len(axis), channels, channels)
    return (prior + prior[::-1, ::-1].swapaxes(-1, -2)) / 2


def _solver_identity(*arrays):
    """Identify the exact fit target, projections and retained coma basis."""
    digest = hashlib.sha256(b"joint-covariance-fit-v1")
    for values in arrays:
        digest.update(str((values.shape, values.dtype.str)).encode())
        digest.update(np.ascontiguousarray(values).data)
    return digest.hexdigest()


def _save_solver_archive(path, **arrays):
    """Publish the solver archive after all of its arrays have been written."""
    with TemporaryDirectory(dir=path.parent, prefix=".solver-checkpoint-") as directory:
        temporary = Path(directory) / path.name
        np.savez(temporary, **arrays)
        temporary.replace(path)


def _load_checkpoint(path, identity, target):
    """Restore the solver state for the same covariance fit."""
    with np.load(path, allow_pickle=False) as saved:
        if saved["identity"].item() != identity:
            raise ValueError(
                "checkpoint does not match this fit target and solver configuration"
            )
        dual, accelerated = saved["dual"], saved["accelerated"]
        step = saved["step"].item()
        history = json.loads(saved["history"].item())
    for matrix in (dual, accelerated):
        if (
            matrix.shape != target.shape
            or matrix.dtype != target.dtype
            or not np.isfinite(matrix).all()
        ):
            raise ValueError("checkpoint contains an invalid solver iterate")
    if not np.isfinite(step) or step < 1 or not history or history[-1]["iteration"] < 1:
        raise ValueError("checkpoint contains invalid iteration state")
    return dual, accelerated, step, history


def _fit_field_pairs(target, tilt_size, solver):
    """Project a normalized target onto PSD matrices with fixed tilt variances."""
    fixed = np.arange(tilt_size)
    variances = target[fixed, fixed]
    target_half_norm = 0.5 * np.sum(target**2)

    def evaluate(multipliers):
        shifted = target.copy()
        shifted[fixed, fixed] += multipliers
        values, vectors = eigh(shifted, driver="evd", check_finite=False)
        positive = values > 0
        values, vectors = values[positive], vectors[:, positive]
        loss = 0.5 * (values @ values) - multipliers @ variances
        gradient = (vectors[fixed] ** 2) @ values - variances
        return loss, gradient, values, vectors

    def objective(multipliers):
        loss, gradient, _, _ = evaluate(multipliers)
        return loss - target_half_norm, gradient

    result = minimize(
        objective,
        np.zeros(tilt_size),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": solver.maximum_iterations, "ftol": 1e-12, "gtol": 1e-7},
    )
    loss, _, values, vectors = evaluate(result.x)
    fitted = (vectors * values) @ vectors.T
    # Scale both arguments to restore the fixed variances while preserving PSD.
    scale = np.sqrt(variances / fitted[fixed, fixed])
    fitted[fixed, :] *= scale[:, None]
    fitted[:, fixed] *= scale
    np.testing.assert_allclose(fitted[fixed, fixed], variances, rtol=1e-13, atol=0)
    primal = 0.5 * np.sum((fitted - target) ** 2)
    dual = target_half_norm - loss
    tolerance = np.finfo(target.dtype).eps * max(target_half_norm, 1)
    gap = 0.0 if abs(primal - dual) <= tolerance else (primal - dual) / max(primal, tolerance)
    if not -1e-8 <= gap <= solver.relative_gap:
        raise RuntimeError(f"Uncertified covariance fit: gap {gap:.4g}, {result.message}")
    return fitted, {
        "iteration": result.nit,
        "relative_gap": gap,
        "primal_objective": primal,
        "dual_bound": dual,
    }


def _expand_fit(fitted, basis, tilt_rms, coma_rms):
    """Restore the original field channels and each channel's physical scale."""
    tilt_size = len(tilt_rms)
    sample = np.empty((tilt_size + len(coma_rms),) * 2, dtype=fitted.dtype)
    sample[:tilt_size, :tilt_size] = fitted[:tilt_size, :tilt_size] * tilt_rms[:, None] * tilt_rms
    sample[:tilt_size, tilt_size:] = (
        (fitted[:tilt_size, tilt_size:] @ basis.T) * tilt_rms[:, None] * coma_rms
    )
    sample[tilt_size:, :tilt_size] = sample[:tilt_size, tilt_size:].T
    sample[tilt_size:, tilt_size:] = (
        (basis @ fitted[tilt_size:, tilt_size:] @ basis.T)
        * coma_rms[:, None]
        * coma_rms
    )
    return sample


def _joint_fit(
    joint,
    prior,
    field,
    field_x,
    field_y,
    separation,
    channels,
    output,
    *,
    resume,
    input_identity,
    solver,
    field_pairs=False,
):
    """Fit a joint PSD on the rectangular field grid with stationary tilt blocks.

    Scale tilt by its zero-separation RMS and coma by its local RMS. The
    common tilt scale makes the projection onto equal separation an
    ordinary group average in the standardized matrix.
    """
    offsets = field[:, None] - field[None, :]
    _, bins, counts = np.unique(
        offsets.reshape(-1, 2), axis=0, return_inverse=True, return_counts=True
    )
    bins = bins.reshape(-1)
    sep_x = np.searchsorted(separation, offsets[..., 0])
    sep_y = np.searchsorted(separation, offsets[..., 1])
    np.testing.assert_array_equal(separation[sep_x], offsets[..., 0])
    np.testing.assert_array_equal(separation[sep_y], offsets[..., 1])
    n = len(field)
    tilt_size = n * channels
    tilt_diagonal = np.arange(tilt_size)
    if resume is not None:
        with np.load(resume.parent / SOLVER_CONTEXT, allow_pickle=False) as saved:
            if saved["input_identity"].item() != input_identity or not bool(
                saved["fix_zero_variance"].item()
            ):
                raise ValueError(
                    "checkpoint inputs or fixed-variance setting do not match this fit"
                )
            context = dict(saved)
        target = context["target"]
        basis = context["basis"]
        tilt_rms = context["tilt_rms"]
        coma_rms = context["coma_rms"]
        prior = context["prior"]
        omitted_loss = context["omitted_loss"].item()
        identity = context["identity"].item()
    pooled_tilt = (
        prior[sep_x, sep_y].transpose(0, 2, 1, 3).reshape(tilt_size, tilt_size)
    )
    if resume is None:
        tilt_rms = np.tile(
            np.sqrt(np.diag(prior[len(separation) // 2, len(separation) // 2])), n
        )
        coma_rms = np.sqrt(np.diag(joint)[tilt_size:])
        cross = joint[:tilt_size, tilt_size:] / tilt_rms[:, None] / coma_rms
        coma = joint[tilt_size:, tilt_size:] / coma_rms[:, None] / coma_rms
        if not np.isfinite(coma).all() or not np.isfinite(cross).all():
            raise ValueError(
                "Joint covariance requires finite, positive channel variances"
            )
        values, basis = eigh(coma, driver="evd", check_finite=False)
        keep = values > solver.coma_rank_cutoff * values[-1]
        basis = basis[:, keep]
        cross_reduced = cross @ basis
        omitted_loss = 0.5 * np.sum(values[~keep] ** 2) + np.sum(
            (cross - cross_reduced @ basis.T) ** 2
        )
        target = np.block(
            [
                [
                    pooled_tilt / tilt_rms[:, None] / tilt_rms,
                    cross_reduced,
                ],
                [cross_reduced.T, np.diag(values[keep])],
            ]
        )
        identity = _solver_identity(
            target,
            basis,
            tilt_rms,
            coma_rms,
            prior,
            field,
            separation,
            np.array([True, True]),
        )
        context = {
            "input_identity": input_identity,
            "identity": identity,
            "fix_zero_variance": True,
            "target": target,
            "basis": basis,
            "tilt_rms": tilt_rms,
            "coma_rms": coma_rms,
            "prior": prior,
            "omitted_loss": omitted_loss,
        }
    if resume is None:
        _save_solver_archive(output / SOLVER_CONTEXT, **context)
    target_variances = target[tilt_diagonal, tilt_diagonal]
    print(
        f"Joint fit dimension {len(target)} ({basis.shape[1]} retained coma modes)",
        flush=True,
    )

    if field_pairs:
        fitted, certificate = _fit_field_pairs(target, tilt_size, solver)
        variances = fitted[tilt_diagonal, tilt_diagonal]
        certificate["max_relative_zero_variance_error"] = float(
            np.max(abs(variances / target_variances - 1))
        )
        certificate["primal_objective"] += omitted_loss
        certificate["dual_bound"] += omitted_loss
        print(
            f"Fit certified after {certificate['iteration']} iterations "
            f"(relative gap {certificate['relative_gap']:.3g}).",
            flush=True,
        )
        return _expand_fit(fitted, basis, tilt_rms, coma_rms), None, [certificate]

    def project(matrix):
        blocks = matrix[:tilt_size, :tilt_size].reshape(n, channels, n, channels)
        blocks = blocks.transpose(1, 3, 0, 2).reshape(channels**2, -1)
        pooled = np.stack([np.bincount(bins, weights=row) / counts for row in blocks])
        result = matrix.copy()
        result[:tilt_size, :tilt_size] = (
            pooled[:, bins]
            .reshape(channels, channels, n, n)
            .transpose(2, 0, 3, 1)
            .reshape(tilt_size, tilt_size)
        )
        result[tilt_diagonal, tilt_diagonal] = 0
        return (result + result.T) / 2

    dual = np.zeros_like(target)
    accelerated = dual
    step = 1.0
    history = []
    if resume is not None:
        dual, accelerated, step, history = _load_checkpoint(resume, identity, target)
        if history[-1]["iteration"] > solver.maximum_iterations:
            raise ValueError("iteration limit is below the saved checkpoint")
        print(f"Resuming from iteration {history[-1]['iteration']}", flush=True)
    previous = (
        history[-1]
        if history
        else {"iteration": 0, "seconds": 0.0, "relative_gap": np.inf}
    )
    start = time.monotonic() - previous["seconds"]

    def certify(iterate):
        update = project(iterate)
        fitted = target + update
        minimum = float(
            eigh(fitted, eigvals_only=True, subset_by_index=[0, 0], check_finite=False)[
                0
            ]
        )
        # A common variance increment preserves tilt stationarity at the knots.
        floor = max(0.0, -minimum) + 1e-10
        fitted.flat[:: len(fitted) + 1] += floor
        # Restore the fixed diagonal by scaling both covariance arguments.
        # The same channel scale at every field knot preserves stationarity.
        scale = np.sqrt(target_variances / (target_variances + floor))
        fitted[:tilt_size, :] *= scale[:, None]
        fitted[:, :tilt_size] *= scale
        fitted[tilt_diagonal, tilt_diagonal] = target_variances
        objective = 0.5 * np.sum((fitted - target) ** 2)
        lower_bound = -np.sum(target * iterate) - 0.5 * np.sum(update**2)
        gap = (objective - lower_bound) / objective
        assert gap >= -1e-8
        return fitted, {
            "relative_gap": gap,
            "variance_increment": floor,
            "primal_objective": objective + omitted_loss,
            "dual_bound": lower_bound + omitted_loss,
        }

    fitted = None
    if previous["relative_gap"] > solver.relative_gap:
        for iteration in range(previous["iteration"] + 1, solver.maximum_iterations + 1):
            trial = accelerated - (target + project(accelerated))
            strengths, modes = eigh(trial, driver="evd", check_finite=False)
            first_positive = np.searchsorted(strengths, 0, side="right")
            strengths = strengths[first_positive:]
            modes = modes[:, first_positive:]
            next_dual = (modes * strengths) @ modes.T
            next_step = (1 + np.sqrt(1 + 4 * step**2)) / 2
            accelerated = next_dual + (step - 1) / next_step * (next_dual - dual)
            dual, step = next_dual, next_step
            if iteration != 1 and iteration != solver.maximum_iterations and iteration % 5:
                continue
            fitted, certificate = certify(dual)
            gap, floor = certificate["relative_gap"], certificate["variance_increment"]
            history.append(
                dict(
                    iteration=iteration, seconds=time.monotonic() - start, **certificate
                )
            )
            converged = gap <= solver.relative_gap
            if (
                iteration % CHECKPOINT_INTERVAL == 0
                or converged
                or iteration == solver.maximum_iterations
            ):
                path = output / f"solver-checkpoint-{iteration:04d}.npz"
                _save_solver_archive(
                    path,
                    identity=identity,
                    dual=dual,
                    accelerated=accelerated,
                    step=step,
                    history=json.dumps(history),
                )
            (output / "joint-fit.json").write_text(json.dumps(history, indent=2) + "\n")
            print(
                f"Iteration {iteration}: gap {gap:.3g}, variance increment {floor:.3g}",
                flush=True,
            )
            if converged:
                break
    if fitted is None:
        fitted, _ = certify(dual)
        (output / "joint-fit.json").write_text(json.dumps(history, indent=2) + "\n")

    tilt_covariance = fitted[:tilt_size, :tilt_size] * tilt_rms[:, None] * tilt_rms
    correction = tilt_covariance - pooled_tilt
    blocks = correction.reshape(n, channels, n, channels).transpose(0, 2, 1, 3)
    spacing_x, spacing_y = np.diff(field_x)[0], np.diff(field_y)[0]
    dx = np.arange(
        field_x[0] - field_x[-1], field_x[-1] - field_x[0] + spacing_x, spacing_x
    )
    dy = np.arange(
        field_y[0] - field_y[-1], field_y[-1] - field_y[0] + spacing_y, spacing_y
    )
    # Every spacing on this lattice occurs between two field knots.
    _, first = np.unique(offsets.reshape(-1, 2), axis=0, return_index=True)
    lattice = blocks.reshape(-1, channels, channels)[first].reshape(
        len(dx), len(dy), channels, channels
    )
    # Carry the fitted correction to the extra separation knots near zero.
    interpolated = RegularGridInterpolator((dx, dy), lattice)(
        _field_points(separation, separation)
    )
    stationary = prior + interpolated.reshape(prior.shape)
    np.testing.assert_allclose(
        stationary[sep_x, sep_y],
        tilt_covariance.reshape(n, channels, n, channels).transpose(0, 2, 1, 3),
        rtol=1e-10,
        atol=1e-9,
    )
    sample = _expand_fit(fitted, basis, tilt_rms, coma_rms)
    return sample, (stationary + stationary[::-1, ::-1].swapaxes(-1, -2)) / 2, history


def _tables(joint, stationary, n, feedback, separation):
    """Return physical-unit tables in the shared constructor's axis order."""
    b = len(feedback)
    channels = 2 * (b + 1)
    size = n * channels
    cross = joint[:size, size:].reshape(n, b + 1, 2, n, b, 6)
    coma = joint[size:, size:].reshape(n, b, 6, n, b, 6)
    if stationary is None:
        tilt = joint[:size, :size].reshape(n, b + 1, 2, n, b + 1, 2)
    else:
        tilt = stationary.reshape(len(separation), len(separation), b + 1, 2, b + 1, 2)
        tilt = tilt.transpose(0, 2, 3, 1, 4, 5)
    tables = {
        "C_t_t": tilt[:, 0, :, :, 0, :].transpose(0, 2, 1, 3).copy(),
        "C_t_Tt": tilt[:, 0, :, :, 1:, :].transpose(0, 2, 3, 1, 4).copy(),
        "C_Tt_Tt": tilt[:, 1:, :, :, 1:, :].transpose(0, 3, 1, 4, 2, 5).copy(),
        "C_t_Tc": cross[:, 0, :, :, :, :].transpose(0, 2, 3, 1, 4).copy(),
        "C_Tt_Tc": cross[:, 1:, :, :, :, :].transpose(0, 3, 1, 4, 2, 5).copy(),
        "C_Tc_Tc": coma.transpose(0, 3, 1, 4, 2, 5).copy(),
    }
    for name, table in tables.items():
        normalize_feedback(name, table, 1 / feedback)
    return tables


def fit_covariance_planes(
    planes, controller, *, atmosphere, field, separation, feedback, discard, checkpoints,
    solver: CovarianceCalibrationSettings | None = None,
    field_pairs: bool = False,
):
    """Fit the retained HDF5 planes and assemble the packed covariance model."""
    axis = np.asarray(field, dtype=np.float64)
    separation = np.asarray(separation, dtype=np.float64)
    feedback = np.asarray(feedback, dtype=np.float64)
    if axis.ndim != 1 or len(axis) < 2 or not np.isfinite(axis).all():
        raise ValueError("Use a uniformly increasing covariance field axis")
    spacings = np.diff(axis)
    if spacings[0] <= 0 or not np.all(spacings == spacings[0]):
        raise ValueError("Use a uniformly increasing covariance field axis")
    if (
        separation.ndim != 1
        or not np.isfinite(separation).all()
        or not np.all(np.diff(separation) > 0)
        or not np.array_equal(separation, -separation[::-1])
        or not np.isin(np.unique(axis[:, None] - axis), separation).all()
    ):
        raise ValueError("Use a symmetric separation axis containing all field offsets")
    zero = np.flatnonzero(separation == 0).item()
    if feedback.ndim != 1:
        raise ValueError("Feedback must be a one-dimensional axis")
    settings = FilterSettings(
        tuple(feedback), controller.gain, controller.delay, discard
    )
    defaults = CovarianceCalibrationSettings()
    solver = defaults if solver is None else solver
    solver_controls = {
        name: getattr(solver, name)
        for name in ("maximum_iterations", "relative_gap", "coma_rank_cutoff")
    }
    # Checkpoints created before the INI controls used these exact solver values.
    original_controls = {"maximum_iterations": 500, "relative_gap": 0.10, "coma_rank_cutoff": 1e-8}
    overrides = solver_controls if solver_controls != original_controls else {}
    if field_pairs:
        overrides = {**overrides, "fit": "field-pairs"}
    input_settings = json.dumps(settings.record() | overrides, sort_keys=True)
    field_points_xy = _field_points(axis, axis)
    channels = 2 * (1 + len(feedback))
    diagnostics = {}
    model_positions = field_points_xy
    if field_pairs:
        field_indices = {tuple(point): index for index, point in enumerate(field_points_xy)}
        for path in planes.values():
            with h5py.File(path) as telemetry:
                positions = telemetry["positions"][:]
            if not all(tuple(point) in field_indices for point in positions):
                raise ValueError("Measured covariance positions must lie on the configured field grid.")
            if model_positions is field_points_xy:
                model_positions = positions
            elif not np.array_equal(model_positions, positions):
                raise ValueError("Covariance telemetry must share the same ordered field positions.")
        measured = np.array([field_indices[tuple(point)] for point in model_positions])
        tilt_channels = measured[:, None] * channels + np.arange(channels)
        coma_channels = measured[:, None] * (6 * len(feedback)) + np.arange(6 * len(feedback))
        selected = np.concatenate(
            (tilt_channels.ravel(), len(field_points_xy) * channels + coma_channels.ravel())
        )

    def fit_samples():
        for angle, path in sorted(planes.items()):
            directory = Path(checkpoints) / f"za{angle:g}"
            directory.mkdir(parents=True, exist_ok=True)
            resume = max(
                directory.glob("solver-checkpoint-*.npz"),
                key=lambda path: int(path.stem.removeprefix("solver-checkpoint-")),
                default=None,
            )
            with path.open("rb") as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            identity = _solver_identity(
                field_points_xy,
                separation,
                feedback,
                np.array([digest, input_settings]),
            )
            print(f"Fitting covariance at ZA{angle:g}", flush=True)
            if field_pairs:
                checkpoint = directory / FIELD_PAIR_CHECKPOINT
                if checkpoint.is_file():
                    with np.load(checkpoint, allow_pickle=False) as saved:
                        if saved["input_identity"].item() != identity:
                            raise ValueError("Field-pair checkpoint inputs do not match this fit")
                        fitted = saved["covariance"]
                        diagnostics[f"za{angle:g}"] = json.loads(saved["diagnostics"].item())
                    yield _tables(fitted, None, len(model_positions), feedback, separation)
                    continue
            if resume is None:
                positions, native, joint = _measure(path, field_points_xy, settings)
                prior = _tilt_prior(native, positions, separation, channels)
                del native
            else:
                joint, prior = None, None
            fitted, stationary, history = _joint_fit(
                joint,
                prior,
                field_points_xy,
                axis,
                axis,
                separation,
                channels,
                directory,
                resume=resume,
                input_identity=identity,
                solver=solver,
                field_pairs=field_pairs,
            )
            del joint
            if field_pairs:
                fitted = fitted[np.ix_(selected, selected)]
                diagnostics[f"za{angle:g}"] = history[-1]
                _save_solver_archive(
                    checkpoint, input_identity=identity, covariance=fitted,
                    diagnostics=json.dumps(history[-1]),
                )
                yield _tables(fitted, None, len(model_positions), feedback, separation)
                continue
            if prior is None:
                with np.load(directory / SOLVER_CONTEXT, allow_pickle=False) as saved:
                    prior = saved["prior"]
            expected = np.diag(prior[zero, zero])
            actual = np.diag(stationary[zero, zero])
            np.testing.assert_allclose(actual, expected, rtol=1e-13, atol=0)
            diagnostics[f"za{angle:g}"] = {
                **history[-1],
                "max_relative_zero_variance_error": float(
                    np.max(abs(actual / expected - 1))
                ),
            }
            yield _tables(
                fitted, stationary, len(field_points_xy), feedback, separation
            )

    model = CovarianceFunctions.from_samples(
        zenith=np.array(sorted(planes), dtype=np.float64),
        positions=model_positions,
        feedback=feedback,
        planes=fit_samples(),
        controller=controller,
        discard=discard,
        atmosphere=atmosphere,
        separation=None if field_pairs else (separation, separation),
        field_interpolation="thin-plate" if field_pairs else "linear",
    )
    return CovarianceCalibrationResult(
        model=model,
        diagnostics={
            "solver": solver_controls,
            "joint_fit": diagnostics,
            "joint_query": joint_query_check(model._interpolator),
        },
    )
