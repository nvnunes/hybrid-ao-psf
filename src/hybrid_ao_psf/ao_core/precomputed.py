"""Precomputed low-order inputs evaluated from fitted products."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from functools import cached_property
from types import MappingProxyType

import numpy as np
from ao_core.models.config import AtmosphereConfig
from ao_core.models.lo import (
    FilteredLoCovariances,
    LoBlurModel,
    LoInputs,
    NgsHoMetrics,
)
from astropy import units as u
from numpy.typing import DTypeLike, NDArray

from .. import _revisions
from .._lo_model import (
    _ControlSolution,
    _LowOrderCovariances,
)
from .._units import _angle, _quantity
from .._validation import validate_psf_dtype
from ..config import HybridConfiguration
from ..contracts import (
    LowOrderModel,
    PsfMetricProvider,
    _freeze_input_files,
)
from ..e2e_calibrated.prediction import (
    E2ELowOrderDiagnostics,
    E2ELowOrderPrediction,
    _NgsDiagnostics,
)
from ..fitted._atmosphere import _check_atmosphere
from ..fitted.coma import (
    ComaResponseModel,
    FieldComaResponse,
    GriddedComaResponse,
    load_coma_calibration,
)
from ..fitted.covariance import (
    CovarianceFunctions,
    load_covariance_calibration,
)
from ..fitted.files import CalibrationFile, _digest
from ..fitted.fourier import FittedFourierTables
from ..fitted.reconstructor import (
    ReconstructorNoiseModel,
    load_reconstructor_calibration,
)
from ..fitted.sensing import SensingModel, load_sensing_calibration
from ..interpolation import BasePsfMetricInterpolator, load_psf_metric_interpolator


@dataclass(frozen=True, kw_only=True, eq=False)
class PrecomputedInputs:
    """Evaluate fitted covariance, sensing, coma and reconstructor inputs."""

    kind = LowOrderModel.PRECOMPUTED
    prediction_type = E2ELowOrderPrediction
    accepts_photon_counts = False
    fixed_ngs_magnitude_zeropoint = None
    ngs_collecting_area = None

    dtype: DTypeLike = np.float32
    covariance: CovarianceFunctions
    coma: ComaResponseModel | GriddedComaResponse | FieldComaResponse
    sensing: SensingModel
    reconstructor: ReconstructorNoiseModel
    ngs_metrics: PsfMetricProvider
    noise_model: str | None = None
    fourier_tables: FittedFourierTables | None = None
    _input_files: Mapping[str, str] = field(default_factory=dict, repr=False)
    _product_fingerprints: Mapping[str, str] = field(default_factory=dict, repr=False)

    @classmethod
    def from_configuration(
        cls,
        configuration: HybridConfiguration,
        *,
        dtype: DTypeLike,
        eager: bool = False,
        ngs_metrics_loader=None,
    ) -> PrecomputedInputs:
        """Open the fitted products and optionally preload their Fourier coefficients."""
        if configuration.calibrated_inputs is None:
            raise ValueError("Precomputed prediction requires fitted model inputs.")
        return _load_fitted_products(
            configuration.calibrated_inputs,
            dtype,
            configuration.atmosphere,
            configuration.noise_model,
            eager=eager,
            ngs_metrics_loader=ngs_metrics_loader,
        )

    def __post_init__(self):
        dtype = validate_psf_dtype(self.dtype)
        object.__setattr__(self, "dtype", dtype)
        if self.noise_model not in (None, "gaussian", "fourier"):
            raise ValueError("Precomputed NoiseModel must be gaussian or fourier.")
        if self.noise_model is None:
            default = "fourier" if self.fourier_tables is not None else "gaussian"
            object.__setattr__(self, "noise_model", default)
        if self.noise_model == "fourier" and self.fourier_tables is None:
            raise ValueError("Precomputed Fourier blur requires fitted Fourier tables.")
        if not isinstance(self.ngs_metrics, PsfMetricProvider):
            raise TypeError("ngs_metrics must implement PsfMetricProvider.")
        if isinstance(self.ngs_metrics, BasePsfMetricInterpolator):
            object.__setattr__(self, "ngs_metrics", self.ngs_metrics._with_dtype(dtype))
        for name, cls in (
            ("covariance", CovarianceFunctions),
            ("coma", (ComaResponseModel, GriddedComaResponse, FieldComaResponse)),
            ("sensing", SensingModel),
            ("reconstructor", ReconstructorNoiseModel),
        ):
            value = getattr(self, name)
            if not isinstance(value, cls):
                raise TypeError(f"invalid fitted {name} product")
            if isinstance(value, CovarianceFunctions) and value.dtype == dtype:
                continue
            object.__setattr__(self, name, value.prepare(dtype=dtype))
        covariance_controller = self.covariance.controller
        sensing_controller = self.sensing.controller
        if self.covariance.coma_components != 2 * self.coma.num_orders:
            raise ValueError("covariance and WFS response coma orders differ")
        if (
            covariance_controller.delay != sensing_controller.delay
            or covariance_controller.gain != sensing_controller.gain
            or covariance_controller.frame_rate != sensing_controller.frame_rate
        ):
            raise ValueError("covariance and sensing controller settings differ")
        coma_photometry = self.coma.photometry
        sensing_photometry = self.sensing.response.photometry
        if (
            coma_photometry.photons_per_frame_zeropoint
            != sensing_photometry.photons_per_frame_zeropoint
        ):
            raise ValueError("coma and sensing photometry zeropoints differ")
        object.__setattr__(self, "_input_files", _freeze_input_files(self._input_files))
        object.__setattr__(
            self, "_product_fingerprints", MappingProxyType(dict(self._product_fingerprints)),
        )

    def _with_ngs_metrics(self, provider: PsfMetricProvider) -> PrecomputedInputs:
        """Retain the configured provider for a matching fit or replace it."""
        matches_fit = getattr(self.ngs_metrics, "_matches_fit", None)
        if matches_fit is not None and matches_fit(provider):
            return self
        input_files = dict(self._input_files)
        fingerprints = dict(self._product_fingerprints)
        input_files.pop("ngs_metrics", None)
        fingerprints.pop("ngs_metrics", None)
        return replace(
            self, ngs_metrics=provider, _input_files=input_files,
            _product_fingerprints=fingerprints,
        )

    @property
    def nominal_atmosphere(self) -> AtmosphereConfig | None:
        """Return the zenith atmosphere recorded with the covariance calibration."""
        return self.covariance.atmosphere

    def prepare(self, *, dtype: DTypeLike) -> PrecomputedInputs:
        """Return immutable runtime state at dtype without altering saved products.

        Args:
            dtype: Numerical precision, either float32 or float64.

        Returns:
            A separate prepared model with the same model files at the requested precision.

        Raises:
            ValueError: If the precision is unsupported or conversion invalidates the calibrated range.
        """
        dtype = validate_psf_dtype(dtype)
        return self if dtype == self.dtype else replace(self, dtype=dtype)

    @property
    def calculation_dtype(self) -> DTypeLike:
        """Use the fitted providers' evaluation precision for the loop solve."""
        return self.dtype

    @cached_property
    def _fourier_centroid_error_fingerprint(self):
        if self.noise_model != "fourier" or "ngs_metrics" not in self._product_fingerprints:
            return None
        try:
            digest = _digest(self.fourier_tables.path)
        except FileNotFoundError:
            # An eagerly loaded model can still evaluate after its file is removed.
            return None
        return f"{_revisions.PRECOMPUTED_LO_LOOKUP_REVISION}:{digest}"

    def bind(self, zenith_angle, *, debug=False):
        """Bind one observation to the fitted lookups used by AO Core."""
        return _FittedLoLookup(self, _angle(zenith_angle, dtype=self.dtype), debug)


class _FittedLoLookup:
    """Evaluate the loaded products at a single observation zenith angle."""

    def __init__(self, products, zenith, debug):
        self.products = products
        self.zenith = zenith
        self.debug = debug
        self.noise_model = products.noise_model
        fingerprints = products._product_fingerprints
        self.ngs_ho_metrics_fingerprint = fingerprints.get("ngs_metrics")
        self.covariance_fingerprint = fingerprints.get("covariance")
        self.coma_response_fingerprint = fingerprints.get("coma")
        self.sensing_fingerprint = fingerprints.get("sensing")
        self.reconstructor_noise_fingerprint = fingerprints.get("reconstructor")

    @property
    def cache_identity(self):
        return self.products._fourier_centroid_error_fingerprint

    @property
    def calculation_dtype(self):
        return self.products.calculation_dtype

    def lookup_lo_inputs(self, *, family, ngs_positions, ngs_magnitudes):
        products = self.products
        positions = _quantity(
            ngs_positions, u.arcsec, "ngs_positions", 2, dtype=products.dtype
        )
        magnitudes = _quantity(
            ngs_magnitudes, u.mag, "ngs_magnitude", 1, dtype=products.dtype
        )
        sensing = products.sensing.predict(
            positions=positions,
            magnitudes=magnitudes,
            zenith_angle=self.zenith,
            family=family,
        )
        if isinstance(products.coma, FieldComaResponse):
            coma = products.coma.predict(magnitude=magnitudes, positions=positions)
        else:
            coma = products.coma.predict(
                magnitude=magnitudes, zenith_angle=self.zenith, positions=positions,
            )
        photons = products.coma.photometry.magnitude_to_photons_per_frame(magnitudes)
        if np.any(photons.value <= 0):
            raise ValueError("positive photon counts required")
        if self.debug:
            self.sensing = sensing
            self.coma = coma
            self.photons = photons
            self.positions = positions
            self.metrics = None
            self.noise_prior = None
        return LoInputs(
            controller=products.covariance.controller,
            sensing_gains=sensing.gain,
            sensing_variances=sensing.variance,
            coma_responses=coma.value.reshape(len(positions), -1),
            photons_per_frame=photons,
        )

    def lookup_ngs_ho_metrics(self, *, ngs_positions):
        positions = ngs_positions.astype(self.products.dtype).to(u.arcsec)
        metrics = self.products.ngs_metrics.evaluate(
            zenith_angle=self.zenith,
            x=positions[:, 0],
            y=positions[:, 1],
        )
        if metrics.dtype != self.products.dtype:
            metrics = replace(metrics, dtype=self.products.dtype)
        if self.debug:
            self.metrics = metrics
        return NgsHoMetrics(ee=metrics.ee, fwhm=metrics.fwhm)

    def lookup_reconstructor_noise(self, *, photons_per_frame, ee, fwhm):
        noise_prior = self.products.reconstructor.build_measurement_noise_covariance(
            photons_per_frame=photons_per_frame,
            ee=ee,
            fwhm=fwhm,
        )
        LoBlurModel.validate_covariance(
            noise_prior.value, "reconstructor_noise_covariance"
        )
        if self.debug:
            self.noise_prior = noise_prior
        return noise_prior

    def lookup_normalized_centroid_error(
        self, *, family, ngs_positions, ngs_magnitudes
    ):
        dtype = self.products.dtype
        return self.products.fourier_tables.lookup(
            ngs_positions.astype(dtype),
            ngs_magnitudes.astype(dtype),
            self.zenith,
            family=family,
        )

    def lookup_unfiltered_lo_covariances(self, *, left_positions, right_positions):
        left_x, left_y = left_positions.astype(self.products.dtype).T
        right_x, right_y = right_positions.astype(self.products.dtype).T
        return self.products.covariance.C_t_t(
            left_x,
            left_y,
            right_x,
            right_y,
            zenith_angle=self.zenith,
        )

    def lookup_filtered_lo_covariances(
        self,
        *,
        feedback_strengths,
        ngs_positions,
        science_positions,
    ):
        dtype = self.products.dtype
        return _evaluate_filtered_covariances(
            self.products.covariance,
            ngs_positions.astype(dtype),
            science_positions.astype(dtype),
            self.zenith,
            feedback_strengths,
        )

    def diagnostics(self, blur):
        if not self.debug:
            return None
        if self.metrics is None:
            self.lookup_ngs_ho_metrics(ngs_positions=self.positions)
        if self.noise_prior is None:
            self.lookup_reconstructor_noise(
                photons_per_frame=self.photons,
                ee=self.metrics.ee,
                fwhm=self.metrics.fwhm,
            )
        control, residual = blur.control, blur.residual_covariance
        return E2ELowOrderDiagnostics(
            ngs=_NgsDiagnostics(
                photons_per_frame=self.photons,
                metrics=self.metrics,
                coma_response_coefficients=self.coma,
                sensing=self.sensing,
                reconstructor_noise_covariance=self.noise_prior,
            ),
            control=_ControlSolution(
                reconstructor=control.reconstructor.value,
                feedback=control.feedback,
                scalar_feedback=control.scalar_feedback,
            ),
            covariances=_LowOrderCovariances(
                terms=blur.terms,
                atmospheric_residual=residual.atmospheric_residual,
                ho_correction=residual.ho_contribution,
                noiseless=residual.noiseless,
                noise_command=residual.command_noise,
            ),
            noise_covariance_scales=(
                np.ones(1, dtype=self.products.dtype)
                if self.noise_model == "gaussian"
                else None
            ),
        )


def _evaluate_filtered_covariances(
    covariance: CovarianceFunctions,
    ngs_positions: u.Quantity,
    science_positions: u.Quantity,
    zenith_angle: u.Quantity,
    strengths: NDArray,
) -> FilteredLoCovariances:
    """Evaluate the five fitted blocks in star, feedback strength, then axis order."""
    ngs_x, ngs_y = np.repeat(ngs_positions, len(strengths), axis=0).T
    feedback = np.tile(strengths, len(ngs_positions))
    science_x, science_y = science_positions.T
    ngs_pairs = (
        ngs_x[:, None],
        ngs_y[:, None],
        ngs_x[None, :],
        ngs_y[None, :],
        feedback[:, None],
        feedback[None, :],
    )
    science_ngs_pairs = (
        science_x[:, None],
        science_y[:, None],
        ngs_x[None, :],
        ngs_y[None, :],
        feedback[None, :],
    )

    def flatten(block: u.Quantity) -> NDArray:
        # Keep each direction and its physical axes together on both sides.
        left, right, left_axes, right_axes = block.shape
        return block.value.transpose(0, 2, 1, 3).reshape(
            left * left_axes, right * right_axes
        )

    return FilteredLoCovariances(
        filtered_tilt=flatten(
            covariance.C_Tt_Tt(*ngs_pairs, zenith_angle=zenith_angle)
        ),
        science_filtered_tilt=flatten(
            covariance.C_t_Tt(*science_ngs_pairs, zenith_angle=zenith_angle)
        ),
        filtered_coma=flatten(
            covariance.C_Tc_Tc(*ngs_pairs, zenith_angle=zenith_angle)
        ),
        filtered_tilt_coma=flatten(
            covariance.C_Tt_Tc(*ngs_pairs, zenith_angle=zenith_angle)
        ),
        science_filtered_coma=flatten(
            covariance.C_t_Tc(*science_ngs_pairs, zenith_angle=zenith_angle)
        ),
    )


def _load_fitted_products(
    config, dtype, atmosphere, noise_model, *, eager: bool, ngs_metrics_loader=None,
) -> PrecomputedInputs:
    """Construct the provider from resolved paths and verify its fitted files."""
    ngs_metrics_path = config.ngs_metrics
    if ngs_metrics_path is None:
        raise ValueError("Precomputed prediction requires NGSMetricsPath.")
    paths = {
        name: getattr(config, name + "_model")
        for name in ("covariance", "coma", "sensing", "reconstructor")
    }
    ngs_metrics_file = CalibrationFile(ngs_metrics_path, _digest(ngs_metrics_path))
    fingerprinted_files = {}
    if noise_model == "fourier":
        fingerprinted_files = {
            name: CalibrationFile(path, _digest(path)) for name, path in paths.items()
        }
        fingerprinted_files["ngs_metrics"] = ngs_metrics_file

    fourier_tables = (
        FittedFourierTables.load(config.fourier_tables, eager=eager)
        if noise_model == "fourier"
        else None
    )
    covariance = load_covariance_calibration(paths["covariance"])
    calibrated_atmosphere = covariance.atmosphere
    if atmosphere is not None and calibrated_atmosphere is not None:
        _check_atmosphere(atmosphere, calibrated_atmosphere)
    metrics = (
        load_psf_metric_interpolator(ngs_metrics_path) if ngs_metrics_loader is None
        else ngs_metrics_loader(ngs_metrics_path, dtype=dtype)
    )
    inputs = PrecomputedInputs(
        covariance=covariance,
        coma=load_coma_calibration(paths["coma"]),
        sensing=load_sensing_calibration(paths["sensing"]),
        reconstructor=load_reconstructor_calibration(paths["reconstructor"]),
        ngs_metrics=metrics,
        dtype=dtype,
        noise_model=noise_model,
        fourier_tables=fourier_tables,
        _product_fingerprints={
            name: artifact.sha256 for name, artifact in fingerprinted_files.items()
        },
        _input_files={
            **{f"{name}_model": str(path) for name, path in paths.items()},
            "ngs_metrics": str(ngs_metrics_path),
            **(
                {"fourier_tables": str(fourier_tables.path)}
                if fourier_tables is not None
                else {}
            ),
        },
    )
    for artifact in fingerprinted_files.values() if fingerprinted_files else (ngs_metrics_file,):
        artifact.verify()
    return inputs
