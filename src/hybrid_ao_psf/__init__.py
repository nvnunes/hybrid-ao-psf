"""Build providers, predict low-order motion and form science PSFs.

Use run_configuration for a single INI or simulate with reusable providers.
Build PSF image and metric providers from samples before prediction.
AOCorePsfModel uses analytical or precomputed low-order inputs.
"""

from ._base_model import BaseModel
from ._diagnostic_io import diagnostic_fields, diagnostic_values
from ._version import __version__
from .analytical.prediction import (
    AnalyticalDiagnostics,
    AnalyticalPrediction,
)
from .ao_core.analytical_fitting import (
    fit_analytical_inputs,
    sample_analytical_inputs,
)
from .ao_core.analytical_fourier import sample_analytical_fourier
from .ao_core.model import AOCorePsfModel
from .config import HybridConfiguration, load_configuration, load_model_configuration
from .contracts import (
    DEFAULT_LO_MODEL,
    CovarianceDiagnostics,
    DiagnosticsLevel,
    HoModel,
    HybridCtotContext,
    HybridCtotCorrection,
    HybridDiagnostics,
    HybridMastselStatistics,
    HybridOutput,
    HybridRequest,
    HybridResult,
    LoModel,
    LowOrderDistribution,
    LowOrderModel,
    MastselDiagnostics,
    NonPsdPolicy,
    PsfMetricPrediction,
    PsfMetricProvider,
    PsfPrediction,
    PsfProvider,
    SampledCentroidErrorDistribution,
)
from .e2e_calibrated.calibration.coma import (
    ComaCalibrationMeasurements,
    ComaCalibrationResult,
    build_coma_calibration,
    load_coma_measurements,
    save_coma_calibration,
    save_coma_measurements,
)
from .e2e_calibrated.calibration.config import (
    ComaCalibrationSettings,
    CovarianceCalibrationSettings,
    E2ECalibrationConfiguration,
    ReconstructorCalibrationSettings,
    SensingCalibrationSettings,
    load_e2e_calibration_configuration,
)
from .e2e_calibrated.calibration.contracts import (
    ComaResponseMeasurements,
    ComaWavefronts,
    ComaWfsMeasurements,
    ComaWfsSampling,
    CovarianceTelemetry,
    ReconstructorNoiseInputs,
    ReconstructorNoiseMeasurements,
    SensingSpot,
    SensingWfsMeasurements,
    SensingWfsSampling,
)
from .e2e_calibrated.calibration.covariance import (
    CovarianceCalibrationMeasurements,
    CovarianceCalibrationResult,
    build_covariance_calibration,
    load_covariance_measurements,
    measure_covariance_calibration,
    save_covariance_calibration,
    save_covariance_measurements,
)
from .e2e_calibrated.calibration.fourier import fit_calibrated_fourier
from .e2e_calibrated.calibration.io import load_calibration_data, save_calibration_data
from .e2e_calibrated.calibration.reconstructor import (
    ReconstructorCalibrationMeasurements,
    ReconstructorCalibrationResult,
    build_reconstructor_calibration,
    load_reconstructor_measurements,
    save_reconstructor_calibration,
    save_reconstructor_measurements,
)
from .e2e_calibrated.calibration.sensing_measurements import (
    SensingCalibrationMeasurements,
    load_sensing_measurements,
    save_sensing_measurements,
)
from .e2e_calibrated.calibration.sensing_noise import (
    SensingNoiseMeasurements,
    SensingNoiseRequest,
    load_sensing_noise,
    save_sensing_noise,
    simulate_sensing_noise,
)
from .e2e_calibrated.calibration.sensing_response import (
    SensingResponseResult,
    build_sensing_response,
)
from .e2e_calibrated.calibration.telemetry import (
    TelemetryCalibration,
    ZenithTelemetry,
    load_telemetry_calibration,
)
from .e2e_calibrated.calibration.workflow import (
    E2ECalibration,
)
from .e2e_calibrated.prediction import E2ELowOrderDiagnostics, E2ELowOrderPrediction
from .engine import (
    apply_finite_fov_otfs,
    blur_psfs_with_ctot,
    image_plane_gaussian_otf,
    simulate,
    simulate_batch,
)
from .fitted.coma import ComaResponseModel, load_coma_calibration
from .fitted.contracts import CalibrationPhotometry, FixedGainIntegrator
from .fitted.covariance import CovarianceFunctions, load_covariance_calibration
from .fitted.files import (
    CalibrationFile,
    CalibrationModelFiles,
    read_calibration_model_files,
)
from .fitted.reconstructor import (
    ReconstructorNoiseModel,
    build_lo_reconstructor,
    load_reconstructor_calibration,
    solve_lo_reconstructor,
)
from .fitted.sensing import (
    SensingModel,
    load_sensing_calibration,
    save_sensing_calibration,
)
from .fitted.sensing_response import SensingPrediction, SensingResponseModel
from .interpolation import (
    BasePsfInterpolator,
    BasePsfMetricInterpolator,
    NgsHoPsfMetricInterpolator,
    PsfComparisonSummary,
    PsfMetricComparisonSummary,
    PsfMetricSamples,
    PsfSamples,
    ScienceHoPsfInterpolator,
    build_psf_interpolator,
    build_psf_metric_interpolator,
    build_psf_metric_interpolator_from_psfs,
    compare_psf_interpolator,
    compare_psf_metric_interpolator,
    load_psf_interpolator,
    load_psf_metric_interpolator,
    measure_psf_metrics,
    save_psf_interpolator,
    save_psf_metric_interpolator,
    zenith_angle_to_airmass,
)
from .mastsel.model import MastselPsfModel
from .model import load_model
from .psf_files import PsfFileProvider
from .psf_library import PsfLibrary, save_psf_library
from .result_io import load_result, save_result
from .standalone import run_configuration, simulate_configuration

# Keep canonical exports in scientific workflow order.
__all__ = [  # noqa: RUF022
    # Simulation requests, execution and results
    "HybridRequest",
    "HybridOutput",
    "LowOrderModel",
    "DEFAULT_LO_MODEL",
    "BaseModel",
    "MastselPsfModel",
    "NonPsdPolicy",
    "DiagnosticsLevel",
    "HoModel",
    "LoModel",
    "HybridConfiguration",
    "load_configuration",
    "load_model_configuration",
    "load_model",
    "PsfProvider",
    "PsfFileProvider",
    "PsfLibrary",
    "save_psf_library",
    "PsfMetricProvider",
    "simulate",
    "simulate_batch",
    "simulate_configuration",
    "run_configuration",
    "HybridCtotCorrection",
    "HybridCtotContext",
    "HybridMastselStatistics",
    "HybridResult",
    "HybridDiagnostics",
    "CovarianceDiagnostics",
    "MastselDiagnostics",
    "LowOrderDistribution",
    "save_result",
    "diagnostic_fields",
    "diagnostic_values",
    "load_result",
    # PSF images
    "BasePsfInterpolator",
    "PsfSamples",
    "ScienceHoPsfInterpolator",
    "PsfPrediction",
    "build_psf_interpolator",
    "PsfComparisonSummary",
    "compare_psf_interpolator",
    "save_psf_interpolator",
    "load_psf_interpolator",
    # PSF metrics
    "PsfMetricSamples",
    "BasePsfMetricInterpolator",
    "NgsHoPsfMetricInterpolator",
    "PsfMetricPrediction",
    "build_psf_metric_interpolator_from_psfs",
    "measure_psf_metrics",
    "build_psf_metric_interpolator",
    "PsfMetricComparisonSummary",
    "compare_psf_metric_interpolator",
    "save_psf_metric_interpolator",
    "load_psf_metric_interpolator",
    # Calibrated low-order prediction
    "AOCorePsfModel",
    "fit_analytical_inputs",
    "sample_analytical_inputs",
    "sample_analytical_fourier",
    "AnalyticalPrediction",
    "SampledCentroidErrorDistribution",
    "AnalyticalDiagnostics",
    "E2ELowOrderDiagnostics",
    "E2ELowOrderPrediction",
    # Calibration configuration and reusable measurements
    "E2ECalibration",
    "TelemetryCalibration",
    "ZenithTelemetry",
    "load_telemetry_calibration",
    "E2ECalibrationConfiguration",
    "load_e2e_calibration_configuration",
    "CalibrationPhotometry",
    "FixedGainIntegrator",
    "save_calibration_data",
    "load_calibration_data",
    "CalibrationModelFiles",
    "CalibrationFile",
    "read_calibration_model_files",
    # Reconstructor noise calibration
    "ReconstructorCalibrationSettings",
    "ReconstructorNoiseInputs",
    "ReconstructorNoiseMeasurements",
    "ReconstructorCalibrationMeasurements",
    "save_reconstructor_measurements",
    "load_reconstructor_measurements",
    "build_reconstructor_calibration",
    "ReconstructorCalibrationResult",
    "ReconstructorNoiseModel",
    "save_reconstructor_calibration",
    "load_reconstructor_calibration",
    # Covariance calibration
    "CovarianceCalibrationSettings",
    "CovarianceTelemetry",
    "measure_covariance_calibration",
    "CovarianceCalibrationMeasurements",
    "save_covariance_measurements",
    "load_covariance_measurements",
    "build_covariance_calibration",
    "CovarianceCalibrationResult",
    "CovarianceFunctions",
    "save_covariance_calibration",
    "load_covariance_calibration",
    # Coma calibration
    "ComaCalibrationSettings",
    "ComaWavefronts",
    "ComaWfsSampling",
    "ComaWfsMeasurements",
    "ComaResponseMeasurements",
    "ComaCalibrationMeasurements",
    "save_coma_measurements",
    "load_coma_measurements",
    "build_coma_calibration",
    "ComaCalibrationResult",
    "ComaResponseModel",
    "save_coma_calibration",
    "load_coma_calibration",
    # Sensing calibration
    "SensingCalibrationSettings",
    "SensingSpot",
    "SensingWfsSampling",
    "SensingWfsMeasurements",
    "SensingCalibrationMeasurements",
    "save_sensing_measurements",
    "load_sensing_measurements",
    "build_sensing_response",
    "fit_calibrated_fourier",
    "SensingResponseResult",
    "SensingResponseModel",
    "SensingPrediction",
    "SensingNoiseRequest",
    "simulate_sensing_noise",
    "SensingNoiseMeasurements",
    "save_sensing_noise",
    "load_sensing_noise",
    "SensingModel",
    "save_sensing_calibration",
    "load_sensing_calibration",
    # Coordinate conversion, reconstruction and image blur
    "zenith_angle_to_airmass",
    "build_lo_reconstructor",
    "solve_lo_reconstructor",
    "blur_psfs_with_ctot",
    "image_plane_gaussian_otf",
    "apply_finite_fov_otfs",
    # Package metadata
    "__version__",
]
