"""Build providers, predict low-order motion and form science PSFs.

Use run_configuration for a single INI or simulate with reusable providers.
Build PSF image and metric providers from samples before prediction.
For E2E-Calibrated, the four calibration products feed E2ECalibratedModel,
which can also predict low-order motion on its own.
"""

from ._base_model import BaseModel
from ._diagnostic_io import diagnostic_fields, diagnostic_values
from ._noise_blur import NoiseBlurModel
from ._version import __version__
from .config import HybridConfiguration, load_configuration, load_model_configuration
from .contracts import (
    DEFAULT_LO_MODEL,
    CovarianceDiagnostics,
    DiagnosticsLevel,
    HybridCtotContext,
    HybridCtotCorrection,
    HybridDiagnostics,
    HybridMastselStatistics,
    HybridRequest,
    HybridResult,
    LowOrderDistribution,
    LowOrderModel,
    MastselDiagnostics,
    NonPsdPolicy,
    PsfMetricPrediction,
    PsfMetricProvider,
    PsfPrediction,
    PsfProvider,
)
from .e2e_calibrated.calibration.coma import (
    ComaCalibrationMeasurements,
    ComaCalibrationResult,
    ComaResponseModel,
    build_coma_calibration,
    load_coma_calibration,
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
    CalibrationPhotometry,
    ComaResponseMeasurements,
    ComaWavefronts,
    ComaWfsMeasurements,
    ComaWfsSampling,
    CovarianceTelemetry,
    FixedGainIntegrator,
    ReconstructorNoiseInputs,
    ReconstructorNoiseMeasurements,
    SensingSpot,
    SensingWfsMeasurements,
    SensingWfsSampling,
)
from .e2e_calibrated.calibration.covariance import (
    CovarianceCalibrationMeasurements,
    CovarianceCalibrationResult,
    CovarianceFunctions,
    build_covariance_calibration,
    load_covariance_calibration,
    load_covariance_measurements,
    measure_covariance_calibration,
    save_covariance_calibration,
    save_covariance_measurements,
)
from .e2e_calibrated.calibration.io import (
    CalibrationFile,
    CalibrationModelFiles,
    load_calibration_data,
    read_calibration_model_files,
    save_calibration_data,
)
from .e2e_calibrated.calibration.reconstructor import (
    ReconstructorCalibrationMeasurements,
    ReconstructorCalibrationResult,
    ReconstructorNoiseModel,
    build_lo_reconstructor,
    build_reconstructor_calibration,
    load_reconstructor_calibration,
    load_reconstructor_measurements,
    save_reconstructor_calibration,
    save_reconstructor_measurements,
    solve_lo_reconstructor,
)
from .e2e_calibrated.calibration.sensing import (
    SensingCalibrationResult,
    SensingModel,
    build_sensing_calibration,
    load_sensing_calibration,
    save_sensing_calibration,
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
    SensingPrediction,
    SensingResponseModel,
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
from .e2e_calibrated.model import E2ECalibratedModel, load_e2e_calibrated_model
from .e2e_calibrated.prediction import E2ELowOrderDiagnostics, E2ELowOrderPrediction
from .engine import (
    apply_finite_fov_otfs,
    blur_psfs_with_ctot,
    image_plane_gaussian_otf,
    simulate,
)
from .ho_psf_driven.model import HoPsfDrivenModel, load_ho_psf_driven_model
from .ho_psf_driven.prediction import (
    HoPsfDrivenDiagnostics,
    HoPsfDrivenPrediction,
    NumericalLowOrderDistribution,
)
from .interpolation import (
    PsfComparisonSummary,
    PsfInterpolator,
    PsfMetricComparisonSummary,
    PsfMetricInterpolator,
    PsfMetricSamples,
    PsfSamples,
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
from .mastsel.model import MastselModel
from .model import load_model
from .psf_files import PsfFileProvider
from .psf_library import PsfLibrary, save_psf_library
from .result_io import load_result, save_result
from .standalone import run_configuration, simulate_configuration

# Keep canonical exports in scientific workflow order.
__all__ = [  # noqa: RUF022
    # Simulation requests, execution and results
    "HybridRequest",
    "LowOrderModel",
    "DEFAULT_LO_MODEL",
    "BaseModel",
    "MastselModel",
    "NonPsdPolicy",
    "DiagnosticsLevel",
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
    "PsfSamples",
    "PsfInterpolator",
    "PsfPrediction",
    "build_psf_interpolator",
    "PsfComparisonSummary",
    "compare_psf_interpolator",
    "save_psf_interpolator",
    "load_psf_interpolator",
    # PSF metrics
    "PsfMetricSamples",
    "PsfMetricInterpolator",
    "PsfMetricPrediction",
    "build_psf_metric_interpolator_from_psfs",
    "measure_psf_metrics",
    "build_psf_metric_interpolator",
    "PsfMetricComparisonSummary",
    "compare_psf_metric_interpolator",
    "save_psf_metric_interpolator",
    "load_psf_metric_interpolator",
    # Calibrated low-order prediction
    "E2ECalibratedModel",
    "HoPsfDrivenModel",
    "HoPsfDrivenPrediction",
    "NumericalLowOrderDistribution",
    "HoPsfDrivenDiagnostics",
    "load_e2e_calibrated_model",
    "load_ho_psf_driven_model",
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
    "SensingResponseResult",
    "SensingResponseModel",
    "SensingPrediction",
    "SensingNoiseRequest",
    "simulate_sensing_noise",
    "SensingNoiseMeasurements",
    "save_sensing_noise",
    "load_sensing_noise",
    "build_sensing_calibration",
    "SensingCalibrationResult",
    "SensingModel",
    "NoiseBlurModel",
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
