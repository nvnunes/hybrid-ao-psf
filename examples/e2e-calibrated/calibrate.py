"""Build the four E2E calibration models from saved HDF5 telemetry."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from hybrid_ao_psf import load_telemetry_calibration


def main(ini: Path, telemetry: Path, output: Path) -> None:
    """Read the configuration and build and save each calibration in order."""
    calibration = load_telemetry_calibration(ini, telemetry, dtype=np.float64)

    reconstructor = calibration.build_reconstructor(
        calibration.read_reconstructor_measurements()
    )
    print(f"Saved {calibration.save_reconstructor(reconstructor, output=output)}")

    covariance = calibration.build_covariance(
        calibration.measure_covariance(),
        validation_telemetry=calibration.read_covariance_telemetry(),
        reconstructor=reconstructor.model,
    )
    print(f"Saved {calibration.save_covariance(covariance, output=output)}")

    coma = calibration.build_coma(calibration.measure_coma())
    print(f"Saved {calibration.save_coma(coma, output=output)}")

    response = calibration.build_sensing_response(calibration.read_sensing())
    displacements = calibration.simulate_sensing_noise(
        response,
        calibration.sensing_noise_requests(response),
        covariance=covariance.model,
        reconstructor=reconstructor.model,
    )
    sensing = calibration.build_sensing(response, displacements)
    print(f"Saved {calibration.save_sensing(sensing, output=output)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ini", type=Path, help="AO system and calibration INI.")
    parser.add_argument("--input", type=Path, required=True, help="HDF5 telemetry directory.")
    parser.add_argument("--output", type=Path, required=True, help="Model directory.")
    args = parser.parse_args()
    main(args.ini, args.input, args.output)
