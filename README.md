# Hybrid AO PSF

Hybrid AO PSF is a standalone Python engine for producing adaptive-optics
science PSFs by combining saved or interpolated high-order PSFs with low-order
image motion. Use MASTSEL or closed-loop prediction with analytical or
precomputed inputs. Run one simulation from an INI file or use the Python
API from an orchestration system.

The project owns Hybrid-specific interpolation products, low-order models,
scientific execution, engine diagnostics, and standalone results. AO Core
provides shared configuration, control, reconstruction, photometry, and
PSF metadata and measurements.

## Status

The package is pre-alpha. Its immutable request and result contracts,
combined-INI loader, versioned interpolation and result persistence, stateless
`simulate()` engine, and INI/CLI route pass the project-owned scientific
regression suite on the minimum and current selected MASTSEL releases.

## Installation

Hybrid AO PSF requires AO Core 0.1.2 or newer. This example uses a sibling
AO Core checkout.

```bash
python -m pip install --force-reinstall --no-deps ../ao-core
python -m pip install .
python -c 'import hybrid_ao_psf'
```

For repository-local development and source overrides, see
[Development](docs/development.md).

## Python Quick Start

Run a selected-model Hybrid INI and receive the validated immutable
result:

```python
from hybrid_ao_psf import run_configuration

result = run_configuration("path/to/simulation.ini", lo_model="mastsel", output="results/hybrid.h5")
print(result.psfs.shape)
```

The call also writes the result to HDF5. For callers that
already manage loaded PSF providers, `simulate()` is the lower-level
stateless operation. See
[Precomputed prediction](docs/e2e-model.md) for fitted inputs,
[Analytical prediction](docs/analytical.md) for inputs calculated during
prediction, and [Configuration](docs/configuration.md) for their INI formats.

## Development Setup

Bootstrap the repository-local environment:

```bash
./scripts/bootstrap.sh
```

The bootstrap installs development and documentation dependencies, activates
the versioned Git hook, runs the tests and Ruff, builds the documentation in
strict mode, and builds the package.

## Standalone Examples

Generate synthetic J-, H-, and K-band science PSFs and single-wavelength
NGS PSFs from the repository root. The analytical and precomputed
examples use these samples for three-NGS K-band observations.

```bash
./.conda/bin/python examples/interpolation/generate_synthetic_ho_psfs.py \
  --output examples/interpolation/samples
./examples/analytical/run.sh
./examples/e2e-calibrated/run.sh
```

The analytical runner converts the FITS cubes to
[HDF5 PSF libraries](docs/interpolation.md#hdf5-psf-libraries) and predicts at
saved field positions using Gaussian noise blur. Set `NoiseModel = sampled` in
`examples/analytical/hybrid.ini` to use Sampled Centroid Error blur. See
[Analytical configuration](docs/configuration.md#analytical-configuration)
for the physical inputs.

The E2E-Calibrated runner builds the PSF interpolators, generates synthetic telemetry, and
fits all four calibration models before predicting the Hybrid PSFs. See the
[calibrated example](docs/configuration.md#executable-e2e-calibrated-example)
for the individual steps and [E2E Calibration](docs/calibration.md) for the
inputs supplied by a physical system.

Each runner writes `results/hybrid.h5` in its example directory.

See [Configuration](docs/configuration.md#executable-sample) for the MASTSEL example
and [Precomputed Low-Order Prediction](docs/e2e-model.md) for the Python entry
points.

## Documentation

- [API guide](docs/api.md)
- [Configuration](docs/configuration.md)
- [Interpolation products](docs/interpolation.md)
- [Engine](docs/engine.md)
- [Result files](docs/results.md)
- [Architecture](docs/architecture.md)
- [Development](docs/development.md)
- [Testing](docs/testing.md)
- [Visualize local setup](visualize/README.md)
- [Generated Python reference](docs/reference/api.md)

## License

Hybrid AO PSF is distributed under the MIT License. See [LICENSE](LICENSE).
