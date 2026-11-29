# Hybrid AO PSF

Hybrid AO PSF produces adaptive-optics science PSFs from interpolated
high-order PSFs and low-order image motion. Choose MASTSEL or closed-loop
prediction with analytical or precomputed inputs. Run standalone through
the CLI or use the Python API from an orchestration system.

The package provides immutable request and result contracts, two reusable
interpolation-product families, combined-INI loading, versioned HDF5 result
persistence, a stateless simulation operation with explicit peer low-order
models, and standalone configuration-to-file execution through Python or the CLI.

## Start Here

- Use the [API guide](api.md) for the supported package surface.
- Use [Configuration](configuration.md) for the model-specific INI contracts.
- Read [Analytical prediction](ho-psf-driven.md) for inputs calculated during prediction.
- Read [Precomputed prediction](e2e-model.md) for fitted inputs.
- Use [Interpolation products](interpolation.md) to build, validate, persist,
  load, and evaluate the two provider families.
- Read [Engine](engine.md) for the stateless simulation and Ctot policy.
- Use [Result files](results.md) for the standalone HDF5 schema.
- Read [Architecture](architecture.md) for ownership and dependency boundaries.
- Use [Development](development.md) to create the local environment.
- Use [Testing](testing.md) for canonical verification commands.
