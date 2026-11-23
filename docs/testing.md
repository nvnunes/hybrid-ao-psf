# Testing

This document defines canonical verification for Hybrid AO PSF source,
dependencies, documentation, and packaging.

## Environment

Use the repository-local environment created by
[Development](development.md). Refresh the editable installation when package
metadata or dependencies change:

```bash
./.conda/bin/python -m pip install -e ".[dev,docs]"
```

## Canonical Commands

Run:

```bash
./.conda/bin/python -m pytest -q
./.conda/bin/ruff check src tests examples
./.conda/bin/mkdocs build --strict
./.conda/bin/python -m build
```

## Completion Expectations

Package-root imports, generated reference, and documented public API must
agree. Automated documentation checks verify navigation targets, local links,
the canonical generated-reference boundary, and the absence of internal
project-history language from public docs. The source distribution must
include the documentation, runnable sample, and packaged regression data
named by the public surfaces. Scientific or interpolation changes require
focused comparison with the project-owned regression baseline.
Persisted-contract changes require round-trip and version-validation tests.
MASTSEL compatibility changes require real execution against the minimum and
current selected releases.

Targeted checks are appropriate during iteration. Complete substantial work
with every canonical command plus the regression checks for the affected
surface.

## PSF Precision Coverage

`test_psf_precision.py` checks explicit float64 pixels at source sample points, flux,
interpolation between sample points and source comparisons through save/load and prediction, while
preserving existing float32 defaults and rejecting unsupported precisions.
It also checks physical metadata, NGS metrics, immutable runtime preparation
and retention of producer precision. `test_execution_precision.py` adds independent FFT comparisons, a source
pixel perturbation below float32 resolution, metrics, both-mode result
round trips and rejection of invalid precision and unsupported result versions.

## PSF File Providers

`test_psf_files.py` compares file and interpolator input through the simulation
entry point at stored coordinates in both precisions. It covers request ordering,
repeated coordinates, reads from multiple files, missing and duplicate matches,
unavailable files, and retained flux.

## Calibration Input Coverage

`tests/test_calibration_boundary.py` uses independent synthetic records for
physical units, pooled-mean input preservation, immutable values/unit metadata,
configuration precedence, schema rejection, atomic sample round trips and
manifest/array file content binding. Native conversion tests belong downstream;
common tests require no native E2E files or software.

## Calibration Pipeline Coverage

`test_calibration_kernels.py` and `test_controller_noise_contracts.py` compare
physical controller/filtering, reconstruction and blur operations with
independent recurrences, impulse sums and closed forms. The four family suites
cover retained measurements, offline building, range, unit and settings rejection,
immutable model state and numerical persistence. `test_calibration_workflows.py`
exercises all four configured workflows with a synthetic subclass, including
configured spot loading, calibrated reconstruction validation, noise-only simulation
and complete shape fitting without native files. Each configured build leaves
its output untouched until explicit saving. Tests interrupt
array file writes and manifest replacement and verify complete usable products and
preserved permissions. Native conversion and source/reuse tests belong downstream.

## Calibrated LO Composition Coverage

`test_e2e_model.py` compares complete one-, two- and three-NGS covariance
composition with an independent matrix recurrence, including noncommuting
reconstructor blocks, unequal gains, correlated tilt/coma and different
realization means. It checks independent noise impulse sums, real/scalar and
complex-feedback behavior, both precisions, prepared-result immutability, complete
preparation of mixed-precision providers, rounding-time validation, content-bound
INI loading without native imports, missing products, numerical conflicts and
out-of-range rejection. `test_contracts.py` additionally checks shared metric
numeric backing and unit metadata throughout the backing chain. PSF
construction is covered separately below.

## Peer-Model Engine Coverage

`test_e2e_engine.py` checks one-, two- and three-NGS calibrated PSFs in both
precisions against independent FFT mixture convolution on odd rectangular
images. A discriminating fixture rejects substituting a Gaussian with the same
Ctot. Tests cover explicit peer selection, incompatible request/configuration
inputs, unchanged provider state, immutable result state and current-schema round trips.
Corrupted model-specific fields and declared precision mismatches are rejected.
A fresh-process CLI test forbids MASTSEL and native imports; saved results load
after removing the fitted product/provider files. Existing MASTSEL golden,
correction and standalone tests protect that peer path.

## HO PSF-Driven Coverage

`test_ho_model.py` exercises physical construction, binary/centred pupil and
read-noise rejection, fixed float64 calculation/cached state, output precision,
prior/noise separation, actuation-gain equivalence, configured asymmetric LGS
geometry and independent HO timing. It uses synthetic PSF files and shared
physical INI sections, with no native runtime or fitted products. Model-only
loader checks omit observation fields entirely, ignore unused science/output
paths, exercise precision precedence and required-file/settings rejection, and
compare both noise modes exactly with standalone-configured prediction.
`test_ho_noise.py` checks deterministic sampling, Lyapunov consistency,
self-contained saved numerical distributions, odd/even image rendering and
non-Gaussian shape at fixed total covariance. Existing peer-model regressions
remain in the full suite.
