# E2E Calibration

Hybrid AO PSF owns the common measurement, filtering, fitting and persistence
operations for reconstructor, covariance, coma and sensing calibration. A
configured downstream `E2ECalibration` subclass supplies native calibration data.
`TelemetryCalibration` reads saved HDF5 telemetry in the schema below.
Calibration is separate from scientific simulation and never starts implicitly
when a prediction loads its products. The
[precomputed provider](e2e-model.md) evaluates those products during prediction.

## Calibration Workflow

Build the four products in this order for a new system. The covariance check
uses the reconstructor prior, and sensing simulation uses both products.

| Calibration | Native input and retained measurements | Offline build and output |
| --- | --- | --- |
| Reconstructor | Measure pre-filter centroid noise on a grid of photon counts and spot metrics. Retain measurements for the grid and interpolation checks. | `build_reconstructor_calibration()` fits a `ReconstructorNoiseModel`. |
| Covariance | Read aligned tilt and coma histories. `measure_covariance_calibration()` filters and measures each zenith plane. | `build_covariance_calibration()` combines the measured planes into `CovarianceFunctions`. The configured build can also check the result against direct loop simulation. |
| Coma | Read paired wavefronts and measure their WFS response. Retain the batch means at each magnitude and zenith plane. | `build_coma_calibration()` fits the coma response and tabulates the three-order fit. |
| Sensing | Measure zero and signed shifts of fixed WFS spots. Retain the paired draws. | `build_sensing_response()` fits the response and retains noise samples. Simulate command histories with `simulate_sensing_noise()`, then fit the displacement shape with `build_sensing_calibration()` to obtain `SensingModel`. |

Pass a destination when saving each fitted model. Keep the measurements
for offline rebuilding.

## Calibration From HDF5

To calibrate from your own HDF5 files, use the example's `hybrid.ini` as a
starting point for your physical settings. Pass the directory containing the
telemetry and the destination for the fitted models.

```bash
./.conda/bin/python examples/e2e-calibrated/calibrate.py path/to/hybrid.ini \
  --input path/to/telemetry --output path/to/models
```

The script reads the saved EE and FWHM from sensing. It needs no PSF
interpolators or synthetic inputs. The example script explicitly uses
float64. See the [executable example](configuration.md#executable-e2e-calibrated-example)
for a complete run with synthetic telemetry and a prediction.

`load_telemetry_calibration(ini, telemetry_directory)` discovers the matching
zenith files and reads system settings from the INI. Each read method opens
the telemetry it needs. Python callers can also construct
`TelemetryCalibration` with explicit `ZenithTelemetry` records and a
reconstructor file. Pass `dtype=np.float64` to reproduce the synthetic example
through Python.

Use `fit_coma()` to build the coma response directly from the on-axis or
field-resolved telemetry. `read_reconstructor_measurements()`,
`measure_covariance()` and `read_sensing()` produce the measurements used by
the other builders. Read `read_covariance_telemetry()` for direct-loop validation.
Use `build_sensing_response()` to fit gain and variance from the sensing draws,
then use `sensing_noise_requests()` to choose cases from the measured grid at
each zenith. The common build and simulation calls below take these inputs
explicitly.

## Native Hooks

Subclass `E2ECalibration` and implement its controller/photometry accessors and
five reading/measurement hooks. Covariance reads aligned tilt/coma histories;
coma separates wavefront reading from WFS measurement; sensing measures supplied
spots; reconstructor measures pre-filter centroid-noise covariances. Hooks own
native resources and propagate failures. They preserve means and paired sample
order, and perform no shared LO filtering, response estimation or model fitting.
The common instance measurement methods call these hooks. See the
[Python API](reference/api.md#hybrid_ao_psf.E2ECalibration) for their signatures.
Native workflows own source selection and reuse checks. They call the same
common builders as offline Python workflows. No acquisition metadata enters model evaluation.

All physical values use Astropy quantities. Covariance histories have axes
`(realizations, frames, directions, components)`. Angular tilt has two
physical x/y components. Coma OPD has a primary x/y pair or three x/y pairs
in radial order 3, 5, 7. Coma is unit pupil RMS,
orthogonal to piston/tilt, after common HO correction and before science-specific
correction. The native reader verifies those conventions and alignment. Each
history remains independent and retains its mean. Record arrays are copied to
immutable backing; returned quantity views cannot mutate stored unit metadata.

## HDF5 Telemetry

Place `reconstructor.h5` and one `covariance-za{angle}.h5`,
`coma-za{angle}.h5`, and `sensing-za{angle}.h5` triplet per zenith angle in
one directory. Use the same angle in degrees in each of the three filenames.
`TelemetryCalibration` reads the datasets described below.

Set `TelescopeDiameter` in metres and `ObscurationRatio` under `[telescope]`.
Half of `TechnicalFoV` is the calibrated sensing radius in arcseconds.
Set one `Wavelength` in metres and `MagnitudeZeropoint` in photons per square
metre per second under `[sources_LO]`. The loader multiplies the zeropoint by
the clear pupil area and divides by the LO frame rate to obtain the photon
count per WFS frame at magnitude zero. Use the zeropoint appropriate to the
capture. Under `[RTC]`, set `SensorFrameRate_LO` in Hz, `LoopGain_LO`, and
`LoopDelaySteps_LO` in frames.

### Covariance Telemetry

`covariance-za20.h5` contains three datasets.

| Dataset | Shape | Contents |
| --- | --- | --- |
| `positions` | `(direction, 2)` | Field coordinates in arcsec |
| `tilt` | `(realization, frame, direction, 2)` | Atmospheric tip/tilt in mas |
| `coma` | `(realization, frame, direction, 2 or 6)` | Residual coma coefficients in nm OPD, in order (3x, 3y[, 5x, 5y, 7x, 7y]) |

Each realization is an independent atmospheric history. Tilt and coma align
frame by frame at the configured `SensorFrameRate_LO` and retain their means.
Use at least two distinct coordinates along each spatial axis and enough frames
to leave at least three after controller settling. Use the same directions and
frame counts at each zenith. An optional `[atmosphere]` section records the
nominal zenith profile in the fitted covariance manifest. Supply the
reference wavelength, Fried parameter, outer scale, and layer heights,
weights and winds used to generate the histories.

### Coma Telemetry

The full on-axis `coma-za20.h5` contains five datasets.

| Dataset | Shape | Contents |
| --- | --- | --- |
| `magnitudes` | `(magnitude,)` | NGS magnitudes in measurement order |
| `wavefront` | `(realization, y, x)` | Residual HO wavefront in nm OPD on the pupil grid |
| `coma` | `(realization, 2 or 6)` | Coma coefficients in nm OPD |
| `tilt_noiseless` | `(realization, magnitude, 2)` | Noiseless WFS tip/tilt in mas |
| `tilt` | `(realization, magnitude, draw, 2)` | Noisy WFS tip/tilt in mas |

Each realization supplies one independent residual HO wavefront, held fixed
across all magnitudes and noise draws. Use a square wavefront grid and set
OPD to zero outside the sampled pupil. For a grid that represents the aperture
as an annulus spanning the grid, the reader uses axes spaced uniformly from
−1 to 1 and takes `ObscurationRatio` as the inner radius. For an explicitly
sampled pupil, place `coma-pupil.h5` in the telemetry directory with a
boolean `pupil` dataset of shape `(y, x)`. The file is shared across zeniths.
Use the same coma basis and component order as in covariance telemetry.

#### Reduced Coma Telemetry

For field-dependent calibration, save the coma coefficients and four
equal-size detector batch means for each paired field and realization.
Set the HDF5 root attributes `schema = hybrid-ao-psf-coma-telemetry-reduced/1`,
`zenith_deg` to the plane's angle, and `noise_draws` to the total draw count
per realization and magnitude.

| Dataset | Shape | Contents |
| --- | --- | --- |
| `positions` | `(direction, 2)` | Cartesian x, y coordinates in arcsec |
| `phase_numbers` | `(realization,)` | Consecutive PH identifiers, from 1 through the realization count |
| `magnitudes` | `(magnitude,)` | Increasing NGS magnitudes |
| `coma` | `(direction, realization, 6)` | OPD coefficients in nm, ordered 3x, 3y, 5x, 5y, 7x, 7y |
| `tilt_batches` | `(direction, realization, magnitude, 4, 2)` | WFS tilt by detector batch in mas |
| `tilt_noiseless` | `(direction, realization, magnitude, 2)` | Noiseless WFS tilt in mas |

Use the same field coordinates and field order at every zenith.
`TelemetryCalibration.fit_coma()` fits all zeniths at each field knot on a
complete Cartesian grid. Full or reduced on-axis data give a field-independent
response.

In either format, use realization and draw counts divisible by four and a
common strictly increasing magnitude grid with at least two magnitudes across
zenith planes. Fit coma with at least three distinct zenith angles.

### Sensing Telemetry

`sensing-za20.h5` contains seven datasets.

| Dataset | Shape | Contents |
| --- | --- | --- |
| `positions` | `(direction, 2)` | Field coordinates in arcsec |
| `magnitudes` | `(magnitude,)` | NGS magnitudes in measurement order |
| `ee` | `(direction,)` | Encircled-energy fraction of the fixed HO spot |
| `fwhm` | `(direction,)` | FWHM of the fixed HO spot in mas |
| `shifts` | `(shift, 2)` | Imposed spot displacements in mas |
| `tilt_unshifted` | `(direction, magnitude, draw, 2)` | WFS tip/tilt in mas with the spot unshifted |
| `tilt_shifted` | `(direction, magnitude, shift, draw, 2)` | WFS tip/tilt in mas for each displacement |

The rows of `shifts` define the measured displacements. For a multi-amplitude
capture, include exactly one +x, −x, +y and −y row per positive amplitude.
Store zero-offset draws in `tilt_unshifted`. Use the same amplitudes and
draw counts at all zeniths. Set `BlockDraws` to a divisor of the unshifted and
shifted draw counts with at least four shifted blocks. Preserve pairing
between the positive and negative shifts of each amplitude and axis.

Use the same fixed spot for every magnitude at a direction. Measure EE and
FWHM with the spot-metric definitions used for the reconstructor grid. The blur
fit selects cases with the saved spot metrics. Each zenith needs enough
measured in-field directions to form the largest requested asterism.
The response grid needs at least two distinct values on each position axis
and at least two magnitudes.

### Reconstructor Noise Measurements

`reconstructor.h5` stores the rectangular grid in `grid`.

| Dataset | Shape | Contents |
| --- | --- | --- |
| `signal` | `(signal,)` | Photon count per frame multiplied by EE |
| `fwhm` | `(fwhm,)` | Spot FWHM axis in mas |
| `covariance` | `(signal, fwhm, 2, 2)` | Pre-filter centroid-noise covariance in mas² |

A grid that keeps photon count and EE separate has `flux` and `ee` axes instead
of `signal`. Its covariance shape is `(flux, ee, fwhm, 2, 2)`.

Each grid axis has at least two positive, increasing values. EE is a fraction
in (0, 1]. The `checks` group contains `flux` in incident photons per frame,
`ee` as a fraction, and `fwhm` in mas, with one value per case. Its
`covariance` has shape `(case, 2, 2)` in mas². The fit requires a scalar
isotropic pre-filter covariance. Supply interpolation
checks inside the grid first, with at least one check. For a signal grid, the product of each check's
flux and EE must lie on or within the signal axis limits. Follow these with
24 groups of three equal-signal checks. In each group, hold signal and FWHM
fixed and use three different EE fractions with their corresponding fluxes.
The reader retains the recorded coordinates and covariance values. The
calibration's calculation precision applies during fitting.

## Shared Configuration

Use `load_e2e_calibration_configuration()` to read the shared fitting
controls. `load_telemetry_calibration()` also reads the physical settings
and discovers the files in the supplied telemetry directory.

```ini
[covariance]
Feedback = [0.2, 0.5, 1.0, 1.5, 2.0]

[sensing]
BlockDraws = 64
NoiseRealizations = 4
NoiseFrames = 2048
DiscardFrames = 384
```

Each calibration family has its own section. For HDF5 noise simulation,
set `OneNGSAsterisms`,
`TwoNGSAsterisms`, and `ThreeNGSAsterisms` in `[sensing]`. The fit requires
single- and multi-NGS cases.

For live spot acquisition, put `NGSPSFPath` in `[inputs]` and give the
imposed `Displacement` in mas in `[sensing]`. Reconstructor grid point counts
control native acquisition. Native workflows can also use a combined INI with
`[e2e]` and `[calibration.<family>]`. Downstream adapters validate their own
sections and supply their fixed controller and photometry. `CalibrationPhotometry`
uses the incident count at magnitude zero before detector cropping.

Controls resolve from built-in defaults, then INI values, then explicit values
passed to `configuration.with_overrides()`. CLI callers must omit absent options
from those mappings. Building a new configuration does not mutate the old one.

## Reusable Calibration Data

`save_calibration_data(data, path)` atomically saves typed calibration inputs or
measurements as numeric NPZ with a versioned JSON header. `load_calibration_data()`
validates kind, fields, units and axes before reconstructing its immutable type.
No native files or software are required. Coma response records retain independent
detector-batch means for offline fitting. Use the generic data writer for
native-facing records such as telemetry or raw WFS draws. Use
`save_<family>_measurements()` for the measurement bundles passed to fitters
and `save_<family>_calibration()` for the fitted models used at prediction time.

## Measurement And Building

Native instance methods `measure_reconstructor()`, `measure_covariance()`,
`measure_coma()`, and `measure_sensing()` return reusable physical measurements.
Covariance yields one ZA plane at a time. Coma retains paired coma/mean WFS
responses, four detector-batch means and noiseless comparisons. Sensing retains
uncentred zero/signed displacement samples. `measure_sensing()` loads the
configured NGS HO PSF interpolator once and measures aligned position and
magnitude rows.
That source file must contain fractions per incident photon: native
normalization and image orientation must be resolved before building it.
The common operation preserves cropped flux and applies no recentering or
unit-flux normalization. The configured precision applies when preparing the
loaded source provider. Its original file and producer precision are retained.

Each family has `save_<family>_measurements()` and
`load_<family>_measurements()` operations. Rebuilding requires these numerical
records, not native sources, setup files or subclass hooks. The standalone
`build_<family>_calibration()` operations return an immutable model and separate
numerical diagnostics; they save nothing implicitly.

Configured `build_reconstructor()`, `build_covariance()`, `build_coma()` and
`build_sensing()` apply the INI settings and return the model and diagnostics
without writing files. Call the matching `save_reconstructor()`,
`save_covariance()`, `save_coma()` or `save_sensing()` explicitly to save that
result to a model directory.

```python
result = calibration.build_reconstructor(measurements)
calibration.save_reconstructor(result, output="products/models")
```

These methods return the absolute manifest path, such as `reconstructor.json`,
and save a matching diagnostics file, such as `reconstructor-diagnostics.json`.
The diagnostics identify the model manifest by SHA-256.
An interrupted save restores both metadata files. Retained numerical
measurements remain untouched. The standalone `save_<family>_calibration()`
functions take an explicit destination and accept either the fitted model or
the build result with diagnostics.

```python
from hybrid_ao_psf import (
    build_reconstructor_calibration,
    load_reconstructor_measurements,
    save_reconstructor_calibration,
)

measurements = load_reconstructor_measurements("measurements.npz")
result = build_reconstructor_calibration(measurements)
save_reconstructor_calibration(result.model, "products/models/reconstructor.json")
```

Covariance filters each realization independently, retains the common settled
window, and uses one pooled realization/time mean with population divisors and
equal realization weighting. It preserves rectangular corner mapping, one
feedback factor per filtered input, airmass interpolation, transpose checks,
whole-realization bootstrap and withheld-position/feedback diagnostics. Hybrid
uses a fixed bootstrap count and seed for the sampling uncertainty report. Different
realization counts across ZA are allowed; directions, frame counts, controller
and settled windows must agree. Pass both `validation_telemetry` and the fitted
`reconstructor` to `build_covariance()` to check the atmospheric tilt assembly against direct
matrix-loop simulation at the feedback grid endpoints.

For HDF5 telemetry with three coma orders, `TelemetryCalibration.fit_covariance()`
fits all six blocks together on a supplied field and feedback grid. It pools the
tilt-only blocks by signed separation and holds their zero-separation variances
fixed while enforcing positive semidefiniteness on the field grid. Coma terms
still depend on both field directions. The fit saves a checkpoint every 100
iterations and resumes the latest checkpoint for matching telemetry and grid
settings. Save the returned product with `save_covariance()`.

The reconstructor prior uses either P×EE and FWHM or separate P, EE and FWHM
axes. For native acquisition, the point counts specify the length of each
axis and Hybrid selects the interpolation checks using a fixed seed. The
HDF5 reader uses the grid and checks recorded in the file.
The build checks isotropy, cross-axis response and the product reduction
against retained measurements. This prior chooses weights; it is distinct from
measured WFS noise variance. `build_lo_reconstructor()` assembles absolute
field-centre weights from loaded covariance/prior products, with I for one NGS.
`solve_lo_reconstructor()` exposes the same solver for supplied physical
covariance matrices. Neither operation conditions matrices or normalizes blocks.

The primary-only coma fit estimates scalar and matrix responses with
wavefront bootstrap and detector-batch diagnostics. The three-order fit
uses joint least squares on the mean WFS tilts to estimate one scalar per
coma order. It reports wavefront bootstrap and split-half estimates. Both
fit the primary magnitude–airmass law. For three orders, evaluate the law
on a magnitude grid and retain the measured order-5 and order-7 values
at their original knots. Prediction interpolates all three orders in
magnitude and airmass using a single field-independent response.

Provide at least three distinct zenith planes. The fitted model enforces the
measured magnitude and zenith ranges. The fit uses each plane's recorded
resampling seed. With a 30° plane and at least three other planes, the fit
checks the primary response at 30° against a fit to the others. The
three-order fit reports this coefficient check as a diagnostic.

## Sensing Noise Simulation And Shape Fitting

Call `statistics()` on a saved sensing measurement to inspect the local gain
matrix and zero-offset noise covariance. Pass `amplitude` if the measurement
contains several signed amplitudes.

With one shift amplitude, `build_sensing_response()` can fit the local gain
and zero-offset variance for all asterisms. With a wider capture it fits
separate responses for one and multiple NGS. The default sets are zero and
±10, ±30, ±50 and ±70 mas for one NGS, and ±20 and ±40 mas for multiple NGS.
Pass `displacement_sets` to use different measured sets. The gain is the scalar
slope fitted across the selected offsets. Centre each offset's draws on their
own mean and average their per-axis variances with equal weight per offset.

The builder streams the gain and log-variance tables and retains paired
white-noise samples for the selected offsets. Pass `magnitude_intervals`
to declare nonuniform magnitude intervals. Interpolation is supported over
measured grid cells and within the calibrated intervals.

`simulate_sensing_noise()` accepts the prepared response, physical
`SensingNoiseRequest` cases, and the fitted covariance and reconstructor models.
The configured `TelemetryCalibration` method uses the INI's history and
settling controls and infers the captured amplitudes and sampling counts.
When calling the standalone function on a wide capture, supply
`SensingCalibrationSettings` with matching `displacement`, `zero_draws`,
`gain_draws` and `block_draws`. Simulation uses
the actual reconstructed feedback matrix and the fixed-gain delayed integrator,
with one pooled mean after settling. When separate sensing responses are
available, it chooses the response and noise samples by asterism size and
samples each selected offset with equal probability. `save_sensing_noise()` and
`load_sensing_noise()` retain the histories and numerical inputs for offline
fitting. `NoiseRealizations` sets the independent histories per case, and
`NoiseFrames` sets the retained frames after `DiscardFrames`. Measured v_g supplies loop noise independently of the reconstruction
prior. Retained histories must agree with recorded covariance and means within
the captured history precision and configured reduction roundoff; empirical width need not
equal the analytical stationary width.

`build_sensing_calibration()` fits the covariance-preserving two-Gaussian shape
from all supplied case histories, balancing single- and multiple-NGS families.
It requires simulation coverage at every measured response ZA. Only the completed
response-plus-shape product is ready to save. Runtime width uses the analytical
Lyapunov covariance; the fitted mixture changes shape while preserving it.
`FixedGainIntegrator` owns filtering, state transitions and stationary
noise-command covariance. `NoiseBlurModel.otf()` requires an angular-squared
covariance and angular pixel scale as quantities.

## Fourier Centroid Error Tables

Use `fit_calibrated_fourier()` with the reader returned by
`load_telemetry_calibration()` and one Cartesian field axis in arcseconds.
The builder uses the retained paired sensing draws, the configured spot
offsets and the shared Precomputed Fourier grid. It writes `fourier.h5`
alongside the sensing manifest. The field axis may be coarser than the
captured grid. [Precomputed prediction](e2e-model.md)

## Product Persistence

The Calibrated workflow writes the [shared fitted product format](e2e-model.md#fitted-products).
Each model consists of a JSON manifest and, when needed, a separate
array file (`.npz`). The Calibrated coma coefficients fit in the manifest.
Each family saves its model using
`save_<family>_calibration()` / `load_<family>_calibration()`. Models have strict
versioned scientific schemas, canonical units, numerical settings and measured
ranges. The numerical table products use
`covariance-interpolators.npz`, `sensing-calibration-interpolators.npz`, and
`reconstructor-noise-interpolator.npz`. Each manifest records the array file’s name and SHA-256 digest. A changed array file gets a numbered filename, such as
`covariance-interpolators-2.npz`, so the previous array file stays available while
the manifest is saved. Saving identical data reuses the current named
array file. Existing manifests still load using their recorded array file filenames.
Serialize writers.
New files respect the process umask and replacement preserves file permissions.

The joint Calibrated covariance fit stores tilt-only blocks by signed
separation. The field-pair fit stores these blocks by absolute position.
Both layouts store coma terms by field pair and pack the symmetric
field-pair autocovariances. Prediction reads the packed tables directly.
The `normalized_tables` property expands each requested table for inspection.
Older dense covariance archives remain readable.

Loaders do not search native directories, infer another product generation,
extrapolate calibrated ranges or use MASTSEL as a fallback. Model state is immutable;
providers can be reused without exposing writable interpolation arrays.

## Model Files

`read_calibration_model_files()` returns the manifest and array-file paths and
checksums for one fitted product. It verifies the optional relative NPZ
`array_file` against `array_file_sha256`. JSON-only models omit both fields.
Scientific model loaders separately validate schema, units, coefficients and
ranges.

`CalibrationModelFiles.verify()` checks that the manifest and array files still
match their recorded checksums. Orchestration can retain these records and reject
changed files before execution or resume, even when paths and settings are
unchanged. A completed result remains self-contained; analysis need not reopen
those external files.

## Numerical Precision

The Python calibration loaders default to float32. The split INI's
`[settings] Precision` sets the precision unless an explicit `dtype` overrides
it in `load_telemetry_calibration()`. The example's `calibrate.py` explicitly
selects float64. Python callers can also set
`configuration.with_overrides(dtype=np.float64)`.
The configured workflows resolve this once and pass it into the shared
calculations and native conversion boundaries. The native WFS keeps its own
arithmetic. SciPy interpolation, fitting and Lyapunov solver internals may use
their required precision; callbacks, shared calculations and returned state use
the selected precision.

Standalone measurement/build operations and physical records accept keyword-only
`dtype=np.float32` or `np.float64`, including ordinary NumPy dtype/string
spellings. Other precisions are rejected. Use the same dtype for source records
and operations: promotion cannot recover values already rounded by a reader.
Sensing and covariance calibration records accept controllers from either
package and store them at the record's dtype. A float32 Hybrid record thus
converts the default float64 AO Core controller to float32.
Integer indices, counters, boolean masks and native sampling seeds retain their
nonfloating types. Population divisors, independent resets, equal realization
weights, one pooled mean, settling requirements and feedback normalization are
unchanged. Numerical checks account for dtype and operation scale separately
from physical acceptance criteria.

Primary-only covariance and coma NPZ records and fitted products use
version 2 with a precision declaration. Their three-order counterparts use
version 3. This includes generic calibration sample NPZs with six coma
components and covariance and coma measurement NPZs. The shared gridded
coma product uses a version-5 JSON manifest and a companion NPZ.
The covariance tables keep every order pairing and every cross-covariance
with tilt. Version-1 inputs remain readable. Loaders preserve stored numeric
values and leave producer precision unspecified when the manifest omits it.
Version-2 and version-3 numeric arrays must match their declared dtype. Older noise-history files
may contain float32 histories alongside float64 moments. The loader retains the
captured history precision for quantization checks.

`CovarianceFunctions`, `ReconstructorNoiseModel`, `ComaResponseModel` and
`SensingModel` offer `prepare(dtype=...)` for immutable runtime conversion.
Their producer-precision record remains unchanged, and the original file
is neither mutated nor rewritten. This conversion does not run calibration.
`grid_precision` separately retains the coarsest coordinate rounding across
conversion and save/load, so promotion keeps the original boundary queries
valid without changing the producer record. It does not permit extrapolation.

The blur fit supplies an analytic gradient to L-BFGS-B, differentiating the
broad component through the unit-covariance constraint. It retains the binned
likelihood, family weights, bounds and four starting points. Callbacks use the
selected precision; convergence status alone is not a distribution-accuracy
check, particularly for nearly Gaussian mixtures at float32.

Sensing manifests declare `centring = "pooled"`. Version 3 stores one
gain and variance response for all asterisms. Version 4 stores separate
responses in one-NGS, multi-NGS order on the final array axis. The
measurement NPZs use version 3 for multiple captured amplitudes. Noise-history
NPZs with two fitted responses use version 3 and record both displacement sets.
