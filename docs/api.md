# API Guide

This guide defines the supported public Python surface of Hybrid AO PSF.

## Requests And Providers

`HybridRequest` describes the observation. Its
keyword-only inputs use Astropy quantities. Supply `science_positions` and
`ngs_positions` as angular arrays of shape `(N, 2)`, with an `(x, y)` pair per
row. Supply the WFS-effective photon rate as `ngs_flux` in `photon / s`, or
supply `ngs_magnitude` in `mag`. Give one value per NGS in the same order.
Array inputs are read-only copies that retain supplied physical units and
floating precision. Set prediction precision when loading or constructing the
model. MASTSEL and the precomputed path prepare physical inputs at the model dtype.
The analytical path uses float64 for physical inputs and calculation.

`DEFAULT_LO_MODEL` is the model name for callers that make model selection optional.
Its value is `"mastsel"`.

Pass a `MastselPsfModel` or `AOCorePsfModel` as `lo_model`
to `simulate()`.
`MastselPsfModel` holds the INI text, NGS metric provider, non-PSD policy and
optional covariance correction. For magnitude inputs, configure the model
with a positive `ngs_magnitude_zeropoint` in `photon / (m2 s)`. The engine uses
`telescope.TelescopeDiameter`, the first `sensor_LO.NumberLenslets` value,
and `RTC.SensorFrameRate_LO` with `ao_core.photometry` to calculate
WFS-effective photon rates once before calling MASTSEL.

For a MASTSEL observation, pass an optional `ao_core.models.config.AtmosphereConfig`
as `HybridRequest.atmosphere`. The model applies the supplied fields and observation
geometry to a fresh copy of its parsed INI. Omitted fields use the base values.
A supplied Fried parameter takes precedence over seeing.

The precomputed path takes magnitudes and uses the saved NGS metrics and photometry.
Coordinates, Ctot axes, and PSF image orientation follow the
[coordinate contract](architecture.md#coordinate-and-image-orientation).

To reuse a science HO library, supply `science_psfs` implementing `PsfProvider`
when constructing the model and call `simulate(request, lo_model=model)` for
each observation. To override that source for one observation, call
`simulate(request, science_psfs=provider, lo_model=model)`. A `MastselPsfModel`
accepts `ngs_metrics` implementing `PsfMetricProvider`. Use
`MastselPsfModel.from_metric_file()` to have the model load a saved interpolator
and evaluate it at each observation’s active NGS positions. These contracts
define the requested coordinates and the returned images or metrics.
The source of the data belongs to the implementation. Both contracts expose
`evaluate()` for requested coordinates. Build or load an interpolator, then
evaluate it directly or pass it to `simulate()`.

`ScienceHoPsfInterpolator` supplies interpolated images. `PsfLibrary` supplies exact
images from an HDF5 library. `PsfFileProvider` supplies saved images through a
caller-supplied reader. All return `PsfPrediction` with pixel scale and physical
metadata.
`NgsHoPsfMetricInterpolator` returns `PsfMetricPrediction`.
See [Interpolation products](interpolation.md) for building interpolators
and reading saved PSFs.

## E2E Calibration

Use `load_telemetry_calibration(ini, telemetry_directory)` for saved HDF5
telemetry. Python callers can also construct `TelemetryCalibration` with file paths
and system settings. Subclass `E2ECalibration` to supply live native
measurements. Both workflows build from reusable measurement records and
save explicitly.
See [Calibration](calibration.md#calibration-from-hdf5) for the file-backed
workflow, physical conventions and model contracts.

## AO Core PSF Model

Use `load_model_configuration()` and `load_model()` to construct a
`AOCorePsfModel`. The `analytical` selector calculates the inputs from NGS HO
images and the physical system. The `precomputed` selector evaluates fitted
products and NGS HO metrics.

Call `model.predict()` for the low-order displacement distribution.
`diagnostics_level="debug"` retains the NGS inputs, control solution and
intermediate covariance terms. Call `simulate()` to apply the distribution to
the science PSFs. [Analytical prediction](analytical.md) ·
[Precomputed prediction](e2e-model.md)

## Results

`HybridResult` returns the ordered Cartesian science `positions`, final
science `psfs` and radial `jitter`. Row `i` identifies the same field point
in all three. Its physical `metadata` is an `ao_core.stats.PsfMetadata` record
accepted by the `ao_core.stats` measurement functions. The arrays are
read-only and retain the simulation precision. The PSF pixels keep the
science HO flux scale. Use `result.full_flux` as the denominator when a
metric requires fractions of the full-plane flux.

Use `requested_outputs` to request any `HybridOutput` independently of diagnostics.

```python
result = simulate(
    request,
    lo_model=model,
    requested_outputs=("psfs_ho", "displacement_distribution", "error_breakdown"),
)
```

- `psfs_ho` contains the science images before low-order blur, on the same grid as `psfs`.
- `displacement_distribution` is the angular distribution used to blur those images.
- `error_breakdown` is available for Analytical and Precomputed predictions. It
  contains `tilt_anisoplanatism`, `temporal_tilt`, `ho_tilt`, and `wfs_noise` as
  radial variance contributions in mas². The temporal and HO contributions
  can be negative. The four values sum to `jitter**2` at each science position
  within numerical precision.

The optional fields default to `None`. `simulate_configuration()` accepts the
same `requested_outputs` argument. AO Core computes the requested error budget as
part of the observation's CLTC solve.
The optional science outputs are available in memory. See
[Result files](results.md) for the persisted quantities.

Optional `diagnostics` provide validation and debug information
from the low-order calculation. See [Engine diagnostics](engine.md#diagnostics)
for the data provided at each level. A batch workflow can declare its fields before running the first observation:

```python
from hybrid_ao_psf import diagnostic_values, load_model_configuration

configuration = load_model_configuration("hybrid.ini", lo_model="analytical")
fields = configuration.diagnostic_fields("debug")
# After simulating a row:
values = diagnostic_values(result.diagnostics, fields=fields)
```

The values use active guide stars in observation order. A fixed-slot writer
reshapes each combined tilt axis of length `2 * active_ngs` into
`(active_ngs, 2)` wherever the field declares `("num_ngs", 2)`. It scatters
each `num_ngs` dimension into the row's active slots and fills unused
floating-point slots with NaN. This applies to both axes of an NGS covariance
matrix. Passing `fields` to `diagnostic_values()` pads shorter numerical
displacement histories with trailing NaNs to the declared batch length. A standalone result saves its retained numerical samples. Saved Fourier
results support `none` and `validation`. [Result files](results.md#diagnostics)

Use `run_configuration()` to run and save an INI observation with its inputs.
Use `save_result()` to save the science output and diagnostics of a
`HybridResult`, and `load_result()` to read them back. See [Standalone HDF5 results](results.md).

## Simulation

Call `simulate(request, lo_model=model)` with a bound science provider. A
model constructed without one can take `science_psfs=provider` in
`simulate()`. With `AOCorePsfModel`, pass a resolved AO Core
`ho_configuration` to `load_model()` to calculate HO images whose provider
is omitted. Hybrid binds the sources and calls AO Core for prediction,
then adapts the covariance, jitter and diagnostics to `HybridResult`.

With Analytical or Precomputed inputs, pass whole-frame
durations up to 20 s to `simulate(exposures=...)` and read
`result.uncertainty` in memory. AO Core uses the same mean PSFs and solved
LO control for every requested duration. Supply the physical inputs in
the model INI or as `ho_configuration` when loading the model. The temporal
calculation requires an even, centred binary pupil grid, the atmosphere,
four finite laser beacons, matching HO and LO frame cadence, and
geometrically centred science PSFs.
For an INI, use `[sensor_HO] TipTiltRemoval = pupil_fit`. For an explicit
`ho_configuration`, set `tilt_removal="pupil_fit"` and
`detector_origin="geometric"`. For precomputed predictions,
match the physical atmosphere and LO frame rate to the fitted products,
and the science PSF diameter to the physical configuration.
An active modal science mirror loop requires unit gain and one frame of delay. [Ctot and diagnostic policies](engine.md)

For Analytical or Precomputed LO, pass a caller-owned
`ao_core.models.RamCache` or `ao_core.models.DiskCache` to
`load_model(configuration, cache=cache)`. Both `simulate()` and
`simulate_batch()` reuse compatible preparation through that cache.
Give concurrent workers separate `DiskCache` instances with the same
directory and budget. Use an owner-controlled directory with trusted files
on a POSIX filesystem. [AO Core disk cache guide](https://github.com/nvnunes/ao-core/blob/main/docs/scientific-models.md#sharing-preparations-across-workers)

Calculated
guide-star solutions can be reused when workers load the same NGS PSF
file revision. Batch preflight applies its own execution buffer budget.

Use `simulate_batch()` for observations at the same zenith angle with
one loaded `AOCorePsfModel`. Each request supplies its own asterism,
science positions and wavelength. The science source options are the same
as for `simulate()`. When supplied, a shared science provider receives one
query per wavelength for all distinct science positions in the batch.
Its images share a detector grid, pupil and full-plane flux within each wavelength. Pass one whole-frame
duration vector per request to return `HybridResult.uncertainty`.
The longest exposure in the original request sets the sampling grid and
Fourier period, so a shorter exposure can have a different variance than in a
standalone `simulate()` call. The duration limits, diagnostics and output
options follow `simulate()`. Fitted debug output adds a lookup per
distinct asterism.

```python
from astropy import units as u

from hybrid_ao_psf import simulate_batch

results = simulate_batch(
    (first_request, second_request),
    lo_model=model,
    exposures=([0.002, 3.0] * u.s, [3.0] * u.s),
)
```

Results follow request order. Hybrid binds the shared providers and
AO Core schedules the predictions. The normal `simulate()` entry
point also supports MASTSEL.

`simulate_batch()` uses a 4 GB (4,000,000,000 bytes) default budget for
AO Core's estimated execution arrays and results. Override it with a positive
integer `max_buffer_bytes`. An oversized batch raises `MemoryError` before
prediction and reports the estimate and limit. Callers choose how to group
their requests.

Declare the science provider's `psf_shape` as a
(rows, columns) tuple if its images exceed the configured detector or the
detector field of view is unavailable. The layout bounds the images at
every wavelength. An oversized returned image raises `ValueError`. Allow
headroom for loaded products, provider-sized inputs and numeric library overhead.

### Covariance Corrections

Set `MastselPsfModel.ctot_correction` to a `HybridCtotCorrection` to replace the
field-wide baseline covariance before conditioning and Gaussian blur. The callable receives
`(Nscience, 2, 2)` unconditioned Ctot in `nm2` and a `HybridCtotContext`.
Return a new Quantity convertible to `nm2` with the same shape/order, or `None`
for no change. Do not mutate inputs. Exceptions propagate; the engine still owns
PSD conditioning, convolution and all result diagnostics.

The context contains the observation request, NGS metrics, angular-to-wavefront
scale, LO frame rate, and the zeropoint used for magnitude inputs. It supplies
the configured numeric loop gain and delay. Automatic gain is reported as
`None`. The required statistics give read-only Css, Cas, centre Cas,
science-position reconstructor blocks, and filtered NGS measurement-noise
covariance for fixed gain. Covariances are in `nm2`, axes are interleaved NGS
`(x, y)`, and reconstructors are dimensionless.

This example doubles Ctot using the providers and request from a combined INI.
First generate the PSFs and build the interpolators for the
[MASTSEL example](configuration.md#executable-sample).

```python
from hybrid_ao_psf import (
    HybridCtotCorrection,
    MastselPsfModel,
    load_configuration,
    load_psf_interpolator,
    simulate,
)

configuration = load_configuration("examples/mastsel/hybrid.ini", lo_model="mastsel")
correction = HybridCtotCorrection(apply=lambda ctot, context: 2 * ctot)
model = MastselPsfModel.from_metric_file(
    mastsel_ini=configuration.mastsel_ini,
    ngs_metric_file=configuration.ngs_metric_file,
    science_psfs=load_psf_interpolator(configuration.science_psf_file),
    dtype=configuration.dtype,
    ngs_magnitude_zeropoint=configuration.ngs_magnitude_zeropoint,
    non_psd_policy=configuration.non_psd_policy,
    ctot_correction=correction,
)
result = simulate(configuration.request, lo_model=model)
```

A correction can keep its input paths in the `HybridCtotCorrection.input_files`
mapping. The correction is configured through the Python API.

Use `blur_psfs_with_ctot()` for externally supplied PSFs with symmetric,
already-conditioned wavefront Ctot in square nanometres. Supply the angular
pixel scale and the angle-to-wavefront conversion. The result uses the
selected `dtype`, which defaults to float32. Pass `dtype=np.float64` for
float64 calculations and results. The finite-field blur retains the flux
inside the crop and rejects materially non-PSD covariance.

`image_plane_gaussian_otf()` takes pixel-space covariance and constructs a
Gaussian OTF at the requested precision (float32 by default).
`apply_finite_fov_otfs()` applies a matching OTF cube to PSFs in place.
OTF shapes are twice the retained PSF
height and width; both operations use NumPy's unshifted FFT convention. The
application crops and clips numerical negatives without renormalizing flux.

## Configuration

`load_configuration(ini, lo_model=…)` reads one model-specific INI and returns
`HybridConfiguration`. It resolves model and library paths relative to the INI
and converts the polar source positions to a Cartesian observation request. See
[Configuration](configuration.md) for the field contract.

`load_model(configuration, precision=...)` uses the configured input libraries
and the selected model. A resolved `ho_configuration` allows AO Core to
generate missing science or guide-star HO images. Reuse the loaded model
for successive calls to `simulate(request, lo_model=model)`. Each call
solves LO for its observation. The CPU default is `configuration.dtype`.
For `AOCorePsfModel`, `load_model(configuration, backend="mps")`
passes MPS to AO Core and uses float32. An explicit `precision` on MPS must
be float32. MASTSEL uses CPU.

Use `load_model(configuration, loading="eager")` to keep the fitted Fourier
coefficients in memory. The default, `loading="ondemand"`, reads the
required Fourier chunks during prediction. Both modes load all other inputs
the same way.

Load the model configuration once with
`load_model_configuration(ini, lo_model=…)`, then call
`model = load_model(configuration)`. Use `simulate_batch(requests, lo_model=model)`
for compatible observations using `AOCorePsfModel` and `simulate(request, lo_model=model)`
for one observation. For MASTSEL and the analytical path, set
`MagnitudeZeropoint` in `[sources_LO]`.
The analytical path exposes this value on the bound model
as `fixed_ngs_magnitude_zeropoint`. The source can be an INI path or an
AO Core `IniSource` containing the stored text, its parser and the original
path for relative references. Set the library paths in the INI. Relative paths
for Hybrid libraries resolve against its directory. The optional MASTSEL wind
PSD follows the native resolver. Pass `dtype` to select a different precision.
`configuration.validate_prediction_inputs()` opens the science and NGS
interpolators and checks their formats. `load_model(configuration)` also
prepares model state, including the four fitted E2E products where applicable.
Providers check observation coverage during evaluation.

For resumable runs, save `configuration.prediction_inputs_checksum()` with the
INI. Compare it against a freshly loaded configuration before binding a new
model on resume. The checksum covers the science and NGS files, plus the
selected model's wind PSD, sampled pupil, or fitted calibration products.
The fitted inputs include `fourier.h5` when Fourier is selected. Keep these
inputs stable during the run.
For each selector, `configuration.diagnostic_fields(level)` supplies the pre-run field declarations.

`simulate_configuration()` loads the selected model and providers and
returns the in-memory result. `run_configuration()` also writes the HDF5
file and is the operation used by the CLI.

## Standalone Execution

Run one INI directly:

```bash
hybrid-ao-psf path/to/simulation.ini --lo-model mastsel --output results/hybrid.h5
```

Supply the required HDF5 destination with `--output` on the CLI or
`output=` in `run_configuration()`. Relative destinations resolve against the
working directory.
Pass `--overwrite` to replace an existing result.
Use `--diagnostics debug` to include intermediate data. For Python calls, pass
`diagnostics="debug"` to `simulate()`, `simulate_configuration()` or
`run_configuration()`. The default is `none`.
The command calls `run_configuration()`, which captures the extra file
fields during the same calculation that produces the in-memory result.

Analytical and Precomputed LO runs can share preparation across invocations
with an AO Core disk cache. Set cache defaults in the nearest
`.hybrid-ao-psf.toml` in the working directory or its parents.

```toml
[cache]
ram_bytes = 4_000_000_000

[[cache.paths]]
path = "/local/ao-cache/shared"
retention = "readonly"

[[cache.paths]]
path = "/local/ao-cache/run"
retention = "lru"
max_disk_bytes = 8_000_000_000
```

AO Core searches disk paths in list order after checking RAM. A
`readonly` path reads an existing directory. At most one path can be writable.
Writable paths use `warmup` or `lru` and require `max_disk_bytes`.
Eligible entries spill to that path when evicted from RAM or when larger
than the RAM budget. [AO Core disk cache guide](https://github.com/nvnunes/ao-core/blob/main/docs/scientific-models.md#sharing-preparations-across-workers)

Override the disk path list by repeating `--disk-cache PATH RETENTION
[MAX_BYTES]` in lookup order. Supply the byte limit for each writable path.

```bash
hybrid-ao-psf path/to/simulation.ini \
  --output results/hybrid.h5 \
  --disk-cache /local/ao-cache/shared readonly \
  --disk-cache /local/ao-cache/trial lru 8000000000
```

Relative TOML paths resolve from the defaults file. Relative CLI paths
resolve from the working directory. `--ram-cache-bytes` overrides the RAM
budget independently. The default for disk-backed runs is 4 GB, and zero
sends eligible entries directly to the writable disk path.

For one LRU path, `disk_path` and `disk_bytes` are shorthand in TOML, with
matching `--disk-cache-path` and `--disk-cache-bytes` flags. Supply both
values after overrides and use one disk configuration form per source.
On its own, `--ram-cache-bytes` enables a cache for the current process.
With no cache settings, the CLI runs without a cache. A MASTSEL invocation
with cache settings raises an error.

A defaults file can also set execution options. For example, a benchmark
folder can select MPS and save validation diagnostics.

```toml
[execution]
backend = "mps"
precision = "float32"
diagnostics = "validation"
```

Override these settings with `--backend`, `--precision` and `--diagnostics`.
The backend defaults to CPU. Precision defaults to float64 on CPU and
float32 on MPS. MASTSEL requires CPU, and MPS requires float32. Diagnostics
default to `none`.

Package version inspection is available:

```python
import hybrid_ao_psf

print(hybrid_ao_psf.__version__)
```

See the [generated reference](reference/api.md) for the current root API.
