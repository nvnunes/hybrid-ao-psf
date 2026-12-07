# Configuration

Choose the science HO and LO models independently. The CLI takes an INI
followed by optional `--ho-model` and `--lo-model` flags. The corresponding
Python arguments are `ho_model=` and `lo_model=`.

- For science HO, use `analytical` to predict the PSF with AO Core Full or
  `interpolated` to read `ScienceHOPSFPath`, or `p3` for single-stage
  Fourier prediction. Omit the choice to use
  `interpolated` when a science library is configured and `analytical` otherwise.
- For LO, use `analytical`, `precomputed`, or `mastsel`. Omit the choice to
  use `precomputed` when a fitted model bank is configured and `analytical`
  otherwise.

On-demand science HO uses `[sensor_science] PixelScale` in mas per pixel
and `FieldOfView` in pixels. AO Core reads the optical configuration for
`analytical` from the same INI.

Select `ho_model="p3"` or `--ho-model p3` to use stock P3 and MASTSEL
for single-stage science HO prediction. P3 uses the INI atmosphere, its
native backend, and its spectral tilt filter. Hybrid expresses the
detector image as a fraction of the full-plane flux and applies the
selected LO blur separately. With analytical or precomputed LO, P3
keeps its spectral tilt convention while AO Core uses pupil-plane tilt
in the LO calculation.

Run `hybrid-ao-psf <ini> --output <hdf5>` for one observation.
Hybrid library paths resolve relative to the INI.
The loader assembles each model's INI coordinates into Cartesian `(x, y)` rows
for `HybridRequest.science_positions` and `HybridRequest.ngs_positions`.

## Prediction Precision

Use CLI `--precision` or Python `dtype` when loading the prediction model.
CPU prediction defaults to `float64` for all models. Set `--precision float32`
or `dtype=np.float32` to use single precision. Standalone
`run_configuration(..., dtype=...)` passes the selection to the model. Loaded
providers use the model dtype and preserve their saved producer precision.
Use [calibration settings](calibration.md#numerical-precision) to choose the
precision of a calibration run.

## Diagnostics

Use `--diagnostics validation` to save covariance and PSD checks or
`--diagnostics debug` to include intermediate data. The default is `none`.
See [Engine diagnostics](engine.md#diagnostics) for the available fields.

## MASTSEL Configuration

Existing MASTSEL sections retain their familiar names and fields. The separate `[hybrid]` section owns
file selection, resolved high-order inputs, and engine
policy.

### Hybrid Section

The `[hybrid]` section requires:

| Field | Meaning |
| --- | --- |
| `ScienceHOPSFPath` | Science HO PSF library path |
| `NGSMetricsPath` | NGS HO PSF metric library path |

Input paths resolve relative to the INI file and must exist when the
configuration is loaded.

In `[sources_LO]`, supply one `Magnitude` per NGS and a `MagnitudeZeropoint`
in photons per square metre per second before the aperture.
Hybrid converts magnitudes to effective WFS photon rates using the MASTSEL
telescope diameter and lenslet count. A legacy INI with `ngs_flux_photon_per_s`
supplies effective rates directly. The INI loader converts them to equivalent
magnitudes using the reference zeropoint of `1e10 photon / (m2 s)`.

`non_psd_policy` is optional and defaults to `error`. The other accepted value
is `clip`.

The loaded science-PSF file owns the PSF pixel scale. Hybrid AO PSF uses
that scale for Ctot blur and preserves it in the result metadata; it does not
relabel or resample the provider output. The retired `pixel_scale_mas` Hybrid
option is rejected so a stale configuration cannot silently imply otherwise.

### MASTSEL-Owned Inputs

The loader reads the following MASTSEL fields to construct the canonical
request:

| Section and field | Request value |
| --- | --- |
| `telescope.ZenithAngle` | Scalar zenith angle in degrees |
| `sources_science.Wavelength` | One science wavelength in metres |
| `sources_science.Zenith`, `Azimuth` | Science polar coordinates in arcseconds and degrees |
| `sources_LO.Zenith`, `Azimuth` | Active-NGS polar coordinates in arcseconds and degrees |

The two polar coordinate pairs are converted to Cartesian arcsecond vectors
before `HybridRequest` is constructed. All other non-Hybrid sections and
values remain MASTSEL-owned configuration and are retained for engine use.
The engine reads the positive scalar `RTC.SensorFrameRate_LO` from the effective
MASTSEL configuration and applies it to each active NGS. An optional
`[telescope] windPsdFile` uses native MASTSEL path resolution, including
`aoSystem/` and `tiptop/` package paths and working-directory-relative files.
The resolved wind PSD participates in the prediction checksum.

### Example Shape

```ini
[telescope]
ZenithAngle = 30.0

[sources_science]
Wavelength = [1.65e-6]
Zenith = [0.0]
Azimuth = [0.0]

[sources_LO]
Wavelength = [710e-9]
Zenith = [30.0, 30.0, 30.0]
Azimuth = [0.0, 120.0, 240.0]
Magnitude = [14.0, 15.0, 16.0]
MagnitudeZeropoint = 1e10

[RTC]
SensorFrameRate_LO = 500.0

[hybrid]
ScienceHOPSFPath = products/science.pkl
NGSMetricsPath = products/ngs-metrics.pkl
non_psd_policy = error
```

This abbreviated example omits other MASTSEL sections required by real engine
execution. Hybrid AO PSF passes those sections through its owned translation
boundary rather than reclassifying them as Hybrid fields.

### Executable Sample

The repository's `examples/mastsel/hybrid.ini` contains a complete small
MASTSEL configuration. Run these commands from the repository root.

```bash
./.conda/bin/python examples/interpolation/generate_synthetic_ho_psfs.py \
  --output examples/interpolation/samples
./examples/mastsel/run.sh
```

The runner builds `science.pkl` and `ngs-metrics.pkl` in
`examples/mastsel/products/` and writes `examples/mastsel/results/hybrid.h5`.
To use your own PSFs, set the
builder's input paths in the run script to directories in the
[example PSF library format](interpolation.md#example-psf-libraries).
The sample is also the Python-and-CLI real-MASTSEL end-to-end verification route.

## Precomputed Configuration

Set the fitted model and interpolator paths in `[hybrid]`. The example uses
the files written by E2E calibration. Specify science and NGS positions in
`[sources_science]` and `[sources_LO]`. [Precomputed prediction](e2e-model.md)

```ini
[telescope]
ZenithAngle = 20

[sources_science]
Wavelength = [2.179e-6]
Zenith = [0.0, 36.0, 60.0]
Azimuth = [0.0, 0.0, 0.0]

[sources_LO]
Zenith = [30.0, 30.0, 30.0]
Azimuth = [0.0, 120.0, 240.0]
Magnitude = [15.0, 16.0, 17.0]

[hybrid]
ScienceHOPSFPath = products/science.pkl
NGSMetricsPath = products/ngs-metrics.pkl
PrecomputedModelPath = products/models
```

Give `Zenith` (field radius) in arcseconds, `Azimuth` and telescope
`ZenithAngle` in degrees, and `Wavelength` in metres. AO Core converts the
positions to Cartesian coordinates for `HybridRequest`. Each source section
requires a `Zenith` and `Azimuth` for each position. Supply one `Magnitude` in `[sources_LO]`
per NGS in the fitted photometry convention. The science wavelength and
telescope zenith angle are also required.
`NonPSDPolicy` defaults to `error`
and does not accept `clip` on this path. MASTSEL settings, external flux and
zeropoint inputs are not used. Unsupported `[hybrid]` fields raise.

A shared INI uses one `ScienceHOPSFPath` for both Analytical and Precomputed inputs.
`PrecomputedModelPath` points to an Analytical or Calibrated directory
containing `reconstructor.json`, `covariance.json`, `coma.json` and
`sensing.json`. Pair it with the matching `NGSMetricsPath` library. The
provider uses the controller and photometry settings saved with the fitted models.
The recorded `E2ECalibratedModelPath` spelling is accepted for existing runs.

Set `NoiseModel = gaussian` for Single Gaussian. Set `NoiseModel = fourier`
to use `fourier.h5` beside the sensing manifest.
Hybrid reads the neighboring packed tables for each guide star. AO Core
restores the angular scale from the fitted sensing variance. Fourier
requires square science PSFs. Saved Fourier results support `none` and
`validation` diagnostics.
If `NoiseModel` is omitted, Hybrid selects Fourier when `fourier.h5` is
present and Single Gaussian otherwise.
The requested wavelength, ZA, directions, magnitudes and feedback strengths
must lie within the applicable provider/product supports.

### Executable E2E-Calibrated Example

Generate the sample PSFs and run the example from the repository root.

```bash
./.conda/bin/python examples/interpolation/generate_synthetic_ho_psfs.py \
  --output examples/interpolation/samples
./examples/e2e-calibrated/run.sh
```

The runner works from `examples/e2e-calibrated/`. It builds the PSF
interpolators, then runs the following commands.

```bash
bin=../../.conda/bin
"$bin/python" generate_synthetic_telemetry.py hybrid.ini --output products/telemetry
"$bin/python" calibrate.py hybrid.ini --input products/telemetry --output products/models
"$bin/hybrid-ao-psf" hybrid.ini --lo-model precomputed --precision float64 \
  --output results/hybrid.h5 --diagnostics debug --overwrite
```

The calibration and prediction commands share `hybrid.ini`. Pass the HDF5
telemetry directory with `--input` and the fitted-model directory with
`--output`. See [HDF5 Telemetry](calibration.md#hdf5-telemetry) for the
filenames and system settings. The reader takes the grid axes and measurement
counts from the telemetry.

The generation script defines the synthetic zenith angles, field radius and
photon zeropoint. Prediction uses the fitted models and `NGSMetricsPath`
in `hybrid.ini` and writes `results/hybrid.h5`.

To substitute your own captured files, follow
[Calibration From HDF5](calibration.md#calibration-from-hdf5).

## Analytical Configuration

Select `analytical` on the command line and provide standard AO Core physical sections
for the telescope/pupil, atmosphere, HO/LO sources, lenslet geometry, LO
detector, common DM, RTC and fitting field. The common HO correction uses
`TomographicRegularizationFloor` and `ReconstructionRegularization` from
`[sensor_HO]` when supplied. Supply either one `Magnitude` per NGS in `[sources_LO]` or one
`NumberPhotons` per NGS in `[sensor_LO]`. `NumberPhotons` gives the incident
photons per frame at the LO detector. Include `MagnitudeZeropoint` in
`[sources_LO]` for magnitude conversion and the saved asterism metadata.

```ini
[sources_LO]
Zenith = [10, 20]
Azimuth = [0, 180]
Wavelength = [710e-9]
Magnitude = [12, 14]
MagnitudeZeropoint = 1e10

[hybrid]
ScienceHOPSFPath = science.pkl
NGSHOPSFPath = ngs.pkl
NoiseModel = sampled
```

Use `load_model_configuration(path, lo_model="analytical", dtype=...)` to resolve model
settings independently of an observation. For the standalone INI and CLI
workflow, provide the science and NGS HO files. For Python, pass a resolved
AO Core `ho_configuration` to `load_model()` and call `simulate()` to
generate images for any omitted `ScienceHOPSFPath` or `NGSHOPSFPath`.
Supply the shared physical AO settings, `MagnitudeZeropoint`, observation
coordinates, guide photometry and science wavelength for either route.
Both PSF paths accept an interpolator or an
[HDF5 PSF library](interpolation.md#hdf5-psf-libraries). With a library,
the requested positions, wavelength and zenith angle must be stored in the file.

`MagnitudeZeropoint` is the pre-aperture zero-magnitude photon rate per square
metre per second. AO Core applies telescope area scaling and the configured
LO frame rate when converting magnitudes. Explicit `NumberPhotons` values
enter the detector calculation directly. Paths resolve relative to the INI.
Shared source sections provide observation coordinates and wavelengths.
Sampled Centroid Error is the default. Set `NoiseModel = gaussian` to use
Single Gaussian blur. Set `NoiseModel = fourier` and a positive
`FourierFrequencyBand` to build and apply a fresh Fourier table per guide
star in memory. The band is normalized by the centroid-error SD and
applies to each frequency axis. Precomputed prediction reads its band
from `fourier.h5`.

`OneNGSDisplacements` defaults to `[0, 10, 30, 50, 70]` and
`MultiNGSDisplacements` to `[20, 40]`, in mas. Each nonzero magnitude generates
positive and negative offsets on both axes. A configured zero contributes one
zero offset; the default multi-NGS set contains none. These sets
control the sensing-response calculation, separately for one and multiple NGSs.
See [Analytical prediction](analytical.md) for physical requirements
and calculation precision.
