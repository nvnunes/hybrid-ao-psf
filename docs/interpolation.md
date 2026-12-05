# Interpolation Products

Hybrid AO PSF provides interpolators for PSF images and measured PSF metrics.
Both accept samples from science or NGS directions.

## PSF Images

`PsfSamples` holds a PSF cube or a stack of cubes and their physical
metadata. Each cube contains all field points for one wavelength and zenith
angle. Its shape is `(field_points, rows, columns)`. A stack has shape
`(cubes, field_points, rows, columns)`.
`build_psf_interpolator()` produces a read-only
`PsfInterpolator`. Call its `evaluate()` method to obtain a `PsfPrediction`.
Image and metric providers use this same method interface.

```python
from hybrid_ao_psf import build_psf_interpolator

psfs = build_psf_interpolator(samples)
prediction = psfs.evaluate(x=x, y=y, wavelength=wavelength, zenith_angle=zenith_angle)
```

The default method fits a regular linear grid. Choose `method="joint_rbf"`
to fit field positions and airmass together at one wavelength. Choose
`method="spatial_rbf"` to fit field positions and interpolate linearly in
airmass and wavelength. RBF methods accept paired field samples and fit
thin-plate spline weights with a linear polynomial and zero smoothing.
Evaluation uses the bounding ranges of the sampled field, airmass and
wavelength. Pixel scale varies linearly over the sampled physical axes.

`save_psf_interpolator()` writes a versioned pickle with identity
`hybrid_ao_psf_science_ho_psf_interpolator`. Version 3 stores the fitted linear
grid. Version 4 stores the RBF method, source cubes, fitted weights and physical
metadata. `load_psf_interpolator()` opens both versions for immediate evaluation.

Set `full_flux` when building an interpolator to record the shared full-plane
flux paired with the input pixels. The pickle stores it in
`metadata["full_flux"]` and `evaluate()` returns it with the interpolated
pixels. The builder defaults to 1.0. Loading files without this metadata
also assigns 1.0.
PSF images and metrics use float32 by default. Pass `dtype=np.float64` to
`build_psf_interpolator()` when source precision must be retained,
for example for fixed-spot WFS calibration. Both stored grids and provider
predictions preserve the chosen precision; no flux normalization is applied.
`PsfPrediction` and `PsfMetricPrediction` also accept an explicit
`dtype` for custom providers. Metric measurement and interpolation accept
the same option, including the `ao_core.stats` measurement step.

Choose precision with `dtype` when building or loading an interpolator.
Loading without `dtype` preserves stored precision. The interpolator retains
`grid_precision`, the coarsest precision used for its coordinates, so coordinate
validation allows rounding at grid boundaries. Hybrid applies
the model dtype internally without changing the caller's provider.

Source images must follow the [coordinate and image orientation contract](architecture.md#coordinate-and-image-orientation);
interpolation does not rotate or flip their pixels.

## HDF5 PSF Libraries

A PSF library serves saved images at their observing coordinates. Use the same
file format for science and NGS images. In an INI, set `ScienceHOPSFPath` or
`NGSHOPSFPath` to the library. Python callers can open it with `PsfLibrary(path)`
and call `evaluate()`. A missing or ambiguous match raises an error.

Write libraries with `save_psf_library(samples, path)`. Each `PsfSamples` set
can have its own field grid. The images share dimensions, telescope diameter
and pupil. The library retains the image flux. For NGS HO sensing, pixels are
fractions of incident photons and the image sum can be below one.

The root attributes are `kind = "psf-library"`, integer `version = 1`, and
`grid_precision` (`float32` or `float64`) for coordinate roundoff. Each image
and its lookup values share one row index.

| Dataset | Shape | Meaning |
| --- | --- | --- |
| `psfs` | `(image, y, x)` | Saved pixels as float32 or float64 |
| `x`, `y` | `(image,)` | Cartesian field coordinates in arcseconds |
| `zenith_angle` | `(image,)` | Zenith angle in degrees |
| `wavelength` | `(image,)` | Wavelength in micrometres |
| `pixel_scale` | `(image,)` | Pixel scale in milliarcseconds per pixel |
| `tel_diameter` | scalar | Telescope diameter in metres |
| `tel_pupil` | `(y, x)` | Dimensionless pupil |

Columns increase towards +x and rows towards +y. A request returns images in
the order given and requires a common pixel scale. The reader loads the lookup
once and reads the selected images on demand.

The Analytical example reuses the synthetic FITS cubes and runs both
conversions before calling the standalone CLI. To convert a directory of
FITS cubes yourself, run this from the repository root.

```bash
./.conda/bin/python examples/interpolation/build_psf_library.py \
  examples/interpolation/samples/ngs-psfs --output examples/analytical/products/ngs.h5
```

See [FITS cubes](#example-psf-libraries) for the input image extensions and header fields.

## PSF Files

`PsfFileProvider` supplies existing PSFs through the same `PsfProvider`
contract as the image interpolator. Supply a sequence of file paths and a
reader returning `PsfSamples`. The reader owns the file format, physical units,
and image orientation. The example FITS reader is
`read_psf_samples()` in `examples/interpolation/psf_fits.py`.

```python
from pathlib import Path

from hybrid_ao_psf import MastselPsfModel, PsfFileProvider, simulate
from psf_fits import read_psf_samples

science_psfs = PsfFileProvider(
    files=sorted(Path("samples/science-psfs").glob("*.fits")),
    reader=read_psf_samples,
)
model = MastselPsfModel(mastsel_ini=ini_text, ngs_metrics=ngs_interpolator)
result = simulate(request, science_psfs, lo_model=model)
```

The `psf_fits` import in this example is available when running from
`examples/interpolation`. Each prediction reads the supplied files and returns
saved images matching the wavelength, zenith angle, and field coordinates in
request order. Coordinate comparison allows numerical rounding. A missing or
duplicate match raises an error. All images returned by one call must share
image dimensions, pixel scale, and telescope aperture. The constructor
accepts `dtype`; Hybrid applies its model dtype internally.

After running the MASTSEL example, compare file and interpolator predictions
at saved coordinates from the repository root.

```bash
./.conda/bin/python examples/interpolation/compare_psf_sources.py \
  --configuration examples/mastsel/hybrid.ini \
  --science-psfs examples/interpolation/samples/science-psfs \
  --science-interpolator examples/mastsel/products/science.pkl \
  --ngs-metrics examples/mastsel/products/ngs-metrics.pkl
```

The comparison uses one request with both sources and checks the input images,
physical sampling, final Hybrid PSFs, and low-order covariance.

## PSF Metrics

Use `build_psf_metric_interpolator_from_psfs()` to measure EE, FWHM and
Strehl and fit a metric provider in one call. To retain the measurements or
use a specific PSF measurement method, call `measure_psf_metrics()` first. Pass its
`PsfMetricSamples`, or measurements from another source, to
`build_psf_metric_interpolator()`.

The resulting `PsfMetricInterpolator` evaluates field coordinates and, when
sampled, airmass. Wavelength enters the measurement. The builder selects
linear interpolation for a complete rectangular field grid and a scaled
thin-plate-spline RBF with a linear polynomial for scattered field samples.
`rbf_smoothing` defaults to 0.05. Set it to zero to interpolate the supplied
metric values at the sample positions. The read-only `interpolation_type`
records the selected method. Grids, RBF evaluators and coordinate scaling are
private interpolation data; callers use the provider's `evaluate()` operation.
Duplicate field points or zenith-angle samples are rejected before fitting, and
evaluation outside the sampled region is rejected.

The internal RBF data stores `coordinate_mean` and `coordinate_scale`, the
mean and standard deviation of each coordinate. `varying_axes` selects the
coordinates with nonzero spread. Fitting and evaluation subtract the means
and divide by the scales on those axes.

PSF metric files use version-4 pickles with identity
`hybrid_ao_psf_ngs_ho_metric_interpolator`. They store the selected type, interpolation
data, units and precision. Loading preserves the saved fit; it does not select
another method or refit the samples. RBF files retain ready-to-evaluate SciPy
evaluators protected by a read-only wrapper. Both interpolator families must come
from trusted sources because pickle reconstruction can execute Python code.

## Example PSF Libraries

`examples/interpolation/generate_synthetic_ho_psfs.py` writes the HO PSF
libraries to the `science-psfs` and `ngs-psfs` directories. Science has one
FITS cube per zenith angle and wavelength. NGS has one FITS cube per zenith
angle at the sensing wavelength. The synthetic images mix an annular-aperture
diffraction core with a Moffat halo. One science model fits all science
cubes jointly, and one NGS model fits all NGS cubes jointly. Both the core
fraction and halo FWHM depend on airmass and vary linearly with field radius
from the centre to 60 arcsec. The science core fraction also depends on
wavelength. The core and saved pupil use the same central obstruction.
Both libraries use the same rectangular field grid. Points farther than
60 arcsec from the centre use the fitted values at 60 arcsec. Each saved
image is normalized to unit sum.

`examples/interpolation/build_interpolators.py` reads the FITS cubes in each
directory and gets their zenith angles and wavelengths from the primary headers.
Each primary HDU stores a PSF cube.
The `XFIELD` and `YFIELD` image extensions give the Cartesian coordinates
in arcseconds, in the same order as the PSFs. The `PUPIL` image extension
contains the 2D dimensionless pupil mask. The primary header holds the
metadata shared by the cube.

| Keyword | Value |
| --- | --- |
| `WAVELEN` | Wavelength in micrometres |
| `PIXSCALE` | Angular pixel scale in milliarcseconds per pixel |
| `ZENITH` | Zenith angle in degrees |
| `TELDIAM` | Telescope diameter in metres |

The example interpolator builder expects common field positions, image
dimensions, aperture diameter and pupil mask within each input directory.
Supply a complete rectangular field grid for each interpolator. Science needs a cube for each zenith angle and
wavelength combination. NGS cubes share one sensing wavelength. The
builder writes the science and NGS image interpolators to `science.pkl`
and `ngs.pkl` in the requested products directory. It also measures FWHM,
Strehl ratio and encircled energy from the NGS images and saves their
interpolator as `ngs-metrics.pkl`. The MASTSEL run script passes
`--skip-ngs-psf` to omit the full NGS image interpolator.
The example INIs specify where to evaluate these interpolators. Adjust the
requested coordinates, wavelength and zenith angle to sampled coordinate
ranges when supplying your own data.

## Validation And Comparison

Building and loading validate the interpolation data. Evaluation checks requested
coordinates and rejects values outside the sampled region or physical ranges.
These checks are internal; callers do not run a separate validation operation.
After the range check, small numerical offsets outside the rectangular field
are clipped to its bounds.
`compare_psf_interpolator()` compares predicted images with supplied reference
PSFs and returns a `PsfComparisonSummary` of image and metric errors.
`compare_psf_metric_interpolator()` compares predicted metrics with reference
measurements and returns a `PsfMetricComparisonSummary`. Reference samples may
be source samples or independent samples within the interpolator's range.
Both summaries report `metric_rms_error` and `metric_max_abs_error` in each
metric's units. Image comparisons also report `pixel_scale_max_abs_error` in
milliarcseconds.

Loading performs full contract validation; callers do not need to reconstruct
interpolation data from source samples.

Inputs passed to builders are not retained as mutable storage. Built and loaded
providers own their array and quantity state and expose it read-only, so one
provider may be reused safely across repeated simulation calls.

File writers use sibling temporary files and atomically replace their
destinations only after writing the complete file. An interrupted or failed
overwrite therefore leaves the prior file intact.

The canonical loaders accept the Hybrid AO PSF file identities
and supported versions described above. Conversion from other file formats occurs outside these
loaders.
