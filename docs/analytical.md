# Analytical Low-Order Prediction

The analytical provider resolves the physical AO configuration and NGS HO
PSFs. AO Core calculates the tilt and residual-coma covariances and the WFS
responses. The residual-coma calculation uses the finite-aperture LGS
sensing, physical common mirror and projected loop response from AO Core's
high-order model. It projects the correction onto coma orders 3, 5 and 7.

## Construction And Reuse

Load the model independently of an observation.

```python
from hybrid_ao_psf import load_model, load_model_configuration

configuration = load_model_configuration("hybrid.ini", lo_model="analytical")
model = load_model(configuration)
```

The loader binds the configured science and NGS HO image sources. Pass positions, NGS photometry and zenith angle to
`model.predict()` for the low-order distribution, or a `HybridRequest` to
`simulate()` for the rendered science PSFs. Pass `dtype` to set output precision.

For a complete standalone observation, load the same model settings with its
request and science PSF library:

```python
from hybrid_ao_psf import load_configuration, load_model, simulate

configuration = load_configuration("hybrid.ini", lo_model="analytical")
model = load_model(configuration)
result = simulate(configuration.request, lo_model=model)
```

AO Core calculates the low-order blur and science PSF. A supplied NGS
image source provides the spots for measuring the WFS response. With a
resolved HOPC configuration, AO Core can generate the guide or science
images when the corresponding source is omitted.

Calculated sensing and control use float64. The displacement covariance,
science images and convolution use the selected output precision. Debug
diagnostics retain the float64 calculation values.

## Sampling And Fitting

`sample_analytical_inputs()` evaluates the Analytical LO inputs on supplied
grids at one zenith angle. Retain its `samples.json` and companion NPZ
together. `fit_analytical_inputs()` reads one or more sample directories and
writes the four fitted LO products. For multiple planes, select the sampled
zenith angle whose reconstructor noise grid covers the expected signal and
FWHM range.

The [Python reference](reference/api.md) describes the two stages.
For [Precomputed prediction](e2e-model.md), pair the fitted products with an
NGS metric interpolator from the same NGS HO reference PSFs.

Use `sample_analytical_fourier()` to generate the companion `fourier.h5`
product from paired detector draws. Supply the normalized coverage per
frequency axis with `frequency_band` and the normalized spacing in inverse
mas with `frequency_spacing` (default 0.05). The bank records these values for
Precomputed prediction, which uses Fourier by default when the bank is present. Set `NoiseModel = gaussian` under
`[hybrid]` to select Single Gaussian.
[Precomputed configuration](configuration.md#precomputed-configuration)

## Physical Inputs

The shared AO sections supply telescope diameter, a sampled pupil, nominal
zenith atmosphere, LGS directions, wavelength and beacon height, HO
lenslet geometry, a common ground-conjugate Gaussian DM, fitting directions
and weights, separate HO/LO controller settings, NGS
sensing wavelength and detector properties. The nominal profile must not
already include the observing-angle projection. Layer winds are transverse
speeds and directions in the same physical coordinate frame as the field.

This version requires:

- an even square, centred binary pupil, with amplitude 0 or 1 and physical pitch;
- square science and NGS images, with odd or even side lengths;
- one full-aperture centroid per NGS and positive detector read noise;
- one NGS sensing wavelength and positive layer wind speeds;
- detector sampling representable by the retained commensurate FFT/bin grid.

The diffraction calibration uses that FFT/bin prescription. Unsupported detector
sampling raises. Supplied NGS-image pixel scales and dimensions remain independent
of the detector grid.

Images retain their supplied sampling and incident-photon normalization.
NGS image sums may be below one to represent field losses; the model does not
renormalize them. Unsupported inputs raise rather than selecting a different
model or changing their physical conventions.

## Prediction

`predict()` receives angular Cartesian `ngs_positions` and `science_positions`,
one of `ngs_magnitude` or `ngs_photons_per_frame`, and a scalar `zenith_angle`.
Hybrid resolves the observing settings and binds the NGS HO source. The file’s
content fingerprint identifies that source for the guide-solution cache.
AO Core measures the sensing response, solves the reconstructor and
feedback, evaluates tilt and coma covariance at the solved feedback
strengths, and forms the selected displacement distribution. [AO Core PSF model](architecture.md#shared-low-order-prediction)

The reconstructor design prior is separate from actual WFS noise. Its default
uses a centred Gaussian spot prescription with the supplied spot FWHM, EE and
photon counts. `reconstructor_noise_covariance` optionally supplies an explicit
angular-squared matrix with shape `(2 * num_ngs, 2 * num_ngs)`. One NGS uses
identity reconstruction. An explicit prior must be symmetric and positive
semidefinite, with interleaved x/y axes for each NGS. Instability and invalid residual covariances raise.

The returned `AnalyticalPrediction.displacement_distribution` contains the
applied angular distribution. Gaussian mode has one covariance per science
position. The noiseless covariance can be singular in all blur modes.
`simulate()` renders the distribution on the supplied science grid.

## Sampled Centroid Error

Direct Analytical uses `NoiseModel = sampled` by default and returns a
`SampledCentroidErrorDistribution`. Its
`noiseless_covariance` contains one float64 matrix per science point;
`noise_displacements` retains float64 angular noise samples common to the
asterism; `noise_covariance` is the analytical Lyapunov covariance. Its
`.covariance` returns completed total covariance in output precision.

The model samples conditional Poisson/read-noise centroid errors and filters
them through the actual reconstructed LO feedback. It retains the existing
seed sequence, starts from zero command history and discards a settling window
of at least 512 frames, doubling until the transition-power norm is at most
1e-10. Retained lengths are 2**20 frames for one NGS and 2**18 for multiple
NGSs. These numerical choices are internal. The mode is fixed by model
configuration; prediction does not switch it dynamically.

Rendering centres the retained noise and matches its covariance to the
Lyapunov result through AO Core's existing covariance-matched empirical OTF,
then combines it with the noiseless Gaussian motion. The target noise covariance
must be positive definite. The empirical covariance of the record and each half
must be full rank. Gaussian mode skips this
sampling. The sampled shape is retained; replacing it with a Gaussian of the
same covariance is not equivalent.

## Diagnostics

Validation level retains total angular covariance and its PSD validity mask.
Debug adds the HO science images and `analytical` prediction with groups:

- `optical`: diffraction-derived angular centroid scale;
- `ngs`: supplied images, photon counts, sensing responses, spot metrics and prior;
- `control`: reconstructor, feedback decomposition and controller settings;
- `covariances`: science/command terms and atmospheric, HO, noiseless and noise contributions.

The public `AnalyticalDiagnostics` contract in the
[Python reference](reference/api.md#hybrid_ao_psf.AnalyticalDiagnostics) defines
all nested field names, shapes, units, axis ordering and fixed precision.

Saved debug results contain their applied distribution and calculated inputs.
They load without reopening PSF files or constructing the physical model.

## Validation Scope

Reference comparisons establish implementation preservation for the tested
physical configurations and sampling. They do not establish physical agreement
with every E2E system or general convergence of the retained quadrature.
Unsupported calibration sampling is rejected rather than selecting another
numerical prescription.
