# Precomputed Low-Order Prediction

The precomputed provider evaluates fitted products and supplies inputs to
`AOCorePsfModel`. `model.predict()` returns the chosen displacement
distribution and optional covariance diagnostics. `simulate()` applies that
distribution to science HO PSFs. [Shared low-order prediction](architecture.md#shared-low-order-prediction)

Precomputed prediction uses one provider for fits to analytical calculations
or fits to E2E simulation telemetry and controlled WFS measurements. The example
uses Calibrated products built from synthetic telemetry.

## Load And Evaluate

Build the products for the [executable example](configuration.md#executable-e2e-calibrated-example)
and run this from the repository root.

```python
from astropy import units as u
from hybrid_ao_psf import load_model, load_model_configuration

configuration = load_model_configuration("examples/e2e-calibrated/hybrid.ini", lo_model="precomputed")
model = load_model(configuration)
result = model.predict(
    ngs_positions=[[30, 0], [-15, 25.98076211353316]] * u.arcsec,
    ngs_magnitude=[15, 16] * u.mag,
    science_positions=[[0, 0], [36, 0]] * u.arcsec,
    zenith_angle=20 * u.deg,
)
```

The loader binds the science PSFs and opens the four fitted manifests
and the NGS HO metric interpolator. Missing products and conflicting
controller or photometry settings raise.

The model uses `float64` by default. Supply `dtype=np.float32` when loading
it to select single precision. `model.prepare(dtype=...)` converts immutable runtime state
without changing saved products or recovering information lost during earlier
rounding. Gaussian prediction uses the loaded products in memory. Fourier
prediction also reads the neighboring table chunks from `fourier.h5` for
each guide star. Standalone INI runs record the fitted input paths under
`/simulation`. [Result files](results.md#run-settings)

## Fitted Products

Both sources use a JSON manifest per product and an NPZ array file where
required. The loader uses the representation recorded in the manifest.
Analytical and Calibrated covariance fits use signed Cartesian separation
for tilt-only blocks and absolute field positions for blocks involving
coma. The Calibrated fit uses thin-plate interpolation for blocks involving
coma. The field-calibrated coma response evaluates a
thin-plate spline for the primary plateau and field-wide plateaus for
orders 5 and 7. A shared magnitude law scales the three responses. The
Analytical coma product interpolates its sampled response table.

[Analytical sampling and fitting](analytical.md#sampling-and-fitting) and
[E2E calibration](calibration.md) produce these files independently. Load
each set with its matching NGS HO metrics.

## Composition

Saved photometry converts each magnitude to incident photons per frame.
For sensing products fitted with separate one- and multi-NGS responses,
AO Core selects the family by the active guide-star count. Hybrid evaluates
the fitted coma response, sensing gain, noise variance and NGS spot metrics.
For multiple NGSs, AO Core uses the atmospheric covariances and passes
EE, FWHM and photon counts to the fitted noise-prior lookup. For one NGS,
the reconstructor is the identity.

The gain-weighted reconstructor determines the actual feedback matrix.
The provider evaluates the fitted covariance functions at the scalar feedback
strengths supplied by `AOCorePsfModel`. When needed, interpolation uses the
symmetric approximation to feedback. The shared discrete Lyapunov calculation
uses the actual feedback matrix to propagate WFS noise.

For a three-order calibration, AO Core applies separate responses for coma
orders 3, 5, and 7. The HO correction includes covariance between orders and
each order's cross-covariance with atmospheric tilt. Covariance and response
products must supply the same orders.

The atmospheric residual and HO correction add to the noiseless covariance.
Single Gaussian uses the total covariance. Fourier propagates the
tabulated centroid errors through the loop and matches the same noise-command
covariance. A noiseless eigenvalue below `-1e-8 mas2` raises. [Blur selection](configuration.md#precomputed-configuration)

## Prediction Result

`prediction.displacement_distribution.covariance` gives the total angular
covariance with shape `(science, 2, 2)` in every blur mode. Gaussian
predictions provide a single component in `covariances` with shape
`(science, 1, 2, 2)`.

With `diagnostics_level="debug"`, the prediction also retains:

- `diagnostics.ngs` with photon counts, spot metrics, coma coefficients, sensing
  gain and variance, and the reconstructor noise prior. The coma coefficient
  array is `(NGS,)` for primary coma or `(NGS, 3)` for orders 3, 5, 7.
- `diagnostics.control` with the reconstructor, actual feedback and
  `scalar_feedback`. The latter contains the effective feedback, strengths and
  projectors used for covariance interpolation.
- `diagnostics.covariances` with the science-tilt and command covariances in
  `terms`, the atmospheric residual, HO correction, noiseless covariance and
  noise-command covariance. The HO correction can be indefinite.
- `diagnostics.noise_covariance_scales` with one noise multiplier per Gaussian
  component and `None` for Fourier.

All angular covariances use physical x/y axes and mas squared. Coma response
uses mas per nm OPD. `simulate()` reports angular covariance at
`result.diagnostics.covariance.ctot` at Validation and Debug levels. Debug
also exposes the prediction at `result.diagnostics.e2e_calibrated`.

The covariance model can record the nominal atmosphere used to build
the products. Hybrid uses that profile and checks any atmospheric fields in the
prediction INI against it when loading the model. Fried parameters are compared
at the same reference wavelength. Zenith coverage is checked for each
observation. For a model without a recorded profile, use the calibration run's
settings to verify applicability.

Queries must lie within all applicable spatial, magnitude, zenith and feedback
ranges. No extrapolation, native acquisition, MASTSEL fallback or
PSF construction occurs in `model.predict()`. See the [Python reference](reference/api.md)
for the result fields and constructor contracts.

## Complete PSF Execution

Pass the loaded model to the same engine used for MASTSEL:

```python
from hybrid_ao_psf import load_configuration, load_model, simulate

configuration = load_configuration("examples/e2e-calibrated/hybrid.ini", lo_model="precomputed")
model = load_model(configuration)
result = simulate(configuration.request, lo_model=model)
```

The supplied model owns the NGS metrics and photometry. At debug level,
the result retains the applied distribution and the intermediate quantities
used to calculate it. See [Engine](engine.md), [Configuration](configuration.md)
and [Result files](results.md).
