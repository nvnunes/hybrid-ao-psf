# Result Files

Hybrid writes one observation in the [AO Core HDF5 format](https://github.com/nvnunes/ao-core).
`save_result()` writes the science result and its diagnostics. `run_configuration()`
also records the observation inputs, original INI and resolved file paths.
`load_result()` returns the science result and diagnostics without opening
the referenced inputs. The [optional Python outputs](api.md#results) are
in-memory fields.

## Science Output

| Path | Contents |
| --- | --- |
| `/setup/{sci_r,sci_theta}` | Science positions in arcseconds and degrees, in PSF order |
| `/options/wavelength` | Common science wavelength |
| `/meta/{pixel_scale,tel_diameter,tel_pupil}` | Physical PSF metadata with one common pixel scale |
| `/meta/full_flux` | Shared full-plane flux paired with the stored PSFs |
| `/psfs/data` | Final science PSFs with shape `(science, y, x)` |
| `/stats/jitter` | Radial jitter in mas for each science position |

Positions remain Cartesian in Python. The file stores polar coordinates,
with zero angle at the origin. Quantity datasets carry a `units` attribute.
The PSF pixels retain the result precision and the provider's flux convention.
Files without `/meta/full_flux` load with a value of 1.0.

## Run Settings

For an INI run, `/simulation/name` identifies the selected model and
`version` records the Hybrid AO PSF version. The group also holds the original
`base_config` text, effective `precision`, `diagnostics_level`, and MASTSEL's
`non_psd_policy` where applicable.

Resolved science paths use `science_ho_psf_interpolator_path` or
`science_ho_psf_library_path`, depending on the file. MASTSEL and the precomputed path
record `ngs_ho_metric_interpolator_path`. The precomputed path also records
`covariance_model_path`, `coma_model_path`, `sensing_model_path`, and
`reconstructor_model_path`. Precomputed Fourier also records `noise_model`
and `fourier_table_path`. The analytical path records `noise_model` and either
`ngs_ho_psf_library_path` or `ngs_ho_psf_interpolator_path`.

INI runs record zenith angle and `ngs_r`, `ngs_theta`, and `ngs_magnitude`
under `/options`. The zeropoint used for MASTSEL magnitudes is recorded
as `/setup/ngs_magnitude_zeropoint`.

## Diagnostics

Hybrid defines the diagnostic fields and AO Core reads and writes them.
`diagnostic_fields()` declares the fields for a model and level.
`diagnostic_values()` returns the corresponding data from one result.

Validation saves `/diagnostics/covariance/ctot` in mas squared and
`psd_valid_mask`. MASTSEL also saves `psd_clipped` and records effective
NGS metrics, flux, scalar `frame_rate`, and the angular-to-wavefront scale
under `/diagnostics/mastsel`.

Saved Fourier results support `none` and `validation`. The Python
`simulate()` result exposes Fourier debug diagnostics in memory.

For blur modes with saved Debug support, that level adds
`/diagnostics/psfs_ho` and model-specific details. MASTSEL
saves its effective INI as `/diagnostics/mastsel/effective_ini`.
The precomputed path saves its prediction under `/diagnostics/e2e_calibrated`,
including the displacement mixture weights and angular covariances.
The analytical path saves `optical`, `ngs`, `control`, `covariances` and
`displacement_distribution` groups under `/diagnostics/analytical`.
Its physical debug values retain float64. The distribution stores weights and
covariances for Gaussian blur, or the noiseless covariance, analytical noise
covariance and angular displacements for Sampled Centroid Error. These data restore and
render the applied blur without opening model inputs.

Hybrid checks the scientific relationships among jitter, covariance and
the applied mixture. Saving with explicit overwrite replaces the file atomically.
