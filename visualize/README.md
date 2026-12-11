# Visualize Hybrid Predictions

Explore how observing conditions and guide-star geometry change the high-order
PSF, low-order image motion and the full science PSF. Visualize runs outside
the Hybrid AO PSF package and uses its public Python API.

## Run Locally

Use a Hybrid AO PSF source checkout and [set up its local Python
environment](../docs/development.md#bootstrap). The launcher uses that
checkout's `.conda/bin/python`. Use an AO Core build with
`fastest_backend()` in `ao_core.dispatch`.

Put at least one precomputed profile in the Git-ignored `visualize/data/`
directory using the [data layout below](#data-directory).

From the Hybrid AO PSF repository, start Visualize:

```bash
./visualize/serve.sh
```

Open `http://127.0.0.1:8000/`. Each worker keeps the selected profile loaded
for later observations. Selecting a different profile replaces the cached
profile. Predictions use CPU float64. Run `./visualize/serve.sh --help` for
server options, including `--port` and `--data-root`.

To stop the local server from another terminal, run:

```bash
./visualize/serve.sh stop
```

If you started it on a different port, pass that port to the stop command,
for example `./visualize/serve.sh stop --port 63064`.

Use **Lock FOV** to hold the angular field of view in both PSF plots as
wavelength changes. Moving the zoom slider sets a new field to hold. If
the selected field is outside the available zoom range, the plots show the
closest available field and restore your selection when it fits again.

## Data Directory

Each `<system>/<profile>/hybrid.ini` defines a selectable profile. Directory
names are the labels in the app. For example:

```text
visualize/data/
  example-system/
    example-profile/
      hybrid.ini
      science-psfs.pkl
      ngs-metrics.pkl
      models/
```

Use a [precomputed Hybrid configuration](../docs/configuration.md) with an
interpolated science PSF provider and fitted inputs that cover a common field
around the optical axis. Enter guide-star magnitudes in the band used by the
fitted inputs. The interface uses the fixed column label **R mag**.
Set the artifact paths relative to the INI so the directory can move between
hosts. Each profile uses its own INI,
including the atmosphere and configured LGS geometry. A Fourier profile
includes its table bank beside the fitted sensing model. The server advertises
limits from the loaded interpolators and fitted inputs.

## Enable the ETC Tab

With a sibling CubeSim source checkout, install the optional dependency in
the same environment as Visualize:

```bash
./.conda/bin/python -m pip install -e ../cubesim -e '.[cubesim]'
```

To enable the MPS spatial FFT for rotating sources on Apple Silicon, install
the CubeSim `mps` extra.

```bash
./.conda/bin/python -m pip install -e '../cubesim[mps]' -e '.[cubesim]'
```

The ETC selects MPS when available on the server and uses the CPU otherwise.

Install the instrument bundle under `<data-root>/<system>/etc/`, with
`etc.ini` at its root. For GIRMOS, run
`workflows/hybrid/girmos/export-visualize-data.py` from the `girmos-aosims`
checkout. The exporter installs the AO profile and the ETC bundle and can
add the bundle to an existing installation.

The ETC tab appears for systems with an instrument bundle when CubeSim is
installed. With CubeSim's `Etc.new()`, each server worker keeps the four
most recently used system, scale, disperser, and atmosphere combinations
in memory. Each request starts from a fresh ETC with that selection.
The ETC uses the full Hybrid PSF and treats it as achromatic for the
selected instrument mode. Choose a point source or a Sérsic profile with
half-light radius (Rₑ) in arcseconds, Sérsic index, axis ratio (minor to major),
and position angle in degrees east of north. An axis ratio of 1 gives a
circular profile.
The line flux is integrated over the main source. The **Line center** field
and the PSF tab's **Wavelength** slider set the same science wavelength.
Choose Sérsic with Rotation to apply CubeSim's arctangent disk rotation
model. The rotation row sets maximum intrinsic speed, turnover radius, and
inclination. The existing PA gives the receding major axis. The line center
sets the systemic wavelength, and dispersion sets the local line width.
Both Sérsic models offer **Add clumps**. Each unresolved clump has an
`(x, y)` offset along the IFU axes from the core, a velocity offset from the
galaxy’s systemic velocity, its own intrinsic dispersion, and an integrated
line flux added to the main source flux.

Calculate displays CubeSim's convolved source across the selected IFU field,
including the extrapolated PSF halo when available. For Sérsic sources,
Calculate also displays the intrinsic profile. With clumps, both previews use
the same asinh stretch, with a transition at 10% of the smooth Sérsic
component's intrinsic peak. The Zoom control sets
the PSF panel's field of view. Choose an IFU scale
and a resolving power. The ETC defaults to
the lowest available power and selects the band that leaves the most room
on both sides of the line. The ETC uses the available airmass closest to
the secant of the selected zenith angle.
It uses the lower airmass in a tie and the lowest precipitable water vapour
available at that airmass. The aperture uses the whole spaxels and channels
that center it closest to the source and line. When the exact center falls
between two valid placements, the offset is half a spaxel or channel.
With CubeSim's `full_flux` support, the target counts account for the
fraction of Hybrid's full-plane flux contained in the PSF stamp.
With halo extrapolation support, the ETC also asks CubeSim to fit extended
wings when the stamp is missing flux.
After calculating, drag the spatial aperture on the IFU map or the shaded
spectral window. The spectrum and aperture S/N update locally from the same
calculation. Moving the spectral window also updates the IFU map. Double-click
either aperture to recenter it. With the aperture focused, the arrow keys
move it and Home recenters it.

**Download Cube** in the ETC summary saves `data.zip` with CubeSim's native full-band
`signals.fits` and `mock.fits`. The latter contains the same
sky-subtracted realization used by the viewer. The server keeps the four
most recently used calculations available for up to 30 minutes of
inactivity. Each download gets its own temporary files, which the server
removes when the transfer ends.

The summary's **S/N**, **Signal**, and **Mock** buttons switch the IFU map
and spectrum together. The IFU map uses the selected spectral channels.
It shows S/N, summed target electrons, or a noisy sky-subtracted observation
in electrons.
Each view keeps its color scale as the spectral aperture moves. The Signal
map uses the highest spaxel value across the full cube in windows matching
the aperture's spectral width.
The spectrum uses the selected spatial aperture and shades the extraction
channels. Its **Window width** slider defaults to ±3 observed FWHM around
the line and adjusts the wavelength range without recalculating the exposure.
The width includes the intrinsic dispersion and instrument resolution, with
extra room for projected rotation. Each view keeps its vertical scale as the
spatial aperture moves, using limits from every placement of that aperture
across the full cube.
Its views show S/N, signal and noise, or the mock observation alongside
the expected target. Signal shows the expected target counts and the target,
sky, thermal, dark and read RMS noise per channel. The noise curves include
the variance from sky subtraction and combine in quadrature to give the
denominator of S/N in each channel. The log scale spans up to six decades.
The S/N map and spectrum share a fixed range from zero to the highest S/N
in either plot across the cube.
The Mock map and spectrum share fixed limits. The lower limit is three times
the median background RMS below zero, and the upper limit covers the highest
value in either plot across the cube. The map offers Linear, Sqrt, and Asinh
stretches. Linear is the default, and Asinh uses one RMS as its transition
scale. The spectrum uses a linear scale and marks zero with a dashed line.
Both plots share the same sky-subtracted realization until the next calculation.

Enter the frame duration and number of target frames to calculate S/N.
Choose AB (one target and one sky frame), ABA (two target and one sky frame),
or ABBA (two target and two sky frames). The target frame count must make
up whole sequences. Total integration includes both target and sky exposure.

## Host the Frontend Separately

Publish only the contents of `frontend/` on your static host, such as GitHub
Pages. Set `HYBRID_VISUALIZE_API` in that copy's `config.js` to the backend URL.
An HTTPS frontend needs an HTTPS backend. Keep the data directory on the
backend host.

For local preview from a separate origin, pass `--frontend-origin` to
`./visualize/serve.sh` with the frontend's origin.

For public hosting, serve the WSGI callable returned by
`server.create_app(data_root, frontend_origin=…)` with a production WSGI server.
Use the frontend's origin, such as `https://your-account.github.io`, for
`frontend_origin`. Put `visualize/backend/` on the server's Python import path.
Start with one worker. The ETC calculation and its download requests must
reach the same worker because the worker holds the calculation in memory.

## Prediction API

- `GET /api/catalog` lists systems and their profiles. Systems with ETC
  capability also list their scale, disperser, and atmosphere options.
- `GET /api/profile` takes `system` and `profile` as query parameters. It returns
  wavelength bounds in µm, zenith bounds in degrees, the field radius and LGS
  Cartesian positions in arcseconds, and the NGS magnitude bounds.
- `POST /api/predict` takes `system`, `profile`, `wavelength_um`,
  `zenith_deg`, `science_arcsec` as an `[x, y]` pair, and `ngs` as one to
  three objects with `position_arcsec` and `magnitude`.
- `POST /api/etc` takes the prediction inputs plus an `etc` object with
  instrument, line, exposure and aperture settings. Use `source: "point"`,
  `source: "sersic"`, or `source: "sersic_rotation"`. Both Sérsic models need
  positive `half_light_radius_mas` and `sersic_index`.
  Sérsic sources also accept `axis_ratio` in (0, 1] and `position_angle_deg`
  east of north. They default to 1 and 0 degrees.
  Rotating Sérsic sources also require `maximum_velocity_kms`,
  `turnover_radius_mas`, and `inclination_deg` in [0, 90).
  Both Sérsic models accept a `clumps` array with `x_arcsec`, `y_arcsec`,
  `velocity_kms`, `dispersion_kms`, and `line_flux` in erg s⁻¹ cm⁻²
  for each clump.
  Pass a numeric
  `resolving_power` to select the band automatically and set `nodding` to AB,
  ABA or ABBA. It returns aperture S/N,
  target and sky counts, integration times, and the data for the map and
  spectrum. The `source_previews` object contains the convolved image and,
  for Sérsic sources, the intrinsic image.
  Optional `aperture_origin` gives the top-left spatial spaxel as a zero-based
  `[x, y]` pair in display coordinates. `aperture_channel_start` gives the
  zero-based index of the first selected detector channel.
- With `interactive_aperture: true`, the ETC response also supplies a
  `download_id`. Pass it as the `calculation` query parameter to
  `GET /api/etc/download` to download the ZIP.

Each PSF prediction returns Strehl ratio, FWHM in mas and EE in a 100 mas
square for both PSFs. It includes the total LO covariance in mas², the
LO error breakdown in mas, and the evaluated LO displacement density.
**Tilt anisoplanatism** uses an instantaneous correction with the prediction's
reconstructor and sensing gains. **Temporal effect on tilt** is the change in
atmospheric tilt variance when using the actual loop. **HO effect on tilt**
includes coma and its correlation with atmospheric tilt. To recover total
variance, square the unrounded contributions and keep the signs of the
temporal and HO terms.

The image payloads contain base64-encoded, display-scaled unsigned bytes in
row-major order, with dimensions and angular pixel scale. Both PSFs use a common
intensity scale. Metrics come from the original Hybrid pixels. The density
includes contour paths in mas at 50%, 80% and 95% enclosed probability.
The PSF payloads include paths in mas at 0.5%, 1%, 2%, 10% and 50% of each PSF's
peak intensity.
