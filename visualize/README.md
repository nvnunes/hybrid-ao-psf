# Visualize Hybrid Predictions

Explore how observing conditions and guide-star geometry change the high-order
PSF, low-order image motion and the full science PSF. Visualize runs outside
the Hybrid AO PSF package and uses its public Python API.

## Run Locally

Use a Hybrid AO PSF source checkout and [set up its local Python
environment](../docs/development.md#bootstrap). The launcher uses that
checkout's `.conda/bin/python`.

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
Start with one worker. Each worker keeps its own loaded profile.

## Prediction API

- `GET /api/catalog` lists the systems and the profile names within each system.
- `GET /api/profile` takes `system` and `profile` as query parameters. It returns
  wavelength bounds in µm, zenith bounds in degrees, the field radius and LGS
  Cartesian positions in arcseconds, and the NGS magnitude bounds.
- `POST /api/predict` takes `system`, `profile`, `wavelength_um`,
  `zenith_deg`, `science_arcsec` as an `[x, y]` pair, and `ngs` as one to
  three objects with `position_arcsec` and `magnitude`.

Each prediction returns Strehl ratio, FWHM in mas and EE in a 100 mas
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
