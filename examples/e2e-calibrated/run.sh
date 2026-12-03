#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
bin=../../.conda/bin

"$bin/python" ../interpolation/build_interpolators.py \
  --science-psfs ../interpolation/samples/science-psfs \
  --ngs-psfs ../interpolation/samples/ngs-psfs \
  --skip-ngs-psf \
  --output products

"$bin/python" generate_synthetic_telemetry.py hybrid.ini --output products/telemetry
"$bin/python" calibrate.py hybrid.ini --input products/telemetry --output products/models

"$bin/hybrid-ao-psf" hybrid.ini --lo-model precomputed --precision float64 --output results/hybrid.h5 --overwrite --diagnostics debug
