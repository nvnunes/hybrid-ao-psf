#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
bin=../../.conda/bin

"$bin/python" ../interpolation/build_psf_library.py ../interpolation/samples/science-psfs \
  --output products/science.h5 --overwrite
"$bin/python" ../interpolation/build_psf_library.py ../interpolation/samples/ngs-psfs \
  --output products/ngs.h5 --overwrite

"$bin/hybrid-ao-psf" hybrid.ini --lo-model analytical --precision float64 --output results/hybrid.h5 --diagnostics debug --overwrite
