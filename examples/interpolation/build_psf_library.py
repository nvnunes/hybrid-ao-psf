"""Pack a directory of FITS PSF cubes into one Hybrid HDF5 library."""

import argparse
from pathlib import Path

from psf_fits import read_psf_samples

from hybrid_ao_psf import save_psf_library


def main() -> None:
    """Convert the FITS cubes in input-directory order."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="Directory of FITS PSF cubes")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()

    files = sorted(args.input.glob("*.fits"))
    if not files:
        parser.error(f"{args.input} contains no FITS PSF cubes.")
    samples = [read_psf_samples(path) for path in files]
    save_psf_library(samples, args.output, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
