"""Science HO prediction with the stock P3 and MASTSEL optics."""

from ast import literal_eval
from configparser import ConfigParser
from math import ceil
from pathlib import Path

import numpy as np
from ao_core.io.ini import ini_to_mapping, parse_ini
from ao_core.stats import PsfMetadata
from astropy import units as u
from numpy.typing import DTypeLike

from ._coordinates import _cartesian_to_polar
from .contracts import PsfPrediction


def _ini_literal(_section, _key, value):
    try:
        return literal_eval(value)
    except (SyntaxError, ValueError):
        return value.strip()


def validate_p3_science_ini(parser: ConfigParser) -> None:
    """Check settings for the single-stage P3 HO path."""
    if "DM_science" in parser or "RTC_science" in parser:
        raise ValueError("P3 science HO supports single-stage correction. Use another HO source for MOAO.")
    reconstruction = parser.get("sensor_HO", "ReconstructionModel", fallback="standard")
    if reconstruction.strip().strip("'\"") != "standard":
        raise ValueError("P3 science HO requires the standard Fourier reconstruction.")
    if parser.getboolean("telescope", "StaticOnRmsCompensation", fallback=False):
        raise ValueError("P3 science HO does not support StaticOnRmsCompensation.")
    if parser.getboolean("sensor_science", "PerfectCoronagraph", fallback=False):
        raise ValueError("P3 science HO does not support PerfectCoronagraph.")
    if parser.getboolean("sensor_science", "PixelResponse", fallback=False):
        raise ValueError("P3 science HO uses point-sampled detector pixels.")
    side = parser.getint("sensor_science", "FieldOfView", fallback=0)
    if side <= 0:
        raise ValueError("P3 science HO requires a positive [sensor_science] FieldOfView.")


def p3_science_paths(ini: str, source: Path | None) -> tuple[Path, ...]:
    """Resolve optical inputs using the same rules as P3 prediction."""
    from p3.aoSystem import __file__ as p3_system_file
    from p3.aoSystem import resolve_config_path

    telescope = ini_to_mapping(parse_ini(ini), _ini_literal).get("telescope", {})
    path_root = str(source.parent) if source is not None else None
    p3_root = str(Path(p3_system_file).absolute().parent.parent)
    keys = ("PathPupil", "PathApodizer", "PathStaticOn", "windPsdFile")
    return tuple(
        Path(resolve_config_path(telescope[key], path_root, p3_root))
        for key in keys
        if telescope.get(key)
    )


class P3SciencePsfs:
    """Evaluate single-stage P3 science HO PSFs in Hybrid field order."""

    def __init__(self, ini: str, source: Path | None, dtype: DTypeLike):
        try:
            from p3.aoSystem import asnumpy
            from p3.aoSystem.fourierModel import fourierModel
        except ImportError as exc:
            raise ImportError("P3 science HO requires P3.") from exc
        from mastsel.mavisPsf import hostData, psdSetToPsfSet

        self._options = ini_to_mapping(parse_ini(ini), _ini_literal)
        self._path_root = str(source.parent) if source is not None else None
        self._fourier_model = fourierModel
        self._p3_to_numpy = asnumpy
        self._psd_to_psfs = psdSetToPsfSet
        self._psf_to_numpy = hostData
        self._dtype = dtype
        side = self._options["sensor_science"]["FieldOfView"]
        self.psf_shape = side, side

    def evaluate(
        self, *, zenith_angle: u.Quantity, wavelength: u.Quantity, x: u.Quantity, y: u.Quantity
    ) -> PsfPrediction:
        positions = u.Quantity(np.column_stack((x.to_value(u.arcsec), y.to_value(u.arcsec))), u.arcsec)
        radii, angles = _cartesian_to_polar(positions)
        wave = wavelength.to_value(u.m)
        options = dict(self._options)
        # The selected LO model owns the guide sensor and its photometry.
        options.pop("sensor_LO", None)
        options["telescope"] = {**options["telescope"], "ZenithAngle": zenith_angle.to_value(u.deg)}
        options["sources_science"] = {
            **options.get("sources_science", {}),
            "Wavelength": [wave],
            "Zenith": radii.to_value(u.arcsec).tolist(),
            "Azimuth": angles.to_value(u.deg).tolist(),
        }
        model = self._fourier_model(
            None,
            calcPSF=False,
            display=False,
            getPSDatNGSpositions=False,
            computeFocalAnisoCov=False,
            TiltFilter=True,
            psdExpansion=True,
            reduce_memory=True,
            path_root=self._path_root,
            config_dict=options,
        )
        grid = model.freq
        pupil = self._p3_to_numpy(model.ao.tel.pupil)
        opd = model.ao.tel.opdMap_on
        diameter = model.ao.tel.D
        freq_range = grid.nOtf * float(self._p3_to_numpy(grid.PSDstep))
        oversampling = grid.kRef_float
        # Stock MASTSEL uses an even native grid and preserves its flux
        # through resampling. Render its full support before cropping.
        native_side = grid.nOtf + grid.nOtf % 2
        full_side = 2 * ceil(native_side / (2 * oversampling))
        detector_side = self.psf_shape[0]
        render_side = max(detector_side, full_side)
        psfs = self._psd_to_psfs(
            self._p3_to_numpy(model.PSD).T,
            pupil,
            [wave],
            nPixPup=diameter * freq_range,
            freq_range=freq_range,
            dk=float(self._p3_to_numpy(grid.dk_)),
            nPixPsf=render_side,
            oversampling=oversampling,
            opdMap=None if opd is None else self._p3_to_numpy(opd),
        )
        images = np.stack([self._psf_to_numpy(psf.sampling) for psf in psfs])
        images /= images.sum(axis=(-2, -1), keepdims=True)
        start = render_side // 2 - detector_side // 2
        stop = start + detector_side
        pixel_scale = float(self._p3_to_numpy(grid.psInMas[0])) * u.mas
        return PsfPrediction(
            psfs=images[:, start:stop, start:stop],
            pixel_scale=pixel_scale,
            metadata=PsfMetadata(
                wavelength=wavelength,
                pixel_scale=pixel_scale,
                tel_diameter=diameter * u.m,
                tel_pupil=pupil * u.one,
            ),
            full_flux=1.0,
            dtype=self._dtype,
        )
