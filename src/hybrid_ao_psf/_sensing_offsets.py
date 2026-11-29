"""Default residual tilt sets for fixed-spot WFS measurements."""

import numpy as np
from ao_core.io.ini import read_ini_array

ONE_NGS_DISPLACEMENTS = (0, 10, 30, 50, 70)
MULTI_NGS_DISPLACEMENTS = (20, 40)


def _read_displacements(section, key, default):
    """Read nonnegative angular magnitudes with at least one nonzero offset."""
    values = (
        np.asarray(default, dtype=float)
        if key not in section
        else read_ini_array(section, key, label=f"hybrid.{key}")
    )
    if (
        values.ndim != 1
        or not len(values)
        or not np.isfinite(values).all()
        or np.any(values < 0)
        or not np.any(values > 0)
    ):
        raise ValueError(
            f"hybrid.{key} requires nonnegative magnitudes including a nonzero displacement"
        )
    return tuple(float(value) for value in values)


def _read_sensing_displacement_sets(section):
    """Read fixed-spot shift sets without loading any model providers."""
    return (
        _read_displacements(section, "OneNGSDisplacements", ONE_NGS_DISPLACEMENTS),
        _read_displacements(section, "MultiNGSDisplacements", MULTI_NGS_DISPLACEMENTS),
    )
