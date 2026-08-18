"""Importing this package registers every experiment (e0..e9) into
src.utils.registry via their @register_experiment decorators."""
from . import (  # noqa: F401
    e0_baseline,
    e1_scale,
    e2_frequency,
    e3_shapebias,
    e4_sota,
    e5_statistics,
    e6_localization,
    e7_calibration,
    e8_prevention,
    e9_realdata,
)
