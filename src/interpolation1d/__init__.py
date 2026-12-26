"""Fill gaps in series observed at irregular integer indices."""

from array_type import FloatArray, IntegerArray, NumericArray

from .extrapolation import Extrapolation
from .filled_series import FilledSeries
from .interpolator import Interpolator
from .interpolator_config import InterpolatorConfig
from .interpolators import (
    AkimaInterpolator,
    CubicSplineInterpolator,
    LinearInterpolator,
    NearestInterpolator,
    NextInterpolator,
    PchipInterpolator,
    PreviousInterpolator,
    SplineBoundary,
)
from .method import InterpolationMethod

__all__ = [
    "AkimaInterpolator",
    "CubicSplineInterpolator",
    "Extrapolation",
    "FilledSeries",
    "FloatArray",
    "IntegerArray",
    "InterpolationMethod",
    "Interpolator",
    "InterpolatorConfig",
    "LinearInterpolator",
    "NearestInterpolator",
    "NextInterpolator",
    "NumericArray",
    "PchipInterpolator",
    "PreviousInterpolator",
    "SplineBoundary",
]
