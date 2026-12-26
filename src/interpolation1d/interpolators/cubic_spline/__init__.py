"""The cubic spline method and its end condition."""

from .boundary import SplineBoundary
from .interpolator import CubicSplineInterpolator

__all__ = ["CubicSplineInterpolator", "SplineBoundary"]
