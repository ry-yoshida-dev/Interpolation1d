"""InterpolationMethod, the name of each interpolation method in a config section."""

from __future__ import annotations

from enum import Enum


class InterpolationMethod(Enum):
    """
    Interpolation method, written by value in a config section.

    Attributes
    ----------
    LINEAR
        A straight line between the observations on either side.
    NEAREST
        The value of the closest observation.
    PREVIOUS
        The value of the latest earlier observation.
    NEXT
        The value of the earliest later observation.
    CUBIC_SPLINE
        A cubic spline with continuous first and second derivatives.
    PCHIP
        A shape-preserving piecewise cubic.
    AKIMA
        A piecewise cubic with locally estimated slopes.
    """

    LINEAR = "Linear"
    NEAREST = "Nearest"
    PREVIOUS = "Previous"
    NEXT = "Next"
    CUBIC_SPLINE = "CubicSpline"
    PCHIP = "PCHIP"
    AKIMA = "Akima"
