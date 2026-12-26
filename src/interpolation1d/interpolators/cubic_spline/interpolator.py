"""CubicSplineInterpolator, a cubic spline with continuous second derivative."""

from __future__ import annotations

from dataclasses import dataclass
from typing import override

from array_type import FloatArray
from parameter_validator import ParameterValidator
from scipy.interpolate import CubicSpline

from ...interpolator import Interpolator
from ...method import InterpolationMethod
from .boundary import SplineBoundary


@dataclass(frozen=True, kw_only=True)
class CubicSplineInterpolator(Interpolator, method=InterpolationMethod.CUBIC_SPLINE):
    """
    A cubic spline whose first and second derivatives are continuous.

    The smoothest of the methods, but it can overshoot between observations, such
    as below zero for non-negative data. Extending continues the outermost cubics,
    which diverge quickly.

    Attributes
    ----------
    boundary : SplineBoundary
        The condition at the first and last observation.

    Raises
    ------
    TypeError
        If a field does not have its annotated type.
    """

    boundary: SplineBoundary = SplineBoundary.NOT_A_KNOT

    @override
    def __post_init__(self) -> None:
        super().__post_init__()
        ParameterValidator.require_instances(SplineBoundary, boundary=self.boundary)

    @property
    @override
    def minimum_observations(self) -> int:
        """
        Get the number of observations needed to estimate a missing index.

        Returns
        -------
        int
            Two, with which every boundary gives a line or a single cubic.
        """
        return 2

    @override
    def _estimate(
        self, positions: FloatArray, values: FloatArray, queries: FloatArray
    ) -> FloatArray:
        spline: CubicSpline = CubicSpline(
            positions, values, axis=0, bc_type=self.boundary.value, extrapolate=True
        )
        return spline(queries)
