"""AkimaInterpolator, a piecewise cubic with locally estimated slopes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import override

from array_type import FloatArray
from parameter_validator import ParameterValidator
from scipy.interpolate import Akima1DInterpolator

from ..interpolator import Interpolator
from ..method import InterpolationMethod


@dataclass(frozen=True, kw_only=True)
class AkimaInterpolator(Interpolator, method=InterpolationMethod.AKIMA):
    """
    A piecewise cubic whose slopes come from nearby observations only (Akima).

    An outlier disturbs only its neighborhood, and oscillation is milder than with
    a cubic spline. Only the first derivative is continuous.

    Attributes
    ----------
    is_modified : bool
        Whether to use the modified Akima method, which also avoids overshoot where
        the data is flat for a while.

    Raises
    ------
    TypeError
        If a field does not have its annotated type.
    """

    is_modified: bool = True

    @override
    def __post_init__(self) -> None:
        super().__post_init__()
        ParameterValidator.require_booleans(is_modified=self.is_modified)

    @property
    @override
    def minimum_observations(self) -> int:
        """
        Get the number of observations needed to estimate a missing index.

        Returns
        -------
        int
            Two.
        """
        return 2

    @override
    def _estimate(
        self, positions: FloatArray, values: FloatArray, queries: FloatArray
    ) -> FloatArray:
        curve: Akima1DInterpolator = Akima1DInterpolator(
            positions,
            values,
            axis=0,
            method="makima" if self.is_modified else "akima",
            extrapolate=True,
        )
        return curve(queries)
