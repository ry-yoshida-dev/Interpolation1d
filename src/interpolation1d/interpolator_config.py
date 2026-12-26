"""InterpolatorConfig, an interpolation method and its settings from a config section."""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import override

from dataclass_initializer import DataclassInitializer

from .interpolator import Interpolator
from .method import InterpolationMethod


@dataclass(frozen=True, eq=False)
class InterpolatorConfig:
    """
    An interpolation method and its settings, as written in a config section.

    Builds from a section such as
    ``{method: CubicSpline, parameters: {boundary: natural, extrapolation: hold}}``
    through DataclassInitializer or DictConfigHandler. The settings are validated
    on construction, and two configs are equal when they build equal interpolators.

    Attributes
    ----------
    method : InterpolationMethod
        The method, written by value.
    parameters : dict[str, object | None]
        Fields of the method's interpolator; missing fields take their defaults.

    Raises
    ------
    TypeError
        If a parameter does not have the type of its field.
    ValueError
        If a parameter is not a field of the interpolator or cannot be converted.
    """

    method: InterpolationMethod
    parameters: dict[str, object | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        """Validate the settings."""
        _ = self.build_interpolator()

    @override
    def __eq__(self, other: object) -> bool:
        """Compare the interpolators the configs build."""
        if not isinstance(other, InterpolatorConfig):
            return NotImplemented
        return self.build_interpolator() == other.build_interpolator()

    @staticmethod
    def from_interpolator(interpolator: Interpolator) -> InterpolatorConfig:
        """
        Describe a registered interpolator as a config, for code that builds one directly.

        Parameters
        ----------
        interpolator : Interpolator
            The interpolator, an instance of a class registered with a method.

        Returns
        -------
        InterpolatorConfig
            The config that builds an equal interpolator.

        Raises
        ------
        TypeError
            If the interpolator's class is not registered with a method.
        """
        method: InterpolationMethod | None = getattr(type(interpolator), "method", None)
        if method is None or Interpolator.type_of(method) is not type(interpolator):
            raise TypeError(
                f"{type(interpolator).__name__} is not an interpolator registered with a method"
            )
        return InterpolatorConfig(
            method,
            {
                interpolator_field.name: getattr(interpolator, interpolator_field.name)
                for interpolator_field in fields(interpolator)
                if interpolator_field.init
            },
        )

    def build_interpolator(self) -> Interpolator:
        """
        Build the interpolator.

        Returns
        -------
        Interpolator
            The interpolator.
        """
        return DataclassInitializer.build(
            Interpolator.type_of(self.method), self.parameters
        )
