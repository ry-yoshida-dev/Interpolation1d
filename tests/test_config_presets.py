from __future__ import annotations

import unittest
from dataclasses import dataclass
from importlib.resources import files
from importlib.resources.abc import Traversable

import numpy as np
from dataclass_initializer import DataclassInitializer
from dictconfig_handler import DictConfigHandler
from omegaconf import DictConfig, OmegaConf

from interpolation1d import (
    AkimaInterpolator,
    CubicSplineInterpolator,
    Extrapolation,
    InterpolationMethod,
    Interpolator,
    InterpolatorConfig,
    LinearInterpolator,
    PchipInterpolator,
    SplineBoundary,
)

_CONFIG: Traversable = files("interpolation1d") / "config"


def _handler(text: str) -> DictConfigHandler:
    cfg = OmegaConf.create({"interpolator": OmegaConf.create(text)})
    assert isinstance(cfg, DictConfig)
    return DictConfigHandler(cfg)


def _presets() -> dict[str, Traversable]:
    return {
        entry.name.removesuffix(".yaml"): entry
        for entry in _CONFIG.iterdir()
        if entry.name.endswith(".yaml")
    }


def _preset_name(method: InterpolationMethod) -> str:
    """Name the preset after the file or folder of the method under ``interpolators``."""
    module: list[str] = Interpolator.type_of(method).__module__.split(".")
    return module[module.index("interpolators") + 1]


class TestConfigPresets(unittest.TestCase):
    def test_every_method_has_a_preset_of_its_defaults(self) -> None:
        presets = _presets()
        for method in InterpolationMethod:
            with self.subTest(method=method.value):
                config = _handler(
                    presets[_preset_name(method)].read_text()
                ).build_dataclass(InterpolatorConfig, "interpolator")
                self.assertIs(config.method, method)
                self.assertEqual(config, InterpolatorConfig(method))
                self.assertEqual(
                    config.build_interpolator(), Interpolator.type_of(method)()
                )

    def test_every_preset_is_named_after_its_method(self) -> None:
        for name, preset in _presets().items():
            with self.subTest(preset=name):
                config = _handler(preset.read_text()).build_dataclass(
                    InterpolatorConfig, "interpolator"
                )
                self.assertEqual(name, _preset_name(config.method))


class TestInterpolatorConfig(unittest.TestCase):
    def test_builds_the_named_method_with_its_parameters(self) -> None:
        config = _handler(
            "{method: CubicSpline, parameters: {boundary: natural, extrapolation: hold}}"
        ).build_dataclass(InterpolatorConfig, "interpolator")
        self.assertEqual(
            config.build_interpolator(),
            CubicSplineInterpolator(
                boundary=SplineBoundary.NATURAL, extrapolation=Extrapolation.HOLD
            ),
        )

    def test_missing_parameters_take_defaults(self) -> None:
        config = _handler("{method: PCHIP}").build_dataclass(
            InterpolatorConfig, "interpolator"
        )
        self.assertEqual(config.build_interpolator(), PchipInterpolator())

    def test_built_interpolator_fills(self) -> None:
        interpolator = DataclassInitializer.build(
            InterpolatorConfig,
            {"method": "Linear", "parameters": {"extrapolation": "extend"}},
        ).build_interpolator()
        filled = interpolator.fill(
            np.array([1, 3]), np.array([1.0, 3.0]), span=range(0, 5)
        )
        np.testing.assert_array_equal(filled.values, [0.0, 1.0, 2.0, 3.0, 4.0])

    def test_invalid_parameters_raise_on_construction(self) -> None:
        with self.assertRaises(ValueError):
            _ = InterpolatorConfig(InterpolationMethod.LINEAR, {"boundary": "natural"})
        with self.assertRaises(ValueError):
            _ = InterpolatorConfig(
                InterpolationMethod.LINEAR, {"extrapolation": "wrap"}
            )

    def test_unknown_method_raises(self) -> None:
        with self.assertRaises(ValueError):
            _ = _handler("{method: Quadratic}").build_dataclass(
                InterpolatorConfig, "interpolator"
            )

    def test_equality_compares_built_interpolators(self) -> None:
        self.assertEqual(
            InterpolatorConfig(InterpolationMethod.AKIMA),
            InterpolatorConfig(InterpolationMethod.AKIMA, {"is_modified": True}),
        )
        self.assertNotEqual(
            InterpolatorConfig(InterpolationMethod.AKIMA),
            InterpolatorConfig(InterpolationMethod.AKIMA, {"is_modified": False}),
        )

    def test_from_interpolator_describes_a_registered_interpolator(self) -> None:
        interpolator = AkimaInterpolator(
            is_modified=False, extrapolation=Extrapolation.NAN
        )
        config = InterpolatorConfig.from_interpolator(interpolator)
        self.assertIs(config.method, InterpolationMethod.AKIMA)
        self.assertEqual(config.build_interpolator(), interpolator)

    def test_from_interpolator_rejects_unregistered_interpolators(self) -> None:
        @dataclass(frozen=True, kw_only=True)
        class _Unregistered(LinearInterpolator):
            pass

        with self.assertRaises(TypeError):
            _ = InterpolatorConfig.from_interpolator(_Unregistered())

    def test_a_method_registers_only_one_interpolator(self) -> None:
        with self.assertRaises(TypeError):

            @dataclass(frozen=True, kw_only=True)
            class _Duplicate(LinearInterpolator, method=InterpolationMethod.LINEAR):
                pass


if __name__ == "__main__":
    _ = unittest.main()
