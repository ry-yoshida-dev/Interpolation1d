# config

## Overview

YAML presets holding every parameter at its default, one per method in [interpolators/](../interpolators/README.md) and named after its file or folder. Each preset names the method and its parameters and builds `InterpolatorConfig`. Copy a preset into an application config to change it.

## Components

| Component | Method |
|-----------|--------|
| [linear.yaml](./linear.yaml) | `Linear` |
| [nearest.yaml](./nearest.yaml) | `Nearest` |
| [previous.yaml](./previous.yaml) | `Previous` |
| [next.yaml](./next.yaml) | `Next` |
| [cubic_spline.yaml](./cubic_spline.yaml) | `CubicSpline` |
| [pchip.yaml](./pchip.yaml) | `PCHIP` |
| [akima.yaml](./akima.yaml) | `Akima` |

## Examples

```yaml
interpolator:
  method: PCHIP
  parameters:
    extrapolation: hold
```

```python
config = DictConfigHandler(cfg).build_dataclass(InterpolatorConfig, "interpolator")
filled = config.build_interpolator().fill(frames, positions)
```
