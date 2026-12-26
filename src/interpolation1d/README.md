# interpolation1d

## Overview

Gap filling for series observed at irregular integer indices. Each `Interpolator` subclass is one method, and its `fill` returns a `FilledSeries` with a value at every requested index. `InterpolatorConfig` builds a method from a config section that names its `InterpolationMethod` and parameters.

## Components

| Component | Description |
|-----------|-------------|
| [extrapolation.py](./extrapolation.py) | `Extrapolation`, how to fill indices outside the observations. |
| [series_validator.py](./series_validator.py) | `SeriesValidator`, runtime checks of observed series and spans. |
| [filled_series.py](./filled_series.py) | `FilledSeries`, the result of filling. |
| [interpolator.py](./interpolator.py) | `Interpolator`, the abstract base class of the methods. |
| [method.py](./method.py) | `InterpolationMethod`, the name of each method in a config section. |
| [interpolator_config.py](./interpolator_config.py) | `InterpolatorConfig`, a method and its parameters from a config section. |
| [interpolators/](./interpolators/README.md) | One class per interpolation method, with the types only one method uses. |
| [config/](./config/README.md) | YAML presets of every method at its defaults. |
