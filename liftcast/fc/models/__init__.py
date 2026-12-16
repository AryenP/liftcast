"""Model-family plugins for the M5 registry.

Each module in this package defines ``SPECS: dict[str, ModelSpec]`` (import ``ModelSpec`` and
the forecast cache from ``liftcast.fc.spec``). ``liftcast.fc.registry`` imports every module
here and merges its ``SPECS`` into ``MODELS``, so adding a model family never edits a shared
file. Heavy libraries (torch, LightGBM, statsforecast) must be imported inside the forecast
functions, not at module level: torch and LightGBM cannot share a process on macOS.
"""
