"""Small compatibility helpers for the original experiment-based CLI scripts."""
from serl_launcher.training.common import DEFAULTS


def config_options(config, **overrides):
    options = {key: getattr(config, key) for key in DEFAULTS if hasattr(config, key)}
    options.update(overrides)
    return options
