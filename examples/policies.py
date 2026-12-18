# Tiny hand-written policies, to show the `module:function` way of passing a policy to fallcheck.
# Use it like:  fallcheck run --policy examples.policies:zero ...
import numpy as np


def zero(obs):
    """'Do nothing': every joint target stays at the default stance. A useful baseline to compare a trained policy against."""
    return np.zeros(12)
