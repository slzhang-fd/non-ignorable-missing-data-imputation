"""Pólya-Gamma draws from a seeded generator.

`random_polyagamma` of the `polyagamma` package draws from a new, randomly seeded generator when no generator is
passed to it. The wrapper below passes one generator, created at the first draw and seeded with the seed of
torch's random number generator (`torch.initial_seed()`, the value last given to `torch.manual_seed`, or torch's
fixed default), so that a fit can be repeated with the same draws.
"""
import numpy as np
import torch
from polyagamma import random_polyagamma as _random_polyagamma

_generator = None


def random_polyagamma(*args, **kwargs):
    """`polyagamma.random_polyagamma` with the shared seeded generator as `random_state`."""
    global _generator
    if _generator is None:
        _generator = np.random.default_rng(torch.initial_seed())
    kwargs.setdefault("random_state", _generator)
    return _random_polyagamma(*args, **kwargs)
