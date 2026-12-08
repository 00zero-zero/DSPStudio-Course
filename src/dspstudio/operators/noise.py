"""Reproducible signal degradation on a sampled RGB frame."""
from functools import lru_cache

import numpy as np

from ..model import Experiment


@lru_cache(maxsize=16)
def periodic_pattern(shape: tuple[int, int], fx: float, fy: float) -> np.ndarray:
    y, x = np.ogrid[:shape[0], :shape[1]]
    return np.sin(2 * np.pi * (fx * x + fy * y)).astype(np.float32)


def add_noise(rgb: np.ndarray, config: Experiment, rng: np.random.Generator) -> np.ndarray:
    if config.noise == "None" or config.strength == 0:
        return rgb
    if config.noise == "Gaussian":
        result = rng.standard_normal(rgb.shape, dtype=np.float32)
        result *= config.strength
        result += rgb
    elif config.noise == "Salt and pepper":
        mask = rng.random(rgb.shape[:2], dtype=np.float32)
        result = rgb.copy()
        result[mask < config.strength / 2] = 0
        result[mask > 1 - config.strength / 2] = 1
    else:
        result = rgb + config.strength * periodic_pattern(rgb.shape[:2], config.periodic_fx,
                                                         config.periodic_fy)[..., None]
    return np.clip(result, 0, 1, out=result)
