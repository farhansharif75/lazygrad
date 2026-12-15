"""Toy datasets for demonstrating training."""
from __future__ import annotations

from typing import Tuple

import numpy as np

# Three 3x3 "digit" images, flattened row by row.
_PROTOTYPES = np.array(
    [
        [0, 1, 0,
         1, 0, 1,
         0, 1, 0],
        [1, 1, 1,
         0, 1, 0,
         1, 1, 1],
        [1, 0, 1,
         1, 1, 1,
         1, 0, 1],
    ],
    dtype=np.float32,
)

def make_toy_digit_dataset(num_samples: int, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Generate noisy 3x3 images from three class prototypes.

    Each sample is its class prototype plus Gaussian noise (std 0.1), so the
    classes are easy to separate.

    Args:
        num_samples: Number of samples to draw.
        seed: Seed for the random generator.

    Returns:
        ``(X, y)``: float32 features of shape ``(num_samples, 9)`` and int64
        labels of shape ``(num_samples,)`` in ``{0, 1, 2}``.
    """
    rng = np.random.default_rng(seed)
    y = rng.integers(0, len(_PROTOTYPES), size=(num_samples,), dtype=np.int64)
    noise = 0.1 * rng.standard_normal(size=(num_samples, _PROTOTYPES.shape[1])).astype(np.float32)
    return _PROTOTYPES[y] + noise, y
