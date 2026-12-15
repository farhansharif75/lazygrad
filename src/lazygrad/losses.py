"""Loss functions."""
from __future__ import annotations

from typing import Sequence, Union

import numpy as np

from lazygrad.tensor import Tensor

def sparse_categorical_cross_entropy(
    logits: Union[Tensor, np.ndarray, Sequence[Sequence[float]]],
    labels: Union[np.ndarray, Sequence[int]],
) -> Tensor:
    """Mean cross-entropy between ``logits`` and integer class ``labels``.

    Computed as ``-mean_i log_softmax(logits)[i, labels[i]]``, entirely from
    tensor ops, so ``backward()`` on the result reaches the logits.

    Args:
        logits: Scores of shape ``(n, classes)``.
        labels: ``n`` integer class indices in ``[0, classes)``.

    Returns:
        A 0-d tensor.

    Raises:
        ValueError: If shapes disagree or a label is out of range.
    """
    t = logits if isinstance(logits, Tensor) else Tensor(logits)
    if t.ndim != 2:
        raise ValueError(f"logits must be 2-D (n, classes), got shape {t.shape}")
    n, classes = t.shape
    idx = np.asarray(labels).astype(int).reshape(-1)
    if idx.shape[0] != n:
        raise ValueError(f"expected {n} labels, got {idx.shape[0]}")
    if idx.min() < 0 or idx.max() >= classes:
        raise ValueError(f"labels must be in [0, {classes})")

    onehot = np.zeros((n, classes), dtype=np.float32)
    onehot[np.arange(n), idx] = 1.0
    picked = t.log_softmax(axis=-1) * Tensor(onehot)  # keeps only the true class
    return picked.sum() * (-1.0 / n)
