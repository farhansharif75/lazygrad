"""Training and evaluation helpers for the MLP."""
from __future__ import annotations

from typing import List, Sequence, Tuple, Union

import numpy as np

from lazygrad.losses import sparse_categorical_cross_entropy
from lazygrad.nn import MLP, sgd_step, zero_grad
from lazygrad.tensor import Tensor

Labels = Union[np.ndarray, Sequence[int]]

def accuracy(logits: Union[Tensor, np.ndarray], labels: Labels) -> float:
    """Fraction of rows whose highest-scoring class equals the label."""
    scores = logits.numpy() if isinstance(logits, Tensor) else np.asarray(logits)
    preds = scores.argmax(axis=-1)
    return float((preds == np.asarray(labels).reshape(-1)).mean())

def train_mlp(
    X: Union[np.ndarray, Sequence[Sequence[float]]],
    y: Labels,
    epochs: int = 50,
    learning_rate: float = 0.1,
    hidden: int = 16,
    seed: int = 0,
) -> Tuple[MLP, List[float]]:
    """Train a two-layer MLP with full-batch gradient descent.

    Args:
        X: Features of shape ``(n, n_features)``.
        y: Integer class labels, ``n`` of them.
        epochs: Number of full passes (one update each).
        learning_rate: SGD step size.
        hidden: Hidden layer width.
        seed: Seed for weight initialisation.

    Returns:
        The trained model and the loss recorded at the start of every epoch.
    """
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y).astype(int).reshape(-1)
    if X.ndim != 2 or X.shape[0] != y.shape[0]:
        raise ValueError(f"X must be (n, features) with n labels, got {X.shape} and {y.shape}")

    model = MLP(X.shape[1], hidden, int(y.max()) + 1, seed=seed)
    inputs = Tensor(X)
    losses: List[float] = []
    for _ in range(epochs):
        loss = sparse_categorical_cross_entropy(model(inputs), y)
        losses.append(loss.item())
        loss.backward()
        sgd_step(model.parameters(), learning_rate)
        zero_grad(model.parameters())
    return model, losses

def evaluate_mlp(
    model: MLP,
    X_test: Union[np.ndarray, Sequence[Sequence[float]]],
    y_test: Labels,
) -> float:
    """Return the model's classification accuracy on ``(X_test, y_test)``."""
    return accuracy(model(Tensor(X_test)), y_test)
