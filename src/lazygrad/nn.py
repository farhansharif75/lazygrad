"""Neural network building blocks: Linear, MLP, and a plain SGD update."""
from __future__ import annotations

from typing import Iterable, List, Optional

from lazygrad.lazybuffer import LazyBuffer
from lazygrad.ops import BinaryOps
from lazygrad.tensor import Tensor

def _next_seed(seed: Optional[int]) -> Optional[int]:
    """Seed for the next layer, so layers don't share a random stream."""
    return None if seed is None else seed + 1

class Linear:
    """Fully connected layer: ``x @ weight + bias``.

    Attributes:
        weight: Tensor of shape ``(in_features, out_features)``.
        bias: Tensor of shape ``(out_features,)``.
    """

    def __init__(self, in_features: int, out_features: int, seed: Optional[int] = None) -> None:
        self.weight = Tensor.randn((in_features, out_features), seed=seed, requires_grad=True)
        self.bias = Tensor.randn((out_features,), seed=_next_seed(seed), requires_grad=True)

    def __call__(self, x: Tensor) -> Tensor:
        """Apply the layer to a ``(batch, in_features)`` tensor."""
        return x @ self.weight + self.bias

    def parameters(self) -> List[Tensor]:
        """Trainable tensors: ``[weight, bias]``."""
        return [self.weight, self.bias]

class MLP:
    """Two-layer perceptron: ``Linear -> relu -> Linear``."""

    def __init__(self, in_features: int, hidden: int, out_features: int,
                 seed: Optional[int] = None) -> None:
        self.l1 = Linear(in_features, hidden, seed=seed)
        self.l2 = Linear(hidden, out_features, seed=_next_seed(_next_seed(seed)))

    def __call__(self, x: Tensor) -> Tensor:
        """Return logits of shape ``(batch, out_features)``."""
        return self.l2(self.l1(x).relu())

    def parameters(self) -> List[Tensor]:
        """All trainable tensors, first layer first."""
        return self.l1.parameters() + self.l2.parameters()

def sgd_step(parameters: Iterable[Tensor], learning_rate: float) -> None:
    """Apply ``p -= learning_rate * p.grad`` to each parameter.

    Parameters whose ``grad`` is ``None`` are skipped. Each parameter gets a
    new buffer, so the previous buffer is never mutated.
    """
    for p in parameters:
        if p.grad is None:
            continue
        step = p.grad.lazydata.e(BinaryOps.MUL, LazyBuffer.const(learning_rate, p.shape))
        p.data = p.data.e(BinaryOps.SUB, step)

def zero_grad(parameters: Iterable[Tensor]) -> None:
    """Reset every parameter's gradient to ``None``."""
    for p in parameters:
        p.grad = None
