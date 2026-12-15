"""Tensor: a value plus its history, and the reverse-mode backward pass.

``Tensor`` holds a ``LazyBuffer`` (``lazydata``), an optional gradient, and the
``Function`` context that produced it. Every operation on a tensor goes through
``Function.apply``, so the graph is recorded automatically and ``backward()``
can walk it.
"""
from __future__ import annotations

from typing import Any, List, Optional, Sequence, Set, Tuple, Type, Union

import numpy as np

from lazygrad._utils import Axis, Shape, prod
from lazygrad.function import (Add, Div, Exp, Expand, Function, Log, Max, Mul,
                               Neg, Permute, Relu, Reshape, Sigmoid, Sqrt, Sub,
                               Sum)
from lazygrad.lazybuffer import LazyBuffer
from lazygrad.ops import BinaryOps

Data = Union["Tensor", LazyBuffer, np.ndarray, float, int, Sequence[Any]]


def _normalize_axes(ndim: int, axis: Axis) -> Shape:
    """Turn ``None``, an int, or a tuple into non-negative axes."""
    if axis is None:
        return tuple(range(ndim))
    axes = (axis,) if isinstance(axis, int) else tuple(axis)
    for a in axes:
        if not -ndim <= a < ndim:
            raise ValueError(f"axis {a} is out of range for a {ndim}-d tensor")
    return tuple(a % ndim for a in axes)


def _shape_arg(shape: Tuple[Any, ...]) -> Shape:
    """Accept ``f(2, 3)`` and ``f((2, 3))`` alike."""
    if len(shape) == 1 and isinstance(shape[0], (tuple, list)):
        shape = tuple(shape[0])
    return tuple(int(d) for d in shape)


def _broadcast(x: Tensor, y: Tensor) -> Tuple[Tensor, Tensor]:
    """Return ``x`` and ``y`` expanded to a common shape, through ``Function``s.

    Rank is equalised with ``Reshape`` (left-padding with 1s) and size with
    ``Expand``. Because both are differentiable, the gradient of an expanded
    input is summed back to that input's original shape.
    """
    target = np.broadcast_shapes(x.shape, y.shape)

    def to_target(t: Tensor) -> Tensor:
        padded = (1,) * (len(target) - len(t.shape)) + t.shape
        if padded != t.shape:
            t = Reshape.apply(t, shape=padded)
        if padded != target:
            t = Expand.apply(t, shape=target)
        return t

    return to_target(x), to_target(y)


class Tensor:
    """An n-dimensional array that records the ops applied to it.

    Do not define ``__eq__`` on this class: the backward pass keys visited
    nodes by identity.

    Attributes:
        lazydata: The underlying ``LazyBuffer``.
        requires_grad: ``True`` to track gradients, ``False`` for constants,
            ``None`` for "undetermined" (treated as no gradient).
        grad: Accumulated gradient as a ``Tensor``, or ``None``.
    """

    def __init__(self, data: Data, requires_grad: Optional[bool] = False,
                 _ctx: Optional[Function] = None) -> None:
        """Wrap ``data``. Raw data is cast to float32; a ``LazyBuffer`` is kept as is."""
        if isinstance(data, Tensor):
            data = data.lazydata
        if not isinstance(data, LazyBuffer):
            data = LazyBuffer(np.asarray(data, dtype=np.float32))
        self.lazydata: LazyBuffer = data
        self.requires_grad: Optional[bool] = requires_grad
        self.grad: Optional[Tensor] = None
        self._ctx: Optional[Function] = _ctx

    # -- creation ------------------------------------------------------------
    @classmethod
    def full(cls, shape: Shape, value: float, requires_grad: Optional[bool] = False) -> Tensor:
        """Tensor of ``shape`` filled with ``value`` (float32)."""
        return cls(LazyBuffer.const(value, tuple(shape)), requires_grad=requires_grad)

    @classmethod
    def zeros(cls, shape: Shape, requires_grad: Optional[bool] = False) -> Tensor:
        """Tensor of zeros."""
        return cls.full(shape, 0.0, requires_grad)

    @classmethod
    def ones(cls, shape: Shape, requires_grad: Optional[bool] = False) -> Tensor:
        """Tensor of ones."""
        return cls.full(shape, 1.0, requires_grad)

    @classmethod
    def randn(cls, shape: Shape, seed: Optional[int] = None,
              requires_grad: Optional[bool] = False) -> Tensor:
        """Standard-normal samples via the Box-Muller transform (float32).

        An empty ``shape`` gives a 0-d tensor.
        """
        rng = np.random.default_rng(seed)
        u1, u2 = rng.random(size=(2, *tuple(shape)))
        z = np.sqrt(-2.0 * np.log(np.clip(u1, 1e-12, 1.0))) * np.cos(2.0 * np.pi * u2)
        return cls(LazyBuffer(z.astype(np.float32)), requires_grad=requires_grad)

    # -- properties ----------------------------------------------------------
    @property
    def data(self) -> LazyBuffer:
        """The underlying buffer. Assign a new ``LazyBuffer`` to update in place."""
        return self.lazydata

    @data.setter
    def data(self, value: LazyBuffer) -> None:
        if not isinstance(value, LazyBuffer):
            raise ValueError("'value' must be a LazyBuffer")
        self.lazydata = value

    @property
    def shape(self) -> Shape:
        return self.lazydata.shape

    @property
    def ndim(self) -> int:
        return len(self.lazydata.shape)

    @property
    def dtype(self) -> np.dtype:
        return self.lazydata.dtype

    def numpy(self) -> np.ndarray:
        """Return a copy of the values as an ndarray."""
        return self.lazydata.numpy().copy()

    def item(self) -> float:
        """Return the value of a one-element tensor as a Python float."""
        return float(self.lazydata.numpy().reshape(()))

    def __repr__(self) -> str:
        return f"Tensor({self.lazydata.numpy()!r}, requires_grad={self.requires_grad})"

    # -- element-wise arithmetic ---------------------------------------------
    @staticmethod
    def _as_tensor(other: Data) -> Tensor:
        return other if isinstance(other, Tensor) else Tensor(other)

    def _binary(self, F: Type[Function], other: Data, reverse: bool = False) -> Tensor:
        x, y = self, self._as_tensor(other)
        if reverse:
            x, y = y, x
        return F.apply(*_broadcast(x, y))

    def __add__(self, other: Data) -> Tensor:
        return self._binary(Add, other)

    def __radd__(self, other: Data) -> Tensor:
        return self._binary(Add, other, reverse=True)

    def __sub__(self, other: Data) -> Tensor:
        return self._binary(Sub, other)

    def __rsub__(self, other: Data) -> Tensor:
        return self._binary(Sub, other, reverse=True)

    def __mul__(self, other: Data) -> Tensor:
        return self._binary(Mul, other)

    def __rmul__(self, other: Data) -> Tensor:
        return self._binary(Mul, other, reverse=True)

    def __truediv__(self, other: Data) -> Tensor:
        return self._binary(Div, other)

    def __rtruediv__(self, other: Data) -> Tensor:
        return self._binary(Div, other, reverse=True)

    def __neg__(self) -> Tensor:
        return Neg.apply(self)

    # -- unary ops -------------------------------------------------------------
    def relu(self) -> Tensor:
        return Relu.apply(self)

    def log(self) -> Tensor:
        return Log.apply(self)

    def exp(self) -> Tensor:
        return Exp.apply(self)

    def sqrt(self) -> Tensor:
        return Sqrt.apply(self)

    def sigmoid(self) -> Tensor:
        return Sigmoid.apply(self)

    # -- movement ops ----------------------------------------------------------
    def reshape(self, *shape: Any) -> Tensor:
        """Reshape to ``shape`` (one ``-1`` is allowed)."""
        return Reshape.apply(self, shape=_shape_arg(shape))

    def expand(self, *shape: Any) -> Tensor:
        """Broadcast size-1 axes to ``shape`` (same rank)."""
        return Expand.apply(self, shape=_shape_arg(shape))

    def permute(self, *order: Any) -> Tensor:
        """Reorder axes: output axis ``i`` is input axis ``order[i]``."""
        return Permute.apply(self, order=_shape_arg(order))

    def transpose(self, ax1: int = -2, ax2: int = -1) -> Tensor:
        """Swap two axes."""
        order = list(range(self.ndim))
        a1, a2 = ax1 % self.ndim, ax2 % self.ndim
        order[a1], order[a2] = order[a2], order[a1]
        return self.permute(order)

    # -- reductions ------------------------------------------------------------
    def _reduce(self, F: Type[Function], axis: Axis, keepdim: bool) -> Tensor:
        axes = _normalize_axes(self.ndim, axis)
        out = F.apply(self, axis=axes)  # reduced axes stay as size 1
        if keepdim:
            return out
        kept = tuple(s for i, s in enumerate(self.shape) if i not in axes)
        return out if kept == out.shape else Reshape.apply(out, shape=kept)

    def sum(self, axis: Axis = None, keepdim: bool = False) -> Tensor:
        """Sum over ``axis`` (all axes by default)."""
        return self._reduce(Sum, axis, keepdim)

    def max(self, axis: Axis = None, keepdim: bool = False) -> Tensor:
        """Maximum over ``axis``. Tied maxima share the gradient equally."""
        return self._reduce(Max, axis, keepdim)

    def mean(self, axis: Axis = None, keepdim: bool = False) -> Tensor:
        """Mean over ``axis`` (all axes by default)."""
        axes = _normalize_axes(self.ndim, axis)
        count = prod(tuple(self.shape[a] for a in axes))
        return self.sum(axis=axes, keepdim=keepdim) * (1.0 / count)

    # -- composed ops ------------------------------------------------------------
    def matmul(self, other: Tensor) -> Tensor:
        """2-D matrix product, built as reshape, broadcast multiply, then sum."""
        if self.ndim != 2 or other.ndim != 2:
            raise ValueError(f"matmul needs 2-D tensors, got {self.shape} and {other.shape}")
        (m, k), (k2, n) = self.shape, other.shape
        if k != k2:
            raise ValueError(f"shape mismatch: {self.shape} @ {other.shape}")
        return (self.reshape(m, k, 1) * other.reshape(1, k, n)).sum(axis=1)

    __matmul__ = matmul

    def softmax(self, axis: int = -1) -> Tensor:
        """Numerically stable softmax along ``axis``."""
        e = (self - self.max(axis=axis, keepdim=True)).exp()
        return e / e.sum(axis=axis, keepdim=True)

    def log_softmax(self, axis: int = -1) -> Tensor:
        """Numerically stable log-softmax along ``axis`` (never takes log of 0)."""
        z = self - self.max(axis=axis, keepdim=True)
        return z - z.exp().sum(axis=axis, keepdim=True).log()

    # -- autograd ----------------------------------------------------------------
    def _topological_order(self) -> List[Tensor]:
        """Post-order over the graph: every tensor appears after its parents.

        Iterative, so deep graphs don't hit Python's recursion limit.
        """
        order: List[Tensor] = []
        visited = set()
        stack: List[Tuple[Tensor, bool]] = [(self, False)]
        while stack:
            node, expanded = stack.pop()
            if expanded:
                order.append(node)
                continue
            if id(node) in visited:
                continue
            visited.add(id(node))
            stack.append((node, True))
            if node._ctx is not None:
                for parent in node._ctx.parents:
                    if id(parent) not in visited:
                        stack.append((parent, False))
        return order

    def backward(self) -> None:
        """Accumulate ``d self / d t`` into ``t.grad`` for every tracked ``t``.

        The gradient is seeded with ones, so for a non-scalar tensor this
        differentiates the sum of its elements. Gradients accumulate across
        calls; reset ``grad`` to ``None`` between steps.
        """
        self.grad = Tensor(LazyBuffer.const(1, self.shape))
        for node in reversed(self._topological_order()):
            if node._ctx is None or node.grad is None:
                continue
            grads = node._ctx.backward(node.grad.lazydata)
            if not isinstance(grads, (tuple, list)):
                grads = (grads,)
            for parent, g in zip(node._ctx.parents, grads):
                if g is None or not parent.requires_grad:
                    continue
                if parent.grad is None:
                    parent.grad = Tensor(g)
                else:  # several paths reach this tensor: sum the contributions
                    parent.grad = Tensor(parent.grad.lazydata.e(BinaryOps.ADD, g))
