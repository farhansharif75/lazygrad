"""LazyBuffer: the compute layer over NumPy.

Everything above this module (Function, Tensor) calls only the handful of
primitives defined here. This is the only module that should touch NumPy
arrays directly.
"""
from __future__ import annotations

from typing import Callable, Dict, Optional

import numpy as np
from numpy.typing import DTypeLike

from lazygrad._utils import Axis, Shape
from lazygrad.ops import BinaryOps, ReduceOps, UnaryOps


def _sigmoid(x: np.ndarray) -> np.ndarray:
    with np.errstate(over="ignore"):  # exp overflows to inf; 1/inf == 0 is correct
        return 1 / (1 + np.exp(-x))

# Dispatch tables to ops
_UNARY: Dict[UnaryOps, Callable[[np.ndarray], np.ndarray]] = {
    UnaryOps.NEG: np.negative,
    UnaryOps.RELU: lambda x: np.maximum(x, 0),
    UnaryOps.LOG: np.log,
    UnaryOps.EXP: np.exp,
    UnaryOps.SQRT: np.sqrt,
    UnaryOps.SIGMOID: _sigmoid,
}

_BINARY: Dict[BinaryOps, Callable[[np.ndarray, np.ndarray], np.ndarray]] = {
    BinaryOps.ADD: np.add,
    BinaryOps.SUB: np.subtract,
    BinaryOps.MUL: np.multiply,
    BinaryOps.DIV: np.divide,
    BinaryOps.MAX: np.maximum,
}

_REDUCE: Dict[ReduceOps, Callable[..., np.ndarray]] = {
    ReduceOps.SUM: np.sum,
    ReduceOps.MAX: np.max,
}

class LazyBuffer:
    """An immutable-by-convention wrapper around a NumPy array.

    Currently every op executes eagerly. The class exists as the seam where
    deferred execution or another backend could be added later.

    Attributes:
        shape: Dimensions of the buffer.
        dtype: NumPy dtype of the buffer.
    """

    def __init__(self, data: np.ndarray | float | list) -> None:
        self._np: np.ndarray = np.asarray(data)
        self.shape: Shape = tuple(int(d) for d in self._np.shape)
        self.dtype: np.dtype = self._np.dtype

    # -- construction ------------------------------------------------------
    @staticmethod
    def const(value: float, shape: Shape) -> LazyBuffer:
        """Return a float32 buffer of ``shape`` filled with ``value``."""
        return LazyBuffer(np.full(shape, value, dtype=np.float32))

    # -- element-wise ops --------------------------------------------------
    def e(self, op: UnaryOps | BinaryOps, *others: LazyBuffer) -> LazyBuffer:
        """Apply an element-wise op.

        ``x.e(UnaryOps.NEG)`` takes no other buffers; ``x.e(BinaryOps.ADD, y)``
        takes exactly one. Binary ops follow NumPy broadcasting, and the left
        operand is ``self`` (so ``a.e(SUB, b)`` is ``a - b``).

        Raises:
            TypeError: If the number of operands does not match the op.
            ValueError: If ``op`` is not a supported op.
        """
        if isinstance(op, UnaryOps):
            if others:
                raise TypeError(f"{op.name} is unary and takes no other buffers")
            return LazyBuffer(_UNARY[op](self._np))
        if isinstance(op, BinaryOps):
            if len(others) != 1:
                raise TypeError(f"{op.name} needs exactly one other buffer")
            other = others[0]._np
            if op is BinaryOps.CMPLT:
                return LazyBuffer((self._np < other).astype(self.dtype))
            return LazyBuffer(_BINARY[op](self._np, other))
        raise ValueError(f"Unknown op: {op!r}")

    # -- reductions --------------------------------------------------------
    def r(self, op: ReduceOps, axis: Axis) -> LazyBuffer:
        """Reduce over ``axis`` with ``op``, keeping reduced axes as size 1."""
        if op not in _REDUCE:
            raise ValueError(f"Unknown reduction operation: {op!r}")
        return LazyBuffer(_REDUCE[op](self._np, axis=axis, keepdims=True))

    # -- movement ----------------------------------------------------------
    def reshape(self, shape: Shape) -> LazyBuffer:
        """Return the same elements viewed with a new shape."""
        return LazyBuffer(self._np.reshape(shape))

    def expand(self, shape: Shape) -> LazyBuffer:
        """Broadcast size-1 axes up to ``shape`` (materialised as a copy)."""
        shape = tuple(int(d) for d in shape)
        return LazyBuffer(np.array(np.broadcast_to(self._np, shape)))

    def permute(self, order: Shape) -> LazyBuffer:
        """Reorder axes so that output axis ``i`` is input axis ``order[i]``."""
        return LazyBuffer(self._np.transpose(order))

    # -- interop -----------------------------------------------------------
    def numpy(self) -> np.ndarray:
        """Return the underlying array (not a copy)."""
        return self._np

    def __array__(self, dtype: Optional[DTypeLike] = None, copy: Optional[bool] = None) -> np.ndarray:
        if copy:
            return np.array(self._np, dtype=dtype, copy=True)
        return np.asarray(self._np, dtype=dtype)

    def __float__(self) -> float:
        if self._np.ndim != 0:
            raise TypeError("only 0-d buffers can be converted to float")
        return float(self._np)

    def __repr__(self) -> str:
        return repr(self._np)

    def __str__(self) -> str:
        return str(self._np)
