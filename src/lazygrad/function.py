"""Function: the autograd graph edge, plus every differentiable op.

Each ``Function`` subclass packages a ``forward`` (buffers in, buffer out) and
a ``backward`` (upstream gradient in, gradient(s) for the inputs out). Both
work on ``LazyBuffer`` only, so gradient computation never builds a graph.
"""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Optional, Tuple, Union

from lazygrad._utils import Axis, Shape, argsort
from lazygrad.lazybuffer import LazyBuffer
from lazygrad.ops import BinaryOps, ReduceOps, UnaryOps

if TYPE_CHECKING:
    from lazygrad.tensor import Tensor

Grad = Union[LazyBuffer, Tuple[Optional[LazyBuffer], ...]]

class Function:
    """Base class for differentiable ops.

    An instance is created per call (the "context"). It records which inputs
    need gradients and keeps whatever ``backward`` needs from ``forward``.

    Attributes:
        needs_input_grad: ``requires_grad`` of each input tensor.
        requires_grad: ``True`` if any input needs a gradient, ``None`` if
            none do but some are undetermined, otherwise ``False``.
        parents: The input tensors, in order.
    """

    def __init__(self, *tensors: Tensor) -> None:
        self.needs_input_grad = [t.requires_grad for t in tensors]
        self.parents = tensors
        self.requires_grad: Optional[bool]
        if any(self.needs_input_grad):
            self.requires_grad = True
        elif None in self.needs_input_grad:
            self.requires_grad = None
        else:
            self.requires_grad = False

    def forward(self, *buffers: LazyBuffer, **kwargs: Any) -> LazyBuffer:
        """Compute the output buffer from the input buffers."""
        raise NotImplementedError(f"forward not implemented for {type(self).__name__}")

    def backward(self, grad_output: LazyBuffer) -> Grad:
        """Return the gradient(s) of the loss w.r.t. the input(s).

        Return a single buffer for one input, or a tuple with one entry per
        input (``None`` for inputs that need no gradient).
        """
        raise NotImplementedError(f"backward not implemented for {type(self).__name__}")

    @classmethod
    def apply(cls, *tensors: Tensor, **kwargs: Any) -> Tensor:
        """Run the op on ``tensors`` and return a new ``Tensor``.

        Non-tensor arguments (``axis``, ``shape``, ``order``) must be passed
        as keywords. The context is attached to the result only when some
        input requires a gradient.
        """
        from lazygrad.tensor import Tensor  # local import avoids an import cycle

        ctx = cls(*tensors)
        out = ctx.forward(*[t.lazydata for t in tensors], **kwargs)
        result = Tensor(out, requires_grad=ctx.requires_grad)
        if ctx.requires_grad:
            result._ctx = ctx
        return result

# -- unary ops --------------------------------------------------------------
class Neg(Function):
    """``-x``."""

    def forward(self, x: LazyBuffer) -> LazyBuffer:
        return x.e(UnaryOps.NEG)

    def backward(self, grad_output: LazyBuffer) -> LazyBuffer:
        return grad_output.e(UnaryOps.NEG)

class Relu(Function):
    """``max(x, 0)``."""

    def forward(self, x: LazyBuffer) -> LazyBuffer:
        self.ret = x.e(UnaryOps.RELU)
        return self.ret

    def backward(self, grad_output: LazyBuffer) -> LazyBuffer:
        zero = LazyBuffer.const(0, self.ret.shape)
        mask = zero.e(BinaryOps.CMPLT, self.ret)  # 1 where output > 0
        return mask.e(BinaryOps.MUL, grad_output)

class Log(Function):
    """Natural logarithm."""

    def forward(self, x: LazyBuffer) -> LazyBuffer:
        self.x = x
        return x.e(UnaryOps.LOG)

    def backward(self, grad_output: LazyBuffer) -> LazyBuffer:
        return grad_output.e(BinaryOps.DIV, self.x)

class Exp(Function):
    """``e ** x``."""

    def forward(self, x: LazyBuffer) -> LazyBuffer:
        self.ret = x.e(UnaryOps.EXP)
        return self.ret

    def backward(self, grad_output: LazyBuffer) -> LazyBuffer:
        return self.ret.e(BinaryOps.MUL, grad_output)

class Sqrt(Function):
    """Square root."""

    def forward(self, x: LazyBuffer) -> LazyBuffer:
        self.ret = x.e(UnaryOps.SQRT)
        return self.ret

    def backward(self, grad_output: LazyBuffer) -> LazyBuffer:
        two = LazyBuffer.const(2, self.ret.shape)
        return grad_output.e(BinaryOps.DIV, self.ret.e(BinaryOps.MUL, two))

class Sigmoid(Function):
    """Logistic function; the derivative is ``a * (1 - a)`` for output ``a``."""

    def forward(self, x: LazyBuffer) -> LazyBuffer:
        self.ret = x.e(UnaryOps.SIGMOID)
        return self.ret

    def backward(self, grad_output: LazyBuffer) -> LazyBuffer:
        one = LazyBuffer.const(1, self.ret.shape)
        slope = self.ret.e(BinaryOps.MUL, one.e(BinaryOps.SUB, self.ret))
        return grad_output.e(BinaryOps.MUL, slope)

# -- binary ops (inputs must already have the same shape) --------------------
class Add(Function):
    """``x + y``."""

    def forward(self, x: LazyBuffer, y: LazyBuffer) -> LazyBuffer:
        return x.e(BinaryOps.ADD, y)

    def backward(self, grad_output: LazyBuffer) -> Grad:
        return (
            grad_output if self.needs_input_grad[0] else None,
            grad_output if self.needs_input_grad[1] else None,
        )

class Sub(Function):
    """``x - y``."""

    def forward(self, x: LazyBuffer, y: LazyBuffer) -> LazyBuffer:
        return x.e(BinaryOps.SUB, y)

    def backward(self, grad_output: LazyBuffer) -> Grad:
        return (
            grad_output if self.needs_input_grad[0] else None,
            grad_output.e(UnaryOps.NEG) if self.needs_input_grad[1] else None,
        )

class Mul(Function):
    """``x * y``."""

    def forward(self, x: LazyBuffer, y: LazyBuffer) -> LazyBuffer:
        self.x, self.y = x, y
        return x.e(BinaryOps.MUL, y)

    def backward(self, grad_output: LazyBuffer) -> Grad:
        return (
            grad_output.e(BinaryOps.MUL, self.y) if self.needs_input_grad[0] else None,
            grad_output.e(BinaryOps.MUL, self.x) if self.needs_input_grad[1] else None,
        )

class Div(Function):
    """``x / y``."""

    def forward(self, x: LazyBuffer, y: LazyBuffer) -> LazyBuffer:
        self.x, self.y = x, y
        return x.e(BinaryOps.DIV, y)

    def backward(self, grad_output: LazyBuffer) -> Grad:
        grad_x = grad_y = None
        if self.needs_input_grad[0]:
            grad_x = grad_output.e(BinaryOps.DIV, self.y)
        if self.needs_input_grad[1]:
            y_squared = self.y.e(BinaryOps.MUL, self.y)
            grad_y = (grad_output.e(UnaryOps.NEG)
                      .e(BinaryOps.MUL, self.x)
                      .e(BinaryOps.DIV, y_squared))
        return (grad_x, grad_y)

# -- reductions --------------------------------------------------------------
class Sum(Function):
    """Sum over ``axis``, keeping reduced axes as size 1."""

    def forward(self, x: LazyBuffer, axis: Axis) -> LazyBuffer:
        self.input_shape = x.shape
        return x.r(ReduceOps.SUM, axis)

    def backward(self, grad_output: LazyBuffer) -> LazyBuffer:
        return grad_output.expand(self.input_shape)

class Max(Function):
    """Max over ``axis``, keeping reduced axes as size 1.

    Ties share the gradient equally, so the contributions sum to the
    upstream gradient.
    """

    def forward(self, x: LazyBuffer, axis: Axis) -> LazyBuffer:
        self.x, self.axis = x, axis
        self.ret = x.r(ReduceOps.MAX, axis)
        return self.ret

    def backward(self, grad_output: LazyBuffer) -> LazyBuffer:
        shape = self.x.shape
        not_max = self.x.e(BinaryOps.CMPLT, self.ret.expand(shape))   # 1 where x < max
        is_max = LazyBuffer.const(1, shape).e(BinaryOps.SUB, not_max)  # 1 where x == max
        counts = is_max.r(ReduceOps.SUM, self.axis).expand(shape)
        share = is_max.e(BinaryOps.DIV, counts)
        return share.e(BinaryOps.MUL, grad_output.expand(shape))

# -- movement ops ------------------------------------------------------------
class Reshape(Function):
    """Change the shape without changing the elements."""

    def forward(self, x: LazyBuffer, shape: Shape) -> LazyBuffer:
        self.input_shape = x.shape
        return x.reshape(shape)

    def backward(self, grad_output: LazyBuffer) -> LazyBuffer:
        return grad_output.reshape(self.input_shape)

class Expand(Function):
    """Broadcast size-1 axes up to ``shape`` (same rank as the input)."""

    def forward(self, x: LazyBuffer, shape: Shape) -> LazyBuffer:
        self.input_shape = x.shape
        return x.expand(shape)

    def backward(self, grad_output: LazyBuffer) -> LazyBuffer:
        # each copy contributes to the same input element, so sum them
        axes = tuple(
            i for i, (before, after) in enumerate(zip(self.input_shape, grad_output.shape))
            if before == 1 and after != 1
        )
        return grad_output.r(ReduceOps.SUM, axes)

class Permute(Function):
    """Reorder axes: output axis ``i`` is input axis ``order[i]``."""

    def forward(self, x: LazyBuffer, order: Shape) -> LazyBuffer:
        self.order = tuple(order)
        return x.permute(self.order)

    def backward(self, grad_output: LazyBuffer) -> LazyBuffer:
        return grad_output.permute(tuple(argsort(self.order)))
