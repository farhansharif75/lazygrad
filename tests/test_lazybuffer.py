import numpy as np
import pytest

from lazygrad.lazybuffer import LazyBuffer
from lazygrad.ops import BinaryOps, ReduceOps, UnaryOps
from lazygrad._utils import argsort, prod

def buf(*rows):
    return LazyBuffer(np.array(rows, dtype=np.float32))

def test_utils():
    assert prod(()) == 1 and prod((2, 3, 4)) == 24
    assert argsort([2, 0, 1]) == [1, 2, 0]

@pytest.mark.parametrize("op,fn", [
    (UnaryOps.NEG, np.negative), (UnaryOps.EXP, np.exp),
    (UnaryOps.RELU, lambda x: np.maximum(x, 0)),
    (UnaryOps.SIGMOID, lambda x: 1 / (1 + np.exp(-x))),
])
def test_unary(op, fn):
    x = np.array([-2.0, 0.0, 1.5], dtype=np.float32)
    np.testing.assert_allclose(LazyBuffer(x).e(op).numpy(), fn(x), rtol=1e-6)

def test_binary_order_and_cmplt():
    a, b = buf(1, 2, 3), buf(2, 2, 2)
    np.testing.assert_array_equal(a.e(BinaryOps.SUB, b).numpy(), [-1, 0, 1])
    np.testing.assert_array_equal(a.e(BinaryOps.CMPLT, b).numpy(), [1, 0, 0])

def test_e_operand_count_errors():
    a = buf(1, 2)
    with pytest.raises(TypeError):
        a.e(BinaryOps.ADD)
    with pytest.raises(TypeError):
        a.e(UnaryOps.NEG, a)

def test_reduce_keeps_dims():
    x = buf([1, 5, 5], [2, 3, 1])
    assert x.r(ReduceOps.SUM, (1,)).shape == (2, 1)
    np.testing.assert_array_equal(x.r(ReduceOps.MAX, (1,)).numpy(), [[5], [3]])

def test_movement_roundtrip():
    x = LazyBuffer(np.arange(24, dtype=np.float32).reshape(2, 3, 4))
    order = (2, 0, 1)
    assert x.permute(order).shape == (4, 2, 3)
    np.testing.assert_array_equal(x.permute(order).permute(argsort(order)).numpy(), x.numpy())
    assert LazyBuffer.const(1, (2, 1)).expand((2, 3)).shape == (2, 3)

def test_float_only_for_0d():
    assert float(LazyBuffer(np.float32(3.5))) == 3.5
    with pytest.raises(TypeError):
        float(buf(1, 2))
