import numpy as np
import pytest

from lazygrad.function import (Add, Div, Exp, Expand, Log, Max, Mul, Neg,
                               Permute, Relu, Reshape, Sigmoid, Sqrt, Sub, Sum)
from lazygrad.lazybuffer import LazyBuffer

def numeric_grad(f, x, h=1e-6):
    """Central-difference gradient of the scalar function f at x."""
    x = x.astype(np.float64)
    g = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        p, m = x.copy(), x.copy()
        p[i] += h
        m[i] -= h
        g[i] = (f(p) - f(m)) / (2 * h)
    return g

def analytic_grad(cls, x, upstream=None, **kw):
    ctx = cls()
    out = ctx.forward(LazyBuffer(x), **kw)
    up = np.ones(out.shape) if upstream is None else upstream
    return ctx.backward(LazyBuffer(up)).numpy()

def scalar(cls, x, upstream=None, **kw):
    out = cls().forward(LazyBuffer(x), **kw).numpy()
    return float((out * (1.0 if upstream is None else upstream)).sum())

X = np.array([[0.5, 1.2, 2.0], [0.7, 3.0, 1.1]])

@pytest.mark.parametrize("cls", [Neg, Relu, Log, Exp, Sqrt, Sigmoid])
def test_unary_gradients(cls):
    np.testing.assert_allclose(
        analytic_grad(cls, X), numeric_grad(lambda a: scalar(cls, a), X), rtol=1e-5)

def test_relu_blocks_negative_inputs():
    x = np.array([-1.0, 2.0])
    np.testing.assert_array_equal(analytic_grad(Relu, x), [0.0, 1.0])

@pytest.mark.parametrize("cls", [Add, Sub, Mul, Div])
def test_binary_gradients(cls):
    x, y = X, X[::-1] + 0.5
    ctx = cls()
    ctx.needs_input_grad = [True, True]
    ctx.forward(LazyBuffer(x), LazyBuffer(y))
    gx, gy = ctx.backward(LazyBuffer(np.ones_like(x)))

    def f(a, b):
        return float(cls().forward(LazyBuffer(a), LazyBuffer(b)).numpy().sum())

    np.testing.assert_allclose(gx.numpy(), numeric_grad(lambda a: f(a, y), x), rtol=1e-5)
    np.testing.assert_allclose(gy.numpy(), numeric_grad(lambda b: f(x, b), y), rtol=1e-5)

def test_binary_skips_unneeded_gradients():
    ctx = Mul()
    ctx.needs_input_grad = [True, False]
    ctx.forward(LazyBuffer(X), LazyBuffer(X))
    gx, gy = ctx.backward(LazyBuffer(np.ones_like(X)))
    assert gx is not None and gy is None

def test_sum_gradient_and_shape():
    ctx = Sum()
    assert ctx.forward(LazyBuffer(X), axis=(1,)).shape == (2, 1)
    g = ctx.backward(LazyBuffer(np.array([[2.0], [3.0]])))
    np.testing.assert_array_equal(g.numpy(), [[2, 2, 2], [3, 3, 3]])

def test_max_gradient_unique():
    np.testing.assert_allclose(
        analytic_grad(Max, X, axis=(1,)),
        numeric_grad(lambda a: scalar(Max, a, axis=(1,)), X), rtol=1e-5)

def test_max_splits_ties_evenly():
    x = np.array([[1.0, 5.0, 5.0], [2.0, 3.0, 1.0]])
    np.testing.assert_allclose(
        analytic_grad(Max, x, axis=(1,)), [[0, 0.5, 0.5], [0, 1, 0]])

def test_reshape_gradient_restores_shape():
    ctx = Reshape()
    ctx.forward(LazyBuffer(X), shape=(3, 2))
    assert ctx.backward(LazyBuffer(np.ones((3, 2)))).shape == X.shape

def test_expand_gradient_sums_broadcast_axes():
    ctx = Expand()
    ctx.forward(LazyBuffer(np.array([[1.0], [2.0]])), shape=(2, 3))
    g = ctx.backward(LazyBuffer(np.array([[1.0, 2, 3], [4, 5, 6]])))
    np.testing.assert_array_equal(g.numpy(), [[6], [15]])

def test_permute_gradient_inverts_order():
    x = np.arange(24, dtype=np.float64).reshape(2, 3, 4)
    ctx = Permute()
    out = ctx.forward(LazyBuffer(x), order=(2, 0, 1))
    assert out.shape == (4, 2, 3)
    np.testing.assert_array_equal(ctx.backward(out).numpy(), x)

def test_base_function_is_abstract():
    with pytest.raises(NotImplementedError):
        Mul.__mro__[1]().forward()
