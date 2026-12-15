import numpy as np
import pytest

from lazygrad import Tensor

def numeric_grad(f, x, h=1e-6):
    x = x.astype(np.float64)
    g = np.zeros_like(x)
    for i in np.ndindex(x.shape):
        p, m = x.copy(), x.copy()
        p[i] += h
        m[i] -= h
        g[i] = (f(p) - f(m)) / (2 * h)
    return g

def grad_check(tensor_fn, numpy_fn, x0, rtol=1e-4, atol=1e-5):
    """Compare Tensor gradients (float32) with float64 finite differences."""
    x = Tensor(x0, requires_grad=True)
    tensor_fn(x).backward()
    np.testing.assert_allclose(x.grad.numpy(), numeric_grad(numpy_fn, x0), rtol=rtol, atol=atol)

def np_softmax(a, axis=-1):
    e = np.exp(a - a.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)

X0 = np.array([[0.5, -1.2, 2.0], [0.7, 3.0, -1.1]])
W = np.array([[1.0, -2.0, 0.5], [3.0, 0.1, -1.0]])

def test_construction_and_dtype():
    t = Tensor([[1, 2], [3, 4]])
    assert t.shape == (2, 2) and t.dtype == np.float32 and t.ndim == 2
    assert Tensor(t).shape == (2, 2)

def test_numpy_returns_a_copy():
    t = Tensor([1.0, 2.0])
    t.numpy()[0] = 99
    assert t.numpy()[0] == 1.0

def test_creation_helpers():
    assert Tensor.zeros((2, 3)).numpy().sum() == 0
    assert Tensor.ones((2, 3)).numpy().sum() == 6
    assert Tensor.full((2,), 7.0).numpy().tolist() == [7.0, 7.0]
    a, b = Tensor.randn((3, 2), seed=0), Tensor.randn((3, 2), seed=0)
    np.testing.assert_array_equal(a.numpy(), b.numpy())
    assert Tensor.randn((), seed=0).shape == ()

def test_operators_with_python_scalars():
    t = Tensor([1.0, 2.0])
    np.testing.assert_allclose((t * 0.5).numpy(), [0.5, 1.0])
    np.testing.assert_allclose((2 - t).numpy(), [1.0, 0.0])
    np.testing.assert_allclose((6 / t).numpy(), [6.0, 3.0])
    np.testing.assert_allclose((-t).numpy(), [-1.0, -2.0])
    np.testing.assert_allclose((1 + t).numpy(), [2.0, 3.0])

def test_diamond_graph_accumulates():
    x = Tensor([2.0], requires_grad=True)
    (x * x + x).backward()
    np.testing.assert_allclose(x.grad.numpy(), [5.0])  # 2x + 1

def test_broadcast_gradients_return_to_input_shape():
    a = Tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], requires_grad=True)
    b = Tensor([1.0, 2.0, 3.0], requires_grad=True)
    (a * b + a).sum().backward()
    np.testing.assert_allclose(a.grad.numpy(), [[2, 3, 4], [2, 3, 4]])
    assert b.grad.shape == (3,)
    np.testing.assert_allclose(b.grad.numpy(), [5, 7, 9])

def test_constants_get_no_gradient():
    w = Tensor([1.0, 2.0])
    x = Tensor([3.0, 4.0], requires_grad=True)
    (x * w).sum().backward()
    assert w.grad is None and x.grad is not None

def test_backward_accumulates_across_calls():
    x = Tensor([1.0], requires_grad=True)
    (x * 3.0).backward()
    (x * 3.0).backward()
    np.testing.assert_allclose(x.grad.numpy(), [6.0])

def test_deep_graph_does_not_hit_recursion_limit():
    x = Tensor([1.0], requires_grad=True)
    y = x
    for _ in range(2000):
        y = y + 1.0
    y.backward()
    np.testing.assert_allclose(x.grad.numpy(), [1.0])

@pytest.mark.parametrize("axis,keepdim", [(None, False), (0, False), (1, True), (-1, False)])
def test_sum_and_mean_shapes_and_gradients(axis, keepdim):
    out = Tensor(X0).sum(axis=axis, keepdim=keepdim)
    expected = X0.sum(axis=axis, keepdims=keepdim)
    assert out.shape == expected.shape
    np.testing.assert_allclose(out.numpy(), expected, rtol=1e-6)
    grad_check(lambda x: x.mean(axis=axis, keepdim=keepdim).sum(),
               lambda a: a.mean(axis=axis, keepdims=keepdim).sum(), X0)

def test_max_values_and_gradient():
    assert Tensor(X0).max(axis=1).shape == (2,)
    grad_check(lambda x: x.max(axis=1).sum(), lambda a: a.max(axis=1).sum(), X0)

def test_matmul_values_and_gradients():
    a0, b0 = X0, np.array([[1.0, 0.0], [2.0, -1.0], [0.5, 3.0]])
    a, b = Tensor(a0, requires_grad=True), Tensor(b0, requires_grad=True)
    out = a @ b
    np.testing.assert_allclose(out.numpy(), a0 @ b0, rtol=1e-6)
    out.sum().backward()
    np.testing.assert_allclose(a.grad.numpy(), np.ones((2, 2)) @ b0.T, rtol=1e-5)
    np.testing.assert_allclose(b.grad.numpy(), a0.T @ np.ones((2, 2)), rtol=1e-5)

def test_matmul_shape_errors():
    with pytest.raises(ValueError):
        Tensor(np.ones((2, 3))) @ Tensor(np.ones((2, 3)))
    with pytest.raises(ValueError):
        Tensor(np.ones(3)) @ Tensor(np.ones((3, 2)))

def test_softmax_is_stable_and_differentiable():
    big = Tensor([[1000.0, 1000.0, 1000.0]]).softmax()
    np.testing.assert_allclose(big.numpy(), [[1 / 3] * 3], rtol=1e-6)
    grad_check(lambda x: (x.softmax() * Tensor(W)).sum(),
               lambda a: (np_softmax(a) * W).sum(), X0)

def test_log_softmax_stays_finite_and_differentiable():
    out = Tensor([[0.0, -2000.0, 0.0]]).log_softmax()
    assert np.isfinite(out.numpy()).all()
    np.testing.assert_allclose(np.exp(Tensor(X0).log_softmax().numpy()).sum(axis=-1), 1.0, rtol=1e-6)
    grad_check(lambda x: (x.log_softmax() * Tensor(W)).sum(),
               lambda a: (np.log(np_softmax(a)) * W).sum(), X0)

def test_movement_ops_round_trip():
    x0 = np.arange(24, dtype=np.float32).reshape(2, 3, 4)
    x = Tensor(x0, requires_grad=True)
    y = x.permute(2, 0, 1).reshape(4, 6).transpose()
    assert y.shape == (6, 4)
    (y * 2.0).sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), np.full(x0.shape, 2.0))

def test_expand_gradient_sums():
    x = Tensor([[1.0], [2.0]], requires_grad=True)
    x.expand(2, 3).sum().backward()
    np.testing.assert_allclose(x.grad.numpy(), [[3.0], [3.0]])

def test_axis_out_of_range():
    with pytest.raises(ValueError):
        Tensor(X0).sum(axis=5)
