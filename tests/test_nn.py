import numpy as np
import pytest

from lazygrad import (MLP, Linear, Tensor, sgd_step,
                      sparse_categorical_cross_entropy, zero_grad)

def test_linear_known_values():
    lin = Linear(3, 2, seed=0)
    lin.weight = Tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]], requires_grad=True)
    lin.bias = Tensor([0.5, -0.5], requires_grad=True)
    out = lin(Tensor([[1.0, 2.0, 3.0], [0.0, 1.0, 0.0]]))
    np.testing.assert_allclose(out.numpy(), [[4.5, 4.5], [0.5, 0.5]])

def test_linear_gradients_reach_parameters():
    lin = Linear(3, 2, seed=0)
    lin(Tensor(np.ones((4, 3)))).sum().backward()
    assert lin.weight.grad.shape == (3, 2)
    assert lin.bias.grad.shape == (2,)
    np.testing.assert_allclose(lin.bias.grad.numpy(), [4.0, 4.0])  # one per sample

def test_seeded_init_is_reproducible_and_layers_differ():
    a, b = MLP(3, 4, 2, seed=0), MLP(3, 4, 2, seed=0)
    for p, q in zip(a.parameters(), b.parameters()):
        np.testing.assert_array_equal(p.numpy(), q.numpy())
    assert not np.array_equal(a.l1.weight.numpy()[:, :2], a.l1.bias.numpy()[:2].reshape(1, 2))

def test_mlp_shapes_and_parameter_count():
    m = MLP(9, 16, 3, seed=0)
    assert m(Tensor(np.ones((5, 9)))).shape == (5, 3)
    assert len(m.parameters()) == 4 and all(p.requires_grad for p in m.parameters())

def test_sgd_step_and_zero_grad():
    p = Tensor([1.0, 2.0], requires_grad=True)
    q = Tensor([5.0], requires_grad=True)  # no gradient: must be left alone
    (p * 3.0).sum().backward()
    sgd_step([p, q], learning_rate=0.1)
    np.testing.assert_allclose(p.numpy(), [0.7, 1.7], rtol=1e-6)
    np.testing.assert_allclose(q.numpy(), [5.0])
    zero_grad([p, q])
    assert p.grad is None

def test_loss_uniform_logits_is_log_classes():
    loss = sparse_categorical_cross_entropy([[0.0] * 3, [0.0] * 3], [1, 2])
    assert loss.shape == ()
    np.testing.assert_allclose(loss.item(), np.log(3), rtol=1e-6)


def test_loss_confident_prediction():
    loss = sparse_categorical_cross_entropy(Tensor([[10.0, 0.0, 0.0]]), [0])
    np.testing.assert_allclose(loss.item(), np.log1p(2 * np.exp(-10.0)), rtol=0, atol=1e-6)

def test_loss_gradient_is_softmax_minus_onehot_over_n():
    x0 = np.array([[1.0, 2.0, 3.0], [0.5, -1.0, 2.0]])
    labels = [2, 0]
    x = Tensor(x0, requires_grad=True)
    sparse_categorical_cross_entropy(x, labels).backward()
    expected = Tensor(x0).softmax().numpy() - np.eye(3)[labels]
    np.testing.assert_allclose(x.grad.numpy(), expected / 2, rtol=1e-4, atol=1e-6)

@pytest.mark.parametrize("logits,labels", [
    ([[0.0, 0.0]], [2]),          # label out of range
    ([[0.0, 0.0]], [-1]),
    ([[0.0, 0.0]], [0, 1]),       # wrong label count
    ([0.0, 0.0], [0]),            # not 2-D
])
def test_loss_validation(logits, labels):
    with pytest.raises(ValueError):
        sparse_categorical_cross_entropy(logits, labels)

def test_training_learns_and_gates():
    X = Tensor([[0, 0], [0, 1], [1, 0], [1, 1]])
    y = [0, 0, 0, 1]  # AND
    model = MLP(2, 8, 2, seed=0)
    first = None
    for _ in range(500):
        loss = sparse_categorical_cross_entropy(model(X), y)
        first = loss.item() if first is None else first
        loss.backward()
        sgd_step(model.parameters(), 0.3)
        zero_grad(model.parameters())
    assert loss.item() < first
    preds = model(X).numpy().argmax(axis=1)
    assert (preds == np.array(y)).all()
