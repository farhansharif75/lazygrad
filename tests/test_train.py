import numpy as np
import pytest

from lazygrad import (Tensor, accuracy, evaluate_mlp, make_toy_digit_dataset,
                      train_mlp)

def test_accuracy_accepts_tensor_and_array():
    logits = [[2.0, 0.0], [0.0, 1.0], [3.0, 1.0]]
    assert accuracy(logits, [0, 1, 1]) == pytest.approx(2 / 3)
    assert accuracy(Tensor(logits), np.array([0, 1, 0])) == 1.0

def test_train_mlp_validates_inputs():
    with pytest.raises(ValueError):
        train_mlp(np.ones((4, 2)), [0, 1, 0], epochs=1)
    with pytest.raises(ValueError):
        train_mlp(np.ones(4), [0, 1, 0, 1], epochs=1)

def test_train_mlp_returns_model_and_loss_curve():
    X, y = make_toy_digit_dataset(40, seed=0)
    model, losses = train_mlp(X, y, epochs=5, hidden=8, seed=0)
    assert len(losses) == 5 and all(np.isfinite(losses))
    assert len(model.parameters()) == 4

def test_toy_digits_end_to_end():
    X_train, y_train = make_toy_digit_dataset(200, seed=0)
    X_test, y_test = make_toy_digit_dataset(60, seed=1)
    model, losses = train_mlp(X_train, y_train, epochs=50, learning_rate=0.1, hidden=16, seed=0)
    assert losses[-1] < losses[0]
    assert evaluate_mlp(model, X_test, y_test) >= 0.9
