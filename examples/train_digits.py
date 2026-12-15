"""Train a small MLP on the toy digit dataset and report held-out accuracy."""
from lazygrad.data import make_toy_digit_dataset
from lazygrad.losses import sparse_categorical_cross_entropy
from lazygrad.nn import MLP
from lazygrad.tensor import Tensor
from lazygrad.train import accuracy, evaluate_mlp, train_mlp

def main() -> None:
    X_train, y_train = make_toy_digit_dataset(num_samples=200, seed=0)
    X_test, y_test = make_toy_digit_dataset(num_samples=60, seed=1)
    print("train features:", X_train.shape, "labels:", y_train.shape)

    untrained = MLP(X_train.shape[1], 16, int(y_train.max()) + 1, seed=0)
    logits = untrained(Tensor(X_train))
    print("initial loss:    ", round(sparse_categorical_cross_entropy(logits, y_train).item(), 4))
    print("initial accuracy:", round(accuracy(logits, y_train), 4))

    model, losses = train_mlp(X_train, y_train, epochs=30, learning_rate=0.1, hidden=16, seed=0)
    print("loss[0], loss[-1]:", round(losses[0], 4), round(losses[-1], 4))
    print("test accuracy:   ", round(evaluate_mlp(model, X_test, y_test), 4))

if __name__ == "__main__":
    main()
