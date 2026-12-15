from lazygrad.data import make_toy_digit_dataset
from lazygrad.losses import sparse_categorical_cross_entropy
from lazygrad.nn import MLP, Linear, sgd_step, zero_grad
from lazygrad.tensor import Tensor
from lazygrad.train import accuracy, evaluate_mlp, train_mlp

__version__ = "0.1.0"

__all__ = ["Tensor", "Linear", "MLP", "sgd_step", "zero_grad",
           "sparse_categorical_cross_entropy", "make_toy_digit_dataset",
           "accuracy", "train_mlp", "evaluate_mlp"]
