# lazygrad: a tinygrad-like autograd engine

![tests](https://github.com/farhansharif75/lazygrad/actions/workflows/tests.yml/badge.svg?branch=main&event=push)

A minimal deep learning framework built from scratch in NumPy, inspired by the
architecture of [tinygrad](https://github.com/tinygrad/tinygrad). It includes:

- a buffer layer over NumPy (`LazyBuffer`), structured so that lazy evaluation can be added later
- a reverse-mode automatic differentiation engine
- a `Tensor` API with broadcasting, movement ops, reductions, matmul and softmax
- neural network primitives (`Linear`, `MLP`, SGD, cross-entropy)

The project ends by training a small MLP on a toy digit dataset, showing how
real autograd libraries work under the hood. Every op currently executes eagerly;
`LazyBuffer` is the seam where deferred execution or another backend could be added.

## Installation

```bash
git clone https://github.com/farhansharif75/lazygrad.git
cd lazygrad
pip install -e ".[dev]"
```

Requires Python 3.10 or newer.

## Quick start

```python
from lazygrad import Tensor

x = Tensor([[1.0, 2.0, 3.0]], requires_grad=True)
y = (x * x).sum()
y.backward()
print(x.grad.numpy())   # [[2. 4. 6.]]
```

Train a small MLP on the toy digit dataset:

```python
from lazygrad import make_toy_digit_dataset, train_mlp, evaluate_mlp

X_train, y_train = make_toy_digit_dataset(200, seed=0)
X_test, y_test = make_toy_digit_dataset(60, seed=1)

model, losses = train_mlp(X_train, y_train, epochs=50, learning_rate=0.1, hidden=16)
print(losses[0], losses[-1])                       # loss falls during training
print(evaluate_mlp(model, X_test, y_test))         # held-out accuracy
```

The same flow is in [`examples/train_digits.py`](examples/train_digits.py).

## Architecture

The library is built in layers, and each layer builds on the one below it:

```
Tensor        requires_grad, grad, backward()   autograd bookkeeping
   ↓
Function      forward / backward per op         graph edges + gradient rules
   ↓
LazyBuffer    unary, binary, reduce, movement   raw computation
   ↓
NumPy         ndarray                           storage and arithmetic
```

Every operation is expressed through a small primitive set: unary ops, binary ops,
reductions, and three movement ops (reshape, expand, permute). Everything else,
including broadcasting, matmul, softmax and the loss, is composed from those, so
gradients flow through all of it automatically. Gradient computation works on
`LazyBuffer`s directly, so it does not build a graph of its own.

## Project structure

```
src/lazygrad/
  ops.py         op enums (UnaryOps, BinaryOps, ReduceOps, MovementOps)
  lazybuffer.py  LazyBuffer: the compute layer over NumPy
  function.py    Function base class and every differentiable op
  tensor.py      Tensor, broadcasting, composed ops, and the backward pass
  nn.py          Linear, MLP, SGD
  losses.py      sparse categorical cross-entropy
  data.py        toy digit dataset
  train.py       training and evaluation helpers
tests/           pytest suite, including finite-difference gradient checks
examples/        runnable scripts, such as training the digit MLP
```

## Development

```bash
pytest     # tests, including finite-difference gradient checks
mypy       # type checking (configured in pyproject.toml)
```

Both run on every push through GitHub Actions.

## Acknowledgements

This repository is a refactored version of my solution to the DeepML project
["Build Your Own teenygrad: A Tiny Tensor Autograd Engine"](https://www.deep-ml.com/projects/build-your-own-teenygrad-a-tiny-tensor-autograd-engine),
refactored with assistance from Claude. DeepML can push each user's work on a
project to a public repo automatically, so repositories like this one are common.
This one aims to be a clean, installable, well-tested version of that engine: it
adds a pytest suite with finite-difference gradient checks, type hints,
docstrings, and a package layout.

_This is an independent educational implementation and is not affiliated with
tinygrad or DeepML._
