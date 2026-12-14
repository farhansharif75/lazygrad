# lazygrad: a tinygrad-like autograd engine

A minimal deep learning framework built from scratch in NumPy, heavily inspired by the
architecture of [tinygrad](https://github.com/tinygrad/tinygrad). It includes:

- a buffer layer over NumPy (`LazyBuffer`), structured so that lazy evaluation can be added later (this was tinygrad's naming convention until December 2024)
- a `Tensor` API with broadcasting and movement ops
- neural network primitives (`Linear`, `MLP`, SGD, cross-entropy)

The project ends by training a small MLP on a toy digit dataset, showing how
real autograd libraries work under the hood. _This repo is currently being refactored._

## Quick start

```python
from lazygrad import Tensor

x = Tensor([[1.0, 2.0, 3.0]], requires_grad=True)
y = (x * x).sum()
y.backward()
print(x.grad.numpy())   # [[2. 4. 6.]]
```

## Running the tests

```bash
pip install -e ".[dev]"
pytest
```

## Architecture

The library is built in layers. Each layer only knows about the one below it:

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
including softmax, matmul and the loss, is composed from those, so gradients flow
through all of it automatically.

## Project structure

```
src/lazygrad/
  ops.py         op enums (UnaryOps, BinaryOps, ReduceOps, MovementOps)
  lazybuffer.py  LazyBuffer: the compute layer over NumPy
  function.py    Function base class and every differentiable op
  tensor.py      Tensor, broadcasting, and the backward pass
  nn.py          Linear, MLP, SGD
  losses.py      sparse categorical cross-entropy
  data.py        toy digit dataset
  train.py       training and evaluation helpers
tests/           pytest suite, including finite-difference gradient checks
examples/        runnable scripts, such as training the digit MLP
```

## Acknowledgements

**This repository is a refactored version (using Claude) of my solution to the DeepML project
["Build Your Own teenygrad: A Tiny Tensor Autograd Engine"](https://www.deep-ml.com/projects/build-your-own-teenygrad-a-tiny-tensor-autograd-engine).
DeepML can push each user's work on a project to a public repo automatically, so
repositories like this one are common. This repo, in particular, aims to be a clean, installable, and
well-tested version of that engine: it adds a pytest suite with finite-difference
gradient checks, type hints, docstrings, and a package layout. The work presented here is an independent educational implementation and is not affiliated with tinygrad or DeepML.**
