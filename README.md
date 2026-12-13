# lazygrad: a tinygrad-like autograd engine

A minimal deep learning framework built from scratch in NumPy, inspired by the
architecture of [tinygrad](https://github.com/tinygrad/tinygrad). It includes:

- a buffer layer over NumPy (`LazyBuffer`), structured so that lazy evaluation can be added later
- a reverse-mode automatic differentiation engine
- a `Tensor` API with broadcasting and movement ops
- neural network primitives (`Linear`, `MLP`, SGD, cross-entropy)

The project ends by training a small MLP on a toy digit dataset, showing how
real autograd libraries work under the hood.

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

## Acknowledgements

This project is based on an exercise from the [DeepML](https://www.deep-ml.com/projects/build-your-own-teenygrad-a-tiny-tensor-autograd-engine) website. It is an independent
educational implementation and is not affiliated with tinygrad or DeepML.
