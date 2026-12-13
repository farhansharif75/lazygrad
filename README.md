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

## How to run

```bash
python scaffold.py
```

## Steps

- [x] **1.** prod
- [x] **2.** argsort
- [x] **3.** make_op_enums
- [x] **4.** LazyBuffer
- [x] **5.** lazybuffer_const
- [x] **6.** rand
- [x] **7.** lazybuffer_unary_e
- [x] **8.** lazybuffer_binary_e
- [x] **9.** lazybuffer_r
- [x] **10.** lazybuffer_reshape
- [x] **11.** lazybuffer_expand
- [x] **12.** lazybuffer_permute
- [x] **13.** Function
- [x] **14.** function_forward_backward_stubs
- [x] **15.** apply
- [x] **16.** Neg
- [x] **17.** Relu
- [x] **18.** Log
- [x] **19.** Exp
- [x] **20.** Sqrt
- [x] **21.** Sigmoid
- [x] **22.** Add
- [x] **23.** Sub
- [x] **24.** Mul
- [x] **25.** Div
- [x] **26.** sum_function_forward
- [x] **27.** sum_function_backward
- [x] **28.** max_function_forward
- [x] **29.** max_function_backward
- [x] **30.** Reshape
- [x] **31.** expand_function_forward
- [x] **32.** expand_function_backward
- [x] **33.** permute_function_forward_backward
- [x] **34.** Tensor
- [x] **35.** tensor_from_data
- [x] **36.** tensor_creation_helpers
- [x] **37.** tensor_randn
- [x] **38.** build_topological_order
- [x] **39.** tensor_backward
- [x] **40.** bind_unary_tensor_methods
- [x] **41.** broadcasted
- [x] **42.** bind_binary_tensor_methods
- [x] **43.** bind_movement_tensor_methods
- [x] **44.** bind_reduce_tensor_methods
- [x] **45.** tensor_mean
- [x] **46.** tensor_transpose
- [x] **47.** tensor_matmul_2d
- [x] **48.** tensor_softmax
- [x] **49.** tensor_log_softmax
- [x] **50.** sparse_categorical_cross_entropy
- [x] **51.** Linear
- [x] **52.** MLP
- [x] **53.** sgd_step
- [x] **54.** zero_grad
- [x] **55.** make_toy_digit_dataset
- [x] **56.** accuracy
- [x] **57.** train_mlp
- [x] **58.** evaluate_mlp

---

Built on Deep-ML.
