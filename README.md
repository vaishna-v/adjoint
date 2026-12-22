# adjoint

A simple [micrograd](https://github.com/karpathy/micrograd)-style autograd engine written in C++ from scratch.

Currently supports:
- Scalar values
- Computational graph construction
- Automatic differentiation using backpropagation
- Basic arithmetic operations: `+`, `-`, `*`, `/`

## Build

```bash
g++ main.cpp Value.cpp -o adjoint
./adjoint
```

## Status

A small learning project. More functionality will be added over time.
