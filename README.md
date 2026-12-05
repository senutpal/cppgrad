# cppgrad

a c++17 implementation of andrej karpathy's [micrograd](https://github.com/karpathy/micrograd) using a minimal tape-based autograd engine.

## files

- `engine.hpp`: tape-based scalar autograd (`Value`, `Node`, `+`, `*`, `pow`, `relu`, `backward`)
- `nn.hpp`: `Neuron`, `Layer`, and `MLP`
- `main.cpp`: 3-4-4-1 mlp trained on 4 examples

## build & run

```sh
g++ -std=c++17 -O2 main.cpp -o main && ./main
```

```text
step	loss
0	4.39165
20	1.04317
40	0.0487964
60	0.00125579
80	0.000137133
99	8.81334e-05

target	pred
 1	 1.00561
-1	-1
-1	-1.00014
 1	 0.99257
```
