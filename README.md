---

# Convolutional Gradient Descent Method

**Implementation of the convolutional gradient descent method with recursive meta-optimization**

Based on the paper: **Esaulov V.A., “Convolutional Gradient Descent Method”**

Implementation authors: **Nikita N. Ishchenko, Kirill D. Kononov**

---

## 📋 What’s Inside

This repository contains two implementations of convolutional gradient descent:

1. **Base implementation** — the classical method implemented in NumPy
2. **Recursive meta-optimization** — an advanced version with a self-learning optimizer

---

## 🚀 Quick Start

### Requirements

```bash
pip install numpy matplotlib scipy
```

### Run the base implementation

```bash
python convolutional_gd_numpy.py
```

**What happens:**

* Experiments are run on 3 test functions (Rosenbrock, Levy, Ackley)
* Each function is optimized 3 times with different initial points
* A plot `results_numpy.png` is generated with the results

### Run meta-optimization

```bash
python demo_meta_optimization.py
```

**What happens:**

* Demonstration on 3 test problems
* Comparison of recursion levels (1 and 2)
* Comparison with classical gradient descent
* 3 plots with result visualizations are generated

---

## 📁 Project Structure

| File                              | Description                                           |
| --------------------------------- | ----------------------------------------------------- |
| **convolutional_gd_numpy.py**     | Base convolutional GD implementation in NumPy         |
| **meta_convolutional_gd.py**      | Recursive meta-optimization with learnable weights    |
| **demo_meta_optimization.py**     | Meta-optimization demo with visualization             |
| **results_numpy.png**             | Base implementation results                           |
| **demo_sphere_comparison.png**    | Comparison of recursion levels on the sphere function |
| **demo_rosenbrock_2d.png**        | Optimization trajectory on 2D Rosenbrock              |
| **demo_comparison.png**           | Comparison with classical GD                          |
| **meta_optimization_results.png** | Detailed meta-optimization results                    |

---

## 🧮 What Happens Under the Hood

### Base Implementation (convolutional_gd_numpy.py)

**Core idea:**
Instead of the standard gradient descent update
`x = x - α·grad`,
we apply convolution to the gradient:

```
x_{k+1} = tanh(x_k - W ⊗ ∇f(x_k))
```

**Architecture:**

```
Input (dim)
    ↓
[Kernel size 2 block] ──┐
                         ├── Averaging → tanh
[Kernel size 4 block] ──┘
    ↓
[Kernel size 8 block]
    ↓
tanh → Output
```

**Process:**

1. Generate 500 random points in the space [-1, 1]^dim
2. Each point is optimized for 50 iterations
3. The gradient is filtered by three parallel convolution blocks
4. Results are averaged and normalized via `tanh`

---

### Meta-Optimization (meta_convolutional_gd.py)

**Key difference:** The convolution weights **W are optimized themselves**.

```
Level 1: x_{k+1} = x_k - W_k · ∇f(x_k)
Level 2: W_{k+1} = W_k - η · ∇g₁(W_k)
         where g₁(w) = f(x_k - w · ∇f(x_k))
```

**Process at each iteration:**

1. **Compute the gradient** of the main function f(x)
2. **Optimize weights W:**

   * Compute g₁(w) = f(x − w·grad)
   * Compute the gradient with respect to w
   * Update W = W − lr·∇g₁(W)
3. **Apply updated weights:**

   * Perform convolution W ⊗ grad
   * Use line search to find the optimal step
   * Update x = x − α·(W ⊗ grad)
4. **Adapt the learning rate** based on progress

---

## 📊 Key Results

### Base Implementation

| Function   | Average Loss | Min Loss     | Time (s) |
| ---------- | ------------ | ------------ | -------- |
| Rosenbrock | 1.60e+05     | 1.60e+05     | 1.29     |
| Levy       | 1.62e+01     | **1.02e-02** | 1.32     |
| Ackley     | 4.48e+00     | 2.73e+00     | 1.30     |

**Best result:** Levy function

---

### Meta-Optimization

**Sphere function f(x) = Σx²:**

| Level   | Final Value  | Improvement             |
| ------- | ------------ | ----------------------- |
| Start   | 84.18        | –                       |
| Level 1 | 9.31         | 9×                      |
| Level 2 | **3.32e-13** | **253 trillion times!** |

**Comparison with classical GD (ill-conditioned function):**

* Classical GD: 3.29
* Meta-optimization: 0.66 (**5× better**)

---

## 💡 Usage Examples

### Example 1: Base Optimization

```python
from convolutional_gd_numpy import TestFunctions, SimpleConvGDOptimizer

optimizer = SimpleConvGDOptimizer(
    dim=5,
    loss_fn=TestFunctions.levy,
    n_samples=500,
    n_iterations=50
)

best_x, history = optimizer.optimize(verbose=True)

print(f"Best point: {best_x}")
print(f"Function value: {history['min_loss'][-1]:.6e}")
```

---

### Example 2: Meta-Optimization

```python
from meta_convolutional_gd import MetaConvolutionalGD
import numpy as np

def sphere(x):
    return np.sum(x**2)

optimizer = MetaConvolutionalGD(
    dim=5,
    kernel_size_w=2,
    learning_rate_base=0.1,
    max_level=2,
    grad_clip=10.0,
    adaptive_lr=True
)

x0 = np.random.randn(5) * 3
x_opt, f_opt = optimizer.optimize(
    f=sphere,
    x0=x0,
    max_iter=50,
    verbose=True
)

print(f"Initial: {sphere(x0):.6f}")
print(f"Optimum: {x_opt}")
print(f"Final: {f_opt:.2e}")
```

---

### Example 3: Level Comparison

```python
from meta_convolutional_gd import MetaConvolutionalGD
import numpy as np

def rosenbrock(x):
    return sum(100.0 * (x[1:] - x[:-1]**2)**2 + (1 - x[:-1])**2)

x0 = np.array([0.5, 0.5, 0.5])

for level in [1, 2]:
    optimizer = MetaConvolutionalGD(
        dim=3,
        max_level=level,
        learning_rate_base=0.1
    )

    x_opt, f_opt = optimizer.optimize(
        rosenbrock, x0.copy(), max_iter=50, verbose=False
    )

    print(f"Level {level}: f = {f_opt:.6e}")
```

---

## 🔧 Configuration Parameters

### SimpleConvGDOptimizer (base)

| Parameter      | Default   | Description                     |
| -------------- | --------- | ------------------------------- |
| `dim`          | –         | Problem dimensionality          |
| `loss_fn`      | –         | Objective function              |
| `n_samples`    | 1000      | Number of random initial points |
| `n_iterations` | 100       | Optimization iterations         |
| `step_size`    | 0.1       | Base step size                  |
| `kernel_sizes` | [2, 4, 8] | Convolution kernel sizes        |

---

### MetaConvolutionalGD (meta-optimization)

| Parameter            | Default | Description                  |
| -------------------- | ------- | ---------------------------- |
| `dim`                | –       | Problem dimensionality       |
| `kernel_size_w`      | 3       | Kernel size W (level 1)      |
| `kernel_size_v`      | 3       | Kernel size V (level 2)      |
| `learning_rate_base` | 0.01    | Base learning rate           |
| `max_level`          | 2       | Recursion level (1, 2, or 3) |
| `grad_clip`          | 1.0     | Gradient clipping            |
| `adaptive_lr`        | True    | Adaptive learning rate       |

### Recommendations

**For fast convergence:**

```python
max_level=1, learning_rate_base=0.5, grad_clip=5.0
```

**For high precision:**

```python
max_level=2, learning_rate_base=0.05, grad_clip=10.0, adaptive_lr=True
```

---

## 🎯 When to Use

### Base Implementation

✅ Many starting points
✅ Global optimization
✅ Parallel minimum search
✅ Fast experiments

### Meta-Optimization

✅ Ill-conditioned functions
✅ Narrow valleys in the landscape
✅ Need for structure-aware adaptation
✅ Single starting point with high precision

---

## ⚙️ Technical Details

### Gradient Computation

Finite differences:

```python
grad[i] = (f(x + ε·eᵢ) - f(x - ε·eᵢ)) / (2ε)
```

where ε = 10⁻⁷

### Convolution

```python
# Base version
result = np.convolve(padded_signal, kernel, mode='valid')

# Meta-optimization
result = signal.convolve(grad, kernel, mode='same')
```

### Normalization

* Inputs are scaled to [-1, 1]
* Output is bounded with `tanh` for stability

---

## 📈 Visualization

Plots automatically show:

* **Function convergence** (log scale)
* **Gradient norm** over iterations
* **Weight evolution W** (meta-optimization only)
* **Optimization trajectory** (2D projection)
* **Adaptive learning rate** (meta-optimization only)

---

## ⚠️ Known Limitations

1. **Rosenbrock function:** Base version does not reach the global minimum
2. **Computational complexity:** O(n_iter × n_dim) for gradient computation
3. **Dimensionality:** Tested up to dim = 10
4. **Local minima:** May get stuck (like any gradient-based method)
5. **Numerical stability:** Requires tuning `grad_clip` in extreme cases

---

## 📚 Theoretical Background

The method is based on:

1. **Convolutional Gradient Descent** (Esaulov V.A., 2025)
2. **Learned Optimizers** (Andrychowicz et al., 2016)
3. **MAML** (Finn et al., 2017)

---
