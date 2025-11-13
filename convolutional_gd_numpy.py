"""
Реализация метода сверточного градиентного спуска на NumPy
Implementation of Convolutional Gradient Descent Method using NumPy only
Based on: Есаулов В.А. "Метод сверточного градиентного спуска"
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Callable, Tuple, List, Dict
import time


# ============================================================================
# Тестовые функции / Test Functions
# ============================================================================

class TestFunctions:
    """Класс с тестовыми функциями для оптимизации"""
    
    @staticmethod
    def rosenbrock(x: np.ndarray) -> np.ndarray:
        """
        Функция Розенброка
        f(x) = sum_{i=1}^{n-1} [100(x_{i+1} - x_i^2)^2 + (1 - x_i)^2]
        Минимум: f(1, 1, ..., 1) = 0
        """
        # Нормализация из [-1, 1] в область поиска [-5, 5]
        x_scaled = x * 5.0
        
        if x.ndim == 1:
            sum_term = np.sum(
                100.0 * (x_scaled[1:] - x_scaled[:-1]**2)**2 + 
                (1 - x_scaled[:-1])**2
            )
        else:
            sum_term = np.sum(
                100.0 * (x_scaled[:, 1:] - x_scaled[:, :-1]**2)**2 + 
                (1 - x_scaled[:, :-1])**2,
                axis=1
            )
        return sum_term
    
    @staticmethod
    def levy(x: np.ndarray) -> np.ndarray:
        """
        Функция Леви
        Минимум: f(1, 1, ..., 1) = 0
        """
        # Нормализация из [-1, 1] в [-10, 10]
        x_scaled = x * 10.0
        
        w = 1 + (x_scaled - 1) / 4
        
        if x.ndim == 1:
            term1 = np.sin(np.pi * w[0])**2
            term2 = np.sum((w[:-1] - 1)**2 * (1 + 10 * np.sin(np.pi * w[:-1] + 1)**2))
            term3 = (w[-1] - 1)**2 * (1 + np.sin(2 * np.pi * w[-1])**2)
        else:
            term1 = np.sin(np.pi * w[:, 0])**2
            term2 = np.sum((w[:, :-1] - 1)**2 * (1 + 10 * np.sin(np.pi * w[:, :-1] + 1)**2), axis=1)
            term3 = (w[:, -1] - 1)**2 * (1 + np.sin(2 * np.pi * w[:, -1])**2)
        
        return term1 + term2 + term3
    
    @staticmethod
    def ackley(x: np.ndarray, a: float = 20, b: float = 0.2, c: float = 2*np.pi) -> np.ndarray:
        """
        Функция Экли (Ackley)
        Минимум: f(0, 0, ..., 0) = 0
        """
        # Нормализация из [-1, 1] в [-5, 5]
        x_scaled = x * 5.0
        
        if x.ndim == 1:
            d = len(x_scaled)
            sum1 = np.sum(x_scaled**2)
            sum2 = np.sum(np.cos(c * x_scaled))
        else:
            d = x_scaled.shape[1]
            sum1 = np.sum(x_scaled**2, axis=1)
            sum2 = np.sum(np.cos(c * x_scaled), axis=1)
        
        term1 = -a * np.exp(-b * np.sqrt(sum1 / d))
        term2 = -np.exp(sum2 / d)
        
        return term1 + term2 + a + np.e


# ============================================================================
# Вспомогательные функции / Helper Functions
# ============================================================================

def compute_gradient(func: Callable, x: np.ndarray, eps: float = 1e-7) -> np.ndarray:
    """
    Вычисление градиента методом конечных разностей
    
    Args:
        func: целевая функция
        x: точка, в которой вычисляется градиент (shape: (batch_size, dim) или (dim,))
        eps: шаг для конечных разностей
        
    Returns:
        градиент (той же формы что и x)
    """
    if x.ndim == 1:
        grad = np.zeros_like(x)
        for i in range(len(x)):
            x_plus = x.copy()
            x_plus[i] += eps
            x_minus = x.copy()
            x_minus[i] -= eps
            grad[i] = (func(x_plus) - func(x_minus)) / (2 * eps)
        return grad
    else:
        grad = np.zeros_like(x)
        for i in range(x.shape[1]):
            x_plus = x.copy()
            x_plus[:, i] += eps
            x_minus = x.copy()
            x_minus[:, i] -= eps
            grad[:, i] = (func(x_plus) - func(x_minus)) / (2 * eps)
        return grad


def conv1d(signal: np.ndarray, kernel: np.ndarray) -> np.ndarray:
    """
    Одномерная свертка
    
    Args:
        signal: входной сигнал (batch_size, dim) или (dim,)
        kernel: ядро свертки (kernel_size,)
        
    Returns:
        результат свертки (той же формы что и signal)
    """
    kernel_size = len(kernel)
    pad_size = kernel_size // 2
    
    if signal.ndim == 1:
        # Дополняем сигнал нулями по краям
        padded = np.pad(signal, pad_size, mode='edge')
        result = np.convolve(padded, kernel, mode='valid')
        return result[:len(signal)]
    else:
        # Батч обработка
        batch_size, dim = signal.shape
        result = np.zeros_like(signal)
        for i in range(batch_size):
            padded = np.pad(signal[i], pad_size, mode='edge')
            result[i] = np.convolve(padded, kernel, mode='valid')[:dim]
        return result


# ============================================================================
# Блок сверточного градиентного спуска / Convolutional GD Block
# ============================================================================

class ConvGradientDescentBlock:
    """
    Элементарный блок сверточного градиентного спуска
    Реализует формулу (8): x_{k+1} = σ(x_k - W ⊗ ∇f(x_k))
    """
    
    def __init__(self, dim: int, kernel_size: int, activation=None):
        """
        Args:
            dim: размерность входного вектора
            kernel_size: размер ядра свертки
            activation: функция активации
        """
        self.dim = dim
        self.kernel_size = kernel_size
        
        # Инициализация ядра свертки (малыми случайными значениями)
        self.kernel = np.random.randn(kernel_size) * 0.01
        
        # Функция активации
        self.activation = activation if activation is not None else lambda x: x
        
    def forward(self, x: np.ndarray, grad: np.ndarray) -> np.ndarray:
        """
        Прямой проход блока
        
        Args:
            x: текущее положение
            grad: градиент функции в точке x
            
        Returns:
            обновленное положение
        """
        # Применяем свертку к градиенту
        filtered_grad = conv1d(grad, self.kernel)
        
        # Обновление: x_{k+1} = x_k - W ⊗ ∇f(x_k)
        x_new = x - filtered_grad
        
        # Применяем функцию активации
        x_new = self.activation(x_new)
        
        return x_new
    
    def update_kernel(self, gradient: np.ndarray, learning_rate: float):
        """Обновление весов ядра свертки"""
        self.kernel -= learning_rate * gradient


# ============================================================================
# Нейросетевая архитектура / Neural Network Architecture
# ============================================================================

class ConvGradientDescentNet:
    """
    Полная нейросетевая архитектура для сверточного градиентного спуска
    
    Архитектура:
    1. Вход (dim)
    2. Параллельные блоки с kernel_size=[2, 4]
    3. Усреднение выходов
    4. Сигмоидальная активация (tanh)
    5. Блок с kernel_size=8
    """
    
    def __init__(self, dim: int, kernel_sizes: List[int] = [2, 4, 8]):
        self.dim = dim
        
        # Параллельные блоки (без активации)
        self.parallel_blocks = [
            ConvGradientDescentBlock(dim, kernel_sizes[0]),
            ConvGradientDescentBlock(dim, kernel_sizes[1])
        ]
        
        # Финальный блок
        self.final_block = ConvGradientDescentBlock(dim, kernel_sizes[2])
        
    def forward(self, x: np.ndarray, loss_fn: Callable) -> np.ndarray:
        """
        Прямой проход сети
        
        Args:
            x: входные точки
            loss_fn: целевая функция для вычисления градиента
            
        Returns:
            обновленные точки
        """
        # Вычисляем градиент
        grad = compute_gradient(loss_fn, x)
        
        # Применяем параллельные блоки
        outputs = []
        for block in self.parallel_blocks:
            out = block.forward(x, grad)
            outputs.append(out)
        
        # Усреднение выходов
        x_averaged = np.mean(outputs, axis=0)
        
        # Сигмоидальная активация (tanh для [-1, 1])
        x_activated = np.tanh(x_averaged)
        
        # Финальный блок
        grad2 = compute_gradient(loss_fn, x_activated)
        x_final = self.final_block.forward(x_activated, grad2)
        
        # Финальная активация
        x_final = np.tanh(x_final)
        
        return x_final


# ============================================================================
# Упрощенный оптимизатор / Simplified Optimizer
# ============================================================================

class SimpleConvGDOptimizer:
    """Упрощенный оптимизатор на основе сверточного градиентного спуска"""
    
    def __init__(
        self,
        dim: int,
        loss_fn: Callable,
        n_samples: int = 1000,
        n_iterations: int = 100,
        step_size: float = 0.1,
        kernel_sizes: List[int] = [2, 4, 8]
    ):
        self.dim = dim
        self.loss_fn = loss_fn
        self.n_samples = n_samples
        self.n_iterations = n_iterations
        self.step_size = step_size
        
        # Создаем блоки градиентного спуска
        self.blocks = [
            ConvGradientDescentBlock(dim, k) for k in kernel_sizes
        ]
        
        self.history = {
            'loss': [],
            'min_loss': [],
            'mean_loss': []
        }
    
    def optimize(self, verbose: bool = True) -> Tuple[np.ndarray, dict]:
        """Выполнение оптимизации"""
        # Генерируем начальные точки в [-1, 1]^dim
        X = np.random.rand(self.n_samples, self.dim) * 2 - 1
        
        if verbose:
            print(f"Starting optimization...")
            print(f"Dimension: {self.dim}")
            print(f"Samples: {self.n_samples}")
            print(f"Iterations: {self.n_iterations}")
            print("-" * 60)
        
        start_time = time.time()
        
        for iteration in range(self.n_iterations):
            # Вычисляем градиенты
            grads = compute_gradient(self.loss_fn, X)
            
            # Применяем блоки и усредняем результаты
            outputs = []
            for block in self.blocks:
                out = block.forward(X, grads)
                outputs.append(out)
            
            # Усреднение и ограничение в [-1, 1]
            X = np.mean(outputs, axis=0)
            X = np.tanh(X)  # ограничиваем в [-1, 1]
            
            # Вычисляем статистику
            losses = self.loss_fn(X)
            min_loss = np.min(losses)
            mean_loss = np.mean(losses)
            
            self.history['loss'].append(mean_loss)
            self.history['min_loss'].append(min_loss)
            self.history['mean_loss'].append(mean_loss)
            
            if verbose and (iteration + 1) % 10 == 0:
                print(f"Iteration {iteration + 1}/{self.n_iterations}: "
                      f"Min loss: {min_loss:.6e}, Mean loss: {mean_loss:.6e}")
        
        elapsed_time = time.time() - start_time
        
        # Находим лучшую точку
        losses = self.loss_fn(X)
        best_idx = np.argmin(losses)
        best_x = X[best_idx]
        best_loss = losses[best_idx]
        
        if verbose:
            print("\n" + "=" * 60)
            print(f"Optimization completed in {elapsed_time:.2f} seconds")
            print(f"Best loss: {best_loss:.6e}")
            print("=" * 60)
        
        return best_x, self.history


# ============================================================================
# Функции для экспериментов / Experimental Functions
# ============================================================================

def run_experiment(
    func_name: str,
    loss_fn: Callable,
    dim: int = 10,
    n_runs: int = 5,
    **optimizer_kwargs
) -> dict:
    """Запуск эксперимента"""
    print("\n" + "=" * 80)
    print(f"Running experiment: {func_name}")
    print("=" * 80)
    
    results = {
        'best_losses': [],
        'best_x': [],
        'times': [],
        'histories': []
    }
    
    for run in range(n_runs):
        print(f"\nRun {run + 1}/{n_runs}")
        print("-" * 60)
        
        optimizer = SimpleConvGDOptimizer(
            dim=dim,
            loss_fn=loss_fn,
            **optimizer_kwargs
        )
        
        start_time = time.time()
        best_x, history = optimizer.optimize(verbose=True)
        elapsed = time.time() - start_time
        
        best_loss = loss_fn(best_x.reshape(1, -1))[0]
        results['best_losses'].append(best_loss)
        results['best_x'].append(best_x)
        results['times'].append(elapsed)
        results['histories'].append(history)
    
    # Статистика
    results['mean_loss'] = np.mean(results['best_losses'])
    results['std_loss'] = np.std(results['best_losses'])
    results['min_loss'] = np.min(results['best_losses'])
    results['max_loss'] = np.max(results['best_losses'])
    results['mean_time'] = np.mean(results['times'])
    results['std_time'] = np.std(results['times'])
    
    print("\n" + "=" * 80)
    print(f"Experiment Summary: {func_name}")
    print("=" * 80)
    print(f"Mean loss: {results['mean_loss']:.6e} ± {results['std_loss']:.6e}")
    print(f"Min loss: {results['min_loss']:.6e}")
    print(f"Max loss: {results['max_loss']:.6e}")
    print(f"Mean time: {results['mean_time']:.2f} ± {results['std_time']:.2f} seconds")
    print("=" * 80)
    
    return results


def plot_results(results_dict: dict, save_path: str = None):
    """Построение графиков результатов"""
    n_funcs = len(results_dict)
    fig, axes = plt.subplots(1, n_funcs, figsize=(6*n_funcs, 5))
    
    if n_funcs == 1:
        axes = [axes]
    
    for idx, (func_name, results) in enumerate(results_dict.items()):
        ax = axes[idx]
        
        # Усредняем истории
        all_losses = [h['min_loss'] for h in results['histories']]
        all_losses = np.array(all_losses)
        
        mean_loss = all_losses.mean(axis=0)
        std_loss = all_losses.std(axis=0)
        
        iterations = np.arange(len(mean_loss))
        
        ax.plot(iterations, mean_loss, label='Mean Loss', linewidth=2)
        ax.fill_between(iterations, 
                        mean_loss - 1.96*std_loss, 
                        mean_loss + 1.96*std_loss,
                        alpha=0.3, label='95% CI')
        
        ax.set_xlabel('Iteration')
        ax.set_ylabel('Loss')
        ax.set_title(f'{func_name} Function')
        ax.set_yscale('log')
        ax.grid(True, alpha=0.3)
        ax.legend()
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Plot saved to {save_path}")
    
    return fig


# ============================================================================
# Главная функция / Main Function
# ============================================================================

def main():
    """Главная функция для запуска экспериментов"""
    
    # Параметры эксперимента (упрощенные)
    dim = 5
    n_runs = 3
    n_samples = 500
    n_iterations = 50
    
    print("=" * 80)
    print("CONVOLUTIONAL GRADIENT DESCENT - NUMERICAL EXPERIMENTS")
    print("=" * 80)
    print(f"\nExperimental Setup:")
    print(f"  Dimension: {dim}")
    print(f"  Number of runs: {n_runs}")
    print(f"  Samples per run: {n_samples}")
    print(f"  Iterations: {n_iterations}")
    
    # Тестовые функции
    test_functions = {
        'Rosenbrock': TestFunctions.rosenbrock,
        'Levy': TestFunctions.levy,
        'Ackley': TestFunctions.ackley
    }
    
    # Запускаем эксперименты
    all_results = {}
    
    for func_name, loss_fn in test_functions.items():
        results = run_experiment(
            func_name=func_name,
            loss_fn=loss_fn,
            dim=dim,
            n_runs=n_runs,
            n_samples=n_samples,
            n_iterations=n_iterations
        )
        all_results[func_name] = results
    
    # Визуализация
    fig = plot_results(all_results, save_path='./results_numpy.png')
    plt.close()
    
    # Сохраняем сводную таблицу
    print("\n" + "=" * 80)
    print("FINAL SUMMARY TABLE")
    print("=" * 80)
    print(f"{'Function':<15} {'Mean Loss':<15} {'Std Loss':<15} {'Min Loss':<15} {'Time (s)'}")
    print("-" * 80)
    for func_name, results in all_results.items():
        print(f"{func_name:<15} {results['mean_loss']:<15.6e} {results['std_loss']:<15.6e} "
              f"{results['min_loss']:<15.6e} {results['mean_time']:<10.2f}")
    print("=" * 80)
    
    return all_results


if __name__ == "__main__":
    results = main()
