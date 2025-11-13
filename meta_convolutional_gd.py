"""
Реализация рекурсивной метаоптимизации с изображения
Recursive Meta-Optimization with Convolutional Gradient Descent

Схема состоит из трех уровней:
1. Основная оптимизация: x_{k+1} = x_k - W_k * ∇f(x_k)
2. Оптимизация весов W: g_1(w) = f(x_k - w * ∇f(x_k)) → min
3. Мета-оптимизация V: g_2(ν) = f(x_k - (w_k - ν * ∇g_1(w_k)) * ∇f(x_k)) → min
"""

import numpy as np
import matplotlib.pyplot as plt
from typing import Callable, Tuple, Optional
from scipy import signal


class MetaConvolutionalGD:
    """
    Рекурсивный сверточный градиентный спуск с метаоптимизацией
    """
    
    def __init__(
        self,
        dim: int,
        kernel_size_w: int = 3,
        kernel_size_v: int = 3,
        learning_rate_base: float = 0.01,
        max_level: int = 2,
        reg_coef: float = 0.01,
        grad_clip: float = 1.0,
        adaptive_lr: bool = True
    ):
        """
        Parameters:
        -----------
        dim : int
            Размерность пространства оптимизации
        kernel_size_w : int
            Размер ядра свертки для уровня W
        kernel_size_v : int
            Размер ядра свертки для уровня V
        learning_rate_base : float
            Базовая скорость обучения
        max_level : int
            Максимальный уровень рекурсии (1, 2, или 3)
        reg_coef : float
            Коэффициент регуляризации для ||x_{k+1} - x_k||
        grad_clip : float
            Клиппинг градиента
        adaptive_lr : bool
            Использовать адаптивный learning rate
        """
        self.dim = dim
        self.kernel_size_w = kernel_size_w
        self.kernel_size_v = kernel_size_v
        self.learning_rate_base = learning_rate_base
        self.max_level = max_level
        self.reg_coef = reg_coef
        self.grad_clip = grad_clip
        self.adaptive_lr = adaptive_lr
        
        # Инициализация ядер свертки
        self.W = self._init_kernel(kernel_size_w)
        self.V = self._init_kernel(kernel_size_v) if max_level >= 2 else None
        
        # Адаптивный learning rate
        self.current_lr = learning_rate_base
        self.best_f = float('inf')
        self.patience_counter = 0
        
        # История оптимизации
        self.history = {
            'x': [],
            'f': [],
            'W': [],
            'V': [],
            'grad_norm': [],
            'lr': []
        }
        
    def _init_kernel(self, size: int) -> np.ndarray:
        """Инициализация ядра свертки"""
        # Более консервативная инициализация
        kernel = np.ones(size) * (self.learning_rate_base / size)
        return kernel
    
    def _clip_gradient(self, grad: np.ndarray) -> np.ndarray:
        """Клиппинг градиента для численной устойчивости"""
        norm = np.linalg.norm(grad)
        if norm > self.grad_clip:
            grad = grad * (self.grad_clip / norm)
        return grad
    
    def _update_learning_rate(self, f_current: float):
        """Адаптивное обновление learning rate"""
        if not self.adaptive_lr:
            return
        
        if f_current < self.best_f:
            self.best_f = f_current
            self.patience_counter = 0
            # Немного увеличиваем lr при улучшении
            self.current_lr = min(self.current_lr * 1.05, self.learning_rate_base * 10)
        else:
            self.patience_counter += 1
            # Уменьшаем lr при отсутствии прогресса
            if self.patience_counter >= 5:
                self.current_lr *= 0.9
                self.patience_counter = 0
    
    def _convolve_gradient(self, grad: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        """
        Свертка градиента с ядром
        Реализует операцию W * ∇f
        """
        # Дополняем ядро нулями до размерности градиента
        if len(kernel) < len(grad):
            # Используем циркулянтную свертку
            result = signal.convolve(grad, kernel, mode='same')
        else:
            result = grad * kernel[0]
        
        return result
    
    def _compute_gradient(self, f: Callable, x: np.ndarray, eps: float = 1e-7) -> np.ndarray:
        """
        Численное вычисление градиента с клиппингом
        ∇f(x)
        """
        grad = np.zeros_like(x)
        fx = f(x)
        
        # Проверка на nan/inf
        if not np.isfinite(fx):
            return np.zeros_like(x)
        
        for i in range(len(x)):
            x_plus = x.copy()
            x_plus[i] += eps
            fx_plus = f(x_plus)
            
            if np.isfinite(fx_plus):
                grad[i] = (fx_plus - fx) / eps
            else:
                grad[i] = 0.0
        
        # Клиппинг градиента
        grad = self._clip_gradient(grad)
        
        return grad
    
    def _g1_function(self, w: np.ndarray, x_k: np.ndarray, grad_f: np.ndarray, f: Callable) -> float:
        """
        Функция уровня 1: g_1(w) = f(x_k - w * ∇f(x_k))
        Минимизируем по w
        """
        # Свертка w с градиентом
        w_conv_grad = self._convolve_gradient(grad_f, w)
        x_new = x_k - w_conv_grad
        return f(x_new)
    
    def _g2_function(
        self, 
        v: np.ndarray, 
        x_k: np.ndarray, 
        w_k: np.ndarray, 
        grad_f: np.ndarray,
        f: Callable
    ) -> float:
        """
        Функция уровня 2: g_2(ν) = f(x_k - (w_k - ν * ∇g_1(w_k)) * ∇f(x_k))
        Минимизируем по ν
        """
        # Вычисляем градиент g_1 по w_k
        grad_g1 = self._compute_gradient(
            lambda w: self._g1_function(w, x_k, grad_f, f),
            w_k
        )
        
        # Обновление w: w_k - ν * ∇g_1(w_k)
        v_conv_grad_g1 = self._convolve_gradient(grad_g1, v)
        w_new = w_k - v_conv_grad_g1
        
        # Применяем обновленное w к основной задаче
        w_conv_grad_f = self._convolve_gradient(grad_f, w_new)
        x_new = x_k - w_conv_grad_f
        
        return f(x_new)
    
    def _optimize_level3(
        self,
        x_k: np.ndarray,
        w_k: np.ndarray,
        grad_f: np.ndarray,
        f: Callable,
        n_steps: int = 5
    ) -> np.ndarray:
        """
        Уровень 3: Оптимизация V для оптимизации W
        """
        v = self.V.copy()
        lr_v = self.learning_rate_base * 0.1
        
        for _ in range(n_steps):
            # Градиент g_2 по v
            grad_g2 = self._compute_gradient(
                lambda nu: self._g2_function(nu, x_k, w_k, grad_f, f),
                v
            )
            
            # Обновляем V
            v = v - lr_v * grad_g2
            
        return v
    
    def _optimize_level2(
        self,
        x_k: np.ndarray,
        grad_f: np.ndarray,
        f: Callable,
        n_steps: int = 3
    ) -> np.ndarray:
        """
        Уровень 2: Оптимизация W (упрощенная версия для стабильности)
        g_1(w) = f(x_k - w * ∇f(x_k)) → min
        w_{k+1} = w_k - lr * ∇g_1(w_k)
        """
        w = self.W.copy()
        lr_w = self.current_lr * 0.1  # Более консервативный шаг
        
        for step in range(n_steps):
            # Градиент g_1 по w
            grad_g1 = self._compute_gradient(
                lambda w_var: self._g1_function(w_var, x_k, grad_f, f),
                w
            )
            
            # Простое обновление без рекурсии на этом этапе
            w_new = w - lr_w * grad_g1
            
            # Проверка на улучшение
            f_old = self._g1_function(w, x_k, grad_f, f)
            f_new = self._g1_function(w_new, x_k, grad_f, f)
            
            if np.isfinite(f_new) and f_new < f_old:
                w = w_new
            else:
                lr_w *= 0.5  # Уменьшаем шаг
                
        return w
    
    def step(self, x: np.ndarray, f: Callable) -> Tuple[np.ndarray, float]:
        """
        Один шаг оптимизации с line search
        
        Returns:
        --------
        x_new : np.ndarray
            Новая точка
        f_new : float
            Значение функции в новой точке
        """
        # Уровень 0: Вычисляем градиент основной функции
        grad_f = self._compute_gradient(f, x)
        
        # Уровень 2: Оптимизируем W (только если уровень >= 2)
        if self.max_level >= 2:
            try:
                W_new = self._optimize_level2(x, grad_f, f, n_steps=2)
                # Проверяем на nan
                if np.all(np.isfinite(W_new)):
                    self.W = W_new
            except:
                pass  # Оставляем старое W
        
        # Уровень 1: Основное обновление с line search
        # x_{k+1} = x_k - α * W_k * ∇f(x_k)
        w_conv_grad = self._convolve_gradient(grad_f, self.W)
        
        # Line search для определения оптимального шага
        alpha = self.current_lr
        f_current = f(x)
        best_x = x
        best_f = f_current
        
        for i in range(5):  # Пробуем разные шаги
            x_candidate = x - alpha * w_conv_grad
            
            # Проверяем на выход за разумные границы
            if np.any(np.abs(x_candidate) > 1e10):
                alpha *= 0.5
                continue
                
            f_candidate = f(x_candidate)
            
            if np.isfinite(f_candidate) and f_candidate < best_f:
                best_x = x_candidate
                best_f = f_candidate
                break
            else:
                alpha *= 0.5
        
        x_new = best_x
        f_new = best_f
        
        # Обновляем адаптивный learning rate
        self._update_learning_rate(f_new)
        
        # Сохраняем историю
        self.history['x'].append(x_new.copy())
        self.history['f'].append(f_new)
        self.history['W'].append(self.W.copy())
        if self.V is not None:
            self.history['V'].append(self.V.copy())
        self.history['grad_norm'].append(np.linalg.norm(grad_f))
        self.history['lr'].append(self.current_lr)
        
        return x_new, f_new
    
    def optimize(
        self,
        f: Callable,
        x0: np.ndarray,
        max_iter: int = 100,
        tol: float = 1e-6,
        verbose: bool = True
    ) -> Tuple[np.ndarray, float]:
        """
        Полная оптимизация функции
        
        Parameters:
        -----------
        f : Callable
            Целевая функция
        x0 : np.ndarray
            Начальная точка
        max_iter : int
            Максимальное число итераций
        tol : float
            Критерий остановки по норме градиента
        verbose : bool
            Выводить информацию о процессе
            
        Returns:
        --------
        x_opt : np.ndarray
            Оптимальная точка
        f_opt : float
            Значение функции в оптимальной точке
        """
        x = x0.copy()
        
        for iteration in range(max_iter):
            x_new, f_new = self.step(x, f)
            
            grad_norm = self.history['grad_norm'][-1]
            
            if verbose and iteration % 10 == 0:
                print(f"Iteration {iteration}: f = {f_new:.6e}, ||∇f|| = {grad_norm:.6e}")
            
            # Проверка критерия остановки
            if grad_norm < tol:
                if verbose:
                    print(f"Convergence achieved at iteration {iteration}")
                break
            
            x = x_new
        
        return x, f(x)


def test_rosenbrock():
    """Тестирование на функции Розенброка"""
    def rosenbrock(x):
        return sum(100.0 * (x[1:] - x[:-1]**2)**2 + (1 - x[:-1])**2)
    
    print("=" * 60)
    print("Тест на функции Розенброка")
    print("=" * 60)
    
    dim = 3
    x0 = np.array([0.5, 0.5, 0.5])  # Ближе к минимуму
    
    # Сравниваем разные уровни
    for level in [1, 2]:
        print(f"\n--- Уровень рекурсии: {level} ---")
        
        optimizer = MetaConvolutionalGD(
            dim=dim,
            kernel_size_w=2,
            kernel_size_v=2,
            learning_rate_base=0.1,
            max_level=level,
            reg_coef=0.0,
            grad_clip=10.0,
            adaptive_lr=True
        )
        
        x_opt, f_opt = optimizer.optimize(
            rosenbrock,
            x0.copy(),
            max_iter=50,
            verbose=False
        )
        
        print(f"Оптимальная точка: {x_opt}")
        print(f"Значение функции: {f_opt:.6e}")
        print(f"Итераций: {len(optimizer.history['f'])}")
        print(f"Норма градиента: {optimizer.history['grad_norm'][-1]:.6e}")


def test_ackley():
    """Тестирование на функции Экли"""
    def ackley(x):
        n = len(x)
        sum1 = np.sum(x**2)
        sum2 = np.sum(np.cos(2 * np.pi * x))
        return -20 * np.exp(-0.2 * np.sqrt(sum1/n)) - np.exp(sum2/n) + 20 + np.e
    
    print("\n" + "=" * 60)
    print("Тест на функции Экли")
    print("=" * 60)
    
    dim = 3
    x0 = np.array([2.0, 1.5, 2.5])  # Начальная точка
    
    optimizer = MetaConvolutionalGD(
        dim=dim,
        kernel_size_w=2,
        kernel_size_v=2,
        learning_rate_base=0.1,
        max_level=2,
        reg_coef=0.0,
        grad_clip=5.0,
        adaptive_lr=True
    )
    
    x_opt, f_opt = optimizer.optimize(
        ackley,
        x0,
        max_iter=100,
        verbose=True
    )
    
    print(f"\nОптимальная точка: {x_opt}")
    print(f"Значение функции: {f_opt:.6e}")
    print(f"Истинный минимум: f([0,0,0]) = {ackley(np.zeros(dim)):.6e}")


def test_sphere():
    """Тестирование на простой сферической функции"""
    def sphere(x):
        return np.sum(x**2)
    
    print("\n" + "=" * 60)
    print("Тест на сферической функции (простой случай)")
    print("=" * 60)
    
    dim = 5
    x0 = np.random.randn(dim) * 3
    
    for level in [1, 2]:
        print(f"\n--- Уровень {level} ---")
        optimizer = MetaConvolutionalGD(
            dim=dim,
            kernel_size_w=2,
            kernel_size_v=2,
            learning_rate_base=0.1,
            max_level=level,
            reg_coef=0.0,
            grad_clip=10.0,
            adaptive_lr=True
        )
        
        x_opt, f_opt = optimizer.optimize(
            sphere,
            x0.copy(),
            max_iter=50,
            verbose=False
        )
        
        print(f"Начальная точка: {x0}")
        print(f"Оптимальная точка: {x_opt}")
        print(f"Значение функции: {f_opt:.6e}")
        print(f"Итераций: {len(optimizer.history['f'])}")


def visualize_optimization(optimizer: MetaConvolutionalGD):
    """Визуализация процесса оптимизации"""
    fig = plt.figure(figsize=(16, 10))
    gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)
    
    # График значения функции
    ax1 = fig.add_subplot(gs[0, 0])
    ax1.plot(optimizer.history['f'], linewidth=2, color='blue')
    ax1.set_xlabel('Итерация')
    ax1.set_ylabel('f(x)')
    ax1.set_title('Значение целевой функции')
    ax1.set_yscale('log')
    ax1.grid(True, alpha=0.3)
    
    # График нормы градиента
    ax2 = fig.add_subplot(gs[0, 1])
    ax2.plot(optimizer.history['grad_norm'], linewidth=2, color='red')
    ax2.set_xlabel('Итерация')
    ax2.set_ylabel('||∇f||')
    ax2.set_title('Норма градиента')
    ax2.set_yscale('log')
    ax2.grid(True, alpha=0.3)
    
    # Эволюция ядра W
    ax3 = fig.add_subplot(gs[1, 0])
    W_history = np.array(optimizer.history['W'])
    for i in range(W_history.shape[1]):
        ax3.plot(W_history[:, i], label=f'W[{i}]', linewidth=2)
    ax3.set_xlabel('Итерация')
    ax3.set_ylabel('Значение')
    ax3.set_title('Эволюция ядра W')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Learning rate
    ax4 = fig.add_subplot(gs[1, 1])
    if 'lr' in optimizer.history and len(optimizer.history['lr']) > 0:
        ax4.plot(optimizer.history['lr'], linewidth=2, color='green')
        ax4.set_xlabel('Итерация')
        ax4.set_ylabel('Learning Rate')
        ax4.set_title('Адаптивный Learning Rate')
        ax4.grid(True, alpha=0.3)
    
    # Траектория в пространстве (первые 2 компоненты)
    ax5 = fig.add_subplot(gs[2, :])
    if len(optimizer.history['x']) > 0:
        x_history = np.array(optimizer.history['x'])
        
        # 2D проекция
        if x_history.shape[1] >= 2:
            ax5.plot(x_history[:, 0], x_history[:, 1], 'o-', linewidth=2, markersize=4, alpha=0.7)
            ax5.plot(x_history[0, 0], x_history[0, 1], 'go', markersize=12, label='Начало', zorder=5)
            ax5.plot(x_history[-1, 0], x_history[-1, 1], 'ro', markersize=12, label='Конец', zorder=5)
            
            # Отметим оптимум для функции Розенброка
            ax5.plot(1, 1, 'y*', markersize=20, label='Истинный минимум', zorder=5)
            
            ax5.set_xlabel('x[0]')
            ax5.set_ylabel('x[1]')
            ax5.set_title('Траектория оптимизации (проекция на первые 2 компоненты)')
            ax5.legend()
            ax5.grid(True, alpha=0.3)
    
    plt.savefig('./meta_optimization_results.png', dpi=150, bbox_inches='tight')
    print("\nГрафики сохранены в ./meta_optimization_results.png")


if __name__ == "__main__":
    # Тестирование
    test_sphere()  # Начинаем с простой функции
    test_rosenbrock()
    test_ackley()
    
    # Детальная визуализация на функции Розенброка
    print("\n" + "=" * 60)
    print("Детальная визуализация")
    print("=" * 60)
    
    def rosenbrock(x):
        return sum(100.0 * (x[1:] - x[:-1]**2)**2 + (1 - x[:-1])**2)
    
    dim = 3
    x0 = np.array([0.5, 0.5, 0.5])
    
    optimizer = MetaConvolutionalGD(
        dim=dim,
        kernel_size_w=2,
        kernel_size_v=2,
        learning_rate_base=0.1,
        max_level=2,
        reg_coef=0.0,
        grad_clip=10.0,
        adaptive_lr=True
    )
    
    x_opt, f_opt = optimizer.optimize(
        rosenbrock,
        x0,
        max_iter=100,
        verbose=True
    )
    
    visualize_optimization(optimizer)
    
    print("\n" + "=" * 60)
    print("Результаты:")
    print(f"Начальная точка: {x0}")
    print(f"Оптимальная точка: {x_opt}")
    print(f"Значение функции: {f_opt:.6e}")
    print(f"Истинный минимум: [1, 1, 1], f = 0")
    print(f"Итераций: {len(optimizer.history['f'])}")
    print("=" * 60)
