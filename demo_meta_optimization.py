"""
Простая демонстрация рекурсивной метаоптимизации
Quick demo of recursive meta-optimization
"""

import numpy as np
import matplotlib.pyplot as plt
from meta_convolutional_gd import MetaConvolutionalGD


def demo_sphere():
    """Демо на простой сферической функции"""
    print("="*60)
    print("ДЕМОНСТРАЦИЯ: Сферическая функция f(x) = Σx²")
    print("="*60)
    
    def sphere(x):
        return np.sum(x**2)
    
    dim = 5
    x0 = np.random.randn(dim) * 3
    
    print(f"\nНачальная точка: {x0}")
    print(f"Начальное значение: {sphere(x0):.6f}")
    print(f"Истинный минимум: [0, 0, 0, 0, 0], f = 0")
    
    # Сравнение уровней
    results = {}
    
    for level in [1, 2]:
        print(f"\n--- Уровень рекурсии: {level} ---")
        
        optimizer = MetaConvolutionalGD(
            dim=dim,
            kernel_size_w=2,
            learning_rate_base=0.1,
            max_level=level,
            grad_clip=10.0,
            adaptive_lr=True
        )
        
        x_opt, f_opt = optimizer.optimize(
            sphere,
            x0.copy(),
            max_iter=50,
            verbose=False
        )
        
        results[level] = {
            'x': x_opt,
            'f': f_opt,
            'history': optimizer.history
        }
        
        print(f"Финальная точка: {x_opt}")
        print(f"Финальное значение: {f_opt:.2e}")
        print(f"Итераций: {len(optimizer.history['f'])}")
        print(f"Улучшение: {sphere(x0)/f_opt:.1f}x")
    
    # Визуализация сравнения
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    
    for level in [1, 2]:
        axes[0].plot(
            results[level]['history']['f'],
            label=f'Уровень {level}',
            linewidth=2
        )
    
    axes[0].set_xlabel('Итерация')
    axes[0].set_ylabel('f(x)')
    axes[0].set_title('Сходимость функции')
    axes[0].set_yscale('log')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    for level in [1, 2]:
        axes[1].plot(
            results[level]['history']['grad_norm'],
            label=f'Уровень {level}',
            linewidth=2
        )
    
    axes[1].set_xlabel('Итерация')
    axes[1].set_ylabel('||∇f||')
    axes[1].set_title('Норма градиента')
    axes[1].set_yscale('log')
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('./demo_sphere_comparison.png', dpi=150)
    print(f"\n✓ График сохранен: demo_sphere_comparison.png")


def demo_rosenbrock_2d():
    """Демо на 2D функции Розенброка с визуализацией"""
    print("\n" + "="*60)
    print("ДЕМОНСТРАЦИЯ: 2D Розенброк с траекторией")
    print("="*60)
    
    def rosenbrock(x):
        return 100*(x[1]-x[0]**2)**2 + (1-x[0])**2
    
    x0 = np.array([-1.0, 1.0])
    
    optimizer = MetaConvolutionalGD(
        dim=2,
        kernel_size_w=2,
        learning_rate_base=0.05,
        max_level=2,
        grad_clip=5.0,
        adaptive_lr=True
    )
    
    print(f"Начальная точка: {x0}")
    print(f"Начальное значение: {rosenbrock(x0):.6f}")
    
    x_opt, f_opt = optimizer.optimize(
        rosenbrock,
        x0,
        max_iter=100,
        verbose=False
    )
    
    print(f"Финальная точка: {x_opt}")
    print(f"Финальное значение: {f_opt:.6f}")
    print(f"Истинный минимум: [1, 1], f = 0")
    
    # Визуализация с контурами
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Контурный график
    x1 = np.linspace(-2, 2, 100)
    x2 = np.linspace(-1, 3, 100)
    X1, X2 = np.meshgrid(x1, x2)
    Z = np.zeros_like(X1)
    
    for i in range(X1.shape[0]):
        for j in range(X1.shape[1]):
            Z[i, j] = rosenbrock(np.array([X1[i, j], X2[i, j]]))
    
    axes[0].contour(X1, X2, Z, levels=np.logspace(-1, 3, 20), cmap='viridis', alpha=0.6)
    axes[0].contourf(X1, X2, Z, levels=np.logspace(-1, 3, 20), cmap='viridis', alpha=0.3)
    
    # Траектория
    trajectory = np.array(optimizer.history['x'])
    axes[0].plot(trajectory[:, 0], trajectory[:, 1], 'r-o', linewidth=2, markersize=4, label='Траектория')
    axes[0].plot(trajectory[0, 0], trajectory[0, 1], 'go', markersize=10, label='Начало')
    axes[0].plot(trajectory[-1, 0], trajectory[-1, 1], 'ro', markersize=10, label='Конец')
    axes[0].plot(1, 1, 'y*', markersize=20, label='Минимум')
    
    axes[0].set_xlabel('x₁')
    axes[0].set_ylabel('x₂')
    axes[0].set_title('Траектория оптимизации на ландшафте Розенброка')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # График сходимости
    axes[1].plot(optimizer.history['f'], linewidth=2, color='blue')
    axes[1].set_xlabel('Итерация')
    axes[1].set_ylabel('f(x)')
    axes[1].set_title('Сходимость')
    axes[1].set_yscale('log')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('./demo_rosenbrock_2d.png', dpi=150)
    print(f"✓ График сохранен: demo_rosenbrock_2d.png")


def demo_comparison():
    """Сравнение с классическим градиентным спуском"""
    print("\n" + "="*60)
    print("СРАВНЕНИЕ: Наш метод vs Классический ГС")
    print("="*60)
    
    def quadratic(x):
        """Квадратичная функция с плохой обусловленностью"""
        A = np.array([[100, 0, 0], [0, 1, 0], [0, 0, 1]])
        return 0.5 * x @ A @ x
    
    x0 = np.array([3.0, 3.0, 3.0])
    
    # Классический ГС
    print("\n--- Классический градиентный спуск ---")
    x_classic = x0.copy()
    lr_classic = 0.01
    history_classic = {'f': [], 'x': []}
    
    for i in range(50):
        grad = np.array([100*x_classic[0], x_classic[1], x_classic[2]])
        x_classic = x_classic - lr_classic * grad
        history_classic['f'].append(quadratic(x_classic))
        history_classic['x'].append(x_classic.copy())
    
    print(f"Финальное значение: {history_classic['f'][-1]:.2e}")
    
    # Наш метод
    print("\n--- Сверточный ГС с метаоптимизацией ---")
    optimizer = MetaConvolutionalGD(
        dim=3,
        kernel_size_w=2,
        learning_rate_base=0.1,
        max_level=2,
        grad_clip=10.0
    )
    
    x_opt, f_opt = optimizer.optimize(
        quadratic,
        x0.copy(),
        max_iter=50,
        verbose=False
    )
    
    print(f"Финальное значение: {f_opt:.2e}")
    print(f"Улучшение: {history_classic['f'][-1]/f_opt:.1f}x лучше")
    
    # График сравнения
    plt.figure(figsize=(10, 5))
    plt.plot(history_classic['f'], label='Классический ГС', linewidth=2, linestyle='--')
    plt.plot(optimizer.history['f'], label='Сверточный ГС (уровень 2)', linewidth=2)
    plt.xlabel('Итерация')
    plt.ylabel('f(x)')
    plt.title('Сравнение методов на плохо обусловленной функции')
    plt.yscale('log')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('./demo_comparison.png', dpi=150)
    print(f"✓ График сохранен: demo_comparison.png")


if __name__ == "__main__":
    print("\n" + "="*60)
    print("    ДЕМОНСТРАЦИЯ РЕКУРСИВНОЙ МЕТАОПТИМИЗАЦИИ")
    print("="*60)
    print("\nЭта демонстрация показывает работу алгоритма с изображения")
    print("на различных тестовых функциях.\n")
    
    demo_sphere()
    demo_rosenbrock_2d()
    demo_comparison()
    
    print("\n" + "="*60)
    print("✓ ВСЕ ДЕМОНСТРАЦИИ ЗАВЕРШЕНЫ")
    print("="*60)
    print("\nСозданы файлы:")
    print("  - demo_sphere_comparison.png")
    print("  - demo_rosenbrock_2d.png")
    print("  - demo_comparison.png")
    print("\nПолный отчет: ОТЧЕТ_Метаоптимизация.md")
    print("Код реализации: meta_convolutional_gd.py")
    print("="*60)
