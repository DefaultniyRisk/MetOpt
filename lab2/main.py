import numpy as np
import sympy as sp
import matplotlib.pyplot as plt
import time
import math

def parse_function(expression):
    x = sp.Symbol("x", real=True)
    expr = sp.sympify(expression, locals={"x": x})
    if expr.free_symbols - {x}:
        raise ValueError("Функция должна зависеть только от x")

    f = sp.lambdify(x, expr, modules="numpy")

    return x, expr, f

def absolute_bound(expr, x, a, b):
    if expr.is_number:
        return abs(float(expr))
    if expr == x:
        return max(abs(a), abs(b))
    if expr.func in (sp.sin, sp.cos, sp.sign):
        return 1.0
    if expr.func == sp.Abs:
        return absolute_bound(expr.args[0], x, a, b)
    if expr.is_Add:
        return sum(
            absolute_bound(term, x, a, b)
            for term in expr.args
        )
    if expr.is_Mul:
        return math.prod(
            absolute_bound(term, x, a, b)
            for term in expr.args
        )
    if expr.is_Pow:
        base, power = expr.args
        if power.is_Integer and power >= 0:
            return absolute_bound(base, x, a, b) ** int(power)
    raise ValueError(
        "Не удалось автоматически оценить константу Липшица"
    )

def lipschitz_constant(expr, x, a, b):
    derivative = sp.diff(expr, x)
    try:
        L = absolute_bound(derivative, x, a, b)
        L = max(L, 1e-12)
    except ValueError:
        L = float(input("Введите верхнюю оценку L: "))
    if not math.isfinite(L) or L <= 0:
        raise ValueError("Константа L должна быть положительной")

    return L, derivative

def intersection(left, right, L):
    x1, y1 = left
    x2, y2 = right
    x_new = (x1 + x2) / 2 + (y1 - y2) / (2 * L)
    y_new = (y1 + y2 - L * (x2 - x1)) / 2

    return x_new, y_new


def piyavskii(f, a, b, L, eps, max_iter=100000):
    start_time = time.perf_counter()
    points = [
        (a, float(f(a))),
        (b, float(f(b)))
    ]
    iterations = 0
    while True:
        lower_vertices = []
        for i in range(len(points) - 1):
            left = points[i]
            right = points[i + 1]
            if abs(right[1] - left[1]) > L * (right[0] - left[0]) + 1e-10:
                raise ValueError("Константа Липшица слишком мала")
            vertex = intersection(left, right, L)
            lower_vertices.append(vertex)
        index = min(
            range(len(lower_vertices)),
            key=lambda i: lower_vertices[i][1]
        )
        x_new, lower_bound = lower_vertices[index]
        x_best, upper_bound = min(
            points,
            key=lambda point: point[1]
        )
        gap = upper_bound - lower_bound
        if gap <= eps:
            break
        if iterations >= max_iter:
            raise RuntimeError("Превышено число итераций")
        if not points[index][0] < x_new < points[index + 1][0]:
            raise RuntimeError("Невозможно уточнить точку")
        y_new = float(f(x_new))
        if not math.isfinite(y_new):
            raise ValueError("Некорректное значение функции")
        points.insert(index + 1, (x_new, y_new))
        iterations += 1
    elapsed = time.perf_counter() - start_time

    return {
        "x_min": x_best,
        "f_min": upper_bound,
        "lower_bound": lower_bound,
        "gap": gap,
        "iterations": iterations,
        "evaluations": len(points),
        "time": elapsed,
        "points": points,
        "lower_vertices": lower_vertices
    }


def plot_result(f, expr, a, b, result):
    x_grid = np.linspace(a, b, 3000)
    y_grid = np.broadcast_to(
        np.asarray(f(x_grid), dtype=float),
        x_grid.shape
    )
    points = np.array(result["points"])
    lower = np.array(result["lower_vertices"])
    broken_line = []
    for i in range(len(lower)):
        broken_line.append(points[i])
        broken_line.append(lower[i])
    broken_line.append(points[-1])
    broken_line = np.array(broken_line)
    x_min = result["x_min"]
    f_min = result["f_min"]
    fig, axes = plt.subplots(2, 1, figsize=(13, 10))
    for ax in axes:
        ax.plot(
            x_grid, y_grid,
            color="royalblue",
            linewidth=2,
            label="Исходная функция"
        )
        ax.plot(
            broken_line[:, 0],
            broken_line[:, 1],
            color="darkorange",
            linewidth=1.2,
            label="Нижняя ломаная"
        )
        ax.scatter(
            points[:, 0], points[:, 1],
            color="royalblue",
            s=12,
            label="Верхние вершины"
        )
        ax.scatter(
            lower[:, 0], lower[:, 1],
            color="darkorange",
            s=12,
            label="Нижние вершины"
        )
        ax.scatter(
            x_min, f_min,
            color="red",
            marker="*",
            s=180,
            zorder=10,
            label="Глобальный минимум"
        )
        ax.set_xlabel("x")
        ax.set_ylabel("f(x)")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper right")
    axes[0].set_title("Метод ломаных (Пиявского)")
    axes[0].set_xlim(a, b)
    radius = (b - a) * 0.025
    axes[1].set_xlim(
        max(a, x_min - radius),
        min(b, x_min + radius)
    )
    axes[1].set_ylim(
        f_min - 20 * result["gap"] - 0.01,
        f_min + max(1.0, 100 * result["gap"])
    )
    axes[1].set_title("Окрестность глобального минимума")
    fig.suptitle(
        f"f(x) = {expr}\n"
        f"x* = {x_min:.6f}; "
        f"f(x*) = {f_min:.6f}; "
        f"итераций: {result['iterations']}",
        fontsize=13
    )
    plt.tight_layout()
    plt.savefig("plot.png", dpi=300, bbox_inches="tight")
    plt.show()

def main():
    expression = input("Введите функцию f(x): ")
    a = float(input("Левая граница: "))
    b = float(input("Правая граница: "))
    eps = float(input("Точность eps: "))
    if not all(math.isfinite(v) for v in (a, b, eps)):
        raise ValueError("Параметры должны быть конечными")
    if a >= b:
        raise ValueError("Левая граница должна быть меньше правой")
    if eps <= 0:
        raise ValueError("Точность должна быть положительной")
    x, expr, f = parse_function(expression)
    L, derivative = lipschitz_constant(expr, x, a, b)
    print("\nИСХОДНЫЕ ДАННЫЕ")
    print("Функция:", expr)
    print("Производная:", derivative)
    print("Отрезок:", [a, b])
    print("Точность:", eps)
    print("Константа Липшица:", round(L, 6))
    print("\nПРОВЕРКА ФУНКЦИИ")
    print("f(a) =", round(float(f(a)), 6))
    print("f(b) =", round(float(f(b)), 6))
    print("f((a+b)/2) =", round(float(f((a + b) / 2)), 6))
    result = piyavskii(f, a, b, L, eps)
    print("\nРЕЗУЛЬТАТЫ МЕТОДА ЛОМАНЫХ")
    print("Точка минимума:", round(result["x_min"], 8))
    print("Минимум функции:", round(result["f_min"], 8))
    print("Нижняя оценка:", round(result["lower_bound"], 8))
    print("Погрешность:", round(result["gap"], 8))
    print("Количество итераций:", result["iterations"])
    print("Вычислений функции:", result["evaluations"])
    print("Время вычислений:", round(result["time"], 6), "сек.")
    print("Требуемая точность достигнута")
    plot_result(f, expr, a, b, result)

if __name__ == "__main__":
    main()
