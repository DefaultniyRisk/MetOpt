import numpy as np

def canonical_form(A, b, c, signs):
    A = A.copy()
    b = b.copy()
    c = c.copy()
    signs = list(signs)
    m, n = A.shape
    basis = [None] * m
    for i in range(m):
        if b[i] < 0:
            A[i] *= -1
            b[i] *= -1
            if signs[i] == "<=":
                signs[i] = ">="
            elif signs[i] == ">=":
                signs[i] = "<="
        if signs[i] in ("<=", ">="):
            column = np.zeros(m)
            if signs[i] == "<=":
                column[i] = 1
                basis[i] = A.shape[1]
            else:
                column[i] = -1
            A = np.column_stack((A, column))
            c = np.append(c, 0)

    return A, b, c, basis

def auxiliary_problem(A, basis):
    A = A.copy()
    basis = basis.copy()
    m = A.shape[0]
    artificial = []
    for i in range(m):
        if basis[i] is None:
            column = np.zeros(m)
            column[i] = 1
            index = A.shape[1]
            A = np.column_stack((A, column))
            basis[i] = index
            artificial.append(index)
    c_aux = np.zeros(A.shape[1])
    for index in artificial:
        c_aux[index] = -1

    return A, c_aux, basis, artificial

def pivot(A, b, basis, row, col):
    element = A[row, col]
    A[row] /= element
    b[row] /= element
    for i in range(A.shape[0]):
        if i != row:
            factor = A[i, col]
            A[i] -= factor * A[row]
            b[i] -= factor * b[row]
    basis[row] = col

def simplex(A, b, c, basis, eps=1e-9, max_iter=1000):
    A = A.copy()
    b = b.copy()
    basis = basis.copy()
    for iteration in range(max_iter):
        c_basis = c[basis]
        delta = c - c_basis @ A
        value = c_basis @ b
        print(f"\nИтерация {iteration}")
        print("Базис:", [f"x{i + 1}" for i in basis])
        print("Симплекс-таблица:")
        print(np.round(np.column_stack((A, b)), 4))
        print("Оценки:", np.round(delta, 4))
        print("Целевая функция:", round(value, 4))
        if np.all(delta <= eps):
            print("Оптимум достигнут")
            return A, b, basis, value
        col = int(np.argmax(delta))
        ratios = np.full(len(b), np.inf)
        mask = A[:, col] > eps
        ratios[mask] = b[mask] / A[mask, col]
        if np.all(np.isinf(ratios)):
            raise ValueError("Целевая функция не ограничена")
        row = int(np.argmin(ratios))
        print(f"Входит в базис: x{col + 1}")
        print(f"Выходит из базиса: x{basis[row] + 1}")
        print("Разрешающий элемент:", A[row, col])
        pivot(A, b, basis, row, col)
    raise RuntimeError("Превышено число итераций")

def remove_artificial(A, b, basis, artificial, eps=1e-9):
    A = A.copy()
    b = b.copy()
    basis = basis.copy()
    artificial = set(artificial)
    i = 0
    while i < len(basis):
        if basis[i] in artificial:
            if abs(b[i]) > eps:
                raise ValueError("Нет допустимого решения")
            candidates = [
                j for j in range(A.shape[1])
                if j not in artificial
                and j not in basis
                and abs(A[i, j]) > eps
            ]
            if candidates:
                pivot(A, b, basis, i, candidates[0])
            else:
                A = np.delete(A, i, axis=0)
                b = np.delete(b, i)
                basis.pop(i)
                continue
        i += 1
    keep = [
        j for j in range(A.shape[1])
        if j not in artificial
    ]
    A = A[:, keep]
    basis = [keep.index(j) for j in basis]

    return A, b, basis


def main():
    c = np.array([1, 2, 4, 1], dtype=float)
    A = np.array([
        [1, 1, 1, 0],
        [0, 1, 2, 1],
        [1, 0, 0, 1]
    ], dtype=float)
    b = np.array([10, 6, 2], dtype=float)
    signs = ["<=", "=", ">="]
    n_original = len(c)
    A, b, c, basis = canonical_form(A, b, c, signs)
    print("КАНОНИЧЕСКИЙ ВИД")
    print("Матрица A:")
    print(A)
    print("Вектор b:", b)
    print("Вектор c:", c)
    A_aux, c_aux, basis, artificial = auxiliary_problem(
        A, basis
    )
    print("\nВСПОМОГАТЕЛЬНАЯ ЗАДАЧА")
    print("Матрица A:")
    print(A_aux)
    print("Целевая функция:", c_aux)
    print("Начальный базис:",
          [f"x{i + 1}" for i in basis])
    print("Искусственные переменные:",
          [f"x{i + 1}" for i in artificial])
    print("\nРЕШЕНИЕ ВСПОМОГАТЕЛЬНОЙ ЗАДАЧИ")
    A_phase1, b_phase1, basis_phase1, w = simplex(
        A_aux, b, c_aux, basis
    )
    print("\nРезультат вспомогательной задачи:")
    print("W =", w)
    print("Базис:", [f"x{i + 1}" for i in basis_phase1])
    print("Значения базисных переменных:", b_phase1)
    if abs(w) > 1e-9:
        print("Исходная задача не имеет допустимых решений")
        return

    print("\nОСНОВНАЯ ЗАДАЧА")
    A_phase2, b_phase2, basis_phase2 = remove_artificial(
        A_phase1, b_phase1, basis_phase1, artificial
    )
    print("Матрица A:")
    print(A_phase2)
    print("Вектор b:", b_phase2)
    print("Целевая функция:", c)
    print("Базис:", [f"x{i + 1}" for i in basis_phase2])
    print("\nРЕШЕНИЕ ОСНОВНОЙ ЗАДАЧИ")
    A_final, b_final, basis_final, z = simplex(
        A_phase2, b_phase2, c, basis_phase2
    )
    x = np.zeros(len(c))
    for i, index in enumerate(basis_final):
        x[index] = b_final[i]
    print("\nИТОГОВОЕ РЕШЕНИЕ")
    for i, value in enumerate(x):
        print(f"x{i + 1} = {round(value, 6)}")
    print("\nОптимальная точка:", x[:n_original])
    print("Максимум целевой функции:", round(z, 6))

if __name__ == "__main__":
    main()
