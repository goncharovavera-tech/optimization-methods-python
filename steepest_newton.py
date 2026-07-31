import numpy as np
import math
import matplotlib.pyplot as plt
import sympy as sp

x1, x2 = sp.symbols('x1 x2')

f = -(sp.sin(x1) * sp.sin(x1 / sp.pi)**2
      + sp.sin(x2) * sp.sin(2 * x2 / sp.pi)**2)

grad_f = [sp.diff(f, x1), sp.diff(f, x2)]
H = sp.hessian(f, (x1, x2))

func = sp.lambdify((x1, x2), f, 'numpy') # преобразовываем символьную функцию f в обычную численную функцию Python
                                          # после этого её можно будет вычислять в конкретных точках
grad_func = sp.lambdify((x1, x2), grad_f, 'numpy')
H_func = sp.lambdify((x1, x2), H, 'numpy')

def function_value(X):
    return func(X[0], X[1])
    # X[0] = x1,
    # X[1] = x2.

def grad(X):
    return np.array(grad_func(X[0], X[1]), dtype=float) # dtype=float нужен, чтобы результат точно был численным,
                                                        # а не объектом sympy

def phi(alpha, x0, g):  # значение f после шага alpha, минимизируем
    x_new = x0 - alpha * g
    x_new = np.clip(x_new, -math.pi, math.pi) # обрезаем чтобы не вылетало за границы
    return function_value(x_new)

#вспомогательная функция для golden_search
# golden_search должен получать функцию только от одного аргумента alpha
current_x0 = None
current_g = None

def phi_for_search(alpha):
    return phi(alpha, current_x0, current_g)

def hessian(X):
    return np.array(H_func(X[0], X[1]), dtype=float)

def golden_search(phi, a, b, eps):
    tau = (math.sqrt(5) - 1) / 2

    while abs(b - a) > eps:
        alpha1 = b - tau * (b - a)
        alpha2 = a + tau * (b - a)

        if phi(alpha1) > phi(alpha2):
            a = alpha1
        else:
            b = alpha2

    alpha_best = (a + b) / 2
    return alpha_best

# -------------------------------
# 1. Проверка выпуклости функции
# -------------------------------
x_min = -math.pi
x_max = math.pi

y_min = -math.pi
y_max = math.pi
N = 200 # кол-во точек
x_grid = np.linspace(x_min, x_max, N)
y_grid = np.linspace(y_min, y_max, N)

min_eig = float("inf")
# if функция невыпукла:
bad_point = None
bad_H = None # матрица Гессе
bad_eig_values = None # собственные числа

is_convex = True

for x in x_grid:
    for y in y_grid:
        X_point = np.array([x, y], dtype=float)

        H_point = hessian(X_point)
        eig_values = np.linalg.eigvalsh(H_point)

        if np.min(eig_values) < -1e-8: #ловим округления
            is_convex = False
            break
print("Проверка выпуклости функции")
#print("Область X: [{}, {}] x [{}, {}]".format(x_min, x_max, y_min, y_max))
#print("Минимальное найденное собственное значение Гессиана:", min_eig)
#print("Точка, где оно найдено:", bad_point)
#print("Собственные значения Гессиана в этой точке:", bad_eig_values)
#print("Матрица Гессе в этой точке:")
#print(bad_H)

if is_convex:
    print("Вывод: по численной проверке функция выпукла на области X.")
else:
    print("Вывод: функция не является выпуклой на области X.")
    print("Причина: в области X найдена точка, где матрица Гессе")
    print("имеет отрицательное собственное значение.")

# -------------------------------
# 2.1) Метод градиентного спуска
# -------------------------------

# метод градиентного спуска формула:
# x**(k+1) = x**k - alp*grad(f(x**k))
# новая точка - x**(k+1)
# текущая точка - x**k
# шаг - alp
# градиент в тек. т. - grad(f(x**k))

x0 = np.array([2, 1.5], dtype=float)

K = 50
eps = 1e-6

points = []
values = []
alp_values = []

points.append(x0.copy())
values.append(function_value(x0))

for _ in range(K):
    g = grad(x0)

    if np.linalg.norm(g) < eps: # если норма градиента мала, значит функция почти не меняется
        break

    # добавлено: сохраняем текущие x0 и g для phi_for_search
    current_x0 = x0.copy()
    current_g = g.copy()

    best_alpha = golden_search(phi_for_search, 1e-8, 1.5, eps) # ищем оптимальный шаг
    print(best_alpha)
    alp_values.append(best_alpha)

    x0 = x0 - best_alpha * g
    x0 = np.clip(x0, -math.pi, math.pi)

    points.append(x0.copy())
    values.append(function_value(x0))

points = np.array(points) #в нампай массив
values = np.array(values)

f_star = -1.1679 #для вычисления погрешности

print("Метод наискорейшего градиентного спуска")
print("Найденная точка:", x0)
print("Значение функции:", function_value(x0))
print("Количество итераций:", len(values) - 1) # содержит начальную точку

if len(alp_values) > 0:
    print("Последний alpha:", alp_values[-1]) # для проверки

# cетка для графиков
x = np.linspace(-math.pi, math.pi, 300)
y = np.linspace(-math.pi, math.pi, 300)

X, Y = np.meshgrid(x, y)
Z = function_value([X, Y])

# график траектории на линиях уровня
plt.figure(figsize=(8, 6))

plt.contour(X, Y, Z, levels=50)
plt.colorbar()

plt.plot(points[:, 0], points[:, 1], marker='o',
         color='red', label='Траектория')

plt.scatter(points[0, 0], points[0, 1], color='black', # начало
            s=120, zorder=5, label='Начало')

plt.scatter(points[-1, 0], points[-1, 1], color='blue', # конец
            s=120, zorder=5, label='Конечная точка')

plt.xlabel("x1")
plt.ylabel("x2")
plt.title("Траектория наискорейшего градиентного спуска")
plt.legend()
plt.grid()
plt.show()

# -------------------------------
# 2.2) Метод Ньютона
# -------------------------------

x0_newton = np.array([2, 1.5], dtype=float)

K_newton = 50
eps_newton = 1e-10

points_newton = []
values_newton = []

points_newton.append(x0_newton.copy())
values_newton.append(function_value(x0_newton))

for _ in range(K_newton):
    g = grad(x0_newton)

    if np.linalg.norm(g) < eps_newton:
        break

    H_point = hessian(x0_newton)

    #направление Ньютона: d = -H**(-1) * grad
    d = -np.linalg.solve(H_point, g) #Hd = -g

    x0_newton = x0_newton + d

    x0_newton = np.clip(x0_newton, -math.pi, math.pi)

    points_newton.append(x0_newton.copy())
    values_newton.append(function_value(x0_newton))

points_newton = np.array(points_newton)
values_newton = np.array(values_newton)

print("Метод Ньютона")
print("Найденная точка:", x0_newton)
print("Значение функции:", function_value(x0_newton))
print("Количество итераций:", len(values_newton) - 1)

#проверка точки
H_final = hessian(x0_newton)
eig_final = np.linalg.eigvalsh(H_final)

print("Матрица Гессе в найденной точке:")
print(H_final)

print("Собственные значения Гессиана в найденной точке:")
print(eig_final)

if np.min(eig_final) >= -1e-8:
    print("Гессиан положительно полуопределён.")
    print("Найденная точка может быть точкой локального минимума.")
else:
    print("Гессиан не является положительно полуопределённым.")
    print("Найденная точка не является точкой минимума.")

#графики логарифмов погрешности

errors_newton = abs(values_newton - f_star)
errors_g = abs(values - f_star)
plt.figure(figsize=(8, 5))
plt.plot(np.log(errors_newton + 1e-16), marker='o', label = 'Метод Ньютона')
plt.plot(np.log(errors_g + 1e-16), marker='o', label = 'Наискорейший градиентный спуск')
plt.xlabel("Номер итерации")
plt.ylabel("ln(|f(xk) - f*|)")
plt.title("Логарифмы погрешности")
plt.legend()
plt.grid()
plt.show()

# график траектории метода Ньютона на линиях уровня

plt.figure(figsize=(8, 6))

plt.contour(X, Y, Z, levels=50)
plt.colorbar()

plt.plot(points_newton[:, 0], points_newton[:, 1],
         marker='o', color='red', label='Траектория Ньютона')

plt.scatter(points_newton[0, 0], points_newton[0, 1],
            color='black', s=120, zorder=5, label='Начало')

plt.scatter(points_newton[-1, 0], points_newton[-1, 1],
            color='blue', s=120, zorder=5, label='Конечная точка')

plt.xlabel("x1")
plt.ylabel("x2")
plt.title("Траектория метода Ньютона")
plt.legend()
plt.grid()
plt.show()