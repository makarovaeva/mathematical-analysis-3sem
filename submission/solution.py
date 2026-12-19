"""Вычислительные функции для раздела 2 (вариант 3): тройные интегралы и замена координат."""
import numpy as np

# Параметры варианта 3 (приложение А)
A, B, C = 2.0, 3.0, 1.0       # размеры области для поворота
ALPHA = np.pi / 3             # угол поворота
R, H = 1.0, 3.0               # радиус и высота цилиндра; радиус шара = R


def midpoint_3d(g, limits, n):
    """Метод средних прямоугольников в 3D.
    g(u, v, w) -- функция (уже умноженная на |якобиан|),
    limits = [(u_min, u_max), (v_min, v_max), (w_min, w_max)],
    n -- число отрезков по каждой координате.
    Возвращает (I_n, (h1, h2, h3))."""
    steps, nodes = [], []
    for lo, hi in limits:
        h = (hi - lo) / n
        steps.append(h)
        nodes.append(lo + (np.arange(n) + 0.5) * h)   # центры ячеек
    U, V, W = np.meshgrid(*nodes, indexing="ij")
    return steps[0] * steps[1] * steps[2] * np.sum(g(U, V, W)), tuple(steps)


# ---------- 2.1. Поворот декартовых осей ----------
def rot_xyz(u, v, w, alpha=ALPHA):
    """Обратная замена: (u, v, w) -> (x, y, z)."""
    return (u * np.cos(alpha) - v * np.sin(alpha),
            u * np.sin(alpha) + v * np.cos(alpha),
            w)

def g_rot(u, v, w):
    x, y, z = rot_xyz(u, v, w)
    return (x**2 + y**2 + z**2) * 1.0        # |J| = 1

def g_rot_vol(u, v, w):
    return np.ones_like(u) * 1.0             # 1 * |J|

LIM_ROT = [(0, A), (0, B), (0, C)]


# ---------- 2.2. Цилиндрические координаты ----------
def g_cyl(r, th, z):
    x, y = r * np.cos(th), r * np.sin(th)
    return (1 + x**2 + y**2 + z) * r         # |J| = r

def g_cyl_vol(r, th, z):
    return r                                 # объём: интегрируется только якобиан

LIM_CYL = [(0, R), (0, np.pi), (0, H)]


# ---------- 2.3. Сферические координаты (порядок r, theta, phi) ----------
def g_sph(r, th, ph):
    z = r * np.cos(ph)
    return z**2 * r**2 * np.sin(ph)          # |J| = r^2 sin(phi)

def g_sph_vol(r, th, ph):
    return r**2 * np.sin(ph)

LIM_SPH = [(0, R), (0, 2 * np.pi), (0, np.pi / 2)]
