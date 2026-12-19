"""Эксперименты раздела 2 (вариант 3). Запуск: python experiments.py"""
import json, platform, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from solution import *

NS = [8, 16, 32, 64]
TASKS = {
    "rot": dict(g=g_rot, gv=g_rot_vol, lim=LIM_ROT, I=28.0, V=A * B * C),
    "cyl": dict(g=g_cyl, gv=g_cyl_vol, lim=LIM_CYL, I=4.5 * np.pi, V=np.pi * R**2 * H / 2),
    "sph": dict(g=g_sph, gv=g_sph_vol, lim=LIM_SPH, I=2 * np.pi * R**5 / 15, V=2 * np.pi * R**3 / 3),
}

res = {}
for name, T in TASKS.items():
    rows = []
    for n in NS:
        In, steps = midpoint_3d(T["g"], T["lim"], n)
        Vn, _ = midpoint_3d(T["gv"], T["lim"], n)
        d = abs(In - T["I"])
        rows.append(dict(n=n, h=1.0 / n, steps=steps, I=In, abs=d, rel=d / abs(T["I"]),
                         V=Vn, Vabs=abs(Vn - T["V"])))
    res[name] = dict(exact=T["I"], V=T["V"], rows=rows)
    print(name, "exact I =", T["I"], " V =", T["V"])
    for r_ in rows:
        print("  n=%2d  I_n=%.9f  abs=%.6e  rel=%.6e  V_n=%.9f  dV=%.2e" %
              (r_["n"], r_["I"], r_["abs"], r_["rel"], r_["V"], r_["Vabs"]))
json.dump(res, open("results.json", "w"), indent=1)

# ---------- графики ошибок ----------
titles = {"rot": "Поворот осей", "cyl": "Цилиндрические координаты", "sph": "Сферические координаты"}
for name in TASKS:
    h = np.array([r_["h"] for r_ in res[name]["rows"]])
    e = np.array([r_["abs"] for r_ in res[name]["rows"]])
    mask = e > 0
    fig, ax = plt.subplots(figsize=(6.4, 3.8), layout="constrained")
    ax.loglog(h[mask], e[mask], "o-", label=r"$\Delta_n=|I_n-I|$")
    ax.loglog(h[mask], e[mask][0] * (h[mask] / h[mask][0])**2, "--", color="gray", label=r"$\propto h^2$")
    ax.set_xlabel(r"$h=1/n$"); ax.set_ylabel(r"$\Delta_n$")
    ax.set_title(titles[name]); ax.grid(True, which="both", alpha=0.35); ax.legend()
    fig.savefig("figures/error_%s.pdf" % name); plt.close(fig)

# ---------- изображения областей ----------
def box_faces(p):
    """6 граней параллелепипеда по 8 вершинам (нижний уровень 0-3, верхний 4-7)."""
    idx = [(0,1,2,3),(4,5,6,7),(0,1,5,4),(1,2,6,5),(2,3,7,6),(3,0,4,7)]
    return [[p[i] for i in f] for f in idx]

def style(ax, lims, xl, yl, zl):
    ax.set_xlabel(xl); ax.set_ylabel(yl); ax.set_zlabel(zl)
    ax.set_xlim(*lims[0]); ax.set_ylim(*lims[1]); ax.set_zlim(*lims[2])
    ax.set_box_aspect([l[1] - l[0] for l in lims])

# 2.1
fig = plt.figure(figsize=(10, 4.4), layout="constrained")
c, s = np.cos(ALPHA), np.sin(ALPHA)
base_uv = [(0, 0), (A, 0), (A, B), (0, B)]
base_xy = [(u*c - v*s, u*s + v*c) for u, v in base_uv]
P = [(x, y, 0) for x, y in base_xy] + [(x, y, C) for x, y in base_xy]
ax = fig.add_subplot(1, 2, 1, projection="3d")
ax.add_collection3d(Poly3DCollection(box_faces(P), facecolor="tab:blue", edgecolor="k", alpha=0.35))
xs = [p[0] for p in P]; ys = [p[1] for p in P]
style(ax, [(min(xs) - .3, max(xs) + .3), (-.3, max(ys) + .3), (0, 3.2)], "$x$", "$y$", "$z$")
ax.set_title("Исходная область $(x,y,z)$, $\\alpha=\\pi/3$")
ax = fig.add_subplot(1, 2, 2, projection="3d")
Q = [(0,0,0),(A,0,0),(A,B,0),(0,B,0),(0,0,C),(A,0,C),(A,B,C),(0,B,C)]
ax.add_collection3d(Poly3DCollection(box_faces(Q), facecolor="tab:orange", edgecolor="k", alpha=0.35))
style(ax, [(0, 3.2), (0, 3.2), (0, 3.2)], "$u$", "$v$", "$w$")
ax.set_title("Новая область $(u,v,w)$: $[0,2]\\times[0,3]\\times[0,1]$")
fig.savefig("figures/region_rot.pdf"); plt.close(fig)

# 2.2
fig = plt.figure(figsize=(5.8, 4.6), layout="constrained")
ax = fig.add_subplot(111, projection="3d")
th, z = np.meshgrid(np.linspace(0, np.pi, 60), np.linspace(0, H, 2))
ax.plot_surface(R*np.cos(th), R*np.sin(th), z, alpha=0.4, color="tab:blue")
for zz in (0, H):
    t = np.linspace(0, np.pi, 60)
    ax.plot_surface(np.outer(np.linspace(0, 1, 2), R*np.cos(t)), np.outer(np.linspace(0, 1, 2), R*np.sin(t)),
                    np.full((2, 60), zz), alpha=0.4, color="tab:blue")
ax.plot_surface(np.array([[-R, R], [-R, R]]), np.zeros((2, 2)), np.array([[0, 0], [H, H]]), alpha=0.35, color="tab:red")
ax.text(0, 0, H + 0.2, "$H=3$", ha="center"); ax.text(R*.9, 0, -0.35, "$R=1$")
ax.text(0, -0.1, H/2, "$y=0$", color="tab:red")
style(ax, [(-1.2, 1.2), (-0.2, 1.2), (0, 3.4)], "$x$", "$y$", "$z$")
ax.set_title("Половина цилиндра $y\\geq0$")
fig.savefig("figures/region_cyl.pdf"); plt.close(fig)

# 2.3
fig = plt.figure(figsize=(5.8, 4.6), layout="constrained")
ax = fig.add_subplot(111, projection="3d")
ph, th = np.meshgrid(np.linspace(0, np.pi/2, 40), np.linspace(0, 2*np.pi, 80))
ax.plot_surface(R*np.sin(ph)*np.cos(th), R*np.sin(ph)*np.sin(th), R*np.cos(ph), alpha=0.4, color="tab:blue")
rr, tt = np.meshgrid(np.linspace(0, R, 2), np.linspace(0, 2*np.pi, 80))
ax.plot_surface(rr*np.cos(tt), rr*np.sin(tt), np.zeros_like(rr), alpha=0.4, color="tab:red")
ax.plot([0, R], [0, 0], [0, 0], "k-"); ax.text(R/2, 0.05, 0.05, "$R=1$")
ax.text(0.5, 0.5, 0, "$z=0$", color="tab:red")
style(ax, [(-1.2, 1.2), (-1.2, 1.2), (0, 1.2)], "$x$", "$y$", "$z$")
ax.set_title("Верхний полушар $z\\geq0$")
fig.savefig("figures/region_sph.pdf"); plt.close(fig)

with open("versions.txt", "w") as f:
    f.write("Python %s\nNumPy %s\nMatplotlib %s\n%s\n" % (sys.version.split()[0], np.__version__, matplotlib.__version__, platform.platform()))
print(open("versions.txt").read())
