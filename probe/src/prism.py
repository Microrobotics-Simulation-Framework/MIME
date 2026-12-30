"""Level prisms: the outline in plan is a polygon, top and bottom are flat. Names: 'p<100 x radius>_<pieces>' (edges along the third axis rounded in so many flat pieces), 'q<power>_<sides>' (|x/a|^n + |y/b|^n = 1). Planes n.x < b in the body's own axes."""
import numpy as np


def normals(shape):
    if shape[0] == "p":
        r, k = shape[1:].split("_")
        k = int(k)
        a = [i * np.pi / 2 for i in range(4)] + ([i * np.pi / 2 + (j + 1) * np.pi / 2 / (k + 1) for i in range(4) for j in range(k)] if int(r) else [])
    else:
        m = int(shape[1:].split("_")[1])
        a = [i * np.pi / 2 for i in range(4)] + [i * np.pi / 2 + j * 2 * np.pi / m for i in range(4) for j in range(1, m // 4)]
    a = np.array(a)
    n = np.round(np.stack([np.cos(a), np.sin(a)], 1), 15)
    return n / np.hypot(*n.T)[:, None]


def support(shape, half, n):
    a, b = half[:2]
    if shape[0] == "p":
        r = float(shape[1:].split("_")[0]) / 100
        return np.abs(n[:, 0]) * (a - r) + np.abs(n[:, 1]) * (b - r) + r
    p = float(shape[1:].split("_")[0])
    q = p / (p - 1)
    return ((a * np.abs(n[:, 0])) ** q + (b * np.abs(n[:, 1])) ** q) ** (1 / q)


def planes(shape, half):
    """the four main faces first"""
    n = normals(shape)
    b = support(shape, half, n)
    return np.concatenate([np.column_stack([n, 0 * b, b]), [[0, 0, 1, half[2]], [0, 0, -1, half[2]]]])


def outline(shape, half):
    P = planes(shape, half)[:-2]
    P = P[np.argsort(np.arctan2(P[:, 1], P[:, 0]))]
    Q = np.roll(P, -1, 0)
    return np.stack([np.linalg.solve([p[:2], q[:2]], [p[3], q[3]]) for p, q in zip(P, Q)])


def reach(shape, half):
    return tuple(half)


def volume(shape, half):
    p = outline(shape, half)
    q = np.roll(p, -1, 0)
    return 2 * half[2] * .5 * (p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]).sum()


def second(shape, half):
    """integrals of x x, y y over the outline (its middle is the centre)."""
    p = outline(shape, half)
    q = np.roll(p, -1, 0)
    c = p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]
    return (c[:, None] * (p ** 2 + p * q + q ** 2)).sum(0) / 12


def mesh(shape, half):
    """corners and triangles, seen from outside counter-clockwise."""
    p = outline(shape, half)
    m = len(p)
    V = np.concatenate([np.column_stack([p, np.full(m, z)]) for z in (-half[2], half[2])])
    F = []
    for i in range(m):
        j = (i + 1) % m
        F += [(i, j, m + j), (i, m + j, m + i)]
    F += [(m, m + i, m + i + 1) for i in range(1, m - 1)] + [(0, i + 1, i) for i in range(1, m - 1)]
    return V, np.array(F)
