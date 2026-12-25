"""Small 2-D triangle meshes, lumped masses, body-frame helper matrices."""
import numpy as np


def disc(n=6, a=1.0, b=1.0):
    """Concentric rings 1, 6, 12, .. 6n; returns nodes, triangles, ring number of each triangle's outer ring."""
    X = [[0.0, 0.0]]; start = [0]
    for j in range(1, n + 1):
        start.append(len(X))
        for k in range(6 * j):
            t = 2 * np.pi * k / (6 * j)
            X.append([j / n * np.cos(t), j / n * np.sin(t)])
    T = []; ring = []
    for j in range(1, n + 1):
        o, i = start[j], start[j - 1]
        no, ni = 6 * j, max(6 * (j - 1), 1)
        for s in range(6):
            for k in range(j):
                p, q = o + (s * j + k) % no, o + (s * j + k + 1) % no
                c = i + (s * (j - 1) + k) % ni if j > 1 else i
                T.append([p, q, c]); ring.append(j)
                if k < j - 1:
                    d = i + (s * (j - 1) + k + 1) % ni
                    T.append([q, d, c]); ring.append(j)
    X = np.array(X) * [a, b]
    return X, np.array(T), np.array(ring), np.arange(start[n], len(X))


def bar(L, h, nx, ny):
    """Crossed quads would add nodes; alternate diagonals instead. Column number of each triangle returned."""
    x = np.linspace(-L / 2, L / 2, nx + 1); y = np.linspace(-h / 2, h / 2, ny + 1)
    X = np.array([[u, v] for u in x for v in y]); f = lambda i, j: i * (ny + 1) + j
    T = []; col = []
    for i in range(nx):
        for j in range(ny):
            a, b, c, d = f(i, j), f(i + 1, j), f(i + 1, j + 1), f(i, j + 1)
            T += [[a, b, c], [a, c, d]] if (i + j) % 2 == 0 else [[a, b, d], [b, c, d]]
            col += [i, i]
    return X, np.array(T), np.array(col), ny


def geom(X, T):
    """Shape gradients (cells, 3, 2), areas, lumped node masses at density 1."""
    a, b, c = X[T[:, 0]], X[T[:, 1]], X[T[:, 2]]
    D = np.stack([b - a, c - a], axis=2)
    A = np.linalg.det(D) / 2
    assert A.min() > 0
    I = np.linalg.inv(D)
    g = np.stack([-(I[:, 0] + I[:, 1]), I[:, 0], I[:, 1]], axis=1)
    m = np.zeros(len(X)); np.add.at(m, T.ravel(), np.repeat(A / 3, 3))
    return g, A, m
