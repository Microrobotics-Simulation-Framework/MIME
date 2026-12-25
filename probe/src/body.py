"""Triangle meshes of a solid with a linear law of unit modulus: disc, bar, L-shape. Consistent mass."""
import numpy as np
from scipy.spatial import Delaunay

def disc(R, n):
    P = [(0., 0.)]
    for k in range(1, n + 1):
        t = 2 * np.pi * np.arange(6 * k) / (6 * k); P += list(zip(R * k / n * np.cos(t), R * k / n * np.sin(t)))
    X = np.array(P); T = []; st = lambda k: 0 if k == 0 else 1 + 3 * k * (k - 1)
    for k in range(1, n + 1):                                      # six equal sectors, ring k-1 to ring k
        for s in range(6):
            o = [st(k) + (s * k + i) % (6 * k) for i in range(k + 1)]; q = [st(k - 1) + ((s * (k - 1) + i) % (6 * (k - 1)) if k > 1 else 0) for i in range(k)]
            T += [(q[i], o[i], o[i + 1]) for i in range(k)] + [(q[i], o[i + 1], q[i + 1]) for i in range(k - 1)]
    return X, np.array(T), np.arange(st(n), st(n) + 6 * n), np.array([max(np.hypot(*X[list(t)].T)) for t in T]) / R

def bar(L, H, nx, ny):
    x = np.linspace(-L / 2, L / 2, nx + 1); y = np.linspace(-H / 2, H / 2, ny + 1); X = np.array([(a, b) for b in y for a in x]); T = []; m = nx + 1
    for j in range(ny):
        for i in range(nx):
            a = j * m + i; T += [(a, a + 1, a + m + 1), (a, a + m + 1, a + m)] if (i + j) % 2 == 0 else [(a, a + 1, a + m), (a + 1, a + m + 1, a + m)]
    b = list(range(m)) + [j * m + nx for j in range(1, ny + 1)] + [ny * m + i for i in range(nx - 1, -1, -1)] + [j * m for j in range(ny - 1, 0, -1)]
    return X, np.array(T), np.array(b), None

class Solid:
    def __init__(s, X, T, bnd, rho=2., nu=.3, soft=None):
        """soft: eps ratio of each triangle's material (index into eps list), 0 = first material"""
        N = len(X); s.T, s.bnd, s.N, s.rho, s.nu = T, np.asarray(bnd), N, rho, nu; s.mat = np.zeros(len(T), int) if soft is None else np.asarray(soft)
        mu = 1 / (2 * (1 + nu)); la = nu / ((1 + nu) * (1 - 2 * nu)); s.D = np.array([[la + 2 * mu, la, 0], [la, la + 2 * mu, 0], [0, 0, mu]])
        p = X[T]; d1, d2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]; A = .5 * (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]); assert (A > 0).all(); s.A = A
        i, j, k = 0, 1, 2; g = np.stack([np.stack([p[:, b, 1] - p[:, c, 1], p[:, c, 0] - p[:, b, 0]], 1) for a, b, c in ((i, j, k), (j, k, i), (k, i, j))], 1) / (2 * A)[:, None, None]; s.g = g      # nt,3,2
        B = np.zeros((len(T), 3, 6)); B[:, 0, 0::2] = g[:, :, 0]; B[:, 1, 1::2] = g[:, :, 1]; B[:, 2, 0::2] = g[:, :, 1]; B[:, 2, 1::2] = g[:, :, 0]; s.B = B
        s.dof = np.stack([2 * T, 2 * T + 1], 2).reshape(len(T), 6); M = np.zeros((N, N))
        for t, a in zip(T, A): M[np.ix_(t, t)] += rho * a / 12 * (np.ones((3, 3)) + np.eye(3))
        m = M.sum(1); s.c0 = m @ X / m.sum(); s.X = X - s.c0; s.M1 = M; s.M = np.kron(M, np.eye(2)); s.mass = m.sum()
        s.R = np.zeros((2 * N, 3)); s.R[0::2, 0] = 1; s.R[1::2, 1] = 1; s.R[0::2, 2] = -s.X[:, 1]; s.R[1::2, 2] = s.X[:, 0]
        s.fd = np.stack([2 * s.bnd, 2 * s.bnd + 1], 1).ravel()
    def K(s, w=None):
        """stiffness; w: factor of each triangle, or None"""
        w = np.ones(len(s.T)) if w is None else w; K = np.zeros((2 * s.N, 2 * s.N)); k = np.einsum('t,tai,ab,tbj->tij', s.A * w, s.B, s.D, s.B)
        for d, q in zip(s.dof, k): K[np.ix_(d, d)] += q
        return .5 * (K + K.T)
    def stress(s, u): return np.einsum('ab,tbj,tj->ta', s.D.astype(u.dtype), s.B.astype(u.dtype), u[s.dof])
