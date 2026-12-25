import numpy as np, scipy.sparse as sp, scipy.linalg as sla, time
from numba import njit, prange, get_num_threads, get_thread_id
from core import cell_quad, _q2, gauss
VI = {2: np.array([[1, 0, 0], [-0.5, 2, -0.5], [0, 0, 1.0]]), 1: np.eye(2), 0: np.eye(1)}
TS = {2: np.array([0, 0.5, 1]), 1: np.array([0.0, 1]), 0: np.array([0.5])}

def bern(t, n):
    t = np.asarray(t, float)
    return np.stack({2: [(1 - t) ** 2, 2 * t * (1 - t), t * t], 1: [1 - t, t], 0: [np.ones_like(t)]}[n], -1)

class Cell:

    def __init__(s, x0, h, a, l, sh):
        s.x0, s.h, s.a, s.l = (x0, h, a, l)
        M = sh.reshape(3, 3, 3)
        s.e = np.array([[np.take(M, 0, d).all(), np.take(M, 2, d).all()] for d in range(3)]).astype(np.int64)
        s.own = np.flatnonzero(~sh)
        s.z = np.stack([a + l - x0, x0 + h - a], 1)
        s.deg = 2 - s.e.sum(1)
        s.keep = [np.arange(3)[s.e[d, 0]:3 - s.e[d, 1]] for d in range(3)]
        s.nf = int(np.prod(s.deg + 1))
        s.N = np.eye(s.nf)
        if s.nf > len(s.own):
            C = []
            done = np.zeros((3,) * 3, bool)
            on = np.zeros((3,) * 3, bool)
            for d in range(3):
                if s.e[d, 0]:
                    on[tuple([slice(None)] * d + [0])] = True
                if s.e[d, 1]:
                    on[tuple([slice(None)] * d + [2])] = True
            f1 = [s.val(d, x0[d] + h * np.arange(3) / 2) for d in range(3)]
            for d in range(3):
                u, v = [q for q in range(3) if q != d]
                for su in (0, 2):
                    for sv in (0, 2):
                        ix = [slice(None)] * 3
                        ix[u] = su
                        ix[v] = sv
                        ix = tuple(ix)
                        if M[ix].all() and (not on[ix].all()):
                            for i in range(s.deg[d] + 1):
                                g = [None] * 3
                                g[d] = np.eye(s.deg[d] + 1)[i]
                                g[u] = f1[u][su]
                                g[v] = f1[v][sv]
                                C.append(np.kron(np.kron(*g[:2]), g[2]))
                            done[ix] = True
            for i, j, k in np.argwhere(M & ~done & ~on):
                C.append(np.kron(np.kron(f1[0][i], f1[1][j]), f1[2][k]))
            C = np.array(C)
            C = C / np.linalg.norm(C, axis=1)[:, None]
            s.N = np.linalg.svd(C)[2][s.nf - len(s.own):].T

    def zf(s, d, x):
        return ((x - s.x0[d]) / s.z[d, 0] if s.e[d, 0] else 1.0) * ((s.x0[d] + s.h - x) / s.z[d, 1] if s.e[d, 1] else 1.0)

    def val(s, d, x):
        return bern((x - s.a[d]) / s.l[d], s.deg[d]) * np.asarray(s.zf(d, x) * np.ones_like(x))[..., None]

    def pts(s, d):
        return s.a[d] + s.l[d] * TS[s.deg[d]]

    def nodal(s):
        f = [s.val(d, s.x0[d] + s.h * np.arange(3) / 2) for d in range(3)]
        return np.kron(np.kron(f[0], f[1]), f[2])[s.own] @ s.N

    def conv(s):
        W = []
        for d in range(3):
            x = s.pts(d)
            xi = (x - s.x0[d]) / s.h
            et = (s.x0[d] + s.h - x) / s.h
            zl, zh = s.z[d] / s.h
            e = tuple(s.e[d])
            V = {(0, 0): [et * (1 - 2 * xi), 4 * xi * et, xi * (2 * xi - 1)], (1, 0): [4 * et * zl, (2 * xi - 1) * zl], (0, 1): [(1 - 2 * xi) * zh, 4 * xi * zh], (1, 1): [4 * zl * zh * np.ones_like(xi)]}[e]
            W.append(VI[s.deg[d]] @ np.stack(V, 1))
        ix = [9 * i + 3 * j + k for i in s.keep[0] for j in s.keep[1] for k in s.keep[2]]
        pos = {a: i for i, a in enumerate(ix)}
        return s.N.T @ np.kron(np.kron(W[0], W[1]), W[2])[:, [pos[a] for a in s.own]]

    def into(s, P):
        E = []
        for d in range(3):
            x = P.pts(d)
            v = bern((x - s.a[d]) / s.l[d], s.deg[d])
            f = np.ones_like(x)
            for q in (0, 1):
                same = s.x0[d] == P.x0[d] if q == 0 else s.x0[d] + s.h == P.x0[d] + P.h
                zx = x - s.x0[d] if q == 0 else s.x0[d] + s.h - x
                if P.e[d, q] and (not (same and s.e[d, q])):
                    return None
                if P.e[d, q]:
                    f = f * P.z[d, q] / s.z[d, q]
                elif s.e[d, q]:
                    f = f * zx / s.z[d, q]
            E.append(VI[P.deg[d]] @ (v * f[:, None]))
        return P.N.T @ np.kron(np.kron(E[0], E[1]), E[2]) @ s.N

