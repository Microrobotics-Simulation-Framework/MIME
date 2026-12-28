"""The lean equations applied at the points, never stored. Any turn of the body, box or round room.
A function is curl(S p e_k): S a scalar of the place, p a spline. Out: numbers -> splines' values and slopes at the points (one matrix
product a direction, all scalars side by side) -> times the scalars -> strain (6) and speed (3). Back: the transpose.
Cells that never feel the body: one small matrix for each kind of cell, made once."""
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

import fast
import lean
import quick

FAC = np.array([0, 1, 1, 1, 2, 2, 2, 2, 2, 2])
PAIR = np.array([[4, 7, 8], [7, 5, 9], [8, 9, 6]])
R2 = np.sqrt(2.0)


@njit(cache=False, nogil=True)
def bases(T, h, film):
    """edge splines (3, 18, 10, n); film (64, 10, n): value, slopes, second slopes xx yy zz xy xz yz."""
    n = len(T)
    B = np.empty((3, 18, 10, n))
    F = np.empty((64 if film else 0, 10, n))
    O = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [2, 0, 0], [0, 2, 0], [0, 0, 2], [1, 1, 0], [1, 0, 1], [0, 1, 1]])
    L = np.empty((3, 4, 4, 3))
    W = np.empty((3, 4, 4, 3, n))
    for q in range(n):
        for d in range(3):
            for p in (1, 2, 3):
                fast.spl(p, T[q, d], h, L[d, p])
                for a in range(p + 1):
                    for o in range(3):
                        W[d, p, a, o, q] = L[d, p, a, o]
    for k in range(3):
        c = 0
        for a in range(2 if k == 0 else 3):
            for b in range(2 if k == 1 else 3):
                for g in range(2 if k == 2 else 3):
                    for o in range(10):
                        x, y, z = W[0, 1 if k == 0 else 2, a, O[o, 0]], W[1, 1 if k == 1 else 2, b, O[o, 1]], W[2, 1 if k == 2 else 2, g, O[o, 2]]
                        t = B[k, c, o]
                        for q in range(n):
                            t[q] = x[q] * y[q] * z[q]
                    c += 1
    if film:
        c = 0
        for a in range(4):
            for b in range(4):
                for g in range(4):
                    for o in range(10):
                        x, y, z = W[0, 3, a, O[o, 0]], W[1, 3, b, O[o, 1]], W[2, 3, g, O[o, 2]]
                        t = F[c, o]
                        for q in range(n):
                            t[q] = x[q] * y[q] * z[q]
                    c += 1
    return B, F


@njit(cache=False, nogil=True, fastmath=True)
def forth(J, N, k, E, V):
    """J (F, 10, n) scalars, N (F, 10, n) splines summed with their numbers, direction k: adds to strain rows E (6, n), speed V (3, n)."""
    i, j = (k + 1) % 3, (k + 2) % 3
    n = E.shape[1]
    r2 = np.sqrt(2.0)
    ij, ii, jj, ik, jk = PAIR[i, j], PAIR[i, i], PAIR[j, j], PAIR[i, k], PAIR[j, k]
    for f in range(len(J)):
        S, P = J[f], N[f]
        s, si, sj, sk, sij, sii, sjj, sik, sjk = S[0], S[1 + i], S[1 + j], S[1 + k], S[ij], S[ii], S[jj], S[ik], S[jk]
        p, pi, pj, pk, pij, pii, pjj, pik, pjk = P[0], P[1 + i], P[1 + j], P[1 + k], P[ij], P[ii], P[jj], P[ik], P[jk]
        Vi, Vj, Ei, Ej, Ek3, Ej3, Ei3 = V[i], V[j], E[i], E[j], E[3 + k], E[3 + j], E[3 + i]
        for q in range(n):
            Vi[q] += sj[q] * p[q] + s[q] * pj[q]
            Vj[q] -= si[q] * p[q] + s[q] * pi[q]
            z = r2 * (sij[q] * p[q] + si[q] * pj[q] + sj[q] * pi[q] + s[q] * pij[q])
            Ei[q] += z
            Ej[q] -= z
            Ek3[q] += (sjj[q] - sii[q]) * p[q] + 2 * (sj[q] * pj[q] - si[q] * pi[q]) + s[q] * (pjj[q] - pii[q])
            Ej3[q] += sjk[q] * p[q] + sj[q] * pk[q] + sk[q] * pj[q] + s[q] * pjk[q]
            Ei3[q] -= sik[q] * p[q] + si[q] * pk[q] + sk[q] * pi[q] + s[q] * pik[q]


@njit(cache=False, nogil=True, fastmath=True)
def back(J, k, E, V, N):
    """transpose of forth; N (F, 10, n) is written."""
    i, j = (k + 1) % 3, (k + 2) % 3
    n = E.shape[1]
    r2 = np.sqrt(2.0)
    ij, ii, jj, ik, jk, kk = PAIR[i, j], PAIR[i, i], PAIR[j, j], PAIR[i, k], PAIR[j, k], PAIR[k, k]
    Vi, Vj, Ei, Ej, Ek3, Ej3, Ei3 = V[i], V[j], E[i], E[j], E[3 + k], E[3 + j], E[3 + i]
    for f in range(len(J)):
        S, P = J[f], N[f]
        s, si, sj, sk, sij, sii, sjj, sik, sjk = S[0], S[1 + i], S[1 + j], S[1 + k], S[ij], S[ii], S[jj], S[ik], S[jk]
        p, pi, pj, pk, pij, pii, pjj, pik, pjk, pkk = P[0], P[1 + i], P[1 + j], P[1 + k], P[ij], P[ii], P[jj], P[ik], P[jk], P[kk]
        for q in range(n):
            z, y, a, b = r2 * (Ei[q] - Ej[q]), Ek3[q], Ej3[q], -Ei3[q]
            vj, vi = Vi[q], -Vj[q]
            p[q] = z * sij[q] + y * (sjj[q] - sii[q]) + a * sjk[q] + b * sik[q] + vj * sj[q] + vi * si[q]
            pi[q] = z * sj[q] - 2 * y * si[q] + b * sk[q] + vi * s[q]
            pj[q] = z * si[q] + 2 * y * sj[q] + a * sk[q] + vj * s[q]
            pk[q] = a * sj[q] + b * si[q]
            pij[q], pjj[q], pii[q], pjk[q], pik[q], pkk[q] = z * s[q], y * s[q], -y * s[q], a * s[q], b * s[q], 0.0


@njit(cache=False, nogil=True, fastmath=True)
def filmforth(H, P, E, V):
    r2 = np.sqrt(2.0)
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        for q in range(E.shape[1]):
            gi, gj, gk, vi, vj, vk = P[1 + i, q], P[1 + j, q], P[1 + k, q], H[1 + i, q], H[1 + j, q], H[1 + k, q]
            V[i, q] += gj * vk - gk * vj
            M, D = P, H
            E[i, q] += r2 * (M[PAIR[j, i], q] * vk - M[PAIR[k, i], q] * vj + gj * D[PAIR[k, i], q] - gk * D[PAIR[j, i], q])
            E[3 + i, q] += (M[PAIR[k, k], q] - M[PAIR[j, j], q]) * vi - M[PAIR[i, k], q] * vk + M[PAIR[i, j], q] * vj \
                + gk * D[PAIR[i, k], q] - gi * D[PAIR[k, k], q] + gi * D[PAIR[j, j], q] - gj * D[PAIR[i, j], q]


@njit(cache=False, nogil=True, fastmath=True)
def filmback(H, E, V, P):
    r2 = np.sqrt(2.0)
    P[:] = 0.0
    for i in range(3):
        j, k = (i + 1) % 3, (i + 2) % 3
        for q in range(E.shape[1]):
            vi, vj, vk = H[1 + i, q], H[1 + j, q], H[1 + k, q]
            a, e, t = V[i, q], r2 * E[i, q], E[3 + i, q]
            D = H
            P[1 + j, q] += a * vk + e * D[PAIR[k, i], q] - t * D[PAIR[i, j], q]
            P[1 + k, q] += -a * vj - e * D[PAIR[j, i], q] + t * D[PAIR[i, k], q]
            P[1 + i, q] += t * (D[PAIR[j, j], q] - D[PAIR[k, k], q])
            P[PAIR[j, i], q] += e * vk + t * vj
            P[PAIR[k, i], q] += -e * vj - t * vk
            P[PAIR[k, k], q] += t * vi
            P[PAIR[j, j], q] -= t * vi


def jets(S, X):
    """scalars at X: names and jets in the room's axes, (F, 10, n) room fields; body fields in the body's axes; the rigid share."""
    b = S.body
    if not S.room.round and S.gs and S.split and S.nk == 4 and not S.near:
        if hasattr(b, "mesh"):
            if not hasattr(S, "_e"):
                S._e = quick.edges(b.mesh[1])
            P = quick.surface((X - b.c) @ b.R, *b.mesh, *S._e)
        else:
            P = b.smooth(X)
        J = quick.scalars(X, P, S.room.lo, S.room.hi, S.D, S.p, b.R, np.array(S.layers), S.gs, S.h)
        J = J.transpose(1, 2, 3, 0) / (float(S.h) ** FAC)[:, None]
        nl = len(S.layers)
        return np.ascontiguousarray(J[0, :1 + nl]), np.ascontiguousarray(J[1, 2 + nl:]), np.ascontiguousarray(J[0, 1 + nl])
    F, H = S.factors(X)
    Z = lambda q: np.stack([q[0], *q[1].T, q[2][:, 0, 0], q[2][:, 1, 1], q[2][:, 2, 2], q[2][:, 0, 1], q[2][:, 0, 2], q[2][:, 1, 2]])
    NR, NO = names(S)
    no = (np.zeros(len(X)), np.zeros((len(X), 3)), np.zeros((len(X), 3, 3)))
    R = b.R
    own = lambda q: (q[0], q[1] @ R, np.matmul(R.T, np.matmul(q[2], R)))
    return np.array([Z(F.get(f, no)) for f in NR]), np.array([Z(own(F.get(f, no))) for f in NO]), Z(H)


def names(S):
    nl = len(S.layers)
    return ["a"] + ["w%d" % j for j in range(nl)], ["b%d_%d" % (j, k) for j in range(nl) for k in range(4)] + ["g_%d" % k for k in range(4)]


class Points:
    """the functions of space S seen at given points; items: (room cell, X, w)."""

    def __init__(self, S, items, pool=None, chunk=256, skip=()):
        t = time.time()
        self.S, self.pool, self.n = S, pool or ThreadPoolExecutor(1), S.n
        self.Q6 = lean.turn(S.body.R)
        NR, NO = names(S)
        mr, mo = S.m, int(np.prod(S.gb))
        self.sR = np.array([[S.start[f] + k * mr for k in range(3)] for f in NR])
        self.sO = np.array([[S.start[f] + k * mo for k in range(3)] for f in NO])
        self.keepO = np.array([f not in skip for f in NO])
        jobs = []
        for num, (c, X, w) in enumerate(items):
            k = S.own(X)[0]
            key = (k[:, 0] * 1000 + k[:, 1]) * 1000 + k[:, 2]
            key[S.body.dist(X)[0] >= S.far] = -1
            o = np.argsort(key, kind="stable")
            for g in np.split(o, np.nonzero(np.diff(key[o]))[0] + 1):
                for a in range(0, len(g), chunk):
                    jobs.append((num, c, X, w, g[a:a + chunk]))
        self.G = [q for q in self.pool.map(self.group, jobs) if q is not None]
        self.t = time.time() - t
        self.points = sum(len(q[1]) for q in self.G)
        self.kept = sum(q[3].size + q[4].size + q[5].size + 8 * len(q[1]) for q in self.G)
        self.scalars = sum((len(q[3]) + len(q[4]) + 1) * len(q[1]) for q in self.G) / max(self.points, 1)

    def group(self, job):
        num, c, X, w, g = job
        S, x = self.S, X[g]
        JR, JO, H = jets(S, x)
        r = JR[:, 0].any(1)
        o = JO[:, 0].any(1) & self.keepO
        film = bool(H[0].any())
        kb, to = S.own(x)
        kb = kb[0]
        ir = [np.ascontiguousarray((self.sR[r, k][:, None] + S.ids(c, S.deg[k])[None])) for k in range(3)]
        io = [np.ascontiguousarray((self.sO[o, k][:, None] + S.ids(kb, S.deg[k], True)[None])) for k in range(3)] if o.any() else None
        ip = S.start["p"] + S.ids(c, (3, 3, 3)) if film else None
        return (num, g), w[g], ((x - S.o) / S.h - np.array(c), to), JR[r], JO[o], H if film else H[:0], ir, io, ip, x

    def _forth(self, G, x, flow=False):
        """E (m, 6, n), V (m, 3, n) from the numbers x (m, N)."""
        (_, w, (tr, to), JR, JO, H, ir, io, ip, X), S = G, self.S
        n, m = len(w), len(x)
        E, V = np.zeros((m, 6, n)), np.zeros((m, 3, n))
        BR, BF = bases(tr, S.h, ip is not None)
        for k in range(3):
            N = (x[:, ir[k]].reshape(-1, 18) @ BR[k].reshape(18, -1)).reshape(m, -1, 10, n)
            for l in range(m):
                forth(JR, N[l], k, E[l], V[l])
        if ip is not None:
            N = (x[:, ip] @ BF.reshape(64, -1)).reshape(m, 10, n)
            for l in range(m):
                filmforth(H, N[l], E[l], V[l])
        if io is not None:
            BO = bases(to, S.h, False)[0]
            e, v = np.zeros((m, 6, n)), np.zeros((m, 3, n))
            for k in range(3):
                N = (x[:, io[k]].reshape(-1, 18) @ BO[k].reshape(18, -1)).reshape(m, -1, 10, n)
                for l in range(m):
                    forth(JO, N[l], k, e[l], v[l])
            E += np.matmul(self.Q6, e)
            V += np.matmul(S.body.R, v)
        else:
            BO = None
        if ip is not None and x[:, S.nf:].any():
            U, D = self.rigid(X, H)
            E += np.einsum("inq,mq->min", D, x[:, S.nf:])
            V += np.einsum("inq,mq->min", U, x[:, S.nf:])
        return E, V, BR, BF, BO

    def rigid(self, X, H):
        Hs = (H[0], H[1:4].T, np.stack([np.stack([H[PAIR[i, j]] for j in range(3)], 1) for i in range(3)], 1))
        U, D = self.S.rigid(X, Hs)
        return U, np.stack([R2 * D[i, i] for i in range(3)] + [D[(i + 1) % 3, (i + 2) % 3] + D[(i + 2) % 3, (i + 1) % 3] for i in range(3)])

    def _back(self, G, E, V, bases_, y, rigid):
        (_, w, _, JR, JO, H, ir, io, ip, X), S = G, self.S
        n, m = len(w), len(E)
        BR, BF, BO = bases_
        N = np.empty((m, len(JR), 10, n))
        for k in range(3):
            for l in range(m):
                back(JR, k, E[l], V[l], N[l])
            z = (N.reshape(-1, 10 * n) @ BR[k].reshape(18, -1).T).reshape(m, -1, 18)
            for l in range(m):
                y[l][ir[k]] += z[l]
        if ip is not None:
            N = np.empty((m, 10, n))
            for l in range(m):
                filmback(H, E[l], V[l], N[l])
            y[:, ip] += N.reshape(m, -1) @ BF.reshape(64, -1).T
        if io is not None:
            e, v = np.ascontiguousarray(np.matmul(self.Q6.T, E)), np.ascontiguousarray(np.matmul(S.body.R.T, V))
            N = np.empty((m, len(JO), 10, n))
            for k in range(3):
                for l in range(m):
                    back(JO, k, e[l], v[l], N[l])
                z = (N.reshape(-1, 10 * n) @ BO[k].reshape(18, -1).T).reshape(m, -1, 18)
                for l in range(m):
                    y[l][io[k]] += z[l]
        if ip is not None and rigid:
            U, D = self.rigid(X, H)
            y[:, S.nf:] += np.einsum("inq,min->mq", D, E) + np.einsum("inq,min->mq", U, V)

    def _share(self, f, m):
        """f(group, own part of the answer) over all groups, shared out."""
        nt = self.pool._max_workers
        Y = [np.zeros((m, self.n)) for _ in range(nt)]
        it = iter(self.G)
        import threading
        lock = threading.Lock()

        def work(y):
            while True:
                with lock:
                    G = next(it, None)
                if G is None:
                    return
                f(G, y)
        list(self.pool.map(work, Y))
        for y in Y[1:]:
            Y[0] += y
        return Y[0]

    def __call__(self, x, mu, al, rigid=False):
        """(mu K + al M) x, x (m, N) all numbers, the six rigid ones last."""
        def f(G, y):
            E, V, *B = self._forth(G, x)
            self._back(G, E * (mu * G[1]), V * (al * G[1]), B, y, rigid)
        return self._share(f, len(x))

    def flow(self, x):
        """speeds at the points, item by item (in the order the points were given)."""
        out = {}

        def f(G, y):
            out[id(G)] = self._forth(G, x[None])[1][0].T
        self._share(f, 1)
        return [(G[0], out[id(G)]) for G in self.G]

    def push(self, u):
        """integral of speed function . u; u: list of arrays by item."""
        def f(G, y):
            num, g = G[0]
            V = (u[num][g] * G[1][:, None]).T[None]
            BR, BF = bases(G[2][0], self.S.h, G[8] is not None)
            BO = bases(G[2][1], self.S.h, False)[0] if G[7] is not None else None
            self._back(G, np.zeros((1, 6, V.shape[2])), np.ascontiguousarray(V), (BR, BF, BO), y, True)
        return self._share(f, 1)[0]


class Still:
    """cells that never feel the body: one K, M for each kind of cell."""

    def __init__(self, S):
        self.kinds, self.t = {}, 0.0
        self.S = S

    def key(self, c):
        n = self.S.nc
        return tuple(int(c[i]) if c[i] < 3 else int(c[i] - n[i]) if n[i] - c[i] <= 3 else 9 for i in range(3))

    def add(self, c, X, w):
        """points of one cell of a new kind."""
        t = time.time()
        ids, K, M, _ = lean.local(self.S, c, X, w)
        self.kinds[self.key(c)] = (K, M, w.sum())
        self.t += time.time() - t

    def ids(self, S, c, n):
        nl = n // 54
        return np.concatenate([S.start[f] + k * S.m + S.ids(c, S.deg[k]) for f in names(S)[0][:nl] for k in range(3)]) if nl > 1 else np.concatenate([S.start["a"] + k * S.m + S.ids(c, S.deg[k]) for k in range(3)])

    def ready(self, S, cells):
        G = {}
        for c in cells:
            G.setdefault(self.key(c), []).append(c)
        self.G = [(self.kinds[k][0], self.kinds[k][1], np.array([self.ids(S, c, len(self.kinds[k][0])) for c in L])) for k, L in G.items()]
        self.volume = sum(self.kinds[k][2] * len(L) for k, L in G.items())

    def __call__(self, x, mu, al, y):
        for K, M, I in self.G:
            A = mu * K + al * M if mu else al * M
            for l in range(len(x)):
                np.add.at(y[l], I, x[l][I] @ A)
        return y
