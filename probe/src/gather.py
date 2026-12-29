"""Reading the old flow in large lots. Frozen code: every cell of the room asks for its own few points, 5 and 14 looks a point a step, one call a cell.
Here all points of a pose are listed first, sorted by whether they lie within the body's reach, asked in lots of `LOT`, and handed back. Same arithmetic at every point."""
import time
import numpy as np
from numba import njit

import fast
import quick

LOT = 8000


@njit(cache=False, nogil=True, fastmath=True)
def draw(J, nR, tr, sh, h, wu, sR, idr, out):
    """push of the speeds wu (times weight) on the room's functions: quick.flow turned round, for points out of the body's reach. J: S.scal(.., low)"""
    L = np.empty((3, 4, 4, 3))
    G = np.empty(3)
    f4 = 1 / h
    for q in range(len(tr)):
        for d in range(3):
            for p in (1, 2):
                fast.spl(p, tr[q, d], h, L[d, p])
        for f in range(nR):
            S = J[q, 0, f]
            if S[0] == 0.0 and S[1] == 0.0 and S[2] == 0.0 and S[3] == 0.0:
                continue
            for k in range(3):
                i, j = (k + 1) % 3, (k + 2) % 3
                d0, d1, d2 = (1 if k == 0 else 2), (1 if k == 1 else 2), (1 if k == 2 else 2)
                c = 0
                base = sR[f, k] + sh[q]
                for a in range(d0 + 1):
                    for b in range(d1 + 1):
                        for g in range(d2 + 1):
                            x, y, z = L[0, d0, a], L[1, d1, b], L[2, d2, g]
                            N = x[0] * y[0] * z[0]
                            G[0] = S[1] * f4 * N + S[0] * x[1] * y[0] * z[0]
                            G[1] = S[2] * f4 * N + S[0] * x[0] * y[1] * z[0]
                            G[2] = S[3] * f4 * N + S[0] * x[0] * y[0] * z[1]
                            out[base + idr[k, c]] += wu[q, i] * G[j] - wu[q, j] * G[i]
                            c += 1


def pushall(m, S, X, wu):
    """the same for many points, side by side"""
    if not len(X):
        return 0.0
    NR, h = S.names()[0], S.h
    sR = np.array([[S.start[f] + i * S.m for i in range(3)] for f in NR])
    idr = np.array([S.ids((0, 0, 0), S.deg[i]) for i in range(3)])
    S.scal(X[:1], True)

    def one(L):
        out = np.zeros(S.n)
        for p in L:
            y = (X[p] - S.o) / h
            k = np.clip(np.floor(y).astype(int), 0, S.nc - 1)
            draw(S.scal(X[p], True), len(NR), y - k, (k[:, 0] * S.g[1] + k[:, 1]) * S.g[2] + k[:, 2], h, wu[p], sR, idr, out)
        return out
    J = np.array_split(np.arange(len(X)), len(X) // LOT + 1)
    return sum(m.pool.map(one, [J[i::4] for i in range(4)]))


def fit(Base):
    class March(Base):
        lots = True

        def points(self, new, old):
            if getattr(self, "_list", None) is not None:
                yield from self._list
            else:
                yield from super().points(new, old)

        def ask(self, X, inb, old, x):
            if getattr(self, "_got", None) is None:
                return super().ask(X, inb, old, x)
            at, base, U, O = self._got
            a = X.__array_interface__["data"][0]
            i = np.searchsorted(base, a, "right") - 1
            k = at[i] + (a - base[i]) // 24
            return U[k:k + len(X)], O[k:k + len(X)]

        def pushfar(self, new, c, X, w, uo):
            if getattr(self, "_got", None) is None:
                return super().pushfar(new, c, X, w, uo)
            return np.zeros(0, int), np.zeros(0)        # all at once in assemble

        def assemble(self, new, old=None, xold=None):
            if old is None or not self.lots or self.carry != "way":
                return super().assemble(new, old, xold)
            t = time.perf_counter()
            L = [(c, np.ascontiguousarray(X), w, inb, far) for c, X, w, inb, far in super().points(new, None)]
            quick.CLK["list"] = quick.CLK.get("list", 0) + time.perf_counter() - t
            t = time.perf_counter()
            n = np.cumsum([0] + [len(q[1]) for q in L])
            X = np.concatenate([q[1] for q in L])
            inb = np.concatenate([np.zeros(len(q[1]), bool) if q[3] is None else q[3] for q in L])
            d = new.body.dist(X)[0]
            band = (d < new.far + .5 * self.h).astype(int)          # only sorts lots of like cost; no answer depends on it
            o = np.argsort(band, kind="stable")
            J = [p for v in (0, 1) for p in np.array_split(o[band[o] == v], max(1, (band == v).sum() // LOT)) if len(p)]
            new.scal(X[:1]), old.scal(X[:1])
            U = O = None
            for p, (u, z) in zip(J, self.pool.map(lambda p: super(March, self).ask(X[p], inb[p], old, xold), J)):
                if U is None:
                    U, O = np.empty(X.shape), np.zeros((len(X), z.shape[1]))
                U[p], O[p] = u, z
            base = np.array([q[1].__array_interface__["data"][0] for q in L])
            s = np.argsort(base)
            self._got, self._list = (n[:-1][s], base[s], U, O), L
            quick.CLK["gather"] = quick.CLK.get("gather", 0) + time.perf_counter() - t
            try:
                K, M, rhs, *rest = super().assemble(new, old, xold)
                t = time.perf_counter()
                f = np.concatenate([np.full(len(q[1]), bool(q[4])) for q in L])
                wu = np.concatenate([q[2] for q in L])[f][:, None] * U[f]
                rhs = rhs + pushall(self, new, X[f], wu)
                quick.CLK["pushfar"] = quick.CLK.get("pushfar", 0) + time.perf_counter() - t
                return (K, M, rhs, *rest)
            finally:
                self._got = self._list = None
    return March
