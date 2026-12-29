"""Reading the old flow in large lots. Frozen code: every cell of the room asks for its own few points, 5 and 14 looks a point a step, one call a cell.
Here all points of a pose are listed first, sorted by whether they lie within the body's reach, asked in lots of `LOT`, and handed back. Same arithmetic at every point."""
import time
import numpy as np
import quick

LOT = 8000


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
                return super().assemble(new, old, xold)
            finally:
                self._got = self._list = None
    return March
