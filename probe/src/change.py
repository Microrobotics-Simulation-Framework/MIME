"""Told motion: one load, the whole flow; solved as the change from the last flow; the stop is a share of the CHANGE's energy.
The six motions' own answers are not needed: force = KK V + KR' y - old flow's push. python change.py "dict(tol=1e-4)" SCENE OUT key=value .."""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import sys
import time

import numpy as np
import scipy.sparse as sp

import rule
import solver as fs

opt = eval(sys.argv.pop(1), {})
Base = rule.March


class March(Base):
    tol, most, how, guess, by, truth = 1e-4, 80, dict(wide=3), 1, "change", False
    hist = ()

    def stage(self, body, g, held, bits, V=None, F=None):
        self.V_ = None if V is None else np.asarray(V, float)
        return super().stage(body, g, held, bits, V, F)

    def step(self, body, dt, V=None, F=None):
        self.V_ = np.zeros(6) if V is None else np.asarray(V, float)
        return super().step(body, dt, V, F)

    def solve(self, new, A, B):
        nf = new.nf
        if self.by == "direct":
            t = time.time()
            Y = super().solve(new, A, B)
            print("    direct %.1f s" % (time.time() - t), flush=True)
            return Y
        d = A.diagonal()[:nf]
        kind = np.zeros(nf)
        edge = sorted(new.start.values()) + [nf]
        for u, v in zip(edge[:-1], edge[1:]):
            kind[u:v] = d[u:v].max(initial=0)
        use = np.nonzero(d > 1e-14 * kind)[0]
        s = 1 / np.sqrt(d[use])
        Q = sp.diags(s) @ A[use][:, use] @ sp.diags(s)
        Q = sp.csr_matrix(Q + self.ridge * sp.diags(np.maximum(1, kind[use] / d[use])))
        fs.threads(4)
        K = fs.whole(Q)
        del Q
        b = B[:, 0] + B[:, 1:] @ self.V_
        R = (s * b[use])[:, None]
        t = time.time()
        P = fs.Fast(new, K, use, s, **self.how)
        t1 = time.time()
        old = [y for y in self.hist if len(y) == nf]
        y0 = np.zeros(len(use)) if not old else old[-1][use] / s
        if self.guess == 2 and len(old) > 1:
            y0 = 2 * y0 - old[-2][use] / s
        y0 = y0[:, None]

        def scale(X):
            Z = X - y0 if self.by == "change" else X
            return np.maximum((Z * fs.mul(K, Z)).sum(0), 1e-30 * (R * R).sum(0))
        y, done, H = fs.cg(P, R, scale, self.tol, self.most, X0=y0)
        P.close()
        fs.threads(1)
        Y = np.zeros((nf, B.shape[1]))
        Y[use, 0] = s * y[:, 0]
        e, c = float((y * fs.mul(K, y)).sum()), float(((y - y0) * fs.mul(K, y - y0)).sum())
        self.hist = (old + [Y[:, 0].copy()])[-2:]
        print("    steps", len(H) - 1, "met", done.tolist(), "energy of the change over the whole %.1e" % (c / e), "make %.1f solve %.1f s" % (t1 - t, time.time() - t1), "patches %.1f GB" % P.info["patch_GB"], flush=True)
        self.info.update(unknowns=len(use), nnz=K.nnz, took=len(H) - 1, t_solve=time.time() - t)
        return Y


rule.March = March
for k, v in opt.items():
    assert hasattr(March, k), k
    setattr(March, k, v)
import run
run.rule = rule
run.main()
