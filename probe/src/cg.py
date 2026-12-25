"""cg.py CASE h L OUT [forms]: the same error bound (check.Check, unchanged tables and forces) with its small solve replaced by a COUNT of conjugate-gradient steps on the small operator
(diagonal scaling only, no factor): E over the true error against the count. Any count gives a true bound; this reads how loose. Answer zero, set errors. Numbers only."""
import json, sys, time
import numpy as np
import two, check
from att import Mine, FORMS
from geom import Rig
nr = np.linalg.norm


class Steps:
    def __init__(s, K, k, exact):
        s.K, s.k, s.d = K, k, exact.q**2

    def op(s, y):
        K = s.K
        f = np.zeros((K.nf, y.shape[1]))
        f[K.live] = y
        return (K.Ct @ K.qt(K.C @ f))[K.live]

    def __call__(s, b):
        x = np.zeros_like(b)
        if s.k == 0:
            return x
        r = b.copy()
        z = s.d[:, None] * r
        p = z.copy()
        rz = (r * z).sum(0)
        for _ in range(s.k):
            Ap = s.op(p)
            den = (p * Ap).sum(0)
            al = np.where(den > 0, rz / np.where(den > 0, den, 1), 0)
            x += al * p
            r -= al * Ap
            z = s.d[:, None] * r
            rz2 = (r * z).sum(0)
            p = z + np.where(rz > 0, rz2 / np.where(rz > 0, rz, 1), 0) * p
            rz = rz2
        return x


def main(name, h, L, out, forms='energy,rows_too'):
    t0 = time.time()
    if float(h) > 0:
        r0 = two.rig_of(name)
        two.rig_of = lambda c: Rig(r0.off, r0.d, r0.ecc, float(h), int(L), 3.0)
    P = two.code_b(name)
    n, N = P.n, P.N
    lv = np.array([k for k, _ in P.leaf])
    M = Mine(P)
    D = P.D.tocsr()
    Kd = lambda X: D.T @ (D @ X)
    rec = dict(case=name, h=float(h), L=int(L), leaves=N, unknowns=n, forms={})
    for nm in forms.split(','):
        rng = np.random.default_rng(11)
        K = check.Check(P, **FORMS[nm])
        dK = K.dK
        v = rng.standard_normal((n, 1))
        for _ in range(20):
            v = Kd(v) / dK[:, None]
            lam = float(nr(v))
            v /= lam
        X = rng.standard_normal((n, 12))
        for _ in range(20):
            X = X - Kd(X) / dK[:, None] / lam
        Rr = Kd(rng.standard_normal((n, 12))) / dK[:, None]
        Lc = np.zeros((n, 12))
        cut = np.flatnonzero(P.cut)
        for j, c in enumerate(rng.choice(cut, 12)):
            Lc[P.cols[c], j] = rng.standard_normal(len(P.cols[c])) / np.sqrt(dK[P.cols[c]])
        Fl = np.zeros((n, 12))
        fin = np.flatnonzero(lv == lv.max())
        for j in range(12):
            for c in rng.choice(fin, max(1, len(fin) // 4), replace=False):
                Fl[P.cols[c], j] = rng.standard_normal(len(P.cols[c])) / np.sqrt(dK[P.cols[c]])
        Y = np.hstack([X, Rr, Lc, Fl])
        tr = M.en(Y)
        exact = K.M
        w = K.work
        f = rec['forms'][nm] = dict(work=w, numbers_one_step=2 * w['C'] + 2 * w['Q'], counts={})
        for k in ('factor', 0, 1, 2, 4, 8, 16, 32):
            K.M = exact if k == 'factor' else Steps(K, k, exact)
            q = K(Y, 1e-8, F=np.zeros((n, 1)), c=np.zeros((4 * N, 1)))
            with np.errstate(all='ignore'):
                e = np.asarray(q['E'] / tr).reshape(4, 12)
            f['counts'][str(k)] = dict(inner_steps=0 if k == 'factor' else 3 * k, smooth=e[0].tolist(), rough=e[1].tolist(), cut_leaf=e[2].tolist(), finest=e[3].tolist(), void=int(q['void'].sum()), void_rim=int(q['void_rim'].sum()), sum_rim=float(q['sum'][1].max()))
            print(nm, k, ['%.3g %.3g %.3g' % (r.min(), np.median(r), r.max()) for r in e], 'void', int(q['void'].sum()), int(q['void_rim'].sum()), '%.0f s' % (time.time() - t0), flush=True)
            rec['seconds'] = time.time() - t0
            json.dump(rec, open(out, 'w'), indent=0)
        del K


if __name__ == '__main__':
    main(*sys.argv[1:])
