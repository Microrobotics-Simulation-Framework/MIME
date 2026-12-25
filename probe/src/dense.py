"""dense.py: min |A u|^2/2 - f.u with C u = g by dense orthogonal factors only (no normal matrix, no shift, no sparse factor), refined with residuals in 80-bit numbers.
A S = Q R; in v = R u / S the problem is the point nearest to a given vector on a plane; (C S / R)' = Z T gives the plane."""
import numpy as np
import scipy.linalg as sl
import scipy.sparse as sp
LD = np.longdouble
nr = lambda x: np.sqrt((x**2).sum(0))
f8 = lambda x: np.asarray(x, float)


def mul(A, x):
    out = np.zeros((A.shape[0], x.shape[1]), LD)
    ne = np.flatnonzero(np.diff(A.indptr))
    if len(ne):
        out[ne] = np.add.reduceat(A.data.astype(LD)[:, None] * x[A.indices], A.indptr[ne], axis=0)
    return out


class Dense:
    def __init__(s, A, C0, R):
        """rows of the constraint: R C0, independent combinations of the stored rows"""
        s.A, s.C0, s.R = A.tocsr(), C0.tocsr(), R.tocsr()
        s.At, s.Ct, s.Rt = s.A.T.tocsr(), s.C0.T.tocsr(), s.R.T.tocsr()
        s.S = 1 / np.sqrt(np.asarray(s.A.multiply(s.A).sum(0)).ravel())
        X = np.asfortranarray((s.A[np.flatnonzero(np.diff(s.A.indptr))] @ sp.diags(s.S)).toarray())
        s.F = np.triu(sl.qr(X, mode='r', overwrite_a=True, check_finite=False)[0][:A.shape[1]])
        del X
        C = (s.R @ s.C0 @ sp.diags(s.S)).toarray()
        H = sl.solve_triangular(s.F, C.T, trans='T', check_finite=False)
        s.q = 1 / nr(H)
        s.Z, s.T = sl.qr(H * s.q, mode='economic', overwrite_a=True, check_finite=False)
        d, e = abs(np.diag(s.F)), abs(np.diag(s.T))
        s.info = dict(n=A.shape[1], rows=len(s.q), diag_functions=float(d.min() / d.max()), diag_rows=float(e.min() / e.max()))

    def step(s, r, c):
        """correction for a force left r and rows left c (already R C0 scaled by nothing)"""
        a = sl.solve_triangular(s.F, s.S[:, None] * r, trans='T', check_finite=False)
        t = sl.solve_triangular(s.T, s.q[:, None] * c, trans='T', check_finite=False)
        b = s.Z.T @ a
        v = s.Z @ (t - b) + a
        p = sl.solve_triangular(s.T, b - t, check_finite=False) * s.q[:, None]
        return s.S[:, None] * sl.solve_triangular(s.F, v, check_finite=False), p, nr(v)

    def left(s, f, g, u, p):
        return f8(f - mul(s.At, mul(s.A, u)) - mul(s.Ct, mul(s.Rt, p))), f8(mul(s.R, g - mul(s.C0, u)))

    def solve(s, f, g, rounds=12):
        f, g = f.astype(LD), g.astype(LD)
        u, p, h = np.zeros(f.shape, LD), np.zeros((len(s.q), f.shape[1]), LD), []
        for _ in range(rounds):
            du, dp, e = s.step(*s.left(f, g, u, p))
            u, p = u + du, p + dp
            h.append(e / f8(nr(mul(s.A, u))))
            if len(h) > 2 and (h[-1].max() < 1e-17 or h[-1].max() > .3 * h[-2].max()):
                break
        # the error of what is handed back, estimated by one more solve for what is left
        e = s.step(*s.left(f, g, u, p))[2] / f8(nr(mul(s.A, u)))
        return u, p, dict(first=h[0].tolist(), second=h[1].tolist(), left=e.tolist(), rounds=len(h))
