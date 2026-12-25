"""truth.py: reference in 80-bit numbers: min |D U|^2 - 2 F'U + D0 with the rows B U = G (one null vector removed), the stored doubles taken as exact. Corrections come from any double solver; residuals, drag and rows are read here."""
import numpy as np
LD = np.longdouble; nr = np.linalg.norm; fl = lambda x: np.asarray(x, float)
def mv(A, X, chunk=3000000):
    """csr times block, sums in 80 bits"""
    X = np.asarray(X, LD); Y = np.zeros((A.shape[0], X.shape[1]), LD); p = A.indptr; a = 0
    while a < A.shape[0]:
        b = max(a + 1, int(np.searchsorted(p, p[a] + chunk, side='right')) - 1); b = min(b, A.shape[0]); q = slice(p[a], p[b]); w = np.flatnonzero(np.diff(p[a:b + 1]) > 0)
        if len(w): Y[a + w] = np.add.reduceat(A.data[q].astype(LD)[:, None] * X[A.indices[q]], p[a:b][w] - p[a], axis=0)
        a = b
    return Y
class Truth:
    def __init__(s, D, B, F, G, D0, one):
        s.D = D.tocsr(); s.Dt = s.D.T.tocsr(); s.B = B.tocsr(); s.Bt = s.B.T.tocsr(); s.F, s.G, s.D0 = F.astype(LD), G.astype(LD), D0.astype(LD); s.o = one.astype(LD); s.oo = s.o @ s.o
    def pj(s, X): return X - np.multiply.outer(s.o, (s.o @ X) / s.oo)
    def E(s, U): V = mv(s.D, U); c = s.F.T @ np.asarray(U, LD); return s.D0 - c - c.T + V.T @ V
    def rows(s, U): return s.pj(mv(s.B, U) - s.G)
    def refine(s, solve, rounds=25):
        U = np.zeros_like(s.F); P = np.zeros_like(s.G); h = []; f, g = nr(fl(s.F), axis=0), nr(fl(s.G), axis=0)
        for i in range(rounds + 1):
            V = mv(s.D, U); ru = s.F - mv(s.Dt, V) - mv(s.Bt, s.pj(P)); rp = -s.rows(U); c = s.F.T @ U; E = s.D0 - c - c.T + V.T @ V; R = s.D0 - c - s.pj(s.G).T @ P; n = nr(fl(E))
            h.append(dict(ru=float((nr(fl(ru), axis=0) / f).max()), rp=float((nr(fl(rp), axis=0) / g).max()), gap=float(nr(fl(E - R)) / n), change=float(nr(fl(E - Eo)) / n) if i else None)); Eo = E
            if i == rounds or (i > 3 and max(h[-1]['gap'], h[-1]['change'], h[-2]['change']) < 1e-17 and h[-1]['rp'] < 1e-16): break
            du, dp = solve(fl(ru), fl(rp)); U = U + du; P = s.pj(P + dp)
        s.U, s.P, s.Es, s.size, s.log = U, P, (E + E.T) / 2, n, h; return h[-1]
    def ends(s, X):
        """least and largest eigenvalue of X - reference, over the size of the reference"""
        X = fl((X + X.T) / 2 - s.Es) / s.size; return [float(v) for v in np.linalg.eigvalsh(X)[[0, -1]]]
