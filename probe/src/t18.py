import numpy as np, scipy.linalg as sla
from lay3 import Slab
def chain(s, ax, j, r):
    """span of n functions along one row of cells: edge-middle node on the plane between rows r-1 and r (normal component),
    two face-centre functions scaled to zero net flux, one-cell functions meeting each cell's three moment rows"""
    n = s.n; ix = (lambda a, g, c: s.idx(a, 2 * j + 1, g, c)) if ax == 0 else (lambda a, g, c: s.idx(2 * j + 1, a, g, c))
    cell = (lambda i, rr: (rr, i % n, j)) if ax == 0 else (lambda i, rr: (rr, j, i % n))
    V = np.zeros((s.N, n))
    for i in range(n):
        v = np.zeros(s.N); e0 = ix(2 * i, 2 * r, 2); v[e0] = 1.0
        for side in (-1, 0):                                   # the two faces beside the edge
            fc = ix(2 * i + 1 + 2 * side, 2 * r, 2); k = s.cellrows[cell(i + side, r)][0]    # mean row of the cell above the face
            v[fc] = -s.B[k, e0] / s.B[k, fc]
        for side in (-1, 0):
            for rr in (r - 1, r):
                own = [ix(2 * i + 1 + 2 * side, g, c) for g in ([2 * rr + 1] + ([0] if rr == 0 else []) + ([2 * s.R] if rr == s.R - 1 else [])) for c in range(3)]
                rows = s.cellrows[cell(i + side, rr)][1:]
                R = s.B[np.ix_(rows, own)]; Ko = s.K[np.ix_(own, own)]; KiR = np.linalg.solve(Ko, R.T)
                v[own] -= KiR @ np.linalg.solve(R @ KiR, s.B[rows] @ v)
        V[:, i] = v
    C = np.nonzero(np.abs(V).sum(axis=1))[0]; L = np.linalg.cholesky(V[C].T @ s.K[np.ix_(C, C)] @ V[C])
    return C, sla.solve_triangular(L, V[C].T, lower=True).T, (np.abs(s.B @ V).max(), 0.0)
def run(n, lens, tag):
    res = {}
    for e in (1e-3, 1e-5):
        s = Slab(n, [e if l is None else l for l in lens]); st = s.stars()
        cx = [chain(s, 0, j, r) for j in range(n) for r in range(1, s.R)]; cy = [chain(s, 1, j, r) for j in range(n) for r in range(1, s.R)]
        rows = max(c[2][0] for c in cx + cy)
        for name, pat in (('stars', st), ('stars + chains', st + cx + cy), ('stars + chains along x', st + cx)): res[(name, e)] = s.spectrum(pat)
    for name in ('stars', 'stars + chains', 'stars + chains along x'):
        a, b = res[(name, 1e-3)], res[(name, 1e-5)]; z = (abs(a) < 1e-9) & (abs(b) < 1e-9); q = a[~z] / b[~z]; f = (q > 50) & (q < 200)
        print('%s n %d %-24s zeros %d, falling with e %d, least other %.3f, next %s (rows of the chain functions %.0e)' % (tag, n, name, z.sum(), f.sum(), b[~z][~f].min(), np.array2string(np.sort(b[~z][~f])[1:4], precision=3), rows), flush=True)
run(4, [None, 1.0, 0.63], 'one layer'); run(6, [None, 1.0, 0.63], 'one layer'); run(4, [None, 1.0, None], 'two layers'); run(4, [None, 1.0, 1.0, 0.63], 'one layer, 4 rows')
