import sys, numpy as np, scipy.linalg as sla
from lay3 import Slab
from lay import Strip
np.set_printoptions(linewidth=220, precision=3)
what = sys.argv[1] if len(sys.argv) > 1 and __name__ == "__main__" else ""
def custom(s, C, cells, rows):
    C = np.array(sorted(set(C))); Rw = np.array([k for (i, j) in cells for r in rows for k in s.cellrows[(r, i % s.n, j % s.n)]])
    U, sv, Vt = np.linalg.svd(s.B[np.ix_(Rw, C)]); rk = len(Rw) - 1
    Y = Vt[rk:].T; L = np.linalg.cholesky(Y.T @ s.K[np.ix_(C, C)] @ Y); return C, sla.solve_triangular(L, Y.T, lower=True).T, (sv[rk - 1], 0.0)
def tube(s, ax, j, r, i0=0, L=None, reduced=False):
    n = s.n; L = L or n; full = (L == n)
    along = list(range(s.m)) if full else list(range(2 * i0 + 1, 2 * (i0 + L)))
    C = []
    for a in along:
        for gz in s.zin([r - 1, r]):
            if reduced and gz != 2 * r and a % 2 == 0: continue        # keep the shared face row and the one-cell functions
            for c in range(3): C.append(s.idx(a, 2 * j + 1, gz, c) if ax == 0 else s.idx(2 * j + 1, a, gz, c))
    cells = [((i0 + i) % n, j) if ax == 0 else (j, (i0 + i) % n) for i in range(L)]
    return custom(s, C, cells, [r - 1, r])
def count(n, sets_of):
    res = {}
    for e in (1e-3, 1e-5):
        s = Slab(n, [e, 1.0, 0.63]); st = s.stars()
        for name, pat in sets_of(s, st).items(): res[(name, e)] = s.spectrum(pat)
    for name in sorted({k[0] for k in res}):
        a, b = res[(name, 1e-3)], res[(name, 1e-5)]; z = (abs(a) < 1e-9) & (abs(b) < 1e-9); r = a[~z] / b[~z]; f = (r > 50) & (r < 200)
        print('n %d %-34s zeros %d, falling with e: %d (size / e: %s), least other %.3f' % (n, name, z.sum(), f.sum(), np.array2string(b[~z][f][[0, -1]] / 1e-5, precision=3) if f.sum() else '-', b[~z][~f].min()), flush=True)
if what == 'reduced':
    count(6, lambda s, st: {'stars + full high tubes': st + [tube(s, ax, j, r) for ax in (0, 1) for j in range(s.n) for r in range(1, s.R)],
                            'stars + reduced high tubes': st + [tube(s, ax, j, r, reduced=True) for ax in (0, 1) for j in range(s.n) for r in range(1, s.R)]})
if what == 'segments':
    count(6, lambda s, st: {'stars + segments of %d' % L: st + [tube(s, ax, j, r, i0, L) for ax in (0, 1) for j in range(s.n) for r in range(1, s.R) for i0 in range(s.n)] for L in (2, 3)})
if what == 'planted':
    def sets(s, st):
        tb = [tube(s, ax, j, r) for ax in (0, 1) for j in range(s.n) for r in range(1, s.R)]
        return {'all': st + tb, 'one tube left out': st + tb[1:], 'one star left out': st[1:] + tb}
    count(4, sets)
if what == 'n64':
    for e in (0.5, 1e-3, 1e-6, 1e-9, 1e-12):
        s = Strip(64, [e, 1, 1, 1, 0.63]); Z = s.kernel(); out = []
        for lp in (False, True):
            s.patches()
            if lp: s.linepatches()
            s.coarse([[0], [1, 2], [3, 4]]); rng = np.random.default_rng(1); xs = Z @ rng.standard_normal(Z.shape[1]); xc, k = s.pcg(s.K @ xs)
            out.append('CG %d err %.0e' % (k, np.sqrt((xc - xs) @ s.K @ (xc - xs) / (xs @ s.K @ xs))))
        print('2-D n 64 e %.0e unchanged: %s | with row patches: %s' % (e, out[0], out[1]), flush=True)
