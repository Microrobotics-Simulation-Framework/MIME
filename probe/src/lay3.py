"""3-D leaf-level model: slab periodic in x and y (n x n cells), rows of cells in z between two flat walls; the first
row may be thin.  Velocity = w(z) * Q2(x) Q2(y) P2(z), P2 in Bernstein form on each row's own fluid interval.
Strain energy; four rows a cell (1, x, y, z moments of the divergence).  Patch sweeps in the rows; no coarse part."""
import numpy as np, scipy.linalg as sla, scipy.sparse as sp, sys
from lay import gauss, lag, ber

class Slab:
    def __init__(s, n, lens):
        s.n, s.lens, s.R = n, list(lens), len(lens); s.m = 2 * n; s.nz = 2 * s.R + 1; s.N = s.m * s.m * s.nz * 3
        s.d0 = [sum(lens[:r]) for r in range(s.R)]; s.d1 = [sum(lens[r + 1:]) for r in range(s.R)]
        s.assemble()
    def idx(s, ix, iy, gz, c): return (((ix % s.m) * s.m + (iy % s.m)) * s.nz + gz) * 3 + c
    def elem(s, r):
        l = s.lens[r]; xq, wxq = gauss(4); tq, wtq = gauss(12)
        X = np.array([lag(x)[0] for x in xq]); Xd = np.array([lag(x)[1] for x in xq])
        D = []; Bm = np.zeros((4, 81))
        for t, wt in zip(tq, wtq):
            s0 = s.d0[r] + l * t; s1 = s.d1[r] + l * (1 - t); den = s0 * s1 + s0 + s1
            w = s0 * s1 / den; wz = (s1 / den) ** 2 - (s0 / den) ** 2
            Z, Zt = ber(t); f = w * Z; fz = wz * Z + w * Zt / l
            for a, wa in enumerate(wxq):
                for b, wb in enumerate(wxq):
                    wq = wa * wb * wt * l
                    g = [np.einsum('i,j,k->ijk', Xd[a], X[b], f).ravel(), np.einsum('i,j,k->ijk', X[a], Xd[b], f).ravel(), np.einsum('i,j,k->ijk', X[a], X[b], fz).ravel()]
                    for i in range(3):
                        row = np.zeros(81); row[i::3] = np.sqrt(2) * g[i]; D.append(np.sqrt(wq) * row)
                    for i, j in ((0, 1), (0, 2), (1, 2)):
                        row = np.zeros(81); row[i::3] = g[j]; row[j::3] = g[i]; D.append(np.sqrt(wq) * row)
                    dv = np.zeros(81)
                    for i in range(3): dv[i::3] = g[i]
                    for k, q in enumerate((1.0, xq[a] - 0.5, xq[b] - 0.5, t - 0.5)): Bm[k] += wq * q * dv
        D = np.array(D); return D.T @ D, Bm
    def dofs(s, r, i, j):
        return np.array([s.idx(2 * i + a, 2 * j + b, 2 * r + c, d) for a in range(3) for b in range(3) for c in range(3) for d in range(3)])
    def assemble(s):
        K = np.zeros((s.N, s.N)); B = np.zeros((4 * s.n * s.n * s.R, s.N)); s.cellrows = {}; k = 0
        for r in range(s.R):
            Ke, Be = s.elem(r)
            for i in range(s.n):
                for j in range(s.n):
                    d = s.dofs(r, i, j); K[np.ix_(d, d)] += Ke; B[k:k + 4, d] += Be; s.cellrows[(r, i, j)] = list(range(k, k + 4)); k += 4
        s.S = 1 / np.sqrt(np.diag(K)); K = K * s.S[:, None] * s.S[None, :]; B = B * s.S[None, :]
        B = B / np.linalg.norm(B, axis=1)[:, None]; s.K, s.B = K, B; s.Ks = sp.csr_matrix(K)
        U, sv, Vt = np.linalg.svd(B); s.sv = sv; s.Z = Vt[B.shape[0] - 1:].T
    def zin(s, rows):
        g = set()
        for r in rows:
            g.add(2 * r + 1)
            if r - 1 in rows: g.add(2 * r)
        if rows[0] == 0: g.add(0)
        if rows[-1] == s.R - 1: g.add(2 * s.R)
        return sorted(g)
    def patch(s, xn, yn, rows, cells):
        C = np.array([s.idx(ix, iy, gz, c) for ix in xn for iy in yn for gz in s.zin(rows) for c in range(3)])
        Rw = np.array([k for (i, j) in cells for r in rows for k in s.cellrows[(r, i % s.n, j % s.n)]])
        Bl = s.B[np.ix_(Rw, C)]; U, sv, Vt = np.linalg.svd(Bl); rk = len(Rw) - 1
        Y = Vt[rk:].T; L = np.linalg.cholesky(Y.T @ s.K[np.ix_(C, C)] @ Y); Y = sla.solve_triangular(L, Y.T, lower=True).T
        return C, Y, (sv[rk - 1], sv[rk] if len(sv) > rk else 0.0)
    def stars(s):
        out = []
        for r in range(1, s.R):
            for i in range(s.n):
                for j in range(s.n):
                    out.append(s.patch([2 * i - 1, 2 * i, 2 * i + 1], [2 * j - 1, 2 * j, 2 * j + 1], [r - 1, r], [(i - 1, j - 1), (i - 1, j), (i, j - 1), (i, j)]))
        return out
    def tubes(s, axes=(0, 1), high=True, flat=True):
        """rows of cells all along an axis: two cells high and one wide (high), or one high and two wide (flat)"""
        out = []; al = list(range(s.m)); n = s.n
        for ax in axes:
            for j in range(n):
                if high:
                    for r in range(1, s.R):
                        cells = [(i, j) if ax == 0 else (j, i) for i in range(n)]
                        out.append(s.patch(al, [2 * j + 1], [r - 1, r], cells) if ax == 0 else s.patch([2 * j + 1], al, [r - 1, r], cells))
                if flat:
                    for r in range(s.R):
                        cells = [(i, j + b) if ax == 0 else (j + b, i) for i in range(n) for b in (-1, 0)]
                        tr = [2 * j - 1, 2 * j, 2 * j + 1]
                        out.append(s.patch(al, tr, [r], cells) if ax == 0 else s.patch(tr, al, [r], cells))
        return out
    def spectrum(s, pat):
        def cyc(b):
            x = np.zeros_like(b)
            for C, Y, _ in pat: x[C] += Y @ (Y.T @ (b[C] - s.Ks[C] @ x))
            for C, Y, _ in reversed(pat): x[C] += Y @ (Y.T @ (b[C] - s.Ks[C] @ x))
            return x
        Z = s.Z; L = np.linalg.cholesky(Z.T @ s.K @ Z); V = sla.solve_triangular(L, Z.T, lower=True).T
        KV = s.K @ V; Mx = KV.T @ cyc(KV); return np.linalg.eigvalsh((Mx + Mx.T) / 2)

if __name__ == '__main__':
    n = int(sys.argv[1]); mode = sys.argv[2]; es = [float(a) for a in sys.argv[3:]]
    np.set_printoptions(linewidth=250, precision=2)
    res = {}
    for e in es:
        s = Slab(n, [e, 1.0, 0.63]); st = s.stars()
        sets = {'stars': st}
        if mode in ('all', 'tubes'): sets['stars+tubes'] = st + s.tubes()
        if mode == 'all':
            sets['stars+tubes x only'] = st + s.tubes(axes=(0,))
            sets['stars+high tubes'] = st + s.tubes(flat=False)
            sets['stars+flat tubes'] = st + s.tubes(high=False)
        for name, pat in sets.items():
            ev = s.spectrum(pat); res[(name, e)] = ev
            print('n %d e %.0e %s: unknowns %d kernel %d patches %d | lowest 28: %s | gaps of the local rank cuts: least kept %.1e' % (n, e, name, s.N, s.Z.shape[1], len(pat), np.array2string(ev[:28]), min(p[2][0] for p in pat)), flush=True)
    if len(es) == 2:
        for name in sets:
            a, b = res[(name, es[0])], res[(name, es[1])]; zero = (np.abs(a) < 1e-9) & (np.abs(b) < 1e-9)
            ratio = a[~zero] / b[~zero]; target = es[0] / es[1]
            print('COUNT n %d %s: exact zeros %d; values falling with e (ratio within 2 of %.0f): %d; least other value %.3f, %.3f'
                  % (n, name, zero.sum(), target, ((ratio > target / 2) & (ratio < target * 2)).sum(), a[~zero][(ratio < target / 2)].min(), b[~zero][(ratio < target / 2)].min()))
