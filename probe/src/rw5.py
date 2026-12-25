"""Plate ends and closing holes: the two sides of a plate are two bits of a cell from the moment the plate enters it.
  Y:gam  V, and the two sides in one cell are tied by gam h^2 (h / t)^2 (o / (o + h))^3 :
         t = length of plate from the side where it came in to its end (0: the two constants are one),
         o = opening between the plate's end and the next wall (0: closed, nothing passes).
Other forms as in rw2.py (with the unchanged bits).
rw5.py tip|pinch N a-b forms s out : step ;  rw5.py plate|hole N a-b forms es out : values
"""
import sys, json, inspect
import numpy as np
import scipy.linalg as sl
import rw
import rw2
import rw3
import rw4
from mf import GX, GW, lag, weight

src = inspect.getsource(rw.build)
src = src.replace('def build(N, solids, load):', 'def build2(N, solids, load, mid, split):')
src = src.replace('    R, Rc = [], []\n', '    cuty.add(mid)\n    R, Rc = [], []\n', 1)
src = src.replace('                    if nb in rects:\n', '                    if nb in rects and not ((i, j) in split and nb[0] == q and bys[p + 1] == mid):\n', 1)
assert src.count('split') == 2 and src.count('mid') >= 3
exec(src)


def geometry(kind, N, e, par):
    h = 1.0 / N
    if kind == 'tip':
        return rw.geometry('tip', N, e, par)
    if kind == 'hcross':      # plate with a hole of 1e-3 to 1 cell; the left part's end passes a lattice line, the right part stays
        r = np.random.default_rng(int(par))
        i0, j0 = int(r.integers(2, N - 2)), int(r.integers(2, N - 2))
        t, oy, o = r.uniform(0.1, 0.5), r.uniform(0.1, 0.4), 10 ** r.uniform(-3, 0)
        y = ((j0 + oy) * h, (j0 + oy + t) * h)
        return [(-1.0, (i0 + e) * h) + y, ((i0 + o) * h, 2.0) + y]
    if kind == 'pinch':
        return rw4.geometry('pinch', N, e, par)
    if kind == 'hole':
        return rw4.hole(N, e, par)
    if kind == 'plate':       # the same plate at every N
        r = np.random.default_rng(int(par))
        a, y = r.uniform(0.3, 0.7), (int(r.integers(10, 22)) + r.uniform(0.05, 0.3)) / 32     # inside one row at N = 8, 16, 32
        return [(-1.0, a, y, y + 0.02)]
    raise ValueError(kind)


def solve(kind, N, e, par, forms):
    solids = geometry(kind, N, e, par)
    h = 1.0 / N
    a = solids[0][1]
    b = solids[1][0] if len(solids) > 1 else 1e9
    mid = 0.5 * (solids[0][2] + solids[0][3])
    j = int(mid / h)
    split = {}
    for i in range(N):
        t = max(a - i * h, 0.0) + max((i + 1) * h - b, 0.0)
        if t > 0:
            split[(i, j)] = t
    out = []
    for fm in forms:
        form, gam = fm.split(':') if ':' in fm else (fm, '0')
        gam = float(gam)
        load = rw.loadf('pose')
        A = build2(N, solids, load, mid, split) if form == 'Y' else rw.build(N, solids, load)
        d = np.sqrt((A['Rg'] ** 2).sum(0))
        T = np.linalg.qr(A['Rg'] / d, mode='r')
        f = np.concatenate([sl.solve_triangular(T, A[k] / d, trans='T') for k in ('fx', 'fy')])
        D = rw2.rows(A, 'V' if form == 'Y' else form)
        X = sl.solve_triangular(T, (D['Bx'] / d).T, trans='T').T
        Y = sl.solve_triangular(T, (D['By'] / d).T, trans='T').T
        G = [t[2] for t in rw2.ties(A, D, 'V' if form == 'Y' else form, gam)]
        S = []
        if form == 'Y':
            by = {}
            for k, bt in enumerate(A['bits']):
                by.setdefault(bt['cell'], []).append(k)
            o = b - a
            for c, t in split.items():
                ks = by[c]
                assert len(ks) == 2, (c, ks)
                k = gam * h * h * (h / t) ** 2 * ((o / (o + h)) ** 3 if o < 1e8 else 1.0)
                g = np.zeros((X.shape[0], 1))
                g[ks[0], 0], g[ks[1], 0] = np.sqrt(k), -np.sqrt(k)
                S.append(g)
        n0 = sum(g.shape[1] for g in G)
        G = np.hstack(G + S) if G or S else np.zeros((X.shape[0], 0))
        L = np.hstack([X, Y, G]).T
        # a huge tie is a stiff row, never a loss: rows in decreasing size before the factorisation
        o_ = np.argsort(-np.abs(L).max(1))
        sc = np.sqrt((L * L).sum(0))
        sc[sc == 0] = 1.0
        ff = np.concatenate([f, np.zeros(G.shape[1])])
        Q, R, pv = sl.qr((L / sc)[o_], mode='economic', pivoting=True)
        dg = np.abs(np.diag(R))
        rk = int((dg > 1e-14 * dg[0]).sum())
        z = np.zeros(L.shape[1])
        z[pv[:rk]] = sl.solve_triangular(R[:rk, :rk], Q[:, :rk].T @ ff[o_])
        r = ff - L @ (z / sc)
        inner = float(np.abs(r[len(f) + n0:] * np.abs(G[:, n0:]).max(0)).sum()) if S else 0.0
        out.append(dict(kind='hole' if kind == 'hole' else kind, N=N, e=e, par=par, form=fm, E=float(f @ r[:len(f)]), through=inner,
                        bits=len(A['bits'])))
    return out


if __name__ == '__main__':
    mode, N = sys.argv[1], int(sys.argv[2])
    a, b = [int(v) for v in sys.argv[3].split('-')]
    forms, fo = sys.argv[4].split(','), open(sys.argv[6], 'a')
    es = [float(t) for t in sys.argv[5].split(',')]
    for sd in range(a, b):
        if mode in ('hole', 'plate'):
            for v in es:
                for o in solve(mode, N, v, sd, forms):
                    print(json.dumps(o), file=fo, flush=True)
        else:
            s = es[0]
            res = [solve(mode, N, e, sd, forms) for e in ((0.0, s, 3 * s) if mode == 'pinch' else (-3 * s, -s, s, 3 * s))]
            for k, fm in enumerate(forms):
                E = [r[k]['E'] for r in res]
                J = (E[1] - E[0]) - 0.5 * (E[2] - E[1]) if mode == 'pinch' else (E[2] - E[1]) - 0.5 * ((E[3] - E[2]) + (E[1] - E[0]))
                print(json.dumps(dict(kind=mode, N=N, seed=sd, form=fm, s=s, E=E, step=abs(J) / abs(E[1]))), file=fo, flush=True)
