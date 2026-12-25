"""Second set of cases for the volume rows of rw.py (imported unchanged): vertex patches, slots and squeezed films
against known values, plate ends, closed plates. Forms as in rw.py, and
  W:gam  one constant and one gradient a cell (nothing by bit), whole jump tied                       (control)
  X:gam  V, and two bits of ONE cell are tied by gam h^2 (h / d), d = way round the plate's end from the cell to it
"""
import sys, json
import numpy as np
import scipy.linalg as sl
import rw
from mf import weight


def geometry(kind, N, e, par):
    h = 1.0 / N
    if kind == 'film':       # block 4 cells of N = 8 wide, its lower side e cells above a floor in general position
        x0 = 0.25 + 0.3 * h
        yf = (N // 4) * h - 0.4 * h
        return [(-1.0, 2.0, -1.0, yf), (x0, x0 + 0.5, yf + e * h, 2.0)]
    if kind == 'slot2':      # slot of rw's 'chan' with its two mouths inside cells
        sol = rw.geometry('chan', N, e, 0.3)
        ya, yb = 0.25 + 0.37 * h, 0.75 + 0.37 * h
        rw.PLATE[0], rw.PLATE[1] = ya, yb
        return sol[:2] + [(s[0], s[1], ya, yb) for s in sol[2:]]
    if kind == 'seal':       # closed plate, 0.3 cell thick, inside a row of cells
        r = np.random.default_rng(int(par))
        j0 = int(r.integers(2, N - 2))
        oy = r.uniform(0.1, 0.5)
        return [(-1.0, 2.0, (j0 + oy) * h, (j0 + oy + 0.3) * h)]
    if kind == 'pinch':      # the same plate with a hole of e cells inside one cell; e <= 0: closed
        r = np.random.default_rng(int(par))
        j0, i0 = int(r.integers(2, N - 2)), int(r.integers(2, N - 2))
        oy, ox = r.uniform(0.1, 0.5), r.uniform(0.3, 0.7)
        if e <= 0:
            return [(-1.0, 2.0, (j0 + oy) * h, (j0 + oy + 0.3) * h)]
        return [(-1.0, (i0 + ox) * h, (j0 + oy) * h, (j0 + oy + 0.3) * h),
                ((i0 + ox + e) * h, 2.0, (j0 + oy) * h, (j0 + oy + 0.3) * h)]
    return rw.geometry(kind, N, e, par)


def setup(kind, N, e, par):
    solids = geometry(kind, N, e, par)
    A = rw.build(N, solids, rw.loadf('chan' if kind == 'slot2' else kind))
    d = np.sqrt((A['Rg'] ** 2).sum(0))
    T = np.linalg.qr(A['Rg'] / d, mode='r')
    return A, d, T


def rows(A, form):
    if form != 'W':
        return rw.rowdata(A, {'X': 'V'}.get(form, form))
    # one bit a cell: merge the bits of each cell, then as V
    m = {}
    for b in A['bits']:
        if b['cell'] in m:
            m[b['cell']]['rects'] = m[b['cell']]['rects'] + b['rects']
        else:
            m[b['cell']] = dict(b)
    bits = list(m.values())
    num = {b['cell']: k for k, b in enumerate(bits)}
    F = [dict(f, segs=[(s[0], s[1], num[f['c1']], num[f['c2']]) for s in f['segs']]) for f in A['faces']]
    A2 = dict(A, bits=bits, faces=F)
    D = rw.rowdata(A2, 'V')
    D['A2'] = A2
    return D


def ties(A, D, form, gam):
    """Factors G_f with C = sum G_f G_f^T, one for each face (list of (cell, cell, G_f))."""
    if form in ('P', 'M') or gam == 0:
        return []
    A2 = D.get('A2', A)
    base = {'W': 'V', 'X': 'V'}.get(form, form)
    out = []
    for f in A2['faces']:
        C = rw.compliance(dict(A2, faces=[f]), D, base, gam)
        k = np.where(np.diag(C) > 0)[0]
        if len(k) == 0:
            continue
        s = np.sqrt(np.diag(C)[k])
        w, v = np.linalg.eigh(C[np.ix_(k, k)] / np.outer(s, s))
        keep = w > 1e-13 * w[-1]
        G = np.zeros((C.shape[0], keep.sum()))
        G[k] = s[:, None] * v[:, keep] * np.sqrt(w[keep])
        out.append((f['c1'], f['c2'], G))
    if form == 'X':
        h = A['h']
        by = {}
        for k, b in enumerate(A['bits']):
            by.setdefault(b['cell'], []).append(k)
        tip = A['solids'][0][1]
        for c, ks in by.items():
            if len(ks) == 2 and tip < 1.5:
                dist = tip - (c[0] + 1) * h
                g = np.zeros((D['Mp'].shape[0], 1))
                g[ks[0], 0], g[ks[1], 0] = 1.0, -1.0
                out.append((c, c, g * np.sqrt(gam * h * h * h / dist)))
    return out


def regions(A):
    lab = list(range(len(A['bits'])))

    def find(k):
        while lab[k] != k:
            k = lab[k]
        return k
    for f in A['faces']:
        for s in f['segs']:
            lab[find(s[2])] = find(s[3])
    return np.array([find(k) for k in range(len(lab))])


def solve(kind, N, e, par, forms):
    A, d, T = setup(kind, N, e, par)
    out = []
    u0 = [sl.solve_triangular(T, sl.solve_triangular(T, A[f] / d, trans='T')) / d for f in ('fx', 'fy')]
    for fm in forms:
        form, gam = (fm.split(':') + ['0'])[:2]
        D = rows(A, form)
        X = sl.solve_triangular(T, (D['Bx'] / d).T, trans='T').T
        Y = sl.solve_triangular(T, (D['By'] / d).T, trans='T').T
        tl = ties(A, D, form, float(gam))
        n = X.shape[0]
        G = np.hstack([t[2] for t in tl]) if tl else np.zeros((n, 0))
        # least squares form: p minimises | [X Y G]^T p - (known) |: no squared conditioning
        L = np.hstack([X, Y, G]).T
        sc = np.sqrt((L * L).sum(0))
        sc[sc == 0] = 1.0
        if kind == 'film':          # unit downward speed of the block: volume source in the film, no force
            b = np.zeros(n)
            x1, x2, y1, y2 = A['solids'][1][0], A['solids'][1][1], A['solids'][0][3], A['solids'][1][2]
            for k, bt in enumerate(A['bits']):
                c = D['info'][k]['c']
                for (xa, xb, ya, yb, ox, oy, wt, px, py) in bt['rects']:
                    if x1 < 0.5 * (xa + xb) < x2 and y1 < 0.5 * (ya + yb) < y2:
                        s = wt / (y2 - y1)
                        b[k] += s.sum()
                        if D['ng']:
                            g = D['nb'] + 2 * D['info'][k]['g']
                            b[g] += s @ ((xa - c[0]) + ox) * N
                            b[g + 1] += s @ ((ya - c[1]) + oy) * N
            Q, R = np.linalg.qr(L / sc)
            z = np.linalg.lstsq(R.T, b / sc, rcond=1e-14)[0]
            E = float(z @ z)
            gap = y2 - y1
            out.append(dict(kind=kind, N=N, e=e, par=par, form=fm, E=E, lub=0.5 ** 3 / gap ** 3,
                            miss=float(np.abs(R.T @ z - b / sc).max() / np.abs(b / sc).max())))
            continue
        f = np.concatenate([T @ (d * u0[0]), T @ (d * u0[1]), np.zeros(G.shape[1])])
        p = np.linalg.lstsq(L / sc, f, rcond=1e-14)[0] / sc
        r = f - L @ p
        na = X.shape[1]
        ux = sl.solve_triangular(T, r[:na]) / d
        uy = sl.solve_triangular(T, r[na:2 * na]) / d
        o = dict(kind=kind, N=N, e=e, par=par, form=fm, E=float(A['fx'] @ ux + A['fy'] @ uy), tie=float((r[2 * na:] ** 2).sum()))
        if kind in ('chan', 'slot2'):
            o['flux'] = rw.slotflux(A, N, e, par, uy)
            W = e * A['h']
            o['lub'] = 0.5 / (12 * 0.5 / W ** 3 + 32 / (np.pi * W ** 2))
        # volume by bit and by connected region, from the velocity alone
        Dm = rw.rowdata(A, 'M')
        q = Dm['Bx'] @ ux + Dm['By'] @ uy
        reg = regions(A)
        top = np.abs(u0[0]).max() * A['h']
        o['cellvol'] = float(np.abs(q).max() / top)
        o['regvol'] = float(max(abs(q[reg == t].sum()) for t in set(reg)) / top)
        o['nreg'] = len(set(reg))
        out.append(o)
    return out


def star(kind, N, e, par, forms):
    """Sum of the projections on the vertex patches of the form's own space {(u, y): B u = G y}: least values."""
    A, d, T = setup(kind, N, e, par)
    na = len(A['act'])
    nn = A['nn']
    Ti = sl.solve_triangular(T, np.eye(na))
    ox, oy = A['act'] % nn, A['act'] // nn
    out = []
    for fm in forms:
        form, gam = (fm.split(':') + ['0'])[:2]
        D = rows(A, form)
        tl = ties(A, D, form, float(gam))
        Bx, By = D['Bx'] / d, D['By'] / d
        n = Bx.shape[0]
        G = np.hstack([t[2] for t in tl]) if tl else np.zeros((n, 0))
        fc = [t[:2] for t in tl for _ in range(t[2].shape[1])]
        ny = G.shape[1]
        full = np.hstack([Bx @ Ti, By @ Ti, -G])        # in energy coordinates
        full /= np.sqrt((full ** 2).sum(1))[:, None]

        cut = []

        def kernel(M):
            if min(M.shape) == 0:
                return np.eye(M.shape[1]), 1.0
            nr = np.sqrt((M * M).sum(1))
            ok = nr > 1e-13 * nr.max()
            q, r, piv = sl.qr((M[ok] / nr[ok, None]).T, pivoting=True)
            dg = np.abs(np.diag(r))
            rk = int((dg > 1e-3 * dg[0]).sum())
            cut.append(float(dg[rk] / dg[0]) if rk < len(dg) else 0.0)
            return q[:, rk:], float(dg[rk - 1] / dg[0])
        Z, gapz = kernel(full)
        S = np.zeros((Z.shape[1], Z.shape[1]))
        least = 1.0
        cells = sorted({b['cell'] for b in A['bits']})
        for j in range(N + 1):
            for i in range(N + 1):
                cs = {(i - 1, j - 1), (i, j - 1), (i - 1, j), (i, j)}
                sel = np.where((abs(ox - 2 * i) <= 1) & (abs(oy - 2 * j) <= 1))[0]
                sy = [k for k in range(ny) if fc[k][0] in cs and fc[k][1] in cs]
                if len(sel) == 0:
                    continue
                q, r = np.linalg.qr(T[:, sel])          # energy basis of the patch's functions
                m = len(sel)
                Q = np.zeros((2 * na + ny, 2 * m + len(sy)))
                Q[:na, :m] = q
                Q[na:2 * na, m:2 * m] = q
                for t, k in enumerate(sy):
                    Q[2 * na + k, 2 * m + t] = 1.0
                un = [k for k, inf in enumerate(D['info']) if D.get('A2', A)['bits'][k]['cell'] in cs]
                if D['ng']:
                    gs = sorted({D['info'][k]['g'] for k in un})
                    un = un + [D['nb'] + 2 * g + t for g in gs for t in (0, 1)]
                ri = np.linalg.inv(r)
                M = np.hstack([Bx[np.ix_(un, sel)] @ ri, By[np.ix_(un, sel)] @ ri, -G[np.ix_(un, sy)]])
                K, g1 = kernel(M)
                least = min(least, g1)
                H = Z.T @ (Q @ K)
                S += H @ H.T
        w = np.linalg.eigvalsh(S)
        out.append(dict(kind=kind + '*', N=N, e=e, par=par, form=fm, low=[float(v) for v in w[:24]], gapz=gapz, gapp=least, cut=max(cut),
                        dim=int(Z.shape[1])))
    return out


if __name__ == '__main__':
    # rw2.py num|star kind N a-b forms es out ; rw2.py step kind N a-b forms s out
    mode, kind, N = sys.argv[1], sys.argv[2], int(sys.argv[3])
    a, b = [int(v) for v in sys.argv[4].split('-')]
    forms = sys.argv[5].split(',')
    fo = open(sys.argv[7], 'a')
    es = [float(v) for v in sys.argv[6].split(',')]
    for sd in range(a, b):
        if mode == 'step':
            s = es[0]
            pts = (0.0, s, 3 * s) if kind == 'pinch' else (-3 * s, -s, s, 3 * s)
            res = [solve(kind, N, e, sd, forms) for e in pts]
            for k, fm in enumerate(forms):
                E = [r[k]['E'] for r in res]
                J = (E[1] - E[0]) - 0.5 * (E[2] - E[1]) if kind == 'pinch' else (E[2] - E[1]) - 0.5 * ((E[3] - E[2]) + (E[1] - E[0]))
                print(json.dumps(dict(kind=kind, N=N, seed=sd, form=fm, s=s, E=E, step=abs(J) / abs(E[1]))), file=fo, flush=True)
        else:
            for e in es:
                for o in (star if mode == 'star' else solve)(kind, N, e, sd, forms):
                    print(json.dumps(o), file=fo, flush=True)
