"""Third set: a plate with a small hole between its two ends (leak of the ties inside a cell), and a mass term.
Forms: those of rw2.py, and
  O:gam  X with its inner ties multiplied by (o / (o + h))^3, o = opening left between the plate's end and the next wall
  S:gam  V with K = gam l m / (1 + M l^2)  (M = mass over step and viscosity)
Arguments: hole N a-b forms es out ;  mass N a-b forms Ms out  (block pose functional) ;  mbirth N a-b forms Ms out (step at a birth)
"""
import sys, json
import numpy as np
import scipy.linalg as sl
import rw
import rw2
from mf import weight, lag


def hole(N, e, par):
    """Plate 0.3 cell thick from the left, a hole of e cells, the plate goes on to the right."""
    h = 1.0 / N
    r = np.random.default_rng(int(par))
    j0 = int(r.integers(2, N - 2))
    oy, ox = r.uniform(0.1, 0.5), r.uniform(0.15, 0.5)
    a = (N // 2 + ox) * h
    y = ((j0 + oy) * h, (j0 + oy + 0.3) * h)
    return [(-1.0, a) + y, (a + e * h, 2.0) + y] if e > 0 else [(-1.0, 2.0) + y]


def solve_hole(N, e, par, forms):
    solids = hole(N, e, par)
    A = rw.build(N, solids, rw.loadf('pose'))
    h = A['h']
    d = np.sqrt((A['Rg'] ** 2).sum(0))
    T = np.linalg.qr(A['Rg'] / d, mode='r')
    f = np.concatenate([sl.solve_triangular(T, A[k] / d, trans='T') for k in ('fx', 'fy')])
    out = []
    for fm in forms:
        form, gam = fm.split(':') if ':' in fm else (fm, '0')
        gam = float(gam)
        D = rw2.rows(A, 'V' if form in 'XO' else form)
        X = sl.solve_triangular(T, (D['Bx'] / d).T, trans='T').T
        Y = sl.solve_triangular(T, (D['By'] / d).T, trans='T').T
        G = [t[2] for t in rw2.ties(A, D, 'V' if form in 'XO' else form, gam)]
        ninner = 0
        if form in 'XO' and e > 0:
            by = {}
            for k, b in enumerate(A['bits']):
                by.setdefault(b['cell'], []).append(k)
            for c, ks in by.items():
                if len(ks) == 2:
                    dist = solids[0][1] - (c[0] + 1) * h if (c[0] + 1) * h <= solids[0][1] else c[0] * h - solids[1][0]
                    k = gam * h ** 3 / dist * ((e / (e + 1)) ** 3 if form == 'O' else 1.0)
                    g = np.zeros((X.shape[0], 1))
                    g[ks[0], 0], g[ks[1], 0] = np.sqrt(k), -np.sqrt(k)
                    G.append(g)
                    ninner += 1
        G = np.hstack(G) if G else np.zeros((X.shape[0], 0))
        L = np.hstack([X, Y, G]).T
        sc = np.sqrt((L * L).sum(0))
        sc[sc == 0] = 1.0
        ff = np.concatenate([f, np.zeros(G.shape[1])])
        p = np.linalg.lstsq(L / sc, ff, rcond=1e-14)[0] / sc
        r = ff - L @ p
        y = r[len(f):]
        inner = float((G[:, -ninner:].max(0) * y[-ninner:]).sum()) if ninner else 0.0
        out.append(dict(kind='hole', N=N, e=e, par=par, form=fm, E=float(f @ r[:len(f)]), through=inner))
    return out


def massrows(A, M):
    """Root of the mass term, scaled: rows sqrt(M wt) w L on the wet rectangles."""
    N, h, nn = A['N'], A['h'], A['nn']
    pos = -np.ones(nn * nn, int)
    pos[A['act']] = np.arange(len(A['act']))
    R = []
    for b in A['bits']:
        i, j = b['cell']
        for (xa, xb, ya, yb, ox, oy, wt, px, py) in b['rects']:
            w = weight(xa, ox, ya, oy, A['solids'])[0]
            lx, ly = lag(((xa - i * h) + ox) / h)[0], lag(((ya - j * h) + oy) / h)[0]
            v = np.einsum('pb,pa->pba', ly, lx).reshape(-1, 9) * (w * np.sqrt(M * wt))[:, None]
            r = np.zeros((len(wt), len(A['act'])))
            ok = pos[b['idx']] >= 0
            r[:, pos[b['idx'][ok]]] = v[:, ok]
            R.append(r)
    return np.vstack(R)


def solve_mass(kind, N, e, par, M, forms):
    A = rw.build(N, rw.geometry(kind, N, e, par), rw.loadf(kind))
    A = dict(A, Rg=np.vstack([A['Rg'], massrows(A, M)]))
    d = np.sqrt((A['Rg'] ** 2).sum(0))
    T = np.linalg.qr(A['Rg'] / d, mode='r')
    f = np.concatenate([sl.solve_triangular(T, A[k] / d, trans='T') for k in ('fx', 'fy')])
    out = []
    for fm in forms:
        form, gam = fm.split(':') if ':' in fm else (fm, '0')
        D = rw2.rows(A, 'V' if form == 'S' else form)
        X = sl.solve_triangular(T, (D['Bx'] / d).T, trans='T').T
        Y = sl.solve_triangular(T, (D['By'] / d).T, trans='T').T
        G = []
        for t, fc in zip(rw2.ties(A, D, 'V' if form == 'S' else form, float(gam)), A['faces']):
            g = t[2]
            if form == 'S':
                m = mw = 0.0
                for (a, b, k1, k2) in fc['segs']:
                    q = a + rw.G8X * (b - a)
                    w = weight(fc['at'], 0 * q, 0.0, q, A['solids'])[0] if fc['axis'] == 0 else weight(0.0, q, fc['at'], 0 * q, A['solids'])[0]
                    wh = w / (w + A['h'])
                    m += (rw.G8W * (b - a)) @ wh
                    mw += (rw.G8W * (b - a)) @ wh ** 2
                g = g / np.sqrt(1.0 + M * (m * m / mw) ** 2)
            G.append(g)
        G = np.hstack(G) if G else np.zeros((X.shape[0], 0))
        L = np.hstack([X, Y, G]).T
        sc = np.sqrt((L * L).sum(0))
        sc[sc == 0] = 1.0
        ff = np.concatenate([f, np.zeros(G.shape[1])])
        r = ff - L @ (np.linalg.lstsq(L / sc, ff, rcond=1e-14)[0] / sc)
        out.append(float(f @ r[:len(f)]))
    return out


if __name__ == '__main__':
    mode, N = sys.argv[1], int(sys.argv[2])
    a, b = [int(v) for v in sys.argv[3].split('-')]
    forms = sys.argv[4].split(',')
    fo = open(sys.argv[6], 'a')
    for sd in range(a, b):
        for v in [float(t) for t in sys.argv[5].split(',')]:
            if mode == 'hole':
                for o in solve_hole(N, v, sd, forms):
                    print(json.dumps(o), file=fo, flush=True)
            elif mode == 'mass':
                for fm, E in zip(forms, solve_mass('pose', N, 0.0, sd, v, forms)):
                    print(json.dumps(dict(kind='mass', N=N, M=v, par=sd, form=fm, E=E)), file=fo, flush=True)
            else:
                s = 1e-6
                Es = [solve_mass('birth', N, e, sd, v, forms) for e in (-3 * s, -s, s, 3 * s)]
                for k, fm in enumerate(forms):
                    E = [q[k] for q in Es]
                    J = (E[2] - E[1]) - 0.5 * ((E[3] - E[2]) + (E[1] - E[0]))
                    print(json.dumps(dict(kind='mbirth', N=N, M=v, par=sd, form=fm, step=abs(J) / abs(E[1]))), file=fo, flush=True)
