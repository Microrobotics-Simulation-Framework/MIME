"""Inf-sup numbers of the volume rows with first moments (1, x, y in each cell's wet box), layer of slivers.

Numbers (low): square roots of the eigenvalues of Mp^-1/2 (B K^-1 B' + C) Mp^-1/2. K: energy with the velocity term of tie.py
(form:gam). C: optional term on the rows' side, gp * hm(m1, m2) * |grad p1 - grad p2|^2 on every face between wet cells,
m = second moment of the wet part about its centre; the mean rows are not touched (volume stays exact a cell).
lowj: the same for the matrix scaled to unit diagonal (no pressure mass).
rows.py kind N form:gam gps es out
"""
import sys, json
import numpy as np
import scipy.linalg as sl
import tie
from mf import GX, GW, lag, weight


def rows_mom(N, solids, A):
    h = 1.0 / N
    nn = 2 * N + 1
    cutx = {c for s in solids for c in s[:2]}
    cuty = {c for s in solids for c in s[2:]}
    B = []
    Mp = []
    info = []
    for (i, j) in A['wet']:
        xc, yc = i * h, j * h
        bxs = sorted({xc, xc + h} | {c for c in cutx if xc < c < xc + h})
        bys = sorted({yc, yc + h} | {c for c in cuty if yc < c < yc + h})
        idx = np.array([(2 * i + a1) + nn * (2 * j + a2) for a2 in range(3) for a1 in range(3)])
        P = []
        for q in range(len(bxs) - 1):
            for p in range(len(bys) - 1):
                xa, xb, ya, yb = bxs[q], bxs[q + 1], bys[p], bys[p + 1]
                xm, ym = 0.5 * (xa + xb), 0.5 * (ya + yb)
                if any(s[0] < xm < s[1] and s[2] < ym < s[3] for s in solids):
                    continue
                ox = np.repeat(GX * (xb - xa), 4)
                oy = np.tile(GX * (yb - ya), 4)
                wt = np.repeat(GW, 4) * np.tile(GW, 4) * (xb - xa) * (yb - ya)
                w, wx, wy = weight(xa, ox, ya, oy, solids)
                lx, dlx = lag(((xa - xc) + ox) / h)
                ly, dly = lag(((ya - yc) + oy) / h)
                L = np.einsum('pb,pa->pba', ly, lx).reshape(-1, 9)
                Lx = np.einsum('pb,pa->pba', ly, dlx).reshape(-1, 9) / h
                Ly = np.einsum('pb,pa->pba', dly, lx).reshape(-1, 9) / h
                P.append((xa, xb, ya, yb, ox, oy, wt, wx[:, None] * L + w[:, None] * Lx, wy[:, None] * L + w[:, None] * Ly))
        x0, x1 = min(p[0] for p in P), max(p[1] for p in P)
        y0, y1 = min(p[2] for p in P), max(p[3] for p in P)
        cx, cy, hx, hy = 0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (x1 - x0), 0.5 * (y1 - y0)
        bx = np.zeros((3, 9))
        by = np.zeros((3, 9))
        M = np.zeros((3, 3))
        m2 = 0.0
        for (xa, xb, ya, yb, ox, oy, wt, px, py) in P:
            xi = ((xa - cx) + ox) / hx
            et = ((ya - cy) + oy) / hy
            ph = np.stack([np.ones_like(xi), xi, et])
            bx += (ph * wt) @ px
            by += (ph * wt) @ py
            M += (ph * wt) @ ph.T
            m2 += float(wt @ ((xi * hx) ** 2 + (et * hy) ** 2))
        B.append((idx, bx, by))
        Mp.append(M)
        info.append((hx, hy, m2))
    return B, Mp, info


def numbers(kind, N, e, form, gam, gps):
    solids = tie.geometry(kind, N, e)
    A = tie.assemble(N, solids, form, gam, tie.loadf(kind))
    Rg, act = A['Rg'], A['act']
    na = len(act)
    pos = -np.ones(A['nn'] ** 2, int)
    pos[act] = np.arange(na)
    B, Mp, info = rows_mom(N, solids, A)
    nc = len(B)
    Bx = np.zeros((3 * nc, na))
    By = np.zeros((3 * nc, na))
    Li = np.zeros((3 * nc, 3 * nc))
    for c, (idx, bx, by) in enumerate(B):
        ok = pos[idx] >= 0
        Bx[3 * c:3 * c + 3, pos[idx[ok]]] = bx[:, ok]
        By[3 * c:3 * c + 3, pos[idx[ok]]] = by[:, ok]
        Li[3 * c:3 * c + 3, 3 * c:3 * c + 3] = np.linalg.inv(np.linalg.cholesky(Mp[c]))
    d = np.sqrt((Rg * Rg).sum(0))
    T = np.linalg.qr(Rg / d, mode='r')
    X = sl.solve_triangular(T, (Bx / d).T, trans='T').T
    Y = sl.solve_triangular(T, (By / d).T, trans='T').T
    S = X @ X.T + Y @ Y.T
    # the term on the rows' side
    C1 = np.zeros((3 * nc, 3 * nc))
    cells = list(A['wet'])
    num = {c: k for k, c in enumerate(cells)}
    for (i, j) in cells:
        for (di, dj) in ((1, 0), (0, 1)):
            o = (i + di, j + dj)
            if o not in num:
                continue
            a, b = num[(i, j)], num[o]
            m1, m2 = info[a][2], info[b][2]
            k = 2.0 * m1 * m2 / (m1 + m2)
            for comp, hh in ((1, 0), (2, 1)):
                v = np.zeros(3 * nc)
                v[3 * a + comp] = 1.0 / info[a][hh]
                v[3 * b + comp] = -1.0 / info[b][hh]
                C1 += k * np.outer(v, v)
    f = np.concatenate([A['fx'], A['fy']])
    u0x = sl.solve_triangular(T, sl.solve_triangular(T, A['fx'] / d, trans='T')) / d
    u0y = sl.solve_triangular(T, sl.solve_triangular(T, A['fy'] / d, trans='T')) / d
    rhs = Bx @ u0x + By @ u0y
    out = dict(kind=kind, N=N, e=e, form=form, gam=gam, cells=nc, rows=3 * nc, gp={})
    for gp in gps:
        St = Li @ (S + gp * C1) @ Li.T
        lam = np.linalg.eigvalsh(0.5 * (St + St.T))
        sg = np.sqrt(np.maximum(lam, 0.0))
        G = S + gp * C1
        dg = 1.0 / np.sqrt(np.diag(G))
        sj = np.sqrt(np.maximum(np.linalg.eigvalsh(0.5 * (G + G.T) * dg[:, None] * dg[None, :]), 0.0))
        p = np.linalg.solve(S + gp * C1, rhs)
        ux = u0x - sl.solve_triangular(T, X.T @ p) / d
        uy = u0y - sl.solve_triangular(T, Y.T @ p) / d
        res = Bx @ ux + By @ uy
        scale = np.abs(Bx).sum(1) * np.abs(ux).max() + np.abs(By).sum(1) * np.abs(uy).max()
        out['gp'][str(gp)] = dict(low=[float(v) for v in sg[:24]], median=float(np.median(sg)), top=float(sg[-1]),
                                  lowj=[float(v) for v in sj[:24]], medj=float(np.median(sj)), topj=float(sj[-1]),
                                  E=float(A['fx'] @ ux + A['fy'] @ uy),
                                  mean_rows=float(np.abs(res[0::3] / scale[0::3]).max()),
                                  moment_rows=float(np.abs(np.delete(res, np.arange(0, 3 * nc, 3)) / np.delete(scale, np.arange(0, 3 * nc, 3))).max()))
    return out


if __name__ == '__main__':
    kind, N = sys.argv[1], int(sys.argv[2])
    gps = [float(v) for v in sys.argv[4].split(',')]
    with open(sys.argv[6], 'a') as fo:
        for e in [float(v) for v in sys.argv[5].split(',')]:
            for fm in sys.argv[3].split(','):
                form, gam = (fm.split(':') + ['0'])[:2]
                print(json.dumps(numbers(kind, N, e, form, float(gam), gps)), file=fo, flush=True)
