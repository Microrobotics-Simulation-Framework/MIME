"""Toy: cost of a row set born on a small region, with and without functions of its own.
Unit square, n x n Q2 cells, zero velocity on the boundary, rows (1, x, y) a cell, smooth load. Dense algebra.
python toy.py SHAPE KMAX   (SHAPE slab or sq); prints json lines.
"""
import sys, json
import numpy as np

n = 4
h = 1.0 / n
CI, CJ = 1, 2          # the cell of the event


def gl(m):
    x, w = np.polynomial.legendre.leggauss(m)
    return 0.5 * (x + 1), 0.5 * w


def q1d(t):
    """Q2 on one cell, t in [0,1]: values and derivatives (d/dt)."""
    return (np.array([2 * (t - .5) * (t - 1), 4 * t * (1 - t), 2 * t * (t - .5)]),
            np.array([4 * t - 3, 4 - 8 * t, 4 * t - 1]))


def hat(y, lo, mid, hi):
    v = np.where(y < mid, (y - lo) / (mid - lo), (hi - y) / (hi - mid))
    d = np.where(y < mid, 1 / (mid - lo), -1 / (hi - mid))
    ins = (y > lo) & (y < hi)
    return v * ins, d * ins


def build(shape, eta, variant):
    x0 = CI * h + (0.2 * h if shape == 'slab' else 0.37 * h)
    a = 0.6 * h if shape == 'slab' else eta
    x1 = x0 + a
    yt = (CJ + 1) * h if shape == 'slab' else CJ * h + 0.71 * h
    yb = yt - eta
    lat = [k * h for k in range(n + 1)]
    bx = sorted(set(lat) | {x0, x1})
    by = sorted(set(lat) | {yb, yt, yt + eta, yb - eta})
    gx, gw = gl(5)
    X = np.concatenate([p + (q - p) * gx for p, q in zip(bx[:-1], bx[1:])])
    WX = np.concatenate([(q - p) * gw for p, q in zip(bx[:-1], bx[1:])])
    Y = np.concatenate([p + (q - p) * gx for p, q in zip(by[:-1], by[1:])])
    WY = np.concatenate([(q - p) * gw for p, q in zip(by[:-1], by[1:])])
    x = np.repeat(X, len(Y)); y = np.tile(Y, len(X)); W = np.repeat(WX, len(Y)) * np.tile(WY, len(X))
    ci = np.minimum((x / h).astype(int), n - 1); cj = np.minimum((y / h).astype(int), n - 1)
    nn = 2 * n + 1
    F = np.zeros((nn * nn, len(x))); FX = np.zeros_like(F); FY = np.zeros_like(F)
    lx, dlx = q1d(x / h - ci); ly, dly = q1d(y / h - cj)
    pts = np.arange(len(x))
    for kx in range(3):
        for ky in range(3):
            idx = (2 * ci + kx) * nn + (2 * cj + ky)
            F[idx, pts] = lx[kx] * ly[ky]
            FX[idx, pts] = dlx[kx] / h * ly[ky]
            FY[idx, pts] = lx[kx] * dly[ky] / h
    I, J = np.divmod(np.arange(nn * nn), nn)
    inner = (I > 0) & (I < nn - 1) & (J > 0) & (J < nn - 1)
    F, FX, FY = F[inner], FX[inner], FY[inner]
    ns = F.shape[0]
    # velocity dofs: (scalar function, component)
    sc = [(F, FX, FY, 0), (F, FX, FY, 1)]
    if variant in ('F', 'B'):
        xi = (x - x0) / a
        inx = (xi > 0) & (xi < 1)
        b = 4 * xi * (1 - xi) * inx; bd = 4 * (1 - 2 * xi) / a * inx
        b2 = b * (xi - .5); b2d = (bd * (xi - .5) + b / a) * inx
        hT, hTd = hat(y, yb, yt, yt + eta)
        hB, hBd = hat(y, yb - eta, yb, yt)
        ze = (y - yb) / eta
        iny = (ze > 0) & (ze < 1)
        bb = 4 * ze * (1 - ze) * iny; bbd = 4 * (1 - 2 * ze) / eta * iny
        P = [(b * hT, bd * hT, b * hTd), (b2 * hT, b2d * hT, b2 * hTd), (b * hB, bd * hB, b * hBd),
             (b2 * hB, b2d * hB, b2 * hBd), (b * bb, bd * bb, b * bbd)]
        PF = np.array([p[0] for p in P]); PX = np.array([p[1] for p in P]); PY = np.array([p[2] for p in P])
        sc.append((PF, PX, PY, 1))
    nd = sum(s[0].shape[0] for s in sc)
    K = np.zeros((nd, nd)); f = np.zeros(nd)
    fx = np.sin(2 * np.pi * y) * (1 + x) + 3 * y * y
    fy = np.cos(3 * x) * y - 2 * x * np.sin(5 * y)
    # rows
    tests = []
    for i in range(n):
        for j in range(n):
            m = (ci == i) & (cj == j)
            tests += [m * 1.0, m * ((x - (i + .5) * h) / h), m * ((y - (j + .5) * h) / h)]
    if variant in ('N', 'B'):
        m = (x > x0) & (x < x1) & (y > yb) & (y < yt)
        tests += [m * 1.0, m * ((x - .5 * (x0 + x1)) / a), m * ((y - .5 * (yb + yt)) / eta)]
    T = np.array(tests)
    Bm = np.zeros((len(tests), nd))
    o1 = 0
    for (A, AX, AY, c1) in sc:
        na = A.shape[0]
        f[o1:o1 + na] = (A * W) @ (fx if c1 == 0 else fy)
        Bm[:, o1:o1 + na] = (T * W) @ (AX if c1 == 0 else AY).T
        o2 = 0
        for (C, CX, CY, c2) in sc:
            nc = C.shape[0]
            G = (AX * W) @ CX.T + (AY * W) @ CY.T            # viscosity 1, full gradient form
            if c1 == c2:
                K[o1:o1 + na, o2:o2 + nc] += G
            # symmetric-gradient form: add d_c2 u_c1 d_c1 v_c2
            D1 = (AX if c2 == 0 else AY); D2 = (CX if c1 == 0 else CY)
            K[o1:o1 + na, o2:o2 + nc] += (D1 * W) @ D2.T
            o2 += nc
        o1 += na
    return K, Bm, f


def solve(K, Bm, f):
    d = 1 / np.sqrt(np.diag(K))
    Ks = K * d[:, None] * d[None, :]
    Bs = Bm * d[None, :]
    Bs = Bs / np.linalg.norm(Bs, axis=1)[:, None]
    U, s, Vt = np.linalg.svd(Bs)
    r = int((s > 1e-9 * s[0]).sum())
    Z = Vt[r:].T
    A = Z.T @ Ks @ Z
    g = Z.T @ (f * d)
    c = np.linalg.solve(A, g)
    return float(g @ c), r, float(s[r - 1] / s[0]), float(np.linalg.cond(A))


def main():
    shape, kmax = sys.argv[1], int(sys.argv[2])
    E0, r0, _, _ = solve(*build(shape, h / 4, '0'))
    print(json.dumps(dict(shape=shape, E0=E0, rank0=r0)))
    for k in range(1, kmax + 1):
        eta = h / 2.0 ** k
        o = dict(shape=shape, k=k, eta_h=eta / h)
        for v in ('N', 'F', 'B'):
            E, r, smin, cond = solve(*build(shape, eta, v))
            o[v] = (E - E0) / E0; o['rank' + v] = r; o['smin' + v] = smin; o['cond' + v] = cond
        print(json.dumps(o), flush=True)


if __name__ == '__main__':
    main()
