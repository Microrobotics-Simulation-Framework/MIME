"""Small 2-D cut-lattice model: memory against work in the local solves of a two-level cycle.

Functions: (a distance-like weight that vanishes on the solids) times Q2, two components. Energy: squared gradients
on the wet parts. Rows: mean divergence of every wet cell. Loop: conjugate gradients kept in
the kernel of the rows by a dense global map. The outer boundary is free; solids are no-slip. Preconditioner: fine part (the arm) plus an exact
coarse part on the lattice twice as wide.
"""
import sys, json
import numpy as np
import scipy.linalg as sl

GX, GW = np.polynomial.legendre.leggauss(4)
GX = (GX + 1) / 2
GW = GW / 2


def lag(s):
    v = np.stack([(1 - s) * (1 - 2 * s), 4 * s * (1 - s), s * (2 * s - 1)], -1)
    d = np.stack([4 * s - 3, 4 - 8 * s, 4 * s - 1], -1)
    return v, d


def weight(xa, ox, ya, oy, solids):
    """Harmonic sum of the distances to the solids, and its gradient. A point is (xa + ox, ya + oy)."""
    inv = 0.0
    gx_s = 0.0
    gy_s = 0.0
    for (x1, x2, y1, y2) in solids:
        ax = -((xa - x1) + ox)
        bx = (xa - x2) + ox
        ay = -((ya - y1) + oy)
        by = (ya - y2) + oy
        dx = np.maximum(np.maximum(ax, bx), 0.0)
        gx = np.where(dx > 0, np.where(bx > ax, 1.0, -1.0), 0.0)
        dy = np.maximum(np.maximum(ay, by), 0.0)
        gy = np.where(dy > 0, np.where(by > ay, 1.0, -1.0), 0.0)
        d = np.hypot(dx, dy)
        inv = inv + 1.0 / d
        gx_s = gx_s + dx * gx / d ** 3
        gy_s = gy_s + dy * gy / d ** 3
    if not solids:
        return np.ones_like(ox), np.zeros_like(ox), np.zeros_like(ox)
    w = 1.0 / inv
    wx = w * w * gx_s
    wy = w * w * gy_s
    return w, wx, wy


def load(x, y):
    return np.sin(2 * np.pi * y) + 0.3 + x, np.cos(3 * x) * (1 + y) - 0.5


def geometry(kind, N, e):
    h = 1.0 / N
    if kind == 'none':
        return []
    if kind == 'slab':      # wet strip of height e cells in row N/4 - 1
        return [(-1.0, 2.0, -1.0, (N // 4) * h - e * h)]
    if kind == 'box':       # strips of width e cells on all four sides of a block
        a, b = (N // 4) * h, (N - N // 4) * h
        return [(a + e * h, b - e * h, a + e * h, b - e * h)]
    if kind == 'boxmix':    # four different strips: e, e^2 (floored), 0.37, 3 e
        a, b = (N // 4) * h, (N - N // 4) * h
        return [(a + e * h, b - 0.37 * h, a + min(1.0, 3 * e) * h, b - max(e * e, 1e-14) * h)]
    if kind == 'rnd':       # four strips drawn log-uniformly from 1e-6 to 0.5 of a cell; e is the seed
        a, b = (N // 4) * h, (N - N // 4) * h
        t = 10.0 ** np.random.default_rng(int(e)).uniform(-6.0, np.log10(0.5), 4)
        return [(a + t[0] * h, b - t[1] * h, a + t[2] * h, b - t[3] * h)]
    if kind == 'throat':    # a plate one cell thick with a gap of e cells
        ya, yb = (N // 2 - 1) * h, (N // 2) * h
        xg = (N // 2 - 1) * h + 0.3 * h
        return [(-1.0, xg, ya, yb), (xg + e * h, 2.0, ya, yb)]
    raise ValueError(kind)


def assemble(N, solids, gam):
    h = 1.0 / N
    nn = 2 * N + 1
    ns = nn * nn
    rows = []
    cols = []
    brx, bry, bcol, wet, cut = [], [], [], {}, {}
    fx = np.zeros(ns)
    fy = np.zeros(ns)
    npts = {}
    cutx = {c for s in solids for c in s[:2]}
    cuty = {c for s in solids for c in s[2:]}
    for j in range(N):
        for i in range(N):
            xc, yc = i * h, j * h
            bxs = sorted({xc, xc + h} | {c for c in cutx if xc < c < xc + h})
            bys = sorted({yc, yc + h} | {c for c in cuty if yc < c < yc + h})
            idx = np.array([(2 * i + a1) + nn * (2 * j + a2) for a2 in range(3) for a1 in range(3)])
            R = []
            bx = np.zeros(9)
            by = np.zeros(9)
            area = 0.0
            dry = False
            for q in range(len(bxs) - 1):
                for p in range(len(bys) - 1):
                    xa, xb, ya, yb = bxs[q], bxs[q + 1], bys[p], bys[p + 1]
                    xm, ym = 0.5 * (xa + xb), 0.5 * (ya + yb)
                    if any(s[0] < xm < s[1] and s[2] < ym < s[3] for s in solids):
                        dry = True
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
                    px = wx[:, None] * L + w[:, None] * Lx
                    py = wy[:, None] * L + w[:, None] * Ly
                    sw = np.sqrt(wt)[:, None]
                    R.append(sw * px)
                    R.append(sw * py)
                    bx += wt @ px
                    by += wt @ py
                    g1, g2 = load(xa + ox, ya + oy)
                    ph = w[:, None] * L
                    np.add.at(fx, idx, (wt * g1) @ ph)
                    np.add.at(fy, idx, (wt * g2) @ ph)
                    area += wt.sum()
            if area > 0:
                R = np.vstack(R)
                rows.append(R)
                cols.append(idx)
                brx.append(bx)
                bry.append(by)
                bcol.append(idx)
                wet[(i, j)] = len(rows) - 1
                cut[(i, j)] = dry
                npts[(i, j)] = len(R) // 2
    ncell = len(rows)
    # the tying term: mismatch of the two cells' polynomials over both cells, faces with a cut cell
    nface = 0
    allfaces = gam < 0          # a negative strength: the term on every face of the lattice
    gam = abs(gam)
    if gam > 0:
        s4 = np.repeat(GX, 4)
        t4 = np.tile(GX, 4)
        w4 = np.repeat(GW, 4) * np.tile(GW, 4) * h * h
        for (i, j) in list(wet):
            for (di, dj) in ((1, 0), (0, 1)):
                o = (i + di, j + dj)
                if o not in wet or not (allfaces or cut[(i, j)] or cut[o]):
                    continue
                nface += 1
                i1 = cols[wet[(i, j)]]
                i2 = cols[wet[o]]
                for shift in (0.0, 1.0):          # points in the first cell, then in the second
                    sx, sy = s4 + shift * di, t4 + shift * dj
                    l1 = np.einsum('pb,pa->pba', lag(sy)[0], lag(sx)[0]).reshape(-1, 9)
                    l2 = np.einsum('pb,pa->pba', lag(sy - dj)[0], lag(sx - di)[0]).reshape(-1, 9)
                    un = np.union1d(i1, i2)
                    M = np.zeros((16, len(un)))
                    M[:, np.searchsorted(un, i1)] += l1
                    M[:, np.searchsorted(un, i2)] -= l2
                    rows.append(np.sqrt(gam * w4)[:, None] * M)
                    cols.append(un)
    nr = sum(len(r) for r in rows)
    Rg = np.zeros((nr, ns))
    k = 0
    rowcell = []
    for r, c in zip(rows, cols):
        Rg[k:k + len(r), c] = r
        rowcell.append((k, k + len(r)))
        k += len(r)
    diag = (Rg * Rg).sum(0)
    act = np.where(diag > 0)[0]
    Bx = np.zeros((ncell, ns))
    By = np.zeros((ncell, ns))
    for c in range(ncell):
        Bx[c, bcol[c]] = brx[c]
        By[c, bcol[c]] = bry[c]
    return dict(N=N, nn=nn, Rg=Rg[:, act], act=act, Bx=Bx[:, act], By=By[:, act], fx=fx[act], fy=fy[act],
                wet=wet, cut=cut, npts=npts, nface=nface, ncell=ncell)


def patches(A, kind):
    N, nn = A['N'], A['nn']
    pos = -np.ones(nn * nn, int)
    pos[A['act']] = np.arange(len(A['act']))
    out = []

    def add(nodes, cells):
        c = np.array([pos[a + nn * b] for (a, b) in nodes if 0 <= a < nn and 0 <= b < nn and pos[a + nn * b] >= 0])
        if len(c):
            out.append((c, any(A['cut'].get(q, False) for q in cells), all(q in A['wet'] for q in cells)))
    if kind == 'star':
        for j in range(N + 1):
            for i in range(N + 1):
                add([(2 * i + a, 2 * j + b) for a in (-1, 0, 1) for b in (-1, 0, 1)],
                    [(i - 1, j - 1), (i, j - 1), (i - 1, j), (i, j)])
    elif kind == 'cell':
        for j in range(N):
            for i in range(N):
                add([(2 * i + a, 2 * j + b) for a in (0, 1, 2) for b in (0, 1, 2)], [(i, j)])
    elif kind == 'edge':
        for j in range(N):
            for i in range(N):
                add([(2 * i + 1, 2 * j + 1), (2 * i + 2, 2 * j + 1), (2 * i + 3, 2 * j + 1)], [(i, j), (i + 1, j)])
                add([(2 * i + 1, 2 * j + 1), (2 * i + 1, 2 * j + 2), (2 * i + 1, 2 * j + 3)], [(i, j), (i, j + 1)])
        for b in range(0, nn, 2):
            for a in range(0, nn, 2):
                add([(a, b)], [])
    return out


def cheb_gain(lam, top, kappa, k):
    """y_k of k Chebyshev steps on lam * y = 1 from 0, interval [top / kappa, top]."""
    a, b = top / kappa, top
    th, de = (b + a) / 2, (b - a) / 2
    sg = th / de
    rho = 1 / sg
    y = np.zeros_like(lam)
    d = np.ones_like(lam) / th
    for _ in range(k):
        y = y + d
        r = 1 - lam * y
        rn = 1 / (2 * sg - rho)
        d = rn * rho * d + (2 * rn / de) * r
        rho = rn
    return y


def fine_part(A, arm):
    """Dense fine preconditioner of the arm, with counts."""
    Rg = A['Rg']
    na = Rg.shape[1]
    info = dict(stored=0, raised=0, minsv=np.inf, minsv_cut=np.inf, apply=0, rebuild=0, polywork=0, npatch=0,
                zero_pivot=0, n_cutp=0)
    if arm == 'diag':
        info['stored'] = na
        return np.diag(1.0 / (Rg * Rg).sum(0)), info
    kind = arm.split('_')[0]
    if kind == 'gpoly':      # one fixed polynomial of the whole level's diagonally scaled matrix: no patches at all
        k = int(arm.split('_')[1])
        kap = float(arm.split('_')[2]) if arm.count('_') > 1 else 30.0
        dn = np.sqrt((Rg * Rg).sum(0))
        lam, V = np.linalg.eigh((Rg / dn).T @ (Rg / dn))
        lam = np.maximum(lam, 0.0)
        X = (V * np.sqrt(cheb_gain(lam, lam[-1], kap, k))) / dn[:, None]
        info['stored'] = na
        info['polywork'] = k
        info['top'] = float(lam[-1])
        return X @ X.T, info
    pk = {'star': 'star', 'star32': 'star', 'chol': 'star', 'chol32': 'star', 'cell': 'cell', 'edge': 'edge',
          'poly': 'star', 'starsc32': 'star'}[kind]
    M = np.zeros((na, na))
    nzr = Rg != 0
    for (c, iscut, _) in patches(A, pk):
        rr = np.where(nzr[:, c].any(1))[0]
        Rp = Rg[np.ix_(rr, c)]
        n, m = len(c), len(rr)
        info['npatch'] += 1
        info['n_cutp'] += int(iscut)
        info['apply'] += n * n
        info['rebuild'] += 2 * n * n * max(m - n / 3, n) + 4 * m * n
        dn = np.sqrt((Rp * Rp).sum(0))
        sv = sl.svdvals(Rp / dn)
        info['minsv'] = min(info['minsv'], sv[-1] / sv[0])
        if iscut:
            info['minsv_cut'] = min(info['minsv_cut'], sv[-1] / sv[0])
        I = np.eye(n)
        if kind in ('star', 'cell', 'edge'):
            T = np.linalg.qr(Rp, mode='r')
            if np.any(np.diag(T) == 0):
                info['zero_pivot'] += 1
                continue
            X = sl.solve_triangular(T, I)
            Mp = X @ X.T
            info['stored'] += n * (n + 1) // 2
        elif kind == 'star32':
            T = np.linalg.qr(Rp, mode='r').astype(np.float32)
            if np.any(np.diag(T) == 0):
                info['zero_pivot'] += 1
                continue
            X = sl.solve_triangular(T, I.astype(np.float32))
            Mp = (X @ X.T).astype(float)
            if not np.all(np.isfinite(Mp)):
                info['raised'] += 1
                continue
            info['stored'] += n * (n + 1) // 4
        elif kind == 'starsc32':     # single triangle of the unit-scaled root
            T = np.linalg.qr(Rp / dn, mode='r').astype(np.float32)
            if np.any(np.diag(T) == 0):
                info['zero_pivot'] += 1
                continue
            X = sl.solve_triangular(T, I.astype(np.float32)).astype(float) / dn[:, None]
            Mp = X @ X.T
            if not np.all(np.isfinite(Mp)):
                info['raised'] += 1
                continue
            info['stored'] += n * (n + 1) // 4
        elif kind in ('chol', 'chol32'):
            Kp = (Rp / dn).T @ (Rp / dn)
            if kind == 'chol32':
                Kp = Kp.astype(np.float32)
            try:
                T = sl.cholesky(Kp)
            except sl.LinAlgError:
                info['raised'] += 1
                continue
            X = sl.solve_triangular(T, np.eye(n, dtype=T.dtype)).astype(float) / dn[:, None]
            Mp = X @ X.T
            info['stored'] += n * (n + 1) // (4 if kind == 'chol32' else 2)
        elif kind == 'poly':
            k = int(arm.split('_')[1])
            kap = float(arm.split('_')[2]) if arm.count('_') > 1 else 100.0
            Kp = (Rp / dn).T @ (Rp / dn)
            lam, V = np.linalg.eigh(Kp)
            lam = np.maximum(lam, 0.0)
            g = cheb_gain(lam, lam[-1], kap, k)
            X = (V * np.sqrt(g)) / dn[:, None]
            Mp = X @ X.T
            info['polywork'] += k * 2 * m * n
            info['stored'] += n
        M[np.ix_(c, c)] += Mp
    return M, info


def coarse_part(A):
    N, nn = A['N'], A['nn']
    Nc = N // 2
    nc = 2 * Nc + 1
    P1 = np.zeros((nn, nc))
    for k in range(nn):
        c = min(k // 4, Nc - 1)
        P1[k, 2 * c:2 * c + 3] = lag(np.array((k - 4 * c) / 4.0))[0]
    P = np.kron(P1, P1)[A['act']]
    RP = A['Rg'] @ P
    keep = np.where((RP * RP).sum(0) > 0)[0]
    T = np.linalg.qr(RP[:, keep], mode='r')
    dg = np.abs(np.diag(T))
    X = P[:, keep] @ sl.solve_triangular(T, np.eye(len(keep)))
    return X @ X.T, dg.min() / dg.max()


def reference(A):
    Rg = A['Rg']
    na = Rg.shape[1]
    B = np.hstack([A['Bx'], A['By']])
    f = np.concatenate([A['fx'], A['fy']])
    d = np.sqrt((Rg * Rg).sum(0))
    d2 = np.concatenate([d, d])
    Bs = B / d2
    Bs = Bs / np.linalg.norm(Bs, axis=1)[:, None]
    U, s, Vt = np.linalg.svd(Bs)
    rank = int((s > 1e-13 * s[0]).sum())
    Z = Vt[rank:].T
    RZ = np.vstack([(Rg / d) @ Z[:na], (Rg / d) @ Z[na:]])
    T = np.linalg.qr(RZ, mode='r')
    g = Z.T @ (f / d2)
    y = sl.solve_triangular(T, sl.solve_triangular(T, g, trans='T'))
    u = (Z @ y) / d2
    return u, dict(rank=rank, nrow=len(s), s_least=float(s[rank - 1] / s[0]),
                   s_next=float(s[rank] / s[0]) if rank < len(s) else 0.0,
                   Tcond=float(np.abs(np.diag(T)).min() / np.abs(np.diag(T)).max()))


def run(A, M, uref, maxit=400, tol=1e-9, extra=None):
    Rg = A['Rg']
    na = Rg.shape[1]
    Bx, By = A['Bx'], A['By']
    f = np.concatenate([A['fx'], A['fy']])

    def K(v):
        return np.concatenate([Rg.T @ (Rg @ v[:na]), Rg.T @ (Rg @ v[na:])])

    def Mv(v):
        return np.concatenate([M @ v[:na], M @ v[na:]]) if v.ndim == 1 else np.vstack([M @ v[:na], M @ v[na:]])
    B = np.hstack([Bx, By])
    MBt = Mv(B.T.copy())
    sc = 1.0 / np.sqrt(np.einsum('ij,ji->i', B, MBt))      # rows scaled to unit diagonal of B M B'
    B = B * sc[:, None]
    MBt = MBt * sc
    S = B @ MBt
    S = 0.5 * (S + S.T)
    lam, V = np.linalg.eigh(S)
    keep = lam > 1e-13 * lam[-1]
    Sp = (V[:, keep] / lam[keep]) @ V[:, keep].T
    ncut = int((~keep).sum())
    least = float(lam[keep].min() / lam[-1])

    def prec(r):
        # the multiplier part is taken out of the residual too (twice), so that z is not a difference of large numbers
        z = Mv(r)
        for _ in range(2):
            y = Sp @ (B @ z)
            z = z - MBt @ y
            r = r - B.T @ y
        return z, r
    eref = np.sqrt(uref @ K(uref))
    x = np.zeros(2 * na)
    r = f.copy()
    z, r = prec(r)
    p = z.copy()
    rz = r @ z
    steps = None
    steps9 = None
    best = 1.0
    hist = []
    for it in range(1, maxit + 1):
        Kp = K(p)
        pKp = p @ Kp
        if not (pKp > 0) or not np.isfinite(pKp):
            break
        al = rz / pKp
        x += al * p
        r -= al * Kp
        d = x - uref
        err = np.sqrt(max(d @ K(d), 0.0)) / eref
        hist.append(err)
        best = min(best, err)
        if err <= 1e-6 and steps is None:
            steps = it
        if err <= tol:
            steps9 = it
            break
        z, r = prec(r)
        rzn = r @ z
        p = z + (rzn / rz) * p
        rz = rzn
    return dict(steps=steps, steps9=steps9, best=float(best), rows=float(np.abs(B @ x).max()), mapcut=ncut, mapleast=least,
                energy=float(f @ x), it=len(hist))


def case(kind, N, e, gam, arms):
    A = assemble(N, geometry(kind, N, e), gam)
    uref, ri = reference(A)
    Mc, cdiag = coarse_part(A)
    na = A['Rg'].shape[1]
    f = np.concatenate([A['fx'], A['fy']])
    out = dict(kind=kind, N=N, e=e, gam=gam, n=2 * na, cells=A['ncell'], cutcells=int(sum(A['cut'][c] for c in A['wet'])),
               faces=A['nface'], pts=int(sum(A['npts'].values())), ref=ri, coarse_diag=float(cdiag),
               Eref=float(f @ uref), arms={})
    for arm in arms:
        Mf, info = fine_part(A, arm)
        res = run(A, Mf + Mc, uref)
        asym = float(np.abs(Mf - Mf.T).max() / np.abs(Mf).max())
        res.update({k: (float(v) if isinstance(v, (float, np.floating)) else int(v)) for k, v in info.items()})
        res['asym'] = asym
        out['arms'][arm] = res
    return out


if __name__ == '__main__':
    kind, N, gam = sys.argv[1], int(sys.argv[2]), float(sys.argv[3])
    es = [float(v) for v in sys.argv[4].split(',')]
    arms = sys.argv[5].split(',')
    fo = open(sys.argv[6], 'a') if len(sys.argv) > 6 else sys.stdout
    for e in es:
        o = case(kind, N, e, gam, arms)
        print(json.dumps(o), file=fo, flush=True)
