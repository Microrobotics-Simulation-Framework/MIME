"""2-D Stokes model on a square lattice with axis-aligned walls off the lattice.
Velocity = weight x Q2 lattice functions (weight vanishes on walls), three volume rows a piece
(net flux by faces, two first moments), rows scaled in the diagonal metric, two levels
(cells merged 2 x 2, coarse functions corrected inside the merges), vertex-star patches.
Solvers: (a) conjugate gradients inside the rows with kernel patch solves, (b) conjugate
gradients on K + r B'B with whole patch solves inside a multiplier iteration."""
import numpy as np

def gauss(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return 0.5 * x + 0.5, 0.5 * w

def q2(t):
    return np.array([(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)]), np.array([4 * t - 3, 4 - 8 * t, 4 * t - 1])

class Model:
    def __init__(s, N, rects, ng=4, nq=6, mass=0.0, visc=None, boxw=True):
        s.boxw = boxw
        s.N, s.R, s.ng, s.nq, s.mass = N, np.asarray(rects, float).reshape(-1, 4), ng, nq, mass
        s.visc = visc
        s.assemble()

    # ---------- geometry
    def solid(s, x, y):
        o = np.zeros(np.shape(x), bool)
        for x0, x1, y0, y1 in s.R:
            o |= (x > x0) & (x < x1) & (y > y0) & (y < y1)
        return o

    def fields(s, x, y):
        """weight w, share q of rect 0, with gradients"""
        P = np.zeros_like(x); Px = np.zeros_like(x); Py = np.zeros_like(x)
        P0 = P0x = P0y = None
        for k, (x0, x1, y0, y1) in enumerate(s.R):
            dx = np.maximum(np.maximum(x0 - x, x - x1), 0); dy = np.maximum(np.maximum(y0 - y, y - y1), 0)
            d = np.maximum(np.hypot(dx, dy), 1e-15)
            gx = np.where(x < x0, -dx, dx) / d; gy = np.where(y < y0, -dy, dy) / d
            a, ax, ay = 1 / d, -gx / d**2, -gy / d**2
            if k == 0: P0, P0x, P0y = a, ax, ay
            P += a; Px += ax; Py += ay
        for d, gx, gy in ((x, 1, 0), (s.N - x, -1, 0), (y, 0, 1), (s.N - y, 0, -1)):
            d = np.maximum(d, 1e-15)
            P += 1 / d; Px += -gx / d**2; Py += -gy / d**2
        w = 1 / (1 + P); wx = -Px * w**2; wy = -Py * w**2
        q = P0 / P; qx = (P0x * P - P0 * Px) / P**2; qy = (P0y * P - P0 * Py) / P**2
        return w, wx, wy, q, qx, qy

    def V(s, x, y):
        """three rigid motions of rect 0: values (3, 2, pts)"""
        x0, x1, y0, y1 = s.R[0]; xc, yc = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
        o, z = np.ones_like(x), np.zeros_like(x)
        return np.array([[o, z], [z, o], [-(y - yc), (x - xc)]])

    def breaks(s, lo, hi, axis):
        b = [lo, hi] + [v for r in s.R for v in (r[0:2] if axis == 0 else r[2:4]) if lo < v < hi]
        return np.unique(b)

    def own(s, i, j, box):
        """nodes of cell (i, j) shared with another wet cell; where the others form a tensor set, their functions written in the piece's box"""
        S = {0: (-1, 0), 1: (0,), 2: (0, 1)}
        sh = np.array([[any((i + dx, j + dy) in s.wetcells for dx in S[a] for dy in S[b] if (dx, dy) != (0, 0)) for b in range(3)] for a in range(3)])
        zx = (sh[0].all(), sh[2].all()); zy = (sh[:, 0].all(), sh[:, 2].all())
        nf = (3 - sum(zx)) * (3 - sum(zy))
        if (~sh).sum() == 0 or not s.boxw or nf != (~sh).sum(): return None
        return sh, zx, zy, box

    def f1(s, t0, z, a, l, x):
        """1-D own functions and derivatives: Bernstein in the box, times a factor for each zero face"""
        deg = 2 - sum(z); t = (x - a) / l
        if deg == 2: f, d = [(1 - t)**2, 2 * t * (1 - t), t**2], [-2 * (1 - t), 2 - 4 * t, 2 * t]
        elif deg == 1: f, d = [1 - t, t], [-np.ones_like(t), np.ones_like(t)]
        else: f, d = [np.ones_like(t)], [np.zeros_like(t)]
        f, d = np.array(f), np.array(d) / l
        if z[0]:
            c = (x - t0) / (a + l - t0); d = d * c + f / (a + l - t0); f = f * c
        if z[1]:
            c = (t0 + 1 - x) / (t0 + 1 - a); d = d * c - f / (t0 + 1 - a); f = f * c
        return f, d

    def basis(s, i, j, ow, X, Y):
        px, dpx = q2(X - i); py, dpy = q2(Y - j)
        ph = (px[:, None] * py[None]).reshape(9, -1); phx = (dpx[:, None] * py[None]).reshape(9, -1); phy = (px[:, None] * dpy[None]).reshape(9, -1)
        if ow is not None:
            sh, zx, zy, (ax, lx, ay, ly) = ow
            fx_, dx_ = s.f1(i, zx, ax, lx, X); fy_, dy_ = s.f1(j, zy, ay, ly, Y)
            k = np.flatnonzero(~sh.ravel())
            ph[k] = (fx_[:, None] * fy_[None]).reshape(len(k), -1); phx[k] = (dx_[:, None] * fy_[None]).reshape(len(k), -1); phy[k] = (fx_[:, None] * dy_[None]).reshape(len(k), -1)
        return ph, phx, phy

    # ---------- assembly
    def assemble(s):
        s.wetcells = set()
        for i in range(s.N):
            for j in range(s.N):
                bx, by = s.breaks(i, i + 1, 0), s.breaks(j, j + 1, 1)
                if any(not s.solid(0.5 * (bx[a] + bx[a + 1]), 0.5 * (by[b] + by[b + 1])) for a in range(len(bx) - 1) for b in range(len(by) - 1)): s.wetcells.add((i, j))
        s.ow = {}; s.fallback = 0
        N, ng, nq = s.N, s.ng, s.nq
        gx, gw = gauss(ng); fx, fw = gauss(nq)
        nn = 2 * N + 1
        leaves, D, DL, Mroot, Braw, graw, cols, wet = [], [], [], [], [], [], [], {}
        for i in range(N):
            for j in range(N):
                bx, by = s.breaks(i, i + 1, 0), s.breaks(j, j + 1, 1)
                X, Y, W = [], [], []
                for a in range(len(bx) - 1):
                    for b in range(len(by) - 1):
                        if s.solid(0.5 * (bx[a] + bx[a + 1]), 0.5 * (by[b] + by[b + 1])): continue
                        lx, ly = bx[a + 1] - bx[a], by[b + 1] - by[b]
                        xx, yy = np.meshgrid(bx[a] + lx * gx, by[b] + ly * gx, indexing='ij')
                        X.append(xx.ravel()); Y.append(yy.ravel()); W.append(np.outer(lx * gw, ly * gw).ravel())
                if not X: continue
                X, Y, W = np.concatenate(X), np.concatenate(Y), np.concatenate(W)
                nu = 1.0 if s.visc is None else s.visc(i, j)
                w, wx, wy, q, qx, qy = s.fields(X, Y)
                box = (X.min() - (X.max() - X.min()) * gx[0] / (1 - 2 * gx[0]), 0, Y.min() - (Y.max() - Y.min()) * gx[0] / (1 - 2 * gx[0]), 0)
                box = (box[0], (X.max() - X.min()) / (1 - 2 * gx[0]), box[2], (Y.max() - Y.min()) / (1 - 2 * gx[0]))
                ow = s.own(i, j, box); s.ow[(i, j)] = ow
                ph, phx, phy = s.basis(i, j, ow, X, Y)
                f, f_x, f_y = w * ph, wx * ph + w * phx, wy * ph + w * phy
                sw = np.sqrt(2 * nu * W); n = len(W)
                d = np.zeros((3 * n, 18))
                d[:n, 0::2] = (sw * f_x).T; d[n:2 * n, 1::2] = (sw * f_y).T
                d[2 * n:, 0::2] = (sw * f_y).T / np.sqrt(2); d[2 * n:, 1::2] = (sw * f_x).T / np.sqrt(2)
                Vv = s.V(X, Y)
                dl = np.zeros((3 * n, 3))
                for t in range(3):
                    vx, vy = Vv[t]
                    rot = 0.0
                    dl[:n, t] = sw * vx * qx; dl[n:2 * n, t] = sw * vy * qy; dl[2 * n:, t] = sw * (vx * qy + vy * qx) / np.sqrt(2)
                mr = np.zeros((2 * n, 18)); mr[:n, 0::2] = (np.sqrt(W) * f).T; mr[n:, 1::2] = (np.sqrt(W) * f).T
                # rows: 0 by faces, 1 and 2 first moments of the divergence
                br, g = np.zeros((3, 18)), np.zeros((3, 3))
                for k, tq in ((1, X - i), (2, Y - j)):
                    tq = tq - (W * tq).sum() / W.sum()
                    br[k, 0::2] = f_x @ (W * tq); br[k, 1::2] = f_y @ (W * tq)
                    for t in range(3):
                        g[k, t] = -((Vv[t, 0] * qx + Vv[t, 1] * qy) * W * tq).sum()
                for ax, side in ((0, 0), (0, 1), (1, 0), (1, 1)):
                    lo = (j, i)[ax]; bb = s.breaks(lo, lo + 1, 1 - ax); c0 = (i, j)[ax] + side; sg = 2 * side - 1; tot = 0.0
                    for a in range(len(bb) - 1):
                        L = bb[a + 1] - bb[a]; tt = bb[a] + L * fx; cc = np.full_like(tt, c0)
                        xx, yy = (cc, tt) if ax == 0 else (tt, cc)
                        if s.solid(*( (c0, 0.5 * (bb[a] + bb[a + 1])) if ax == 0 else (0.5 * (bb[a] + bb[a + 1]), c0))): continue
                        if c0 == 0 or c0 == N: continue
                        w_, _, _, q_, _, _ = s.fields(xx.astype(float), yy.astype(float))
                        ph_ = s.basis(i, j, ow, xx.astype(float), yy.astype(float))[0]
                        br[0, ax::2] += sg * (ph_ * w_) @ (L * fw)
                        Vf = s.V(xx.astype(float), yy.astype(float))
                        g[0] -= sg * (Vf[:, ax] * q_) @ (L * fw)
                        tot += L
                    wet[(i, j, ax, side)] = tot
                # flux of the rigid motion through the body's wall inside this cell (outward for the fluid)
                x0, x1, y0, y1 = s.R[0]
                for ax, c, sg, lo, hi in ((0, x0, 1, y0, y1), (0, x1, -1, y0, y1), (1, y0, 1, x0, x1), (1, y1, -1, x0, x1)):
                    ci = (i, j)[ax]; oi = (j, i)[ax]
                    own = (ci < c <= ci + 1) if sg == 1 else (ci <= c < ci + 1)
                    if not own: continue
                    bb = s.breaks(oi, oi + 1, 1 - ax); bb = bb[(bb >= lo) & (bb <= hi)]
                    bb = np.unique(np.concatenate([bb, np.clip([lo, hi], oi, oi + 1)]))
                    for a in range(len(bb) - 1):
                        m = 0.5 * (bb[a] + bb[a + 1])
                        if not (lo < m < hi): continue
                        pt = (c, m) if ax == 0 else (m, c)
                        ins = any((r[0] < pt[0] < r[1]) and (r[2] < pt[1] < r[3]) for r in s.R[1:])
                        if ins or not (0 < pt[0] < N and 0 < pt[1] < N): continue
                        L = bb[a + 1] - bb[a]; tt = bb[a] + L * fx; cc = np.full_like(tt, c)
                        xx, yy = (cc, tt) if ax == 0 else (tt, cc)
                        g[0] -= sg * s.V(xx, yy)[:, ax] @ (L * fw)
                nd = np.array([(2 * i + a) * nn + (2 * j + b) for a in range(3) for b in range(3)])
                leaves.append((i, j)); D.append(d); DL.append(dl); Mroot.append(mr); Braw.append(br); graw.append(g)
                cols.append(np.stack([2 * nd, 2 * nd + 1], 1).ravel())
        s.leaves, s.wet = leaves, wet
        s.lid = {c: k for k, c in enumerate(leaves)}
        nd = 2 * nn * nn
        diag = np.zeros(nd)
        if s.mass:
            D = [np.concatenate([d, np.sqrt(s.mass) * m]) for d, m in zip(D, Mroot)]
        for d, c in zip(D, cols): np.add.at(diag, c, (d**2).sum(0))
        keep = np.flatnonzero(diag > 0); ren = np.full(nd, -1); ren[keep] = np.arange(len(keep))
        s.n = len(keep); s.diag = diag[keep]
        s.cols = [ren[c] for c in cols]; s.D = D
        assert all((c >= 0).all() for c in s.cols)
        s.K = np.zeros((s.n, s.n)); s.F = np.zeros((s.n, 3)); s.D0 = np.zeros((3, 3))
        nl = [0 if s.mass == 0 else 0 for _ in D]
        for d, dl, c in zip(D, DL, s.cols):
            dd = d[:len(dl)]
            s.K[np.ix_(c, c)] += d.T @ d; s.F[c] -= dd.T @ dl; s.D0 += dl.T @ dl
        # scaled rows
        m = 3 * len(leaves); s.m = m
        s.B = np.zeros((m, s.n)); s.G = np.zeros((m, 3)); s.wt = np.zeros(len(leaves)); s.Braw0 = np.zeros((len(leaves), s.n))
        for k, (br, g, c) in enumerate(zip(Braw, graw, s.cols)):
            Rr = np.linalg.qr((br / np.sqrt(s.diag[c])).T, mode='r')
            sgn = np.sign(np.diag(Rr)); sgn[sgn == 0] = 1; Rr = sgn[:, None] * Rr
            M = np.linalg.inv(Rr).T
            s.B[3 * k:3 * k + 3, c] = M @ br; s.G[3 * k:3 * k + 3] = M @ g; s.wt[k] = Rr[0, 0]**2; s.Braw0[k, c] = br[0]
        one = np.zeros(m); one[0::3] = np.sqrt(s.wt); s.one = one / np.linalg.norm(one)
        s.flux_miss = np.abs(one @ s.G).max()
        s.G = s.pj(s.G)
        s.Dg = np.zeros((sum(len(d) for d in D), s.n)); o = 0
        for d, c in zip(D, s.cols):
            s.Dg[o:o + len(d), c] = d; o += len(d)
        s.supp = [set() for _ in range(s.n)]
        for k, c in enumerate(s.cols):
            for x in c: s.supp[x].add(k)

    def pj(s, p):
        return p - np.multiply.outer(s.one, s.one @ p)

    def joined(s, a, b):
        """leaves a, b share a face with fluid on it"""
        (i, j), (k, l) = s.leaves[a], s.leaves[b]
        if abs(i - k) + abs(j - l) != 1: return False
        key = (min(i, k), j, 0, 1) if i != k else (i, min(j, l), 1, 1)
        return s.wet.get(key, 0.0) > 0


def closing(rows_w, edges, nrows, pos):
    """closing sums: one a connected set of mean rows; rows_w = {mean-row id: weight}, pos = its place among nrows"""
    ids = list(rows_w); par = {a: a for a in ids}
    def f(a):
        while par[a] != a: a = par[a]
        return a
    for a, b in edges:
        if a in par and b in par: par[f(a)] = f(b)
    sets = {}
    for a in ids: sets.setdefault(f(a), []).append(a)
    t = np.zeros((len(sets), nrows))
    for k, v in enumerate(sets.values()):
        for a in v: t[k, pos[a]] = np.sqrt(rows_w[a])
        t[k] /= np.linalg.norm(t[k])
    return t, list(sets.values())


def local(A, g, Q, cut=1e-10, tol=1e-10):
    """A: root restricted to the functions (rows x n); g: rows on them; Q orthonormal rows. Kernel basis Y, restoring map T, cut count, row rank"""
    c = np.linalg.norm(A, axis=0); c = 1 / np.where(c > 0, c, 1)
    _, sa, Vt = np.linalg.svd(A * c, full_matrices=False)
    k = sa > cut * sa[0]
    Fk = c[:, None] * (Vt[k].T / sa[k])
    Mr = (Q @ g) @ Fk
    if Mr.shape[0] == 0:
        return Fk, np.zeros((A.shape[1], g.shape[0])), int((~k).sum()), 0, np.zeros(0)
    U, sv, Wt = np.linalg.svd(Mr)
    rk = int((sv > tol * sv[0]).sum()) if sv.size and sv[0] > 0 else 0
    Y = Fk @ Wt[rk:].T
    T = Fk @ (Wt[:rk].T / sv[:rk]) @ U[:, :rk].T @ Q
    return Y, T, int((~k).sum()), rk, sv


class Levels:
    """two levels: patches on the leaf level, merges 2 x 2, exact solve on the coarse level"""

    def __init__(s, md, cut=1e-10):
        s.md = md; N = md.N; n, m = md.n, md.m; nl = len(md.leaves)
        B, K = md.B, md.K
        # patches: maximal vertex stars
        stars = set()
        for i in range(N + 1):
            for j in range(N + 1):
                c = frozenset(md.lid[c] for c in ((i - 1, j - 1), (i - 1, j), (i, j - 1), (i, j)) if c in md.lid)
                if c: stars.add(c)
        stars = [c for c in stars if not any(c < d for d in stars)]
        stars.sort(key=lambda c: sorted(c))
        edges = [(a, b) for a in range(nl) for b in range(a + 1, nl) if md.joined(a, b)]
        s.edges = edges
        s.patch, s.cutn, s.short = [], 0, []
        for c in stars:
            C = np.array([x for x in range(n) if md.supp[x] <= c])
            if not len(C): continue
            lv = sorted(c); rows = np.concatenate([np.arange(3 * k, 3 * k + 3) for k in lv])
            pos = {k: 3 * a for a, k in enumerate(lv)}
            t, _ = closing({k: md.wt[k] for k in lv}, edges, len(rows), pos)
            Q = np.linalg.svd(t)[2][len(t):]
            A = md.Dg[:, C]; A = A[np.abs(A).sum(1) > 0]
            Y, _, nc, rk, _ = local(A, B[np.ix_(rows, C)], Q, cut)
            s.cutn += nc
            s.patch.append((C, Y, rows, A))
        # merges
        nc = N // 2; nnc = 2 * nc + 1; nn = 2 * N + 1
        E = np.zeros((2 * nn * nn, 2 * nnc * nnc))
        t = np.arange(nn) / 2.0; e1 = np.zeros((nn, nnc))
        for a in range(nn):
            ce = min(int(t[a] // 2), nc - 1); ph, _ = q2(np.array([(t[a] - 2 * ce) / 2]))
            e1[a, 2 * ce:2 * ce + 3] += ph[:, 0]
        E2 = np.kron(e1, e1)
        E[0::2, 0::2] = E2; E[1::2, 1::2] = E2
        # reduce to kept fine unknowns: weight is common, so coarse function = w x coarse Q2
        keepmap = np.full(2 * nn * nn, -1)
        for c, lf in zip(md.cols, md.leaves):
            i, j = lf
            ndl = np.array([(2 * i + a) * nn + (2 * j + b) for a in range(3) for b in range(3)])
            keepmap[np.stack([2 * ndl, 2 * ndl + 1], 1).ravel()] = c
        idx = np.flatnonzero(keepmap >= 0); Ef = np.zeros((n, E.shape[1])); Ef[keepmap[idx]] = E[idx]
        for c, lf in zip(md.cols, md.leaves):
            ow = md.ow[lf]
            if ow is None: continue
            k = np.flatnonzero(~ow[0].ravel())
            xn = lf[0] + 0.5 * (k // 3); yn = lf[1] + 0.5 * (k % 3)
            Vm = md.basis(lf[0], lf[1], ow, xn, yn)[0][k].T          # own function values at the own nodes
            for comp in (0, 1):
                dof = c[2 * k + comp]
                Ef[dof] = np.linalg.solve(Vm, Ef[dof])
        Tt = np.zeros((n, m)); Rl = []; cw = []; cset = []
        for I in range(nc):
            for J in range(nc):
                lv = sorted(md.lid[c] for c in ((2 * I, 2 * J), (2 * I, 2 * J + 1), (2 * I + 1, 2 * J), (2 * I + 1, 2 * J + 1)) if c in md.lid)
                if not lv: continue
                rows = np.concatenate([np.arange(3 * k, 3 * k + 3) for k in lv]); pos = {k: 3 * a for a, k in enumerate(lv)}
                t, sets = closing({k: md.wt[k] for k in lv}, edges, len(rows), pos)
                for a, st in enumerate(sets):
                    r = np.zeros(m); r[rows] = t[a]; Rl.append(r); cw.append(sum(md.wt[k] for k in st)); cset.append(set(st))
                if len(rows) > len(t):
                    C = np.array([x for x in range(n) if md.supp[x] <= set(lv)])
                    Q = np.linalg.svd(t)[2][len(t):]
                    if len(C):
                        A = md.Dg[:, C]; A = A[np.abs(A).sum(1) > 0]
                        _, T, ncut, rk, sv = local(A, B[np.ix_(rows, C)], Q, cut)
                        s.cutn += ncut
                        Tt[np.ix_(C, rows)] = T
                        if rk < len(rows) - len(t): s.short.append((I, J, len(rows) - len(t) - rk))
                        s.short_sv = min(getattr(s, 'short_sv', 1.0), float(sv[rk - 1] / sv[0]) if rk else 0.0)
                    else:
                        s.short.append((I, J, len(rows) - len(t)))
        R = np.array(Rl); s.R, s.Tt = R, Tt
        P = Ef - Tt @ (B @ Ef)
        kc = np.linalg.norm(md.Dg @ P, axis=0) > 0
        s.P = P[:, kc]
        s.Bc = R @ B @ s.P
        s.Dc = np.linalg.qr(md.Dg @ s.P, mode='r')
        mc = len(R)
        own = {x: a for a in range(mc) for x in cset[a]}
        ce = sorted({(min(own[x], own[y]), max(own[x], own[y])) for x, y in edges if own[x] != own[y]})
        t0, _ = closing({a: cw[a] for a in range(mc)}, ce, mc, {a: a for a in range(mc)})
        s.nsets = len(t0)
        Q0 = np.linalg.svd(t0)[2][len(t0):]
        s.Y0, s.T0, nc0, rk0, sv0 = local(s.Dc, s.Bc, Q0, cut)
        s.cutn += nc0; s.last_short = mc - len(t0) - rk0; s.last_sv = float(sv0[rk0 - 1] / sv0[0]) if rk0 else 0.0
        s.TR = Tt + s.P @ (s.T0 @ (R @ (np.eye(m) - B @ Tt)))

    def start(s, G):
        md = s.md
        U = s.TR @ G
        return U + s.TR @ (G - md.pj(md.B @ U))

    def cycle(s, b):
        K = s.md.K; x = np.zeros_like(b)
        for C, Y, _, _ in s.patch:
            x[C] += Y @ (Y.T @ (b[C] - K[C] @ x))
        x += s.P @ (s.Y0 @ (s.Y0.T @ (s.P.T @ (b - K @ x))))
        for C, Y, _, _ in s.patch[::-1]:
            x[C] += Y @ (Y.T @ (b[C] - K[C] @ x))
        return x


class Whole:
    """cycle for A = K + r B'B: whole patch solves on the same supports, same coarse functions"""

    def __init__(s, lv, r, cut=1e-12, dtype=np.float64, drop_level=None, fdtype=None):
        md = lv.md; s.lv, s.r = lv, r
        s.A = (md.K + r * md.B.T @ md.B).astype(dtype)
        adt = dtype; dtype = fdtype or dtype
        s.W, s.cutn = [], 0
        sq = np.sqrt(r)
        for C, _, rows, A in lv.patch:
            Ar = np.concatenate([sq * md.B[np.ix_(rows, C)], A]) if r else A
            s.W.append((C, s.pinv(Ar, cut).astype(dtype)))
        Ar = np.concatenate([sq * lv.Bc, lv.Dc]) if r else lv.Dc
        s.W0 = s.pinv(Ar, cut).astype(dtype); s.P = lv.P.astype(adt)
        if fdtype is not None:
            s.W = [(C, W.astype(adt)) for C, W in s.W]; s.W0 = s.W0.astype(adt)      # rounded to single, used in double
        s.drop = drop_level

    def pinv(s, Ar, cut):
        c = np.linalg.norm(Ar, axis=0); c = 1 / np.where(c > 0, c, 1)
        _, sa, Vt = np.linalg.svd(Ar * c, full_matrices=False)
        k = sa > cut * sa[0]; s.cutn += int((~k).sum())
        return c[:, None] * (Vt[k].T / sa[k])

    def cycle(s, b):
        A = s.A; x = np.zeros_like(b)
        if s.drop != 'fine':
            for C, W in s.W:
                x[C] += W @ (W.T @ (b[C] - A[C] @ x))
        if s.drop != 'coarse':
            x += s.P @ (s.W0 @ (s.W0.T @ (s.P.T @ (b - A @ x))))
        if s.drop != 'fine':
            for C, W in s.W[::-1]:
                x[C] += W @ (W.T @ (b[C] - A[C] @ x))
        return x


RN = 100.0

class Seen:
    """measures for every solver: whole residual (penalty 100 in the norm), rows left, three reads of the 3 x 3 matrix against the reference"""

    def __init__(s, md, Ud, pd, Ds, lv=None, stop=1e-10):
        s.md, s.Ds, s.h, s.stop, s.lv = md, Ds, [], stop, lv
        s.f = md.F + RN * md.B.T @ md.G
        s.nf = np.sqrt((s.f**2).sum(0) + (md.G**2).sum(0)); s.nD = np.linalg.norm(Ds)
        s.DUd = md.Dg @ Ud; s.nU = np.linalg.norm(s.DUd, axis=0); s.nG = np.linalg.norm(md.G, axis=0)

    def __call__(s, U, p):
        md = s.md; U = U.astype(np.float64); p = md.pj(p.astype(np.float64))
        DU = md.Dg @ U; BU = md.B @ U
        gq = md.G - md.pj(BU)
        q = s.f - md.Dg.T @ DU - RN * md.B.T @ BU - md.B.T @ p
        whole = float((np.sqrt((q**2).sum(0) + (gq**2).sum(0)) / s.nf).max())
        rows = float((np.linalg.norm(gq, axis=0) / s.nG).max())
        E = md.D0 - md.F.T @ U; E = E - U.T @ md.F + DU.T @ DU; E = 0.5 * (E + E.T)
        qq = -p.T @ gq
        Em = E + qq + qq.T
        e = lambda X: float(np.linalg.norm(X - s.Ds) / s.nD)
        und = lambda X: float(np.linalg.eigvalsh(X - s.Ds)[0] / s.nD) if np.isfinite(X).all() else float('nan')
        rec = [whole, rows, e(E), e(Em), e(md.D0 - md.F.T @ U - md.G.T @ p), float((np.linalg.norm(DU - s.DUd, axis=0) / s.nU).max()), und(E), und(Em)]
        if s.lv is not None:                         # read at the iterate put back on the rows by the tree
            U2 = U + s.lv.TR @ gq
            DU2 = md.Dg @ U2; E2 = md.D0 - md.F.T @ U2; E2 = E2 - U2.T @ md.F + DU2.T @ DU2; E2 = 0.5 * (E2 + E2.T)
            g2 = md.G - md.pj(md.B @ U2)
            rec += [e(E2), und(E2), float((np.linalg.norm(g2, axis=0) / s.nG).max())]
        s.h.append(rec)
        return whole < s.stop

KEYS = ['whole', 'rows', 'energy_read', 'multiplier_read', 'reaction_read', 'energy_error', 'under_energy', 'under_multiplier', 'tree_read', 'under_tree', 'rows_tree']


def direct(md, rounds=30):
    """reference: dense pivoted solve of the bordered system with penalty 100, refined with extended-precision residuals"""
    import scipy.linalg as sla
    n, m = md.n, md.m; B = md.B
    A = md.K + RN * B.T @ B
    sc = 1 / np.sqrt(np.diag(A))
    Mx = np.zeros((n + m, n + m))
    Mx[:n, :n] = A * sc[:, None] * sc; Mx[:n, n:] = sc[:, None] * B.T; Mx[n:, :n] = B * sc; Mx[n:, n:] = -np.outer(md.one, md.one)
    lu = sla.lu_factor(Mx)
    rhs = np.concatenate([sc[:, None] * (md.F + RN * B.T @ md.G), md.G])
    L = np.longdouble; ML, bL = Mx.astype(L), rhs.astype(L)
    x = sla.lu_solve(lu, rhs).astype(L); best = None
    for _ in range(rounds):
        res = bL - ML @ x
        nr = float(np.abs(res).max() / np.abs(bL).max())
        if best is not None and nr > 0.5 * best: break
        best = nr
        x = x + sla.lu_solve(lu, res.astype(np.float64)).astype(L)
    x = x.astype(np.float64)
    return sc[:, None] * x[:n], md.pj(x[n:]), best


def reads(md, U, p):
    DU = md.Dg @ U
    E = md.D0 - md.F.T @ U - U.T @ md.F + DU.T @ DU
    q = -p.T @ (md.G - md.pj(md.B @ U))
    return 0.5 * (E + E.T) + q + q.T, md.D0 - md.F.T @ U - md.G.T @ p


def inrows(md, lv, see, limit=60):
    """block conjugate gradients on the rows' affine set, tree start, kernel cycle"""
    U = lv.start(md.G); Q = None; t0 = None
    for k in range(limit + 1):
        rr = md.F - md.K @ U
        p = md.pj(lv.TR.T @ rr); rr = rr - md.B.T @ p
        if see(U, p) or k == limit: break
        Z = lv.cycle(rr); t = (rr * Z).sum(0)
        if t0 is None: t0 = t
        if (t < 1e-24 * t0).all(): break
        if Q is not None:
            for _ in range(2): Z = Z - Q @ (Q.T @ (md.K @ Z))
        Z = Z / np.linalg.norm(md.Dg @ Z, axis=0)
        try:
            Rr = np.linalg.qr(md.Dg @ Z, mode='r'); Q = Z @ np.linalg.inv(Rr)
        except np.linalg.LinAlgError:
            break
        if not np.isfinite(Q).all(): break
        U = U + Q @ (Q.T @ rr)
    return U, p


def alcg(md, wh, see, limit=240, drop=1e-3, F=None, G=None, outer='multiplier'):
    """multiplier iteration on A = K + r B'B; each solve by conjugate gradients with the cycle until its own residual has fallen by drop. Returns steps and rounds."""
    r = wh.r; dt = wh.A.dtype.type
    F = md.F if F is None else F; G = md.G if G is None else G
    B = md.B.astype(dt); F = F.astype(dt); G = G.astype(dt)
    U = np.zeros_like(F); p = np.zeros_like(G)
    b = F + dt(r) * (B.T @ G)
    n = rounds = 0
    see(U, p)
    while n < limit:
        rounds += 1
        q = b - B.T @ p - wh.A @ U
        z = wh.cycle(q); rz = rz0 = (q * z).sum(0); d = z
        while n < limit:
            Ad = wh.A @ d
            den = (d * Ad).sum(0); a = rz / np.where(den != 0, den, 1)
            U = U + d * a; q = q - Ad * a; n += 1
            if see(U, p + dt(r) * md.pj(B @ U - G).astype(dt)):
                return U, p, n, rounds
            z = wh.cycle(q); new = (q * z).sum(0)
            if (new < drop**2 * rz0).all() or not np.isfinite(new).all(): break
            d = z + d * (new / np.where(rz != 0, rz, 1)); rz = new
        p = p + dt(r) * md.pj(B @ U - G).astype(dt)
        if not np.isfinite(U).all(): break
    return U, p, n, rounds


def first(h, k, tol):
    v = [x[k] for x in h]; n = None
    for i in range(len(v) - 1, -1, -1):
        if not v[i] < tol: break
        n = i
    return n


def schur(md):
    """singular values of B A^-1/2 on the complement of the constant: their squares are the values of B K^-1 B'"""
    import scipy.linalg as sla
    sc = 1 / np.sqrt(np.diag(md.K))
    w, V = np.linalg.eigh(md.K * sc[:, None] * sc)
    w = np.maximum(w, 1e-300)
    X = (md.B * sc) @ (V / np.sqrt(w))
    sv = np.linalg.svd(X, compute_uv=False)
    return sv**2, float(w[0] / w[-1])


def aldual(md, wh, see, limit=240, drop=1e-6):
    """conjugate gradients on the multipliers (operator B A^-1 B'), each product one solve with A by conjugate gradients with the cycle to drop; steps = all inner steps"""
    r = wh.r; B = md.B; n = [0]

    def solve(q0):
        x = np.zeros_like(q0); q = q0.copy(); z = wh.cycle(q); rz = rz0 = (q * z).sum(0); d = z
        while n[0] < limit:
            Ad = wh.A @ d; den = (d * Ad).sum(0); a = rz / np.where(den != 0, den, 1)
            x = x + d * a; q = q - Ad * a; n[0] += 1
            z = wh.cycle(q); new = (q * z).sum(0)
            if (new < drop**2 * rz0).all() or not np.isfinite(new).all(): break
            d = z + d * (new / np.where(rz != 0, rz, 1)); rz = new
        return x
    p = np.zeros_like(md.G)
    U = solve(md.F + r * (B.T @ md.G)); rounds = 1
    g = md.pj(B @ U - md.G); d = g; gg = (g * g).sum(0)
    if see(U, p + r * g): return U, p, n[0], rounds
    while n[0] < limit:
        V = solve(B.T @ d); Sd = md.pj(B @ V); rounds += 1
        den = (d * Sd).sum(0); al = gg / np.where(den != 0, den, 1)
        p = p + d * al; U = U - V * al; g = g - Sd * al
        if see(U, p + r * md.pj(B @ U - md.G)): break
        new = (g * g).sum(0); d = g + d * (new / np.where(gg != 0, gg, 1)); gg = new
    return U, p, n[0], rounds
