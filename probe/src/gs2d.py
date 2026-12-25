"""2-D model: Q2 lattice functions times a linear wall distance, nested refined squares
with hanging nodes, strain energy, three rows a leaf (1, x, y) written by parts.
Tests a start that meets all rows: one scalar solve for the mean rows, then each
leaf's own functions for its first moments.  Own code, nothing copied."""
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import cholesky, solve_triangular, cho_factor, cho_solve

GX, GW = leggauss(6)
GX = (GX + 1) / 2
GW = GW / 2


def l3(t):
    return np.array([(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)])


def dl3(t):
    return np.array([4 * t - 3, 4 - 8 * t, 4 * t - 1])


class Model:
    def __init__(self, N, L, regs, V, theta, d, boxwrite=True, throat=None):
        self.boxwrite = boxwrite
        self.throat = throat
        # regs: for k = 1..L a rectangle (x0, y0, x1, y1) in units of h / 2^(L+1)
        self.N, self.L, self.U = N, L, 2 ** (L + 1)
        self.regs = regs
        self.V = np.array(V, float)
        self.n = np.array([np.cos(theta), np.sin(theta)])
        self.d = d
        self.nodes = {}
        self.args = (N, L, regs, V, theta, d)
        self.kw = dict(throat=throat)
        self.build()

    # ---- geometry
    def rel(self, X, Y):
        return np.array([X / self.U - self.V[0], Y / self.U - self.V[1]])

    def walls(self, yc):
        """The walls (normal, offset) seen from a cell whose centre has height yc above V:
        fluid where offset - normal . x > 0 for all of them; the weight is their product."""
        if self.throat is None:
            return [(self.n, self.d)]
        beta, l, cx = self.throat[:3]
        sb, cb = np.sin(beta), np.cos(beta)
        sg = -1.0 if yc > 0 else 1.0
        w = [(np.array([-sb, sg * cb]), (l / 2 - cx) * sb), (np.array([sb, sg * cb]), (cx + l / 2) * sb)]
        return w[:1] if len(self.throat) > 3 else w   # a fourth entry: the left wedge alone

    def clip(self, pts, walls):
        for n, d in walls:
            out = []
            m = len(pts)
            sv = [d - p @ n for p in pts]
            for i in range(m):
                p, q, sp, sq = pts[i], pts[(i + 1) % m], sv[i], sv[(i + 1) % m]
                if sp > 0:
                    out.append(p)
                    if sq < 0:
                        out.append(p + (sp / (sp - sq)) * (q - p))
                elif sq > 0:
                    out.append(q + (sq / (sq - sp)) * (p - q))
            pts = out
            if len(pts) < 3:
                break
        return pts

    def wetseg(self, p, q, walls):
        a, b = p, q
        for n, d in walls:
            sp, sq = d - a @ n, d - b @ n
            if sp <= 0 and sq <= 0:
                return None
            if sp > 0 and sq > 0:
                continue
            if sp > 0:
                b = a + (sp / (sp - sq)) * (b - a)
            else:
                a = b + (sq / (sq - sp)) * (a - b)
        return a, b

    def inreg(self, k, X0, Y0, W):
        if k > self.L:
            return False
        x0, y0, x1, y1 = self.regs[k - 1]
        return x0 <= X0 and X0 + W <= x1 and y0 <= Y0 and Y0 + W <= y1

    # ---- unknowns
    def nid(self, X, Y):
        return self.nodes.setdefault((X, Y), len(self.nodes))

    def resolve(self, X, Y, K):
        NU = self.N * self.U
        if X == 0 or Y == 0 or X == NU or Y == NU:
            return {}
        if K >= 1:
            x0, y0, x1, y1 = self.regs[K - 1]
            Wc = 2 ** (self.L + 2 - K)
            par = None
            if (X == x0 or X == x1) and y0 <= Y <= y1 and Y % (Wc // 2):
                b = (Y // Wc) * Wc
                par = [(X, b), (X, b + Wc // 2), (X, b + Wc)]
                pos = (Y - b) / Wc
            elif (Y == y0 or Y == y1) and x0 <= X <= x1 and X % (Wc // 2):
                b = (X // Wc) * Wc
                par = [(b, Y), (b + Wc // 2, Y), (b + Wc, Y)]
                pos = (X - b) / Wc
            if par is not None:
                wts = (0.375, 0.75, -0.125) if pos == 0.25 else (-0.125, 0.75, 0.375)
                assert pos in (0.25, 0.75)
                out = {}
                for (PX, PY), wt in zip(par, wts):
                    for k2, v2 in self.resolve(PX, PY, K - 1).items():
                        out[k2] = out.get(k2, 0.0) + wt * v2
                return out
        return {self.nid(X, Y): 1.0}

    # ---- leaves
    def build(self):
        L, U, N = self.L, self.U, self.N
        leaves = []
        for K in range(L + 1):
            W = 2 ** (L + 1 - K)
            if K == 0:
                rx = (0, 0, N * U, N * U)
            else:
                rx = self.regs[K - 1]
            for X0 in range(rx[0], rx[2], W):
                for Y0 in range(rx[1], rx[3], W):
                    if self.inreg(K + 1, X0, Y0, W):
                        continue
                    c = [self.rel(X0, Y0), self.rel(X0 + W, Y0), self.rel(X0 + W, Y0 + W), self.rel(X0, Y0 + W)]
                    wl = self.walls((Y0 + W / 2) / U - self.V[1])
                    poly = self.clip(c, wl)
                    if len(poly) < 3:
                        continue
                    P = np.array(poly)
                    area = 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - P[:, 1] * np.roll(P[:, 0], -1))
                    if not area > 0:
                        continue
                    leaves.append(dict(K=K, X0=X0, Y0=Y0, W=W, P=P, area=area, walls=wl))
        self.leaves = leaves
        for lf in leaves:
            lf['G'] = [self.resolve(lf['X0'] + a * lf['W'] // 2, lf['Y0'] + b * lf['W'] // 2, lf['K'])
                       for a in range(3) for b in range(3)]
        self.nn = len(self.nodes)
        nd = 2 * self.nn
        nl = len(leaves)
        self.index = {(lf['K'], lf['X0'], lf['Y0']): i for i, lf in enumerate(leaves)}
        K_ = np.zeros((nd, nd))
        Bf = np.zeros((3 * nl, nd))   # face parts
        Bv = np.zeros((3 * nl, nd))   # volume parts
        Bd = np.zeros((3 * nl, nd))   # the same rows as volume integrals of q div u (control)
        supp = [set() for _ in range(self.nn)]
        self.segs = {}
        self.edges = []
        self.hang = []     # (coarse leaf, [(fine leaf, key)...]) for each coarse face with fine parts
        self.patches = set()
        self.roots = []
        for i, lf in enumerate(leaves):
            Gl = np.zeros((9, self.nn))
            for j, g in enumerate(lf['G']):
                for k2, v2 in g.items():
                    Gl[j, k2] = v2
                    supp[k2].add(i)
            lf['Gl'] = Gl
        for i, lf in enumerate(leaves):
            lf['ownloc'] = [j for j, g in enumerate(lf['G']) if len(g) == 1 and len(supp[list(g)[0]]) == 1]
            self.ownbox(lf)
            self.leaf_mats(i, lf, K_, Bf, Bv, Bd)
        self.supp = supp
        own = np.zeros(nd, bool)
        ownof = -np.ones(nd, int)
        for k2 in range(self.nn):
            if len(supp[k2]) == 1:
                own[2 * k2:2 * k2 + 2] = True
                ownof[2 * k2:2 * k2 + 2] = list(supp[k2])[0]
        self.own, self.ownof = own, ownof
        self.own_face_max = np.abs(Bf[:, own]).max() if own.any() else 0.0
        Bf[:, own] = 0.0
        self.K = K_
        self.B = Bf + Bv
        self.Bd = Bd
        self.nl = nl

    def ownbox(self, lf):
        """Own functions written in the piece's box: Bernstein polynomials of the box times a
        factor for each face whose three nodes are all shared; point conditions for the rest."""
        h = lf['W'] / self.U
        x0 = self.rel(lf['X0'], lf['Y0'])
        a = lf['P'].min(0)
        l = lf['P'].max(0) - a
        ownloc = lf['ownloc']
        isown = [j in ownloc for j in range(9)]
        f1 = []
        for d in range(2):
            lo = all(not isown[(0 * 3 + b) if d == 0 else (b * 3 + 0)] for b in range(3))
            hi = all(not isown[(2 * 3 + b) if d == 0 else (b * 3 + 2)] for b in range(3))
            f1.append((2 - lo - hi, lo, hi))
        lf['box'] = (x0, h, a, l, f1)
        cand = [(i, j) for i in range(f1[0][0] + 1) for j in range(f1[1][0] + 1)]
        if len(cand) == len(ownloc):
            C = np.eye(len(cand))
        else:
            rows = []
            for j in range(9):
                if isown[j]:
                    continue
                aa, bb = j // 3, j % 3
                if (aa == 0 and f1[0][1]) or (aa == 2 and f1[0][2]) or (bb == 0 and f1[1][1]) or (bb == 2 and f1[1][2]):
                    continue
                x = x0 + h * np.array([aa / 2, bb / 2])
                v = np.array([self.box1(lf, 0, i, x[0])[0] * self.box1(lf, 1, k, x[1])[0] for i, k in cand])
                rows.append(v / np.linalg.norm(v))
            assert len(cand) - len(rows) == len(ownloc), (len(cand), len(rows), len(ownloc))
            C = np.linalg.svd(np.array(rows))[2][len(rows):]
        lf['cand'], lf['C'] = cand, C

    def box1(self, lf, d, i, x):
        x0, h, a, l, f1 = lf['box']
        deg, lo, hi = f1[d]
        t = (x - a[d]) / l[d]
        if deg == 2:
            v, dv = [((1 - t) ** 2, -2 * (1 - t)), (2 * t * (1 - t), 2 - 4 * t), (t * t, 2 * t)][i]
        elif deg == 1:
            v, dv = [(1 - t, -1.0), (t, 1.0)][i]
        else:
            v, dv = 1.0, 0.0
        dv = dv / l[d]
        if lo:
            c = a[d] + l[d] - x0[d]
            v, dv = v * (x - x0[d]) / c, dv * (x - x0[d]) / c + v / c
        if hi:
            c = x0[d] + h - a[d]
            v, dv = v * (x0[d] + h - x) / c, dv * (x0[d] + h - x) / c - v / c
        return v, dv

    def basis(self, lf, x):
        h = lf['W'] / self.U
        x0 = self.rel(lf['X0'], lf['Y0'])
        t = (x - x0) / h
        a, b = l3(t[0]), l3(t[1])
        da, db = dl3(t[0]) / h, dl3(t[1]) / h
        phi = np.array([a[i] * b[j] for i in range(3) for j in range(3)])
        gx = np.array([da[i] * b[j] for i in range(3) for j in range(3)])
        gy = np.array([a[i] * db[j] for i in range(3) for j in range(3)])
        if self.boxwrite and lf['ownloc']:
            f = [[self.box1(lf, d, i, x[d]) for i in range(lf['box'][4][d][0] + 1)] for d in range(2)]
            cv = np.array([f[0][i][0] * f[1][k][0] for i, k in lf['cand']])
            cx = np.array([f[0][i][1] * f[1][k][0] for i, k in lf['cand']])
            cy = np.array([f[0][i][0] * f[1][k][1] for i, k in lf['cand']])
            for m_, j in enumerate(lf['ownloc']):
                phi[j], gx[j], gy[j] = lf['C'][m_] @ cv, lf['C'][m_] @ cx, lf['C'][m_] @ cy
        sv = [d - x @ n for n, d in lf['walls']]
        w = np.prod(sv)
        gw = np.zeros(2)
        for i, (n, d) in enumerate(lf['walls']):
            gw -= n * np.prod([sv[j] for j in range(len(sv)) if j != i])
        return w * phi, gw[0] * phi + w * gx, gw[1] * phi + w * gy

    def leaf_mats(self, i, lf, K_, Bf, Bv, Bd):
        P, Gl = lf['P'], lf['Gl']
        a = P.min(0)
        l = P.max(0) - a
        pts, wts = [], []
        for k in range(1, len(P) - 1):
            A, Bp, C = P[0], P[k], P[k + 1]
            J = abs((Bp[0] - A[0]) * (C[1] - A[1]) - (Bp[1] - A[1]) * (C[0] - A[0]))
            for xi, wx in zip(GX, GW):
                for et, we in zip(GX, GW):
                    pts.append(A + xi * (Bp - A) + xi * et * (C - Bp))
                    wts.append(wx * we * xi * J)
        wts = np.array(wts)
        vals = [self.basis(lf, x) for x in pts]
        S = np.array([v[0] for v in vals])
        GXv = np.array([v[1] for v in vals])
        GYv = np.array([v[2] for v in vals])
        area = wts.sum()
        m = (np.array(pts) - a).T @ wts / area / l
        lf['a'], lf['l'], lf['m'] = a, l, m
        r2 = np.sqrt(2.0)
        sw = np.sqrt(wts)[:, None]
        Z = np.zeros_like(S)
        Dl = np.vstack([np.hstack([r2 * GXv, Z]), np.hstack([Z, r2 * GYv]), np.hstack([GYv, GXv])]) * np.vstack([sw, sw, sw])
        # local order: 9 x-components then 9 y-components; global: 2 * node + comp
        G2 = np.zeros((18, 2 * self.nn))
        G2[:9, 0::2] = Gl
        G2[9:, 1::2] = Gl
        lf['G2'] = G2
        DG = Dl @ G2
        K_ += DG.T @ DG
        self.roots.append(np.linalg.qr(Dl, mode='r') @ G2)
        q = [(np.array(pts)[:, k] - a[k]) / l[k] - m[k] for k in range(2)]
        # volume parts of rows x, y:  - integral of u_k / l_k
        for k in range(2):
            loc = np.zeros(18)
            loc[9 * k:9 * k + 9] = -(wts @ S) / l[k]
            Bv[3 * i + 1 + k] += loc @ G2
        # control: rows as integrals of q div u
        div = np.hstack([GXv, GYv])
        Bd[3 * i] += (wts @ div) @ G2
        for k in range(2):
            Bd[3 * i + 1 + k] += ((wts * q[k]) @ div) @ G2
        # faces
        X0, Y0, W, K = lf['X0'], lf['Y0'], lf['W'], lf['K']
        for dax in range(2):
            for side in range(2):
                fixed = (X0, Y0)[dax] + side * W
                T0 = (Y0, X0)[dax]
                # is the neighbour across finer?
                nb = [X0, Y0]
                nb[dax] = fixed if side else fixed - W
                fine = self.inreg(K + 1, nb[0], nb[1], W)
                parts = [(T0, T0 + W // 2), (T0 + W // 2, T0 + W)] if fine else [(T0, T0 + W)]
                sign = 1.0 if side else -1.0
                wet_any = False
                hl = []
                for Ta, Tb in parts:
                    pa = self.rel(fixed, Ta) if dax == 0 else self.rel(Ta, fixed)
                    pb = self.rel(fixed, Tb) if dax == 0 else self.rel(Tb, fixed)
                    ws = self.wetseg(pa, pb, lf['walls'])
                    if ws is None:
                        continue
                    ln = np.linalg.norm(ws[1] - ws[0])
                    if not ln > 0:
                        continue
                    wet_any = True
                    xs = [ws[0] + g * (ws[1] - ws[0]) for g in GX]
                    sv = np.array([self.basis(lf, x)[0] for x in xs])
                    wq = GW * ln
                    key = (dax, fixed, Ta, Tb)
                    if key in self.segs:
                        f0, other = self.segs[key][:2]
                        self.segs[key].append(i)
                        self.edges.append((other, i))
                    else:
                        loc = np.zeros(18)
                        loc[9 * dax:9 * dax + 9] = wq @ sv
                        f0 = loc @ G2
                        self.segs[key] = [f0, i]
                    hl.append(key)
                    Bf[3 * i] += sign * f0
                    for k in range(2):
                        qq = np.array([(x[k] - a[k]) / l[k] - m[k] for x in xs])
                        loc = np.zeros(18)
                        loc[9 * dax:9 * dax + 9] = (wq * qq) @ sv
                        Bf[3 * i + 1 + k] += sign * (loc @ G2)
                if fine and len(hl) > 0:
                    self.hang.append((i, sign, hl))
                if wet_any:
                    loc_nodes = [(side * 2) * 3 + b for b in range(3)] if dax == 0 else [a_ * 3 + side * 2 for a_ in range(3)]
                    dofs = set()
                    for j in loc_nodes:
                        for k2 in lf['G'][j]:
                            dofs.add(2 * k2 + dax)
                    if dofs:
                        self.patches.add(frozenset(dofs))


class Start:
    """The start under test, in unknowns scaled to unit energy diagonal."""

    def __init__(self, M, variant='J', wrong=False, coupled=False):
        self.M = M
        dg = np.sqrt(np.diag(M.K))
        assert (dg > 0).all()
        self.dg = dg
        Kh = M.K / dg[:, None] / dg[None, :]
        Bh = M.B / dg[None, :]
        self.Kh, self.Bh = Kh, Bh
        nl, nd = M.nl, len(dg)
        self.i0 = np.arange(0, 3 * nl, 3)
        self.im = np.array([j for j in range(3 * nl) if j % 3])
        phi = ~M.own
        B0 = Bh[self.i0] * phi[None, :]
        assert np.abs(Bh[self.i0][:, M.own]).max() == 0
        # the local symmetric positive definite map on the shared functions
        if variant == 'J':
            Minv = np.diag(phi.astype(float))
        else:
            Minv = np.zeros((nd, nd))
            for p in M.patches:
                ix = np.array(sorted(p))
                Minv[np.ix_(ix, ix)] += np.linalg.inv(Kh[np.ix_(ix, ix)])
        self.Minv = Minv
        B0s = B0.copy()
        if wrong:   # planted: a coarse face with fine parts counted once (equal shares to the parts)
            raw = M.B[self.i0].copy()
            for (ci, sign, keys) in M.hang:
                if len(keys) < 2:
                    continue
                fs = [M.segs[k][0] for k in keys]
                mean = sum(fs) / len(fs)
                for k, f in zip(keys, fs):
                    if len(M.segs[k]) < 3:
                        continue
                    fl = M.segs[k][2]
                    # the fine leaf's row holds -sign * f ; replace f by the mean
                    raw[fl] += -sign * (mean - f)
            B0s = raw / dg[None, :] * phi[None, :]
        self.B0s = B0s
        S = B0s @ Minv @ B0s.T
        self.g = int(np.argmax([lf['area'] for lf in M.leaves]))
        keep = np.array([j for j in range(nl) if j != self.g])
        self.keep = keep
        Sk = S[np.ix_(keep, keep)]
        self.sd = np.sqrt(np.diag(Sk))
        Sn = Sk / self.sd[:, None] / self.sd[None, :]
        self.condS = np.linalg.cond(Sn)
        self.offpos = (Sn - np.diag(np.diag(Sn))).max()
        try:
            self.cf = cho_factor(Sn)
        except Exception:
            self.cf = None   # reported by the caller; nothing is repaired
        # first moments: each leaf's own functions
        self.own_ix, self.Q, self.Koo_cf, self.Kos, self.Rm = [], [], [], [], []
        self.coupled = coupled
        for i in range(nl):
            ix = np.where(M.ownof == i)[0]
            Koo = Kh[np.ix_(ix, ix)]
            cf = cho_factor(Koo)
            R = Bh[3 * i + 1:3 * i + 3][:, ix]
            KR = cho_solve(cf, R.T)
            Sm = R @ KR
            self.own_ix.append(ix)
            self.Q.append((KR, np.linalg.inv(Sm)))
            self.Koo_cf.append(cf)
            self.Kos.append(Kh[ix])
            self.Rm.append(R)

    def mean_hp(self, g0, prec=50):
        """The mean stage alone in 50-digit decimal arithmetic (metric J): S, its solve and
        B0' lam; the result is rounded to doubles.  Everything else stays in doubles."""
        from decimal import Decimal, getcontext
        getcontext().prec = prec
        keep = list(self.keep)
        rows = [{int(j): Decimal(float(self.B0s[i, j])) for j in np.nonzero(self.B0s[i])[0]} for i in keep]
        n = len(keep)
        A = [[Decimal(0)] * n for _ in range(n)]
        for a in range(n):
            for b in range(a, n):
                ra, rb = (rows[a], rows[b]) if len(rows[a]) < len(rows[b]) else (rows[b], rows[a])
                v = sum((x * rb[j] for j, x in ra.items() if j in rb), Decimal(0))
                A[a][b] = A[b][a] = v
        y = [Decimal(float(x)) for x in g0[self.keep]]
        # elimination without pivoting (the matrix is symmetric positive definite)
        for k in range(n):
            pk = A[k][k]
            for i in range(k + 1, n):
                if A[i][k] != 0:
                    f = A[i][k] / pk
                    for j in range(k, n):
                        A[i][j] -= f * A[k][j]
                    y[i] -= f * y[k]
        lam = [Decimal(0)] * n
        for k in range(n - 1, -1, -1):
            lam[k] = (y[k] - sum((A[k][j] * lam[j] for j in range(k + 1, n)), Decimal(0))) / A[k][k]
        u = np.zeros(self.B0s.shape[1])
        acc = {}
        for a in range(n):
            for j, x in rows[a].items():
                acc[j] = acc.get(j, Decimal(0)) + x * lam[a]
        for j, v in acc.items():
            u[j] = float(v)
        return u

    def apply(self, g, hp=False):
        M = self.M
        g0 = g[self.i0]
        if hp:
            u = self.mean_hp(g0)
        else:
            lam = np.zeros(M.nl)
            lam[self.keep] = cho_solve(self.cf, g0[self.keep] / self.sd) / self.sd
            u = self.Minv @ (self.B0s.T @ lam)
        r = g[self.im] - self.Bh[self.im] @ u
        for i in range(M.nl):
            ix = self.own_ix[i]
            KR, Si = self.Q[i]
            ri = r[2 * i:2 * i + 2]
            if self.coupled:
                z = cho_solve(self.Koo_cf[i], self.Kos[i] @ u)
                mu = Si @ (ri + self.Rm[i] @ z)
                u[ix] += KR @ mu - z
            else:
                u[ix] += KR @ (Si @ ri)
        return u

    def applyT(self, f):
        """The transpose of apply (plain first-moment step), written out step by step."""
        M = self.M
        p = np.zeros(3 * M.nl)
        f1 = f.copy()
        for i in range(M.nl):
            ix = self.own_ix[i]
            KR, Si = self.Q[i]
            pm = Si.T @ (KR.T @ f[ix])
            p[3 * i + 1:3 * i + 3] = pm
        f1 = f1 - self.Bh[self.im].T @ p[self.im]
        f1[M.own] = 0.0
        t = self.B0s @ (self.Minv @ f1)
        lam = np.zeros(M.nl)
        lam[self.keep] = cho_solve(self.cf, t[self.keep] / self.sd) / self.sd
        p[self.i0] = lam
        return p


def reference(st, g):
    """Least-energy field meeting all rows but the fixed leaf's mean row; returns energy, strengths."""
    M = st.M
    Lc = cholesky(st.Kh, lower=True)
    X = solve_triangular(Lc, st.Bh.T, lower=True)
    strength = np.sqrt((X * X).sum(0))
    keep = np.array([j for j in range(3 * M.nl) if j != 3 * st.g])
    Xk = X[:, keep] / strength[keep]
    Sc = Xk.T @ Xk
    mu = np.linalg.solve(Sc, g[keep] / strength[keep])
    uh = solve_triangular(Lc.T, Xk @ mu, lower=False)
    return uh, strength, np.linalg.cond(Sc)


def measures(st, g, u, strength):
    """Rows left: (a) each row over its own strength, worst over the worst datum;
    (b) each row over the size of the terms that cancel in it (rounding's own scale)."""
    r = st.Bh @ u - g
    a = np.abs(r / strength).max() / np.abs(g / strength).max()
    b = (np.abs(r) / (np.abs(st.Bh) @ np.abs(u) + np.abs(g))).max()
    return a, b


def make(N, L, case, theta, d):
    """Geometry cases.  Box N = 6.  Region 1 = coarse cells 1..4 (both ways); region 2 = its middle quarter."""
    U = 2 ** (L + 1)
    regs = []
    if L >= 1:
        regs.append((1 * U, 1 * U, 5 * U, 5 * U))
    if L >= 2:
        regs.append((2 * U, 2 * U, 4 * U, 4 * U))
    if L >= 3:
        regs.append((5 * U // 2, 5 * U // 2, 7 * U // 2, 7 * U // 2))
    if case == 'centre':
        return Model(N, 0, [], (N / 2, N / 2), theta, d)
    V = {'fine': (3.0, 3.0),        # a vertex of the finest cells, inside the finest region
         'corner_if': (5.0, 3.0),   # a level-0 cell corner on the surface of region 1
         'mid_if': (5.0, 2.5),      # a level-0 face's mid node on that surface: a corner of two fine cells
         'hang_if': (5.0, 2.75),    # a hanging node there (L >= 1)
         'mid_if2': (4.0, 3.25),    # a level-1 face's mid node on the surface of region 2 (L = 2)
         }[case]
    return Model(N, L, regs, V, theta, d)


def data(st, kind, seed=0):
    M = st.M
    nd = len(st.dg)
    if kind == 'white':
        z = np.random.default_rng(seed).standard_normal(nd)
        return st.Bh @ z
    # rows of (wall distance) x (a smooth polynomial): taken in the nodal writing, where the
    # coefficients are point values; the rows of a field do not depend on the writing
    if kind == 'forced':
        up = [(lf['area'] if lf['Y0'] / M.U > M.V[1] else 0) for lf in M.leaves]
        dn = [(lf['area'] if lf['Y0'] / M.U < M.V[1] else 0) for lf in M.leaves]
        g = np.zeros(3 * M.nl)
        g[3 * int(np.argmax(up))] = 1.0
        g[3 * int(np.argmax(dn))] = -1.0
        return g
    M2 = Model(*M.args, boxwrite=False, **M.kw)
    assert M2.nodes == M.nodes
    z = np.zeros(nd)
    for (X, Y), k in M.nodes.items():
        x, y = X / M.U, Y / M.U
        z[2 * k] = 1 + 0.3 * x - 0.2 * y + 0.05 * x * y
        z[2 * k + 1] = 0.5 - 0.1 * x + 0.4 * y - 0.03 * x * x
    return M2.B @ z


def reference_qr(st, g, cols=None, rows=None):
    """Least-energy field meeting the rows, through the root of the energy and orthogonal
    factors only (no product D'D is solved with).  cols, rows: restrict the unknowns and the rows."""
    M = st.M
    nd = len(st.dg)
    cols = np.arange(nd) if cols is None else cols
    rows = np.array([j for j in range(3 * M.nl) if j != 3 * st.g]) if rows is None else rows
    D = np.vstack(M.roots)[:, cols] / st.dg[cols]
    B = st.Bh[np.ix_(rows, cols)]
    B = B / np.linalg.norm(B, axis=1)[:, None]
    gg = g[rows] / np.linalg.norm(st.Bh[np.ix_(rows, cols)], axis=1)
    Q, R = np.linalg.qr(B.T, mode='complete')
    m = len(rows)
    up = Q[:, :m] @ solve_triangular(R[:m].T, gg, lower=True)
    Z = Q[:, m:]
    c = np.linalg.lstsq(D @ Z, -D @ up, rcond=None)[0]
    u = up + Z @ c
    out = np.zeros(nd)
    out[cols] = u
    return out, np.sum((D @ u) ** 2)


def make_throat(L, l, cx, beta=np.radians(30), single=False):
    """Two wedge bodies tip to tip on the lattice line through V = (3, 3): two chambers joined
    only through the wet part (length l, centred cx from V) of that line."""
    U = 2 ** (L + 1)
    regs = []
    if L >= 1:
        regs.append((1 * U, 1 * U, 5 * U, 5 * U))
    if L >= 2:
        regs.append((2 * U, 2 * U, 4 * U, 4 * U))
    return Model(6, L, regs, (3.0, 3.0), 0.0, 0.0, throat=(beta, l, cx) + (() if not single else (1,)))


class StartBlock:
    """One solve for all rows together: u = Minv B' (B Minv B')^-1 g, with Minv = 1 / diag(K) on the
    shared functions and the inverse of each leaf's own block on its own functions."""

    def __init__(self, st):
        M = st.M
        self.st = st
        nd = len(st.dg)
        Minv = np.diag((~M.own).astype(float))
        for i in range(M.nl):
            ix = st.own_ix[i]
            Minv[np.ix_(ix, ix)] = cho_solve(st.Koo_cf[i], np.eye(len(ix)))
        self.Minv = Minv
        self.rows = np.array([j for j in range(3 * M.nl) if j != 3 * st.g])
        Bk = st.Bh[self.rows]
        S = Bk @ Minv @ Bk.T
        self.sd = np.sqrt(np.diag(S))
        Sn = S / self.sd[:, None] / self.sd[None, :]
        self.condS = np.linalg.cond(Sn)
        self.cf = cho_factor(Sn)
        self.Bk = Bk

    def apply(self, g):
        mu = cho_solve(self.cf, g[self.rows] / self.sd) / self.sd
        return self.Minv @ (self.Bk.T @ mu)
