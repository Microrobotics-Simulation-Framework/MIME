"""2-D test model: Q2 lattice functions times a wall weight 1/(1 + sum 1/s) on a quadtree
with hanging nodes, fluid = box minus convex polygons.  Strain energy, three rows a leaf
(1, x, y) written by parts.  Two starts that meet the rows are built and measured:
a scalar one (mean rows by one solve, first moments by each leaf's centre function) and a
block one.  Own code."""
import numpy as np
from numpy.polynomial.legendre import leggauss
from scipy.linalg import cholesky, solve_triangular, eigh

GX, GW = leggauss(6)
GX = (GX + 1) / 2
GW = GW / 2


def L3(t):
    return np.array([(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)])


def dL3(t):
    return np.array([4 * t - 3, 4 - 8 * t, 4 * t - 1])


def area(P):
    P = np.asarray(P)
    return 0.5 * np.sum(P[:, 0] * np.roll(P[:, 1], -1) - P[:, 1] * np.roll(P[:, 0], -1))


def clip(poly, n, v, keep_in=True):
    """Part of a convex polygon where n.(x - v) >= 0 (keep_in) or <= 0."""
    sg = 1.0 if keep_in else -1.0
    out = []
    m = len(poly)
    f = [sg * float(n @ (p - v)) for p in poly]
    for i in range(m):
        p, q, fp, fq = poly[i], poly[(i + 1) % m], f[i], f[(i + 1) % m]
        if fp >= 0:
            out.append(p)
            if fq < 0:
                out.append(p + (fp / (fp - fq)) * (q - p))
        elif fq > 0:
            out.append(q + (fq / (fq - fp)) * (p - q))
    return out


class Body:
    def __init__(self, V):
        V = np.array(V, float)
        if area(V) < 0:
            V = V[::-1]
        self.V = V
        E = np.roll(V, -1, axis=0) - V
        self.E = E
        self.len2 = np.sum(E * E, axis=1)
        self.n = np.stack([-E[:, 1], E[:, 0]], axis=1) / np.sqrt(self.len2)[:, None]   # inward

    def minus(self, poly):
        out, rem = [], poly
        for n, v in zip(self.n, self.V):
            o = clip(rem, n, v, False)
            if len(o) >= 3 and area(o) > 0:
                out.append(o)
            rem = clip(rem, n, v, True)
            if len(rem) < 3:
                break
        return out

    def dist(self, X):
        """Distance to the polygon's boundary and its gradient (points outside)."""
        best = np.full(len(X), np.inf)
        grad = np.zeros_like(X)
        for v, e, l2 in zip(self.V, self.E, self.len2):
            t = np.clip(((X - v) @ e) / l2, 0.0, 1.0)
            D = X - (v + t[:, None] * e)
            d = np.sqrt(np.sum(D * D, axis=1))
            m = d < best
            best[m] = d[m]
            grad[m] = D[m] / np.maximum(d[m], 1e-300)[:, None]
        return best, grad

    def cut_interval(self, p, q):
        """Parameters (t0, t1) of the part of the segment p -> q inside the polygon."""
        t0, t1 = 0.0, 1.0
        for n, v in zip(self.n, self.V):
            fp, fq = float(n @ (p - v)), float(n @ (q - v))
            if fp <= 0 and fq <= 0:
                return None
            if fp > 0 and fq > 0:
                continue
            t = fp / (fp - fq)
            if fp > 0:
                t1 = min(t1, t)
            else:
                t0 = max(t0, t)
        return (t0, t1) if t1 > t0 else None


def rect(x0, y0, x1, y1):
    return Body([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])


def plate(p, q, th):
    p, q = np.array(p, float), np.array(q, float)
    e = (q - p) / np.linalg.norm(q - p)
    n = np.array([-e[1], e[0]]) * th / 2
    return Body([p - n, q - n, q + n, p + n])


class Model:
    def __init__(self, N, bodies, refine, Lmax, drop=None, own_all=False):
        """refine(lev, i, j) -> True if that cell is split; drop = a predicate on leaves
        (lev, i, j, area) that removes a leaf (to plant a one-sided part)."""
        self.N, self.bodies, self.Lmax = N, bodies, Lmax
        self.U = 2 ** (Lmax + 1)
        self.build_tree(refine)
        self.build_leaves(drop)
        self.build_unknowns()
        self.assemble()

    # ---------------- geometry
    def weight(self, X):
        N = self.N
        phi = np.zeros(len(X))
        g = np.zeros_like(X)
        for k, (c, sg, off) in enumerate([(0, 1, 0.0), (0, -1, N), (1, 1, 0.0), (1, -1, N)]):
            s = np.maximum(sg * (X[:, c] - off), 1e-300)
            phi += 1 / s
            g[:, c] += -sg / s ** 2
        for b in self.bodies:
            s, gs = b.dist(X)
            s = np.maximum(s, 1e-300)
            phi += 1 / s
            g += -gs / (s ** 2)[:, None]
        w = 1 / (1 + phi)
        return w, -(w ** 2)[:, None] * g

    def build_tree(self, refine):
        cells = []

        def rec(lev, i, j):
            if lev < self.Lmax and refine(lev, i, j):
                for a in (0, 1):
                    for b in (0, 1):
                        rec(lev + 1, 2 * i + a, 2 * j + b)
            else:
                cells.append((lev, i, j))
        for i in range(self.N):
            for j in range(self.N):
                rec(0, i, j)
        cells.sort()
        self.cells = cells
        W = np.array([self.U >> c[0] for c in cells])
        self.cW = W
        self.cX = np.array([c[1] for c in cells]) * W
        self.cY = np.array([c[2] for c in cells]) * W

    def build_leaves(self, drop):
        self.leaf_of_cell = -np.ones(len(self.cells), int)
        self.leaves = []
        for ci, (lev, i, j) in enumerate(self.cells):
            Wh = 1.0 / 2 ** lev
            x0, y0 = i * Wh, j * Wh
            polys = [[np.array(p) for p in [(x0, y0), (x0 + Wh, y0), (x0 + Wh, y0 + Wh), (x0, y0 + Wh)]]]
            for b in self.bodies:
                polys = [o for P in polys for o in b.minus(P)]
                if not polys:
                    break
            polys = [P for P in polys if len(P) >= 3 and area(P) > 0]
            if not polys:
                continue
            A = sum(area(P) for P in polys)
            if drop is not None and drop(lev, i, j, A):
                continue
            self.leaf_of_cell[ci] = len(self.leaves)
            self.leaves.append(dict(cell=ci, lev=lev, x0=x0, y0=y0, Wh=Wh, polys=polys, area=A, nbits=len(polys)))
        self.nl = len(self.leaves)

    # ---------------- unknowns
    def build_unknowns(self):
        self.nodes = {}
        self.memo = {}
        for lf in self.leaves:
            ci = lf['cell']
            W = self.cW[ci]
            lf['res'] = [self.resolve(self.cX[ci] + a * W // 2, self.cY[ci] + b * W // 2)
                         for a in range(3) for b in range(3)]
        self.nn = len(self.nodes)
        use = np.zeros(self.nn, int)
        for lf in self.leaves:
            seen = set()
            for r in lf['res']:
                seen.update(r)
            for k in seen:
                use[k] += 1
            G = np.zeros((9, self.nn))
            for a, r in enumerate(lf['res']):
                for k, v in r.items():
                    G[a, k] = v
            lf['G'] = G
        self.use = use

    def resolve(self, X, Y):
        if (X, Y) in self.memo:
            return self.memo[(X, Y)]
        m = (self.cX <= X) & (X <= self.cX + self.cW) & (self.cY <= Y) & (Y <= self.cY + self.cW)
        hw = self.cW // 2
        notnode = m & (((X - self.cX) % hw != 0) | ((Y - self.cY) % hw != 0))
        idx = np.nonzero(notnode)[0]
        if len(idx) == 0:
            out = {self.nodes.setdefault((X, Y), len(self.nodes)): 1.0}
        else:
            c = idx[np.argmax(self.cW[idx])]
            W = self.cW[c]
            ls, lt = L3((X - self.cX[c]) / W), L3((Y - self.cY[c]) / W)
            out = {}
            for a in range(3):
                for b in range(3):
                    wt = ls[a] * lt[b]
                    if wt != 0.0:
                        for k, v in self.resolve(self.cX[c] + a * hw[c], self.cY[c] + b * hw[c]).items():
                            out[k] = out.get(k, 0.0) + wt * v
        self.memo[(X, Y)] = out
        return out

    def shapes(self, lf, X):
        s = (X[:, 0] - lf['x0']) / lf['Wh']
        t = (X[:, 1] - lf['y0']) / lf['Wh']
        ls, lt, ds, dt = L3(s), L3(t), dL3(s) / lf['Wh'], dL3(t) / lf['Wh']
        phi = np.array([ls[a] * lt[b] for a in range(3) for b in range(3)])
        gx = np.array([ds[a] * lt[b] for a in range(3) for b in range(3)])
        gy = np.array([ls[a] * dt[b] for a in range(3) for b in range(3)])
        w, gw = self.weight(X)
        return w * phi, w * gx + phi * gw[:, 0], w * gy + phi * gw[:, 1]     # 9 x m each

    # ---------------- assembly
    def assemble(self):
        nn, nl = self.nn, self.nl
        nd = 2 * nn
        K = np.zeros((nd, nd))
        B = np.zeros((3 * nl, nd))        # rows 3 i + k, k = 0 (mean), 1 (x), 2 (y)
        uu, vv = np.meshgrid(GX, GX, indexing='ij')
        ww = np.outer(GW, GW)
        for li, lf in enumerate(self.leaves):
            Xs, Ws = [], []
            for P in lf['polys']:
                for k in range(1, len(P) - 1):
                    v0, v1, v2 = P[0], P[k], P[k + 1]
                    A2 = abs((v1 - v0)[0] * (v2 - v0)[1] - (v1 - v0)[1] * (v2 - v0)[0])
                    X = v0 + uu.reshape(-1, 1) * (v1 - v0) + (uu * vv).reshape(-1, 1) * (v2 - v1)
                    Xs.append(X)
                    Ws.append((ww * uu).ravel() * A2)
            X, Wq = np.vstack(Xs), np.concatenate(Ws)
            allv = np.vstack(lf['polys'])
            a = allv.min(axis=0)
            l = allv.max(axis=0) - a
            lf['a'], lf['l'] = a, l
            vol = Wq.sum()
            lf['m'] = np.array([(Wq * (X[:, d] - a[d]) / l[d]).sum() / vol for d in (0, 1)])
            f, gx, gy = self.shapes(lf, X)
            Kxx = (gx * Wq) @ gx.T
            Kyy = (gy * Wq) @ gy.T
            Kxy = (gx * Wq) @ gy.T
            G = lf['G']
            idx = np.nonzero(np.abs(G).sum(axis=0))[0]
            Gs = G[:, idx]
            k00 = Gs.T @ (2 * Kxx + Kyy) @ Gs
            k11 = Gs.T @ (Kxx + 2 * Kyy) @ Gs
            k01 = Gs.T @ Kxy.T @ Gs       # (a,x),(b,y): d_y psi_a d_x psi_b
            K[np.ix_(2 * idx, 2 * idx)] += k00
            K[np.ix_(2 * idx + 1, 2 * idx + 1)] += k11
            K[np.ix_(2 * idx, 2 * idx + 1)] += k01
            K[np.ix_(2 * idx + 1, 2 * idx)] += k01.T
            fi = Gs.T @ (f @ Wq)
            for d in (0, 1):
                B[3 * li + 1 + d, 2 * idx + d] -= fi / l[d]
            lf['idx'] = idx
        self.K = K
        # parts
        self.parts = []
        self.onesided = []
        for li, lf in enumerate(self.leaves):
            ci = lf['cell']
            W, X0, Y0 = self.cW[ci], self.cX[ci], self.cY[ci]
            for c in (0, 1):                 # normal direction
                for hi in (0, 1):
                    sgn = 1.0 if hi else -1.0
                    if c == 0:
                        Xf, Ym = X0 + hi * W, Y0 + W // 2
                        m = ((self.cX == Xf) if hi else (self.cX + self.cW == Xf)) & (self.cY <= Ym) & (Ym <= self.cY + self.cW)
                    else:
                        Yf, Xm = Y0 + hi * W, X0 + W // 2
                        m = ((self.cY == Yf) if hi else (self.cY + self.cW == Yf)) & (self.cX <= Xm) & (Xm <= self.cX + self.cW)
                    idx = np.nonzero(m)[0]
                    if len(idx) != 1:
                        continue             # outer wall (0) or finer cells across (2)
                    cn = idx[0]
                    if self.cW[cn] < W or (self.cW[cn] == W and not hi):
                        continue
                    x0, y0, Wh = lf['x0'], lf['y0'], lf['Wh']
                    if c == 0:
                        p, q = np.array([x0 + hi * Wh, y0]), np.array([x0 + hi * Wh, y0 + Wh])
                    else:
                        p, q = np.array([x0, y0 + hi * Wh]), np.array([x0 + Wh, y0 + hi * Wh])
                    wet = [(0.0, 1.0)]
                    for b in self.bodies:
                        iv = b.cut_interval(p, q)
                        if iv is None:
                            continue
                        new = []
                        for (s0, s1) in wet:
                            if iv[0] > s0:
                                new.append((s0, min(s1, iv[0])))
                            if iv[1] < s1:
                                new.append((max(s0, iv[1]), s1))
                        wet = [(s0, s1) for (s0, s1) in new if s1 > s0]
                    if not wet:
                        continue
                    ts = np.concatenate([s0 + (s1 - s0) * GX for s0, s1 in wet])
                    wq = np.concatenate([(s1 - s0) * GW * Wh for s0, s1 in wet])
                    X = p + ts[:, None] * (q - p)
                    f = self.shapes(lf, X)[0]
                    G = lf['G'][:, lf['idx']]
                    ln = self.leaf_of_cell[cn]
                    if ln < 0:
                        self.onesided.append((li, c, hi, wq.sum()))
                    for side, lk, sg in ((0, li, sgn), (1, ln, -sgn)):
                        if lk < 0:
                            continue
                        lfk = self.leaves[lk]
                        qs = [np.ones(len(X))] + [(X[:, d] - lfk['a'][d]) / lfk['l'][d] - lfk['m'][d] for d in (0, 1)]
                        for k in range(3):
                            B[3 * lk + k, 2 * lf['idx'] + c] += sg * (G.T @ (f @ (wq * qs[k])))
                    self.parts.append((li, ln, c, hi, wq.sum(), len(wet)))
        self.B = B
        # own = centre functions; joined sets
        own = np.zeros(nd, bool)
        self.own_of = []
        for lf in self.leaves:
            k = [kk for kk in lf['res'][4]][0]
            assert len(lf['res'][4]) == 1 and self.use[k] == 1
            own[[2 * k, 2 * k + 1]] = True
            self.own_of.append(np.array([2 * k, 2 * k + 1]))
        self.own = own
        self.sh = np.nonzero(~own)[0]
        par = list(range(nl))

        def find(i):
            while par[i] != i:
                par[i] = par[par[i]]
                i = par[i]
            return i
        for (li, ln, *_r) in self.parts:
            if ln >= 0:
                par[find(li)] = find(ln)
        self.setid = np.array([find(i) for i in range(nl)])
        self.anchors = sorted(set(self.setid.tolist()), key=lambda r: r)
        self.anchor_leaf = [int(np.nonzero(self.setid == r)[0][0]) for r in self.anchors]

    # ---------------- the two starts
    def prepare(self, anchors=None, sdtype=np.float64):
        K, B, nl = self.K, self.B, self.nl
        anc = self.anchor_leaf if anchors is None else anchors
        self.keep0 = np.array([i for i in range(nl) if i not in anc])
        d = np.diag(K).copy()
        self.live = d > 0
        self.dinv = np.where(self.live, 1 / np.where(self.live, d, 1), 0.0)
        sh = self.sh
        B0 = B[0::3][:, sh]
        self.B0 = B0
        S = (B0 * self.dinv[sh]) @ B0.T
        self.Sfull = S
        Sr = S[np.ix_(self.keep0, self.keep0)]
        self.sc = 1 / np.sqrt(np.diag(Sr))
        self.Ss = Sr * np.outer(self.sc, self.sc)
        self.cS = cholesky(self.Ss, lower=True)
        # own blocks
        self.Q = []
        for li in range(nl):
            o = self.own_of[li]
            Koo = K[np.ix_(o, o)]
            R = B[3 * li + 1:3 * li + 3][:, o]
            KiR = np.linalg.solve(Koo, R.T)
            self.Q.append(KiR @ np.linalg.inv(R @ KiR))
        # block start: Minv, S4
        Minv = np.diag(self.dinv)
        for li in range(nl):
            o = self.own_of[li]
            Minv[np.ix_(o, o)] = np.linalg.inv(K[np.ix_(o, o)])
        self.Minv = Minv
        self.keep4 = np.array([r for r in range(3 * nl) if not (r % 3 == 0 and (r // 3) in anc)])
        Br = B[self.keep4]
        S4 = Br @ Minv @ Br.T
        self.sc4 = 1 / np.sqrt(np.diag(S4))
        self.S4s = S4 * np.outer(self.sc4, self.sc4)
        self.c4 = cholesky(self.S4s, lower=True)
        self.rs = np.sqrt(np.maximum(np.einsum('ij,jk,ik->i', B, Minv, B), 1e-300))

    def _sol(self, c, sc, r):
        y = solve_triangular(c, sc * r, lower=True)
        return sc * solve_triangular(c.T, y, lower=False)

    def T1(self, g, plant=None):
        """Scalar start, one pass.  plant = (leaf, factor): that leaf's mean row scaled in the carrier."""
        nd, nl = self.K.shape[0], self.nl
        lam = np.zeros(nl)
        lam[self.keep0] = self._sol(self.cS, self.sc, g[0::3][self.keep0])
        self.lam = lam
        B0 = self.B0
        if plant is not None:
            B0 = B0.copy()
            B0[plant[0]] *= plant[1]
        u = np.zeros(nd)
        u[self.sh] = self.dinv[self.sh] * (B0.T @ lam)
        rho = g - self.B @ u
        for li in range(nl):
            u[self.own_of[li]] = self.Q[li] @ rho[3 * li + 1:3 * li + 3]
        return u

    def T1t(self, f):
        nl = self.nl
        p = np.zeros(3 * nl)
        for li in range(nl):
            p[3 * li + 1:3 * li + 3] = self.Q[li].T @ f[self.own_of[li]]
        pm = p.copy()
        ft = f - self.B.T @ pm
        r = self.B0 @ (self.dinv[self.sh] * ft[self.sh])
        p[0::3][self.keep0] = self._sol(self.cS, self.sc, r[self.keep0])
        return p

    def T4(self, g, plant=None):
        lam = np.zeros(3 * self.nl)
        lam[self.keep4] = self._sol(self.c4, self.sc4, g[self.keep4])
        return self.Minv @ (self.B.T @ lam)

    def T4t(self, f):
        p = np.zeros(3 * self.nl)
        p[self.keep4] = self._sol(self.c4, self.sc4, (self.B @ (self.Minv @ f))[self.keep4])
        return p

    def passes(self, T, g, n=2, **kw):
        u = T(g, **kw)
        out = [u.copy()]
        for _ in range(n - 1):
            u = u + T(g - self.B @ u, **kw)
            out.append(u.copy())
        return out

    def left(self, g, u):
        return np.max(np.abs(g - self.B @ u) / self.rs) / np.max(np.abs(g) / self.rs)

    # ---------------- references
    def kfac(self):
        d = np.diag(self.K)
        lv = np.nonzero(d > 0)[0]
        s = 1 / np.sqrt(d[lv])
        c = cholesky(self.K[np.ix_(lv, lv)] * np.outer(s, s), lower=True)
        return lv, s, c

    def worst(self):
        """Worst-case root(energy of start / least energy) over all data, both starts, and
        the extremes of K against the block metric."""
        lv, s, c = self.kfac()
        nd = self.K.shape[0]
        rows = self.keep4
        Br = self.B[rows][:, lv] * s
        Y = solve_triangular(c, Br.T, lower=True)          # A = Y'Y
        A = Y.T @ Y
        sa = 1 / np.sqrt(np.diag(A))
        ca = cholesky(A * np.outer(sa, sa), lower=True)
        Lc = ca / sa[:, None]                               # A = Lc Lc'
        out = {}
        for name, T in (('G1', self.T1), ('G4', self.T4)):
            Tm = np.zeros((nd, len(rows)))
            for k, r in enumerate(rows):
                e = np.zeros(3 * self.nl)
                e[r] = 1.0
                Tm[:, k] = T(e)
            Mx = Lc.T @ (Tm.T @ self.K @ Tm) @ Lc
            ev = np.linalg.eigvalsh((Mx + Mx.T) / 2)
            out[name] = np.sqrt(ev[-1])
            out[name + '_med'] = np.sqrt(np.median(ev))
        cm = cholesky(self.Minv[np.ix_(lv, lv)], lower=True)
        ev = np.linalg.eigvalsh(cm.T @ self.K[np.ix_(lv, lv)] @ cm)
        out['lmax'], out['lmin'] = ev[-1], ev[0]
        out['bound'] = np.sqrt(ev[-1] / ev[0])
        return out

    def least(self, g):
        lv, s, c = self.kfac()
        rows = self.keep4
        Br = self.B[rows][:, lv] * s
        Y = solve_triangular(c, Br.T, lower=True)
        A = Y.T @ Y
        sa = 1 / np.sqrt(np.diag(A))
        ca = cholesky(A * np.outer(sa, sa), lower=True)
        mu = self._sol(ca, sa, g[rows])
        return float(mu @ g[rows])

    def conds(self):
        e1 = np.linalg.eigvalsh(self.Ss)
        e4 = np.linalg.eigvalsh(self.S4s)
        return e1[-1] / e1[0], e1[0], e4[-1] / e4[0], e4[0]

    def describe(self):
        return dict(leaves=self.nl, nodes=self.nn, parts=len(self.parts), sets=len(self.anchors),
                    twobit=sum(lf['nbits'] > 1 and self._two(lf) for lf in self.leaves),
                    multi=sum(p[5] > 1 for p in self.parts), onesided=len(self.onesided),
                    minarea=min(lf['area'] / lf['Wh'] ** 2 for lf in self.leaves),
                    minpart=min(p[4] for p in self.parts) if self.parts else 0.0)

    def _two(self, lf):
        """True if the leaf's fluid is not connected (pieces that share no edge)."""
        P = lf['polys']
        n = len(P)
        par = list(range(n))

        def find(i):
            while par[i] != i:
                i = par[i]
            return i
        for a in range(n):
            for b in range(a + 1, n):
                hit = 0
                for p in P[a]:
                    for q in P[b]:
                        if np.linalg.norm(p - q) < 1e-13:
                            hit += 1
                if hit >= 2:
                    par[find(a)] = find(b)
        return len({find(i) for i in range(n)}) > 1
