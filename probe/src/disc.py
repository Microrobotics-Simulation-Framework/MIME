"""Leaves, lattice functions, own-box functions, leaf roots, volume rows, block scale."""
import itertools
import math
import numpy as np
from geom import G4

LOC = np.array(list(itertools.product(range(3), repeat=3)))          # node j -> (i0,i1,i2)
NB26 = [v for v in itertools.product((-1, 0, 1), repeat=3) if v != (0, 0, 0)]
FACEN = {(d, s): np.nonzero(LOC[:, d] == 2 * s)[0] for d in range(3) for s in (0, 1)}
EDGES = []                                                            # (dir e, cross a, side, cross b, side, nodes)
for _e in range(3):
    _a, _b = (_e + 1) % 3, (_e + 2) % 3
    for _sa in (0, 1):
        for _sb in (0, 1):
            EDGES.append((_e, _a, _sa, _b, _sb, np.nonzero((LOC[:, _a] == 2 * _sa) & (LOC[:, _b] == 2 * _sb))[0]))
HW = {1: (3 / 8, 3 / 4, -1 / 8), 3: (-1 / 8, 3 / 4, 3 / 8)}


def lag(t):
    return np.stack([(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)], -1)


def dlag(t):
    return np.stack([4 * t - 3, 4 - 8 * t, 4 * t - 1], -1)


def tens(f):
    a, b, c = f
    n = a.shape[0]
    return (a[:, :, None, None] * b[:, None, :, None] * c[:, None, None, :]).reshape(n, -1)


def kron3(M):
    return np.kron(np.kron(M[0], M[1]), M[2])


def lattice_eval(x0, h, X, grad=False):
    t = (X - x0) / h
    f = [lag(t[:, d]) for d in range(3)]
    v = tens(f)
    if not grad:
        return v
    g = [dlag(t[:, d]) / h for d in range(3)]
    return v, [tens([g[i] if i == d else f[i] for i in range(3)]) for d in range(3)]


def bern(t, deg):
    if deg == 2:
        return np.stack([(1 - t)**2, 2 * t * (1 - t), t * t], -1), np.stack([2 * t - 2, 2 - 4 * t, 2 * t], -1)
    if deg == 1:
        return np.stack([1 - t, t], -1), np.stack([-np.ones_like(t), np.ones_like(t)], -1)
    return np.ones(t.shape + (1,)), np.zeros(t.shape + (1,))


BPTS = {2: np.array([0, .5, 1]), 1: np.array([0., 1.]), 0: np.array([.5])}


def to_bern(P):
    """values at BPTS (rows) -> Bernstein coefficients."""
    if len(P) == 3:
        return np.stack([P[0], 2 * P[1] - 0.5 * (P[0] + P[2]), P[2]])
    return P


class CellFn:
    """The function set of one level-k cell: shared nodes and own functions in the box [a, a+l]."""

    def __init__(self, k, I, x0, h, shared, a, l):
        self.k, self.I, self.x0, self.h, self.a, self.l = k, I, x0, h, a, l
        self.sh, self.ow = np.nonzero(shared)[0], np.nonzero(~shared)[0]
        self.zero = np.array([[bool(shared[FACEN[d, s]].all()) for s in (0, 1)] for d in range(3)])
        self.deg = 2 - self.zero.sum(1)
        self.b = a + l
        nf = int(np.prod(self.deg + 1))
        free = np.ones(27, bool)
        for d in range(3):
            for s in (0, 1):
                if self.zero[d, s]:
                    free[FACEN[d, s]] = False
        self.grid = np.nonzero(free)[0]                               # nodes outside the zero faces: nf of them
        assert len(self.grid) == nf
        if nf == len(self.ow):
            self.N = None
        else:
            rows, done = [], np.zeros(27, bool)
            for e, a_, sa, b_, sb, nd in EDGES:
                if shared[nd].all():
                    done[nd] = True
                    if not (self.zero[a_, sa] or self.zero[b_, sb]):
                        va = self.f1(a_, np.array([x0[a_] + sa * h]))[0][0]
                        vb = self.f1(b_, np.array([x0[b_] + sb * h]))[0][0]
                        for m in range(self.deg[e] + 1):
                            ve = np.zeros(self.deg[e] + 1)
                            ve[m] = 1
                            F = [None] * 3
                            F[e], F[a_], F[b_] = ve, va, vb
                            rows.append(np.kron(np.kron(F[0], F[1]), F[2]))
            for j in np.nonzero(shared & free & ~done)[0]:
                x = x0 + LOC[j] * 0.5 * h
                rows.append(tens([self.f1(d, x[d:d + 1])[0] for d in range(3)])[0])
            R = np.array(rows)
            R /= np.linalg.norm(R, axis=1)[:, None]
            Vt = np.linalg.svd(R)[2]
            self.N = Vt[nf - len(self.ow):].T

    def f1(self, d, x):
        """1-D functions of direction d and their derivative at x."""
        t = (x - self.a[d]) / self.l[d]
        v, g = bern(t, self.deg[d])
        g = g / self.l[d]
        x0, h = self.x0[d], self.h
        if self.zero[d, 0]:
            s = 1 / (self.b[d] - x0)
            f = (x - x0) * s
            g = g * f[:, None] + v * s
            v = v * f[:, None]
        if self.zero[d, 1]:
            s = 1 / (x0 + h - self.a[d])
            f = (x0 + h - x) * s
            g = g * f[:, None] - v * s
            v = v * f[:, None]
        return v, g

    def own_eval(self, X, grad=False):
        F = [self.f1(d, X[:, d]) for d in range(3)]
        N = self.N
        ap = (lambda M: M) if N is None else (lambda M: M @ N)
        v = ap(tens([f[0] for f in F]))
        if not grad:
            return v
        return v, [ap(tens([F[i][1] if i == d else F[i][0] for i in range(3)])) for d in range(3)]

    def T_own(self):
        """values at the own nodes -> own coefficients (exact, factor by factor in the box)."""
        M = []
        for d in range(3):
            y = self.a[d] + self.l[d] * BPTS[int(self.deg[d])]
            t = (y - self.x0[d]) / self.h
            lo, hi = self.zero[d]
            c = np.ones_like(t)
            if lo:
                c = c * (self.b[d] - self.x0[d]) / self.h
            if hi:
                c = c * (self.x0[d] + self.h - self.a[d]) / self.h
            cols = []
            if not lo:
                cols.append((1 - 2 * t) if hi else (1 - t) * (1 - 2 * t))
            cols.append(4 * np.ones_like(t) if lo and hi else 4 * (1 - t) if lo else 4 * t if hi else 4 * t * (1 - t))
            if not hi:
                cols.append((2 * t - 1) if lo else t * (2 * t - 1))
            M.append(to_bern(np.stack(cols, 1) * c[:, None]))
        T = kron3(M)[:, np.isin(self.grid, self.ow)]
        return T if self.N is None else self.N.T @ T

    def into_child(self, c):
        """case (b): own functions of self written in the only child c's own functions; None if it does not apply."""
        if (c.zero & ~self.zero).any() or len(c.ow) == 0:
            return None
        M = []
        for d in range(3):
            y = c.a[d] + c.l[d] * BPTS[int(c.deg[d])]
            t = (y - self.a[d]) / self.l[d]
            v = bern(t, self.deg[d])[0]
            for s in (0, 1):
                if self.zero[d, s]:
                    if s == 0:
                        x0, den = self.x0[d], self.b[d] - self.x0[d]
                        f = (c.b[d] - x0) / den if c.zero[d, 0] else (y - x0) / den
                    else:
                        x1 = self.x0[d] + self.h
                        den = x1 - self.a[d]
                        f = (x1 - c.a[d]) / den if c.zero[d, 1] else (x1 - y) / den
                    v = v * np.reshape(f, (-1, 1))
            M.append(to_bern(v))
        T = kron3(M)
        if self.N is not None:
            T = T @ self.N
        return T if c.N is None else c.N.T @ T


class Leaf:
    __slots__ = ('k', 'I', 'x0', 'h', 'q', 'vol', 'a', 'l', 'md')


class Disc:
    def __init__(self, rig):
        self.rig = rig
        self.find_leaves()
        self.wet = {}
        self.boxes = {}
        kmin = 0
        while max(rig.n[0]) / 2**(-kmin) > 2:
            kmin -= 1
        self.kmin = kmin
        for k in range(kmin, rig.L + 1):
            bx = {}
            for lf in self.leaves:
                if lf.k >= k:
                    s = lf.k - k
                    J = tuple(i >> s for i in lf.I)
                    if J in bx:
                        lo, hi = bx[J]
                        bx[J] = (np.minimum(lo, lf.a), np.maximum(hi, lf.a + lf.l))
                    else:
                        bx[J] = (lf.a, lf.a + lf.l)
            self.boxes[k] = bx
        self.cf = {}

    # ---- leaves ----
    def find_leaves(self):
        r = self.rig
        self.leaves, self.drywet = [], 0
        g1 = G4[0]
        for k in range(r.L + 1):
            h = r.hk(k)
            for J in itertools.product(*[range(int(x)) for x in r.n[k]]):
                I = tuple(int(r.o[k][d]) + J[d] for d in range(3))
                if r.refined(k, I):
                    continue
                x0 = r.org + h * np.array(I)
                if r.dry(x0, h):
                    continue
                q = r.vol_quad(x0, h)
                if q is None or not q[1].sum() > 0:
                    self.drywet += 1
                    continue
                lf = Leaf()
                lf.k, lf.I, lf.x0, lf.h, lf.q, lf.vol = k, I, x0, h, q[:2], float(q[1].sum())
                pn, px = q[0].min(0), q[0].max(0)
                e = (px - pn) * g1 / (1 - 2 * g1)
                lf.a = np.maximum(x0, pn - e)
                lf.l = np.minimum(x0 + h, px + e) - lf.a
                lf.md = (((q[0] - x0) / h) * q[1][:, None]).sum(0) / lf.vol
                self.leaves.append(lf)
        self.leafid = {(lf.k, lf.I): i for i, lf in enumerate(self.leaves)}

    # ---- nodes ----
    def surface_nodes(self, k, I):
        """27 flags: on the true surface of region k (the lattice's own end is not one). rig.tie 'wet': of those only the nodes that touch
        a wet coarser cell. 'plant': as is, and on the finest level each node that touches a missing cell (the misreading, a control)."""
        out = np.zeros(27, bool)
        if k < 1:
            return out
        r = self.rig
        top = r.n[0] * 2**k
        for d in range(3):
            lo, hi = r.o[k][d], r.o[k][d] + r.n[k][d]
            if I[d] == lo and lo > 0:
                out[FACEN[d, 0]] = True
            if I[d] + 1 == hi and hi < top[d]:
                out[FACEN[d, 1]] = True
        if r.tie == 'wet':
            for j in np.nonzero(out)[0]:
                sides = []
                for d in range(3):                                   # level k-1 cells that touch the node; the node in their quarter cells
                    n2 = 2 * I[d] + int(LOC[j, d])
                    sides.append((n2 // 4 - 1, n2 // 4) if n2 % 4 == 0 else (n2 // 4,))
                out[j] = any((q, tuple(c >> (k - 1 - q) for c in J)) in self.leafid for J in itertools.product(*sides) for q in range(k))
        elif r.tie == 'plant' and k == r.L:
            for v in NB26:
                nb = tuple(I[d] + v[d] for d in range(3))
                if r.in_region(k, nb) and (k, nb) not in self.leafid:
                    m = np.ones(27, bool)
                    for d in range(3):
                        if v[d]:
                            m &= LOC[:, d] == (2 if v[d] > 0 else 0)
                    out |= m
        return out

    def chain(self, k, f):
        """points (half cells of level k) with weights: a point that is tied itself goes on to the next coarser level."""
        out = []
        for x, w in f:
            tied = False
            if k > 0:                                                # a cell of region k that has the point as a node
                r = self.rig
                for J in itertools.product(*[(c // 2 - 1, c // 2) if c % 2 == 0 else (c // 2,) for c in x]):
                    if r.in_region(k, J):
                        j = int(np.nonzero((LOC == np.array(x) - 2 * np.array(J)).all(1))[0][0])
                        tied = tied or bool(self.surface_nodes(k, J)[j])
            if not tied:
                out.append((self.key(k, x), w))
                continue
            if not any(c % 2 for c in x):                            # the same point, a node of the next coarser level
                out += self.chain(k - 1, [(tuple(c // 2 for c in x), w)])
                continue
            o = [[(c // 2, 1.0)] if c % 2 == 0 else [(2 * (c // 4) + i, HW[c % 4][i]) for i in range(3)] for c in x]
            out += self.chain(k - 1, [((p[0], q[0], s[0]), w * p[1] * q[1] * s[1]) for p in o[0] for q in o[1] for s in o[2]])
        return out

    def cell(self, k, I):
        c = self.cf.get((k, I))
        if c is None:
            sh = self.surface_nodes(k, I)
            wet = self.boxes[k]
            for v in NB26:
                if (I[0] + v[0], I[1] + v[1], I[2] + v[2]) in wet:
                    m = np.ones(27, bool)
                    for d in range(3):
                        if v[d]:
                            m &= LOC[:, d] == (2 if v[d] > 0 else 0)
                    sh |= m
            lo, hi = wet[I]
            h = self.rig.hk(k)
            c = CellFn(k, I, self.rig.org + h * np.array(I), h, sh, lo, hi - lo)
            self.cf[k, I] = c
        return c

    def key(self, k, c2):
        """point key: coordinates in half-cells of the finest level."""
        s = 2**(self.rig.L - k)
        return ('p', int(c2[0]) * s, int(c2[1]) * s, int(c2[2]) * s)

    def gather(self, k, I):
        """local functions of the cell -> [(key, weight)] a local shared node; own keys."""
        c = self.cell(k, I)
        surf = self.surface_nodes(k, I)
        base = np.array([4 * (i // 2) for i in I])
        out = []
        for j in c.sh:
            n2 = 2 * np.array(I) + LOC[j]
            if self.rig.chain:
                q = {}
                for kk, w in self.chain(k, [(tuple(int(x) for x in n2), 1.0)]):
                    q[kk] = q.get(kk, 0.0) + w                       # a point reached on several ways: added up
                out.append(list(q.items()))
            elif surf[j] and (n2 % 2).any():
                f = []
                for d in range(3):
                    o = int(n2[d] - base[d])
                    f.append([(base[d] // 2 + i, HW[o][i]) for i in range(3)] if o % 2 else [(int(n2[d]) // 2, 1.0)])
                f = [((p[0], q[0], s[0]), p[1] * q[1] * s[1]) for p in f[0] for q in f[1] for s in f[2]]
                out.append([(self.key(k - 1, x), w) for x, w in f])
            else:
                out.append([(self.key(k, n2), 1.0)])
        return out, [('o', k) + I + (m,) for m in range(len(c.ow))]

    # ---- leaf system ----
    def assemble(self):
        r = self.rig
        idx, order = {}, []

        def gid(key):
            i = idx.get(key)
            if i is None:
                i = idx[key] = len(order)
                order.append(key)
            return i
        nl = len(self.leaves)
        self.cols, self.D, self.Rl, Bl, gl = [], [], [], [], []
        D0 = np.zeros((6, 6))
        gV = r.gradV()
        edges = []
        s2 = math.sqrt(2)
        self.hanging = set()
        for il, lf in enumerate(self.leaves):
            cf = self.cell(lf.k, lf.I)
            gsh, gow = self.gather(lf.k, lf.I)
            for g in gsh:
                if len(g) > 1:
                    pass
            keys = sorted({kk for g in gsh for kk, _ in g}, key=lambda z: z[1:])
            loc = {kk: i for i, kk in enumerate(keys)}
            ns, no = len(gsh), len(gow)
            H = np.zeros((ns + no, len(keys) + no))
            for i, g in enumerate(gsh):
                for kk, w_ in g:
                    H[i, loc[kk]] = w_
            H[ns:, len(keys):] = np.eye(no)
            gk = [gid(kk) for kk in keys] + [gid(kk) for kk in gow]
            H3 = np.kron(H, np.eye(3))
            nloc = ns + no
            # volume points
            P, W = lf.q
            w, gw, qs, gq = r.fields(P)
            v, g = lattice_eval(lf.x0, lf.h, P, True)
            ov, og = cf.own_eval(P, True)
            f = np.concatenate([v[:, cf.sh], ov], 1)
            sq = np.sqrt(W)[:, None]
            GR = [sq * (w[:, None] * np.concatenate([g[d][:, cf.sh], og[d]], 1) + gw[:, d:d + 1] * f) for d in range(3)]
            Vp = r.V(P)
            LG = [[sq * (gq[:, d:d + 1] * Vp[:, c] + qs[:, None] * gV[d, c]) for c in range(3)] for d in range(3)]
            M = np.concatenate(GR + [LG[d][c] for d in range(3) for c in range(3)], 1)
            if len(M) > M.shape[1]:
                M = np.linalg.qr(M, mode='r')
            n0 = len(M)
            GR = [M[:, d * nloc:(d + 1) * nloc] for d in range(3)]
            LG = [[M[:, 3 * nloc + 6 * (3 * d + c):3 * nloc + 6 * (3 * d + c) + 6] for c in range(3)] for d in range(3)]
            S = np.zeros((6 * n0, 3 * nloc + 6))
            for i in range(3):
                S[i * n0:(i + 1) * n0, i:3 * nloc:3] = s2 * GR[i]
                S[i * n0:(i + 1) * n0, 3 * nloc:] = s2 * LG[i][i]
                j = (i + 1) % 3
                b = slice((3 + i) * n0, (4 + i) * n0)
                S[b, j:3 * nloc:3] = GR[i]
                S[b, i:3 * nloc:3] = GR[j]
                S[b, 3 * nloc:] = LG[i][j] + LG[j][i]
            # columns scaled before the factor, so small ones keep their digits
            R = np.linalg.qr(S, mode='r')
            m = 3 * nloc
            Dl = R[:m, :m]
            Lf = R[:m, m:]
            D0 += R[:, m:].T @ R[:, m:]
            # rows
            Br, gg = np.zeros((4, m)), np.zeros((4, 6))
            vf = (w * W) @ f
            for d in range(3):
                Br[d + 1, d::3] -= vf / lf.h
            meets = r.meets_body(lf.x0, lf.h)
            wall = r.meets_wall(lf.x0, lf.h)
            sh_q = (lambda q: q) if not meets else (lambda q: q - 1)
            both = meets and wall
            if both:
                vq = np.einsum('nct,nc->nt', Vp, gq) * W[:, None]
                xl = (P - lf.x0) / lf.h - lf.md
                for d in range(3):
                    gg[d + 1] = (xl[:, d:d + 1] * vq).sum(0)
            else:
                for d in range(3):
                    gg[d + 1] = -(Vp[:, d] * (sh_q(qs) * W)[:, None]).sum(0) / lf.h
            for d in range(3):
                for s in (0, 1):
                    y = lf.x0.copy()
                    y[d] += s * lf.h
                    nb = list(lf.I)
                    nb[d] += 2 * s - 1
                    nb = tuple(nb)
                    sg = 2 * s - 1
                    if r.in_region(lf.k, nb) and r.refined(lf.k, nb):
                        sq4 = []
                        for a_ in (0, 1):
                            for b_ in (0, 1):
                                z = y.copy()
                                z[(d + 1) % 3] += a_ * lf.h / 2
                                z[(d + 2) % 3] += b_ * lf.h / 2
                                sq4.append((z, lf.h / 2))
                    else:
                        sq4 = [(y, lf.h)]
                    wetw = 0.0
                    for z, side in sq4:
                        (Pf, Wf), (Pb, Wbd) = r.face_quad(z, side, d)
                        if len(Wf):
                            wetw += Wf.sum()
                            ww, _, qf, _ = r.fields(Pf)
                            fv = lattice_eval(lf.x0, lf.h, Pf)[:, cf.sh]
                            Q = np.concatenate([np.ones((len(Pf), 1)), (Pf - lf.x0) / lf.h - lf.md], 1)
                            Br[:, d:3 * ns:3] += sg * (Q * (Wf * ww)[:, None]).T @ fv
                            Vn = r.V(Pf)[:, d]
                            if both:
                                gg[0] += sg * (Wf * qf) @ Vn
                            else:
                                gg += sg * (Q * (Wf * sh_q(qf))[:, None]).T @ Vn
                        if both and len(Wbd):
                            gg[0] += sg * Wbd @ r.V(Pb)[:, d]
                    if len(sq4) == 1 and wetw > 0:
                        if r.in_region(lf.k, nb):
                            j = self.leafid.get((lf.k, nb))
                        else:
                            kk, nn = lf.k, nb
                            j = None
                            while kk > 0 and j is None:
                                kk, nn = kk - 1, tuple(i >> 1 for i in nn)
                                j = self.leafid.get((kk, nn))
                        if j is not None:
                            edges.append((min(il, j), max(il, j)))
            self.cols.append((np.array(gk)[:, None] * 3 + np.arange(3)).ravel())
            self.D.append(Dl @ H3)
            self.Rl.append(Lf)
            Bl.append(Br @ H3)
            gl.append(-gg)
            lf.q = None
        self.keys, self.n = order, 3 * len(order)
        self.edges = sorted(set(edges))
        self.D0 = 0.5 * (D0 + D0.T)
        diag = np.zeros(self.n)
        for c, D in zip(self.cols, self.D):
            np.add.at(diag, c, (D**2).sum(0))
        self.ndrop = int((diag == 0).sum())
        assert self.ndrop == 0, 'a function without energy'
        self.diag = diag
        F = np.zeros((self.n, 6))
        for c, D, L in zip(self.cols, self.D, self.Rl):
            F[c] -= D.T @ L
        self.F = F
        # block scale
        cnt = np.zeros(self.n, int)
        for c in self.cols:
            cnt[c] += 1
        G = np.zeros((4 * nl, 6))
        self.B, self.m00 = [], np.zeros(nl)
        for i, (c, D, Bw) in enumerate(zip(self.cols, self.D, Bl)):
            no = 3 * len(self.cell(self.leaves[i].k, self.leaves[i].I).ow)
            ns = len(c) - no
            Do = D[:, ns:]
            root = [(Bw[:, :ns] / np.sqrt(diag[c[:ns]])).T]
            if no:
                sc = np.linalg.norm(Do, axis=0)
                U, s, Vt = np.linalg.svd(Do / sc, full_matrices=False)
                root.append((Vt @ (Bw[:, ns:] / sc).T) / s[:, None])
            root = np.concatenate(root)
            cs = np.linalg.norm(root, axis=0)
            R = np.linalg.qr(root / cs, mode='r')
            R = R * np.sign(np.diag(R))[:, None]
            M = np.linalg.inv(R).T / cs                                # lower triangular, positive diagonal
            self.m00[i] = M[0, 0]
            self.B.append(M @ Bw)
            G[4 * i:4 * i + 4] = M @ gl[i]
        one = np.zeros(4 * nl)
        one[::4] = 1 / self.m00
        self.one = one / np.linalg.norm(one)
        self.G = self.pj(G)
        self.Graw = G
        del self.Rl

    def pj(self, p):
        return p - np.multiply.outer(self.one, self.one @ p)
