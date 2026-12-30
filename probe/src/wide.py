"""More functions of the body, each belonging to ONE flat face: potential = (wall factor or layer shape) x cut(d) x share of the face in the distance x cubic splines
of the two ways along the face (cell `cell` x h, a knot at the face's middle, centres up to one such cell beyond the edge) x a unit vector along the face. Cut at the form's own reach for that cell;
layer lengths up to half that cell. Sides of a box only: a round body has no flat face and gets nothing.
Added beside the quick sums: the same points, the same old flow, one more block of rows."""
import numpy as np
from numba import njit

import dist
import distq
import fast
import lean
import quad
import quick
from quick import jc, jm

CELL = 0.0                      # 0: off
CUTS = True                     # pieces also cut at the finer knots


@njit(cache=False, nogil=True)
def jets(t, h, o):
    o[0], o[1], o[2], o[3], o[4], o[5], o[6], o[7], o[8], o[9] = t[0], t[1], t[2], t[3], 2 * t[4], 2 * t[7], 2 * t[9], t[5], t[6], t[8]
    for i in range(1, 10):
        o[i] *= h if i < 4 else h * h


@njit(cache=False, nogil=True)
def cubic(t, B):
    """t in 0..1; value and two slopes in units of the cell."""
    B[0, 0], B[1, 0], B[2, 0], B[3, 0] = (1 - t) ** 3 / 6, (3 * t ** 3 - 6 * t * t + 4) / 6, (-3 * t ** 3 + 3 * t * t + 3 * t + 1) / 6, t ** 3 / 6
    B[0, 1], B[1, 1], B[2, 1], B[3, 1] = -(1 - t) ** 2 / 2, 1.5 * t * t - 2 * t, -1.5 * t * t + t + 0.5, t * t / 2
    B[0, 2], B[1, 2], B[2, 2], B[3, 2] = 1 - t, 3 * t - 2, 1 - 3 * t, t


@njit(cache=False, nogil=True)
def rows(Y, G, P, PF, h, cell, D, half, nc, col, mark, B, C):
    """Y: places, body axes; G (n, shapes, 10): the shapes, slopes times h^order; P: Taylor numbers of the distance, PF (6, n, 20): of the distance to each face alone.
    col (6, nmax, nmax, 2, shapes): number of the column. mark: only say which are met. B (n, 6, m), C (n, 3, m), body axes."""
    n, ns = len(Y), G.shape[1]
    d, w, s, a, b, c, q, F = np.empty(10), np.empty(10), np.empty(10), np.empty(10), np.empty(10), np.empty(10), np.empty(10), np.empty(10)
    I = np.empty((6, 10))
    U, V = np.empty((4, 3)), np.empty((4, 3))
    r2 = np.sqrt(2.0)
    k1 = h / cell                                       # slopes along the face, in units of h
    ix = ((0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (2, 0, 0), (0, 2, 0), (0, 0, 2), (1, 1, 0), (1, 0, 1), (0, 1, 1))
    for z in range(n):
        if P[z, 0] >= D:
            continue
        s[:] = 0.0
        for f in range(6):
            jets(PF[f, z], h, d)
            y = d[0]
            jc(d, y ** -2, -2 * y ** -3, 6 * y ** -4, I[f])
            s += I[f]
        y = 1 / s[0]
        jc(s, y, -y * y, 2 * y ** 3, a)
        jets(P[z], h, d)
        x = 1 - (d[0] / D) ** 2
        jc(d, x ** 3, -6 * d[0] / D ** 2 * x * x, -6 / D ** 2 * x * x + 24 * d[0] ** 2 / D ** 4 * x, b)
        jm(a, b, c)
        for f in range(6):
            i = f // 2
            j, k = (i + 1) % 3, (i + 2) % 3
            u, v = Y[z, j] / cell, Y[z, k] / cell
            i0, j0 = int(np.floor(u)), int(np.floor(v))
            if abs(u) > nc[j] + 2 or abs(v) > nc[k] + 2:
                continue
            jm(I[f], c, w)
            if not mark:
                cubic(u - i0, U)
                cubic(v - j0, V)
            for e in range(4):
                for g in range(4):
                    p, r = i0 - 1 + e, j0 - 1 + g
                    if abs(p) > nc[j] or abs(r) > nc[k]:
                        continue
                    if mark:
                        col[f, p + nc[j], r + nc[k], :, :] = 1
                        continue
                    if col[f, p + nc[j], r + nc[k], 0, 0] < 0:
                        continue
                    for m in range(10):
                        o = ix[m]
                        q[m] = 0.0 if o[i] else U[e, o[j]] * V[g, o[k]] * k1 ** (o[j] + o[k])
                    jm(w, q, a)
                    for l in range(ns):
                        jm(a, G[z, l], F)
                        P1 = (F[1] / h, F[2] / h, F[3] / h)
                        P2 = ((F[4] / h ** 2, F[7] / h ** 2, F[8] / h ** 2), (F[7] / h ** 2, F[5] / h ** 2, F[9] / h ** 2), (F[8] / h ** 2, F[9] / h ** 2, F[6] / h ** 2))
                        for t in range(2):
                            kk = j if t == 0 else k
                            ii, jj = (kk + 1) % 3, (kk + 2) % 3
                            m = col[f, p + nc[j], r + nc[k], t, l]
                            C[z, ii, m], C[z, jj, m] = P1[jj], -P1[ii]
                            if len(B):
                                B[z, ii, m], B[z, jj, m] = r2 * P2[ii][jj], -r2 * P2[ii][jj]
                                B[z, 3 + kk, m], B[z, 3 + jj, m], B[z, 3 + ii, m] = P2[jj][jj] - P2[ii][ii], P2[jj][kk], -P2[ii][kk]


Was = quick.Space


class Space(Was):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        b = self.body
        self.nw = 0
        if not CELL or not self.quick() or type(b) is not lean.Box:
            return
        self.cell = CELL * self.h
        self.Dw = self.D * CELL
        self.sh = [4 * len(self.layers)] + [4 * j for j, L in enumerate(self.layers) if L <= self.cell / 2 * (1 + 1e-9)]        # places of the shapes among the scalars of the body
        self.cen = np.floor(b.half / self.cell + 1 + 1e-9).astype(int)
        N, ns = 2 * self.cen + 1, len(self.sh)
        c = np.full((6, N.max(), N.max(), 2, ns), -1)
        n = self.nf
        for l in range(ns):                             # a kind: a shape
            self.start["own%d" % l] = n
            for f in range(6):
                j, k = (f // 2 + 1) % 3, (f // 2 + 2) % 3
                m = N[j] * N[k] * 2
                c[f, :N[j], :N[k], :, l] = n + np.arange(m).reshape(N[j], N[k], 2)
                n += m
        self.col, self.nw = c, n - self.nf
        self.nf, self.n = n, n + 6
        F = b.mesh[1]                                   # triangles by face: dist.box lists them so
        self.faces = [F[2 * f:2 * f + 2] for f in range(6)]
        self.fe = [distq.edges(F_) for F_ in self.faces]

    def cuts(self):
        o = super().cuts()
        if getattr(self, "nw", 0) and CUTS:
            b, m = self.body, int(round(1 / CELL))
            o = o + [[*b.R[:, i], b.R[:, i] @ b.c + k * self.cell] for i in range(3) for k in range(-self.cen[i] - 1, self.cen[i] + 2) if k % m]
        return o

    def own_rows(self, X, low):
        """columns met, B, C (room axes) at places X (all inside the reach is not needed)."""
        b = self.body
        Y = (X - b.c) @ b.R
        if not hasattr(self, "_e"):
            self._e = distq.edges(b.mesh[1])
        s = distq.low if low else distq.surface
        P = s(Y, *b.mesh, *self._e)
        met = np.full(self.col.shape, -1)
        z = np.zeros((0, 6, 1)), np.zeros((1, 3, 1))
        PF = np.zeros((6, len(Y), 20))
        rows(Y, np.zeros((len(Y), 0, 10)), P, PF + 1, self.h, self.cell, self.Dw, b.half, self.cen, met, True, *z)
        use = np.nonzero((met > 0) & (self.col >= 0))
        if not len(use[0]):
            return np.zeros(0, int), None, None
        met[:] = -1
        met[use] = np.arange(len(use[0]))
        for f in range(6):
            PF[f] = s(Y, b.mesh[0], self.faces[f], *self.fe[f])
        G = np.ascontiguousarray(self.scal(X, low)[:, 1][:, [2 + len(self.layers) + v for v in self.sh]])
        if low:
            G, H = np.zeros((len(Y), len(self.sh), 10)), G
            G[:, :, :H.shape[2]] = H
        m = len(use[0])
        B, C = np.zeros((0 if low else len(Y), 6, m)), np.zeros((len(Y), 3, m))
        rows(Y, G, P, PF, self.h, self.cell, self.Dw, b.half, self.cen, met, False, B, C)
        return self.col[use], None if low else np.matmul(lean.turn(b.R), B), np.matmul(b.R, C)

    def look(self, X, x):
        if len(X) > 30000:
            return np.concatenate([self.look(q, x) for q in np.array_split(X, len(X) // 20000 + 1)])
        u = super().look(X, x)
        if self.nw:
            near = np.nonzero(self.body.dist(X)[0] < self.Dw * 3 ** .5)[0]
            key = np.floor((X[near] - self.body.c) @ self.body.R / self.h).astype(int) @ np.array([10000, 100, 1])
            o = np.argsort(key, kind="stable")
            for g in np.split(near[o], np.nonzero(np.diff(key[o]))[0] + 1) if len(near) else []:
                for a in range(0, len(g), 2000):
                    q = g[a:a + 2000]
                    ids, _, C = self.own_rows(X[q], True)
                    if len(ids):
                        u[q] += C @ x[ids]
        return u


def attach(Base):
    """Base: the march class whose assemble is quick's."""
    was_points, was_ask, was = Base.points, Base.ask, Base.assemble

    def points(self, new, old):
        self._seen = []
        for q in was_points(self, new, old):
            if not q[4]:
                self._seen.append(q)
            yield q

    def ask(self, X, inb, old, x):
        r = was_ask(self, X, inb, old, x)
        self._told[id(X)] = r[0]
        return r

    def assemble(self, new, old=None, xold=None):
        self._told = {}
        K, M, rhs, *rest = was(self, new, old, xold)
        if not getattr(new, "nw", 0):
            return (K, M, rhs, *rest)
        import scipy.sparse as sp
        Q6, R = lean.turn(new.body.R), new.body.R

        def lot(q):
            c, X, w, inb = q[:4]
            uo = self._told.get(id(X)) if old is not None else None
            f = np.nonzero(~inb & (new.body.dist(X)[0] < new.Dw * 3 ** .5))[0]
            out = []
            if not len(f):
                return out
            import copy
            S = copy.copy(new)
            for g in S.groups(X[f]):
                g = f[g]
                t = np.floor((X[g] - S.body.c) @ R / S.cell).astype(int) @ np.array([10000, 100, 1])        # points of one finer cell together: fewer columns
                for g in [g[t == v] for v in np.unique(t)]:
                    for a in range(0, len(g), 1000):
                        o = g[a:a + 1000]
                        x, v = X[o], np.sqrt(w[o])
                        il, BL, CL = S.own_rows(x, False)
                        if not len(il):
                            continue
                        (Sa, Z), film, H, ids = S.fieldlists(c, x)
                        Bs, Cs = [], []
                        B, C = fast.rows((x - S.o) / S.h - np.array(c), S.h, *Sa, film, H[1], H[2], v, 0)
                        Bs.append(B), Cs.append(C)
                        if len(Z[0]):
                            B, C = fast.rows(S.own(x)[1], S.h, *Z, False, H[1], H[2], v, 0)
                            Bs.append(np.matmul(Q6, B)), Cs.append(np.matmul(R, C))
                        U, G = S.rigid(x, H)
                        B, C = np.empty((len(x), 6, 6)), np.empty((len(x), 3, 6))
                        for i in range(3):
                            j, k = (i + 1) % 3, (i + 2) % 3
                            C[:, i] = U[i] * v[:, None]
                            B[:, i] = 2 ** .5 * G[i, i] * v[:, None]
                            B[:, 3 + i] = (G[j, k] + G[k, j]) * v[:, None]
                        Bs.append(B), Cs.append(C)
                        ia = np.concatenate(ids[0] + ids[1] + [S.nf + np.arange(6)])
                        BL, CL = BL * v[:, None, None], CL * v[:, None, None]
                        flat = lambda T: T.reshape(-1, T.shape[2])
                        B, C, BL, CL = flat(np.concatenate(Bs, 2)), flat(np.concatenate(Cs, 2)), flat(BL), flat(CL)
                        out.append((ia, il, B.T @ BL, C.T @ CL, BL.T @ BL, CL.T @ CL, None if uo is None else CL.T @ (uo[o] * v[:, None]).ravel()))
            # one cell: gather
            if not out:
                return out
            A, L = np.unique(np.concatenate([o[0] for o in out])), np.unique(np.concatenate([o[1] for o in out]))
            T = [np.zeros((len(A), len(L))), np.zeros((len(A), len(L))), np.zeros((len(L),) * 2), np.zeros((len(L),) * 2), np.zeros(len(L))]
            for ia, il, *b, r in out:
                p, q_ = np.searchsorted(A, ia), np.searchsorted(L, il)
                T[0][np.ix_(p, q_)] += b[0]
                T[1][np.ix_(p, q_)] += b[1]
                T[2][np.ix_(q_, q_)] += b[2]
                T[3][np.ix_(q_, q_)] += b[3]
                if r is not None:
                    T[4][q_] += r
            return [(A, L, *T)]
        new.scal(np.array([new.body.c + 3 * new.body.reach()]))
        lo = new.nf - new.nw
        X1 = [np.zeros((new.n, new.nw)) for _ in range(2)]                  # dense strips: base and rigid x own
        X2 = [np.zeros((new.nw, new.nw)) for _ in range(2)]
        for res in self.pool.map(lot, self._seen):
            for A, L, k1, m1, k2, m2, r in res:
                p = np.ix_(A, L - lo)
                X1[0][p] += k1
                X1[1][p] += m1
                p = np.ix_(L - lo, L - lo)
                X2[0][p] += k2
                X2[1][p] += m2
                rhs[L] += r
        o = []
        for Z, a, b in ((K, X1[0], X2[0]), (M, X1[1], X2[1])):
            up = sp.coo_matrix(a[:lo])
            ri = sp.coo_matrix(a[new.nf:].T)
            ii = sp.coo_matrix(np.triu(b))
            add = sp.csr_matrix((np.concatenate([up.data, ii.data, ri.data]), (np.concatenate([up.row, lo + ii.row, lo + ri.row]), np.concatenate([lo + up.col, lo + ii.col, new.nf + ri.col]))), (new.n, new.n))
            o.append(sp.csr_matrix(Z + add))
        self._told = {}
        self._seen = []
        return (*o, rhs, *rest)
    Base.points, Base.ask, Base.assemble = points, ask, assemble


def use(cell, cuts=True):
    global CELL, CUTS
    CELL, CUTS = float(cell), cuts
    lean.Space = Space
