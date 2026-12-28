"""Several rigid solids in one room with a flow that carries itself. Functions, distance, lengths and time rule are those of the frozen
one-solid code (lean.py, quick.py, rule.py there): shares over the walls and ALL solids, each solid with its own carried functions, film scalar and
rigid potential. Beside it only: rooms and solids given by a smooth function (tube with round ends, finned screw), and several solids in the
map of the flow that carries: M(x) = x - sum over solids of share x way of that solid's matter."""
import resource
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import scipy.sparse as sp

import dist
import distq
import kern
import quad
import travel
from quick import Writer

I3 = np.eye(3)
TICK = {}


def tick(name, t):
    TICK[name] = TICK.get(name, 0.0) + time.perf_counter() - t


# ---------------------------------------------------------------- solids
class Solid:
    R = I3

    def own(self, X):
        return (X - self.c) @ self.R

    def inertia(self):
        """volume integral of r r^T about the centre, room axes."""
        return self.R @ self.J @ self.R.T


class Ball(Solid):
    kind = "ball"

    def __init__(self, c, a, R=I3):
        self.c, self.a, self.R = np.array(c, float), float(a), np.array(R, float)
        self.vol, self.area, self.J = 4 * np.pi * a ** 3 / 3, 4 * np.pi * a ** 2, I3 * 4 * np.pi * a ** 5 / 15
        self.size = np.full(3, self.a)

    def at(self, c, R):
        return Ball(c, self.a, R)

    def inside(self, X):
        return ((X - self.c) ** 2).sum(1) <= self.a ** 2

    def taylor(self, X, low, D):
        return kern.sphere(self.own(X), self.a)

    def ends(self, D):
        """way from the centre where the smooth distance is D."""
        b = 2 * self.a ** 2 + 3 * D * D
        return np.sqrt((b + np.sqrt(b * b - 4 * (self.a ** 4 - D * D * self.a ** 2))) / 2)

    def near(self, X, D):
        return ((X - self.c) ** 2).sum(1) < self.ends(D) ** 2


class Box(Solid):
    kind = "box"

    def __init__(self, c, half, R=I3):
        self.c, self.half, self.R = np.array(c, float), np.array(half, float), np.array(R, float)
        h = self.half
        self.vol, self.area = 8 * np.prod(h), 8 * (h[0] * h[1] + h[1] * h[2] + h[2] * h[0])
        self.J, self.size = np.diag(self.vol * h ** 2 / 3), h
        self.mesh = dist.box(h)
        self.edges = distq.edges(self.mesh[1])

    def at(self, c, R):
        return Box(c, self.half, R)

    def inside(self, X):
        return np.all(np.abs(self.own(X)) <= self.half, 1)

    def near(self, X, D):
        q = self.own(X)
        return ((q - np.clip(q, -self.half, self.half)) ** 2).sum(1) < 3 * D * D

    def taylor(self, X, low, D):
        P = np.zeros((len(X), 20))
        P[:, 0] = 2 * D
        k = self.near(X, D)
        if k.any():
            P[k] = (distq.low if low else distq.surface)(self.own(X[k]), *self.mesh, *self.edges)
        return P


class Screw(Solid):
    """rod of radius r0 round |z| < l with round ends and one fin of height a round it: solid where kern.finned < 0."""
    kind = "screw"

    def __init__(self, c, R, s, J=None):
        self.c, self.R, self.s = np.array(c, float), np.array(R, float), s
        self.size = np.array([s["r0"] + s["a"], s["r0"] + s["a"], s["l"] + s["r0"]])
        if J is None:                                   # volume, turning numbers, surface by many points
            n = 400
            th = 2 * np.pi * np.arange(n) / n
            t, w = np.polynomial.legendre.leggauss(n)
            z, w = s["l"] * t, s["l"] * w * 2 * np.pi / n
            r = self.radius(th[:, None], z[None])
            q, l, r0 = r ** 2 / 2, s["l"], s["r0"]
            v = (q * w).sum()
            C, S = np.cos(th)[:, None], np.sin(th)[:, None]
            f = r ** 4 / 4 * w
            cap = 2 / 3 * np.pi * r0 ** 3               # half balls at the ends
            xx = 2 * np.pi * r0 ** 5 / 15
            zz = cap * l * l + 2 * l * np.pi * r0 ** 4 / 4 + xx
            J = np.diag([(f * C * C).sum() + 2 * xx, (f * S * S).sum() + 2 * xx, (q * z ** 2 * w).sum() + 2 * zz])
            J[0, 1] = J[1, 0] = (f * C * S).sum()
            g = r ** 3 / 3 * w * z
            J[0, 2] = J[2, 0] = (g * C).sum()
            J[1, 2] = J[2, 1] = (g * S).sum()
            e = 1e-5
            rt, rz = (self.radius(th[:, None] + e, z[None]) - r) / e, (self.radius(th[:, None], z[None] + e) - r) / e
            J = (J, v + 2 * cap, (np.sqrt(r ** 2 * (1 + rz ** 2) + rt ** 2) * w).sum() + 4 * np.pi * r0 ** 2)
        self.keep = J
        self.J, self.vol, self.area = J

    def radius(self, th, z):
        s = self.s
        return s["r0"] + s["a"] * (1 - (z / s["l"]) ** 4) ** 2 * ((1 + np.cos(th - 2 * np.pi * z / s["pitch"])) / 2) ** s["p"]

    def at(self, c, R):
        return Screw(c, R, self.s, self.keep)

    def taylor(self, X, low, D):
        s = self.s
        return kern.finned(self.own(X), s["r0"], s["a"], s["p"], s["pitch"], s["l"])

    def inside(self, X):
        y, l = self.own(X), self.s["l"]
        r = np.hypot(y[:, 0], y[:, 1])
        m = np.abs(y[:, 2]) < l
        o = np.hypot(r, np.abs(y[:, 2]) - l) <= self.s["r0"]
        o[m] = r[m] <= self.radius(np.arctan2(y[m, 1], y[m, 0]), y[m, 2])
        return o

    def near(self, X, D):
        return np.ones(len(X), bool)


# ---------------------------------------------------------------- rooms
class BoxRoom:
    kind = "box"

    def __init__(self, lo, hi):
        self.lo, self.hi = np.array(lo, float), np.array(hi, float)
        self.vol = np.prod(self.hi - self.lo)

    def weight(self, X, D, p):
        return kern.wallbox(X, self.lo, self.hi, D, p)

    def inside(self, X):
        return np.all((X >= self.lo) & (X <= self.hi), 1)

    def far(self, c, e):
        with np.errstate(divide="ignore"):
            return np.min([np.where(e[:, k] > 0, (self.hi[k] - c[k]) / e[:, k], np.where(e[:, k] < 0, (self.lo[k] - c[k]) / e[:, k], np.inf)) for k in range(3)], 0)

    def shells(self, c, e, S):
        return [planehits(c, e, [*I3[i], v]) for i in range(3) for s in S for v in (self.lo[i] + s, self.hi[i] - s)]

    def gap(self, b):
        r = np.abs(b.R) @ b.size if b.kind == "box" else b.size
        return min((b.c - r - self.lo).min(), (self.hi - b.c - r).min())


class Round:
    """all within R of the piece |z| < l of an axis along z through c (l = 0: a round room)."""
    kind = "round"

    def __init__(self, c, R, l=0.0):
        self.c, self.R, self.l = np.array(c, float), float(R), float(l)
        self.lo, self.hi = self.c - (R, R, R + l), self.c + (R, R, R + l)
        self.vol = 4 / 3 * np.pi * R ** 3 + 2 * l * np.pi * R * R

    def weight(self, X, D, p):
        return kern.wallround(X, self.c, self.R, self.l, D, p)

    def inside(self, X):
        y = X - self.c
        y = np.column_stack([y[:, :2], np.maximum(np.abs(y[:, 2]) - self.l, 0)])
        return (y * y).sum(1) <= self.R ** 2

    def far(self, c, e):
        return ballhits(c, e, self.c, self.R)[1]

    def shells(self, c, e, S):
        return [ballhits(c, e, self.c, self.R - s)[1] for s in S if s < self.R]

    def gap(self, b):
        if b.kind == "ball":
            return self.R - np.linalg.norm(b.c - self.c) - b.a
        if b.kind == "screw":
            return self.R - b.size[0]
        q = b.c + b.mesh[0] @ b.R.T - self.c
        return self.R - np.linalg.norm(q, axis=1).max()


def apart(a, b):
    """gap between two solids (balls; level boxes)."""
    if a.kind == b.kind == "ball":
        return np.linalg.norm(a.c - b.c) - a.a - b.a
    if a.kind == b.kind == "box":
        return np.linalg.norm(np.maximum(np.abs(a.c - b.c) - a.half - b.half, 0))
    raise ValueError("this pair of solids has no points yet")


# ---------------------------------------------------------------- the space of one pose
class Space:
    def __init__(self, room, bodies, h, reach=1.5, power=2, layers=(), off=(0., 0., 0.)):
        self.room, self.bodies, self.h, self.D, self.p = room, list(bodies), float(h), reach * h, power
        self.layers = np.array(layers, float)
        self.o = room.lo - np.array(off) * h - 1e-12
        self.nc = np.ceil((room.hi - self.o) / h - 1e-9).astype(int)
        self.g = self.nc + 3
        nl, nb = len(layers), len(self.bodies)
        self.half = np.array([np.ceil((b.size + self.D * 3 ** .5) / h + 1e-9).astype(int) for b in self.bodies])
        self.gb = 2 * self.half + 3
        m = int(np.prod(self.g))
        self.start, n = {}, 0
        for f in ["a"] + ["w%d" % j for j in range(nl)]:
            self.start[f] = n
            n += 3 * m
        for b in range(nb):
            self.start["p", b] = n
            n += m
            for j in range(4 * (nl + 1)):
                self.start["o", b, j] = n
                n += 3 * int(np.prod(self.gb[b]))
        self.nf, self.n, self.nl, self.nb, self.m = n, n + 6 * nb, nl, nb, m
        self.sR = np.array([[self.start[f] + k * m for k in range(3)] for f in ["a"] + ["w%d" % j for j in range(nl)]])
        self.sP = np.array([self.start["p", b] for b in range(nb)])
        self.sO = np.array([[[self.start["o", b, j] + k * int(np.prod(self.gb[b])) for k in range(3)] for j in range(4 * (nl + 1))] for b in range(nb)])
        self.R = np.array([b.R for b in self.bodies])
        self.c = np.array([b.c for b in self.bodies])
        z = (0, 0, 0)
        self.edge = [self.ids(z, self.g, (1 if k == 0 else 2, 1 if k == 1 else 2, 1 if k == 2 else 2)) for k in range(3)]
        self.edgeo = [[self.ids(z, g, (1 if k == 0 else 2, 1 if k == 1 else 2, 1 if k == 2 else 2)) for k in range(3)] for g in self.gb]
        self.cube = self.ids(z, self.g, (3, 3, 3))

    @staticmethod
    def ids(c, g, deg):
        r = [np.arange(c[i], c[i] + deg[i] + 1) for i in range(3)]
        return (((r[0][:, None, None] * g[1]) + r[1][None, :, None]) * g[2] + r[2][None, None, :]).ravel()

    def distances(self, X, low=False):
        return np.array([b.taylor(X, low, self.D) for b in self.bodies])

    def cell(self, X):
        return np.clip(np.floor((X - self.o) / self.h).astype(int), 0, self.nc - 1)

    def own(self, b, X):
        y = self.bodies[b].own(X) / self.h
        return np.clip(np.floor(y).astype(int), -self.half[b], self.half[b] - 1) + self.half[b], y

    def cuts(self):
        """planes of the carried lattices within their reach."""
        return [[*b.R[:, i], b.R[:, i] @ b.c + k * self.h] for b, H in zip(self.bodies, self.half) for i in range(3) for k in range(1 - H[i], H[i])]

    def planes(self):
        return [[*I3[i], self.o[i] + k * self.h] for i in range(3) for k in range(self.nc[i] + 1)]

    def look(self, X, x):
        """flow at points outside the solids and inside the room."""
        return kern.look(X, self.room.weight(X, self.D, self.p), self.distances(X, True), self.R, self.c, self.D, self.p, self.layers, self.h, self.o, self.nc, self.g,
                         self.half, self.gb, self.sR, self.sP, self.sO, np.asarray(x), self.nf)

    def owner(self, X):
        o = np.full(len(X), -1)
        for i, b in enumerate(self.bodies):
            o[b.inside(X)] = i
        return o

    def velocity(self, X, x):
        """the same anywhere: rigid in the solids, nought outside the room."""
        k = self.owner(X)
        u = np.zeros(X.shape)
        V = x[self.nf:].reshape(-1, 6)
        for i, b in enumerate(self.bodies):
            q = k == i
            u[q] = V[i, :3] + np.cross(V[i, 3:], X[q] - b.c)
        f = (k < 0) & self.room.inside(X)
        if f.any():
            u[f] = self.look(X[f], x)
        return u, k < 0

    def pulled(self, X, x, Y, bodies, V):
        """the flow x of this place with the solids now at `bodies`, moving with V: the whole old flow read at M(x) = x - sum_b H_b(x) x way of b's matter,
        A -> (grad M)^T A(M), speeds -> adj(grad M) u(M). Changed speeds: the solved answer Y (numbers per unit motion) at the old place first."""
        U = np.empty((self.nb, 6))
        Q = [a.R @ b.R.T for a, b in zip(self.bodies, bodies)]         # directions now -> then
        for i in range(self.nb):
            U[i] = np.concatenate([Q[i] @ V[i, :3], Q[i] @ V[i, 3:]])
        U = U.ravel()
        y = x if np.array_equal(U, x[self.nf:]) else np.concatenate([x[:self.nf] + Y @ (U - x[self.nf:]), U])
        H = kern.shares(self.room.weight(X, self.D, self.p), np.array([b.taylor(X, True, self.D) for b in bodies]), np.array([b.R for b in bodies]), self.D, self.p)
        M, J = X.copy(), np.repeat(I3[None], len(X), 0)
        for i, (a, b) in enumerate(zip(self.bodies, bodies)):
            d = X - (a.c + (X - b.c) @ Q[i].T)
            M = M - H[:, i, :1] * d
            J = J - H[:, i, 0][:, None, None] * (I3 - Q[i]) - d[:, :, None] * H[:, i, None, 1:]
        G = np.stack([np.cross(J[:, 1], J[:, 2]), np.cross(J[:, 2], J[:, 0]), np.cross(J[:, 0], J[:, 1])], 2)
        return np.einsum("nij,nj->ni", G, self.velocity(M, y)[0])


class Way:
    """the solids from one pose to the next, each at even speed and turning."""

    def __init__(self, a, b, dt):
        self.w = [travel.Told(p, q, dt) for p, q in zip(a, b)]

    def at(self, t):
        q = [w.at(t) for w in self.w]
        return [z[0] for z in q], np.array([z[1] for z in q])


# ---------------------------------------------------------------- steps
class March:
    def __init__(self, room, bodies, h, points, mu=1.0, rho=0.0, ratio=1.0, e=.25, order=4, sub=1, reach=1.5, layers=(), off=(0., 0., 0.), n=3, ridge=1e-13, workers=4, fade=True, carry=True):
        self.arg = dict(h=h, reach=reach, layers=layers, off=off)
        self.room, self.h, self.mu, self.rho, self.e, self.order, self.sub, self.ridge, self.n = room, h, mu, rho, e, order, sub, ridge, n
        self.rhob = np.broadcast_to(ratio, len(bodies)) * rho
        self.basic = sorted([2 * L for L in layers] + [reach * h])
        self.points, self.fade, self.carry = points, fade, carry      # carry False (control): round 6's old flow standing still, one solve a step
        self.pool = ThreadPoolExecutor(workers)
        self.info = {}
        self.space = Space(room, bodies, **self.arg)
        self.x, self.last = np.zeros(self.space.n), 0.0
        self.refine = 1

    def narrow(self, bodies):
        """the thin shells of points, a factor 4 apart until under half the narrowest gap. Returns the gap."""
        g = [self.room.gap(b) for b in bodies] + [apart(a, b) for i, a in enumerate(bodies) for b in bodies[:i]]
        gap = min(g)
        assert gap > 0, "solids or walls touch: not in this form"
        self.shells = list(self.basic)
        while self.shells[0] >= gap / 2:
            self.shells.insert(0, self.shells[0] / 4)
        self.info["gap"] = float(gap)
        return gap

    def chunks(self, f, X, n=3000):
        r = list(self.pool.map(f, [X[k:k + n] for k in range(0, len(X), n)]))
        return [np.concatenate(z) for z in zip(*r)] if isinstance(r[0], tuple) else np.concatenate(r)

    def assemble(self, new, source=None):
        """K, M (upper), push of the old flow, sum of its square, sums beside."""
        t = time.perf_counter()
        self.narrow(new.bodies)
        X, w = self.points(new, self)
        tick("points", t)
        t = time.perf_counter()
        uo, sq, tally = None, 0.0, None
        if source is not None:
            uo, by = self.chunks(source, X)
            sq, tally = float(w @ (uo ** 2).sum(1)), w @ by
        tick("old flow", t)
        t = time.perf_counter()
        # lots of points that see the same functions
        c = new.cell(X)
        key = (c[:, 0] * new.nc[1] + c[:, 1]) * new.nc[2] + c[:, 2]
        on = np.empty((new.nb, len(X)), bool)
        for b, B in enumerate(new.bodies):
            on[b] = B.near(X, new.D)
            k = new.own(b, X)[0]
            k = ((k[:, 0] * new.gb[b][1] + k[:, 1]) * new.gb[b][2] + k[:, 2] + 1) * on[b]
            key = key * (int(np.prod(new.gb[b])) + 1) + k
        wall = self.chunks(lambda q: self.room.weight(q, new.D, new.p)[:, 0], X) > 0
        o = np.argsort(key, kind="stable")
        lots = np.split(o, np.nonzero(np.diff(key[o]))[0] + 1)
        nl = new.nl
        sets = []
        for g in lots:
            i, cc = g[0], c[g[0]]
            base = (cc[0] * new.g[1] + cc[1]) * new.g[2] + cc[2]
            fr = 1 + nl if wall[g].any() else 1
            ids = [np.concatenate([new.sR[f, k] + base + new.edge[k] for f in range(fr) for k in range(3)])]
            for b in range(new.nb):
                if on[b, i]:
                    k = new.own(b, X[i:i + 1])[0][0]
                    bb = (k[0] * new.gb[b][1] + k[1]) * new.gb[b][2] + k[2]
                    ids += [new.sP[b] + base + new.cube, np.concatenate([new.sO[b, j, a] + bb + new.edgeo[b][a] for j in range(4 * (nl + 1)) for a in range(3)]), new.nf + 6 * b + np.arange(6)]
            sets.append((fr, np.concatenate(ids)))
        W = Writer([(np.sort(s), np.sort(s)) for _, s in sets], new.n)
        tick("pattern", t)
        rhs = np.zeros(new.n)

        def work(z):
            (fr, ids), g = z
            m = len(ids)
            K, M, r = np.zeros((m, m)), np.zeros((m, m)), np.zeros(m)
            size = max(16, int(3e6 / 9 / m))
            for a in range(0, len(g), size):
                i = g[a:a + size]
                Y, v = X[i], np.sqrt(w[i])
                bs = [b for b in range(new.nb) if on[b, i[0]]]
                P = np.array([new.bodies[b].taylor(Y, False, new.D) for b in bs]).reshape(len(bs), len(Y), 20)
                Jr, JH, Jo = kern.jets(self.room.weight(Y, new.D, new.p), P, new.R[bs], new.D, new.p, new.layers)
                B, C = np.empty((len(Y), 6, m)), np.empty((len(Y), 3, m))
                T = (Y - new.o) / new.h - c[i]
                kern.edges(T, new.h, Jr[:, :fr], v, B, C, 0)
                at = 54 * fr
                for j, b in enumerate(bs):
                    H = np.ascontiguousarray(JH[:, j])
                    kern.film(T, new.h, H, v, B, C, at)
                    at += 64
                    k, y = new.own(b, Y)
                    q = slice(at, at + 216 * (nl + 1))
                    kern.edges(y - (k[0] - new.half[b]), new.h, Jo[:, j], v, B, C, at)
                    R = new.R[b]
                    if np.abs(R - I3).max() > 1e-15:
                        B[:, :, q], C[:, :, q] = np.matmul(turn(R), B[:, :, q]), np.matmul(R, C[:, :, q])
                    at = q.stop
                    kern.rigid(Y - new.c[b], H, v, B, C, at)
                    at += 6
                B, C = B.reshape(-1, m), C.reshape(-1, m)
                K += B.T @ B
                M += C.T @ C
                if uo is not None:
                    r += C.T @ (uo[i] * v[:, None]).ravel()
            return ids, K, M, r
        t = time.perf_counter()
        todo = list(zip(sets, lots))
        for k in range(0, len(todo), 12):               # a few lots waiting at a time, written in the same order
            for ids, K, M, r in self.pool.map(work, todo[k:k + 12]):
                kern.scatter(W.ptr, W.ix, ids, K, M, W.K, W.M, W.pos)
                rhs[ids] += r
        tick("sums", t)
        self.info.update(points=len(X), lots=len(lots), volume=float(w.sum() + sum(b.vol for b in new.bodies) - self.room.vol), biggest=max(len(s) for _, s in sets))
        K, M = W.done()
        return K, M, rhs, sq, tally

    def solve(self, new, A, B):
        """free part for right sides B (n, k); A upper csr (as quick.March.solve)."""
        nf = new.nf
        d = A.diagonal()[:nf]
        top = np.zeros(nf)
        cut = sorted(new.start.values()) + [nf]
        for u, v in zip(cut[:-1], cut[1:]):
            top[u:v] = d[u:v].max(initial=0)
        use = np.nonzero(d > 1e-14 * top)[0]
        s = 1 / np.sqrt(d[use])
        Q = A[use]
        Q = Q[:, use]
        Q.sort_indices()
        Q.data *= np.repeat(s, np.diff(Q.indptr)) * s[Q.indices]
        Q.data[Q.indptr[:-1]] += self.ridge * np.maximum(1, top[use] / d[use])      # upper half: the diagonal stands first
        t = time.time()
        import pypardiso
        ps = pypardiso.PyPardisoSolver(mtype=2)
        ps.factorize(Q)
        R = np.asfortranarray(s[:, None] * B[use])
        y = ps.solve(Q, R).reshape(len(use), -1)
        diag, QT = Q.diagonal()[:, None], Q.T
        for _ in range(self.refine):
            y = y + ps.solve(Q, np.asfortranarray(R - (Q @ y + QT @ y - diag * y))).reshape(len(use), -1)
        self.info["factor_GB"] = 8e-9 * ps.get_iparm(18)
        ps.free_memory(everything=True)
        X = np.zeros((nf, B.shape[1]))
        X[use] = s[:, None] * y
        self.info.update(unknowns=len(use), nnz=Q.nnz, t_solve=time.time() - t)
        return X

    def fluid(self, space, x):
        """what the matter outside the solids holds."""
        return lambda Y: space.velocity(Y, x)

    def stage(self, bodies, al, ab, source, bits, V=None, F=None):
        """one solve of weights al (fluid density / time) and ab (solids'): held speed by `source`, the solids' matter holds `bits`."""
        t0 = time.time()
        new = Space(self.room, bodies, **self.arg)
        K, M, r, sq, tally = self.assemble(new, source)
        t1 = time.time()
        nf, nb = new.nf, new.nb
        A = K                                           # in the same place (memory): K comes back below as A - al M
        A.data *= self.mu
        for k in range(0, len(A.data), 10 ** 7):
            A.data[k:k + 10 ** 7] += al * M.data[k:k + 10 ** 7]
        del K
        KR, KK = A[:nf][:, nf:].toarray(), A[nf:][:, nf:].toarray()
        KK = KK + np.triu(KK, 1).T
        Y = self.solve(new, A, np.concatenate([al * r[:nf, None], -KR], 1))
        S = KK + KR.T @ Y[:, 1:]
        push = al * r[nf:] - KR.T @ Y[:, 0]
        MB, gb = np.zeros((6 * nb, 6 * nb)), np.zeros(6 * nb)
        if ab is not None:
            for i, b in enumerate(bodies):
                J, q = b.inertia(), slice(6 * i, 6 * i + 6)
                MB[q, q] = ab[i] * np.block([[I3 * b.vol, np.zeros((3, 3))], [np.zeros((3, 3)), np.trace(J) * I3 - J]])
                gb[q] = ab[i] * bits[i].momentum(b.vol, J)
        if V is None:
            V = np.linalg.solve(S + MB, np.asarray(F, float).ravel() + push + gb)
        V = np.asarray(V, float).ravel()
        x = np.concatenate([Y[:, 0] + Y[:, 1:] @ V, V])
        sym = lambda Z: float(2 * (x @ (Z @ x)) - Z.diagonal() @ (x * x))
        fluid, m = S @ V - push, sym(M)
        rub = sym(A) - al * m
        q = dict(self.info, V=V.reshape(nb, 6), fluid=fluid.reshape(nb, 6), S=S, loss=rub, K=.5 * self.rho * m, lost=.5 * self.rho * (m + sq - 2 * float(r @ x)),
                 mirror=.5 * self.rho * (4 * m - 4 * float(r @ x) + sq), tally=tally, t_setup=t1 - t0)
        return new, x, Y[:, 1:], q

    def rest(self, bodies, V):
        """slow flow round the solids with speeds V: a start."""
        self.space, self.x, self.y, q = self.stage(bodies, 0.0, None, None, None, V=V)
        self.last, self.lost, self.al = q["K"], q["loss"], 0.0
        return q

    def still(self):
        self.x = np.zeros(self.space.n)
        self.last = 0.0

    def blend(self, parts, way):
        """sum of factor x flow, each brought to where the solids are now."""
        room = self.room

        def flow(X, t):
            bodies, V = way.at(t)
            k = np.full(len(X), -1)
            for i, b in enumerate(bodies):
                k[b.inside(X)] = i
            u = np.zeros(X.shape)
            for i, b in enumerate(bodies):
                q = k == i
                u[q] = V[i, :3] + np.cross(V[i, 3:], X[q] - b.c)
            f = (k < 0) & room.inside(X)
            if f.any():
                u[f] = sum(a * S.pulled(X[f], x, Y, bodies, V) for a, S, x, Y in parts)
            return u
        return flow

    def go(self, t, told=None, F=None):
        """one step. told: time since the step's start -> (solids, speeds (nb, 6)); else free under the loads F (nb, 6) or a function of time."""
        push = lambda u: F(u) if callable(F) else F
        s0, x0, y0, K0 = self.space, self.x, self.y, self.last
        nb = s0.nb
        V0 = x0[s0.nf:].reshape(nb, 6)
        now = self.fluid(s0, x0)
        bits = [travel.Bits.rigid(v) for v in V0]
        speed = lambda q: told(q)[1] if told else None
        moved = lambda B, V, g: [b.at(b.c + g * v[:3], travel.spin(g * v[3:]) @ b.R) for b, v in zip(B, V)]
        turned = lambda bits, B, A: [z.turned(b.R @ a.R.T) for z, b, a in zip(bits, B, A)]

        def source(held, way):
            def f(X):
                Y = way(X)
                u, out = held(Y)
                return u, np.stack([(~out).astype(float), (u * u).sum(1)], 1)
            return f
        sums = lambda q, was: dict(q, T=.5 * self.rho * q["tally"][1] - was, stray=q["tally"][0] / self.room.vol)
        e, out = self.e, {}
        if not self.carry:                              # control only
            q2 = told(t)[0]
            s2, x2, y2, b = self.stage(q2, self.rho / t, None, source(now, lambda X: X), None, V=speed(t))
            out["last"] = sums(b, K0)
        else:
            g1, g2 = (1 - e) * t / 2, e * t
            q1 = told(g1)[0] if told else moved(s0.bodies, V0, g1)
            f1 = self.blend([(1., s0, x0, y0)], Way(s0.bodies, q1, g1))
            wa = lambda X: travel.back(X, f1, g1, self.sub, self.order)
            bits = turned(bits, q1, s0.bodies)
            s1, x1, y1, a = self.stage(q1, self.rho / g1, self.rhob / g1, source(now, wa), bits, speed(g1), push(g1))
            out["first"] = sums(a, K0)
            here = self.fluid(s1, x1)

            def held(Y):
                u, o = here(Y)
                return 2 * u - now(wa(Y))[0], o
            V1 = x1[s1.nf:].reshape(nb, 6)
            bits = [z.mirror(v) for z, v in zip(bits, V1)]
            q2 = told(t)[0] if told else moved(q1, 2 * V1 - V0, g1 + g2)
            f2 = self.blend([(2., s1, x1, y1), (-1., s0, x0, y0)], Way(q1, q2, g1 + g2))
            wb = lambda X: travel.back(X, f2, g1 + g2, self.sub, self.order)
            s2, x2, y2, b = self.stage(q2, self.rho / g2, self.rhob / g2, source(held, wb), turned(bits, q2, q1), speed(t), push(t))
            out["last"] = sums(b, a["mirror"])
        self.last, self.lost, self.al = b["K"], b["loss"], self.rho / (e * t if self.carry else t)
        self.space, self.x, self.y = s2, x2, y2
        return out

    def witness(self, add=1):
        """the solved flow read again with one more point a way: relative change of loss, of motion energy, of the solve's energy."""
        keep, x = self.n, self.x
        sym = lambda Z: float(2 * (x @ (Z @ x)) - Z.diagonal() @ (x * x))
        self.n, info, pts = keep + add, dict(self.info), self.points
        self.points = pts.more() if hasattr(pts, "more") else pts
        K, M = self.assemble(self.space)[:2]
        self.n, self.info, self.points = keep, info, pts
        a, b = self.mu * sym(K), .5 * self.rho * sym(M)
        al = 2 * self.al / self.rho if self.rho else 0.0
        return a / self.lost - 1, b / self.last - 1 if self.last else 0.0, (a + al * b) / (self.lost + al * self.last) - 1


def turn(R):
    from lean import turn as f
    return f(R)


def memory():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


# ---------------------------------------------------------------- points
def planehits(c, e, q):
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.nan_to_num((q[3] - c @ np.array(q[:3])) / (e @ np.array(q[:3])), nan=0, posinf=0, neginf=0)


def ballhits(c, e, m, a):
    q = m - c
    B = (e * q).sum(-1)
    s = np.sqrt(np.maximum(B * B - (q * q).sum(-1) + a * a, 0))
    return B - s, B + s


def along(c, e, wa, br, n, h, power=2):
    """points on rays c + r e between the sorted breaks br (rays, m): n + 4 x length in cells."""
    a, L = br[:, :-1], np.diff(br, axis=1)
    r, k = np.nonzero(L > 1e-10 * h)
    a, L = a[r, k], L[r, k]
    m = n + np.maximum(0, np.ceil(quad.RISE * L / h - .5)).astype(int)
    Xs, Ws = [], []
    for q in np.unique(m):
        t, w = quad.gauss01(int(q))
        i = m == q
        rr = a[i, None] + L[i, None] * t
        cc = c if c.ndim == 1 else c[r[i]][:, None]
        Xs.append((cc + rr[:, :, None] * e[r[i]][:, None]).reshape(-1, 3))
        Ws.append((wa[r[i]][:, None] * L[i, None] * w * rr ** power).ravel())
    return np.concatenate(Xs), np.concatenate(Ws)


class Rays:
    """balls, one or two: rays from each centre to the walls, or to the plane half way in the gap between the balls. nang x 2 nang rays a ball."""

    def __init__(self, nang=60, flat=False):
        self.nang, self.flat = nang, flat               # flat: pole along z always (as the frozen code)

    def more(self):
        return Rays(self.nang + 8, self.flat)

    def __call__(self, new, m):
        room, h, B, S = new.room, new.h, new.bodies, m.shells
        ct, wt = np.polynomial.legendre.leggauss(self.nang)
        nf = 2 * self.nang
        ph = (np.arange(nf) + .37) * np.pi / self.nang
        st = np.sqrt(1 - ct ** 2)
        E = np.stack([(st[:, None] * np.cos(ph)).ravel(), (st[:, None] * np.sin(ph)).ravel(), np.repeat(ct, nf)], 1)
        wa0 = np.repeat(wt, nf) * np.pi / self.nang
        planes = new.planes() + new.cuts()
        Xs, Ws = [], []
        for i, b in enumerate(B):
            c, e, wa = b.c, E, wa0
            z = None
            if len(B) == 2:                             # the pole towards the other ball
                o = B[1 - i]
                D = np.linalg.norm(o.c - c)
                z = (o.c - c) / D
                mid = [*z, z @ c + (D + b.a - o.a) / 2]
            elif not self.flat and room.kind == "round" and np.linalg.norm(c - room.c) > 1e-9:
                z = (c - room.c) / np.linalg.norm(c - room.c)
            if z is not None:
                x = np.cross(z, I3[np.argmin(np.abs(z))])
                x /= np.linalg.norm(x)
                e = E @ np.array([x, np.cross(z, x), z])
            if len(B) == 2:                             # directions cut at the rim, where the half-way plane meets the walls: two sets of rays, each smooth
                f = lambda u: room.far(c, u) - (lambda t: np.where(t > 0, t, np.inf))(planehits(c, u, mid))
                fr = np.array([x, np.cross(z, x), z])
                ray = lambda th: np.stack([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), np.cos(th)], 1) @ fr
                u, v = np.zeros(nf), np.full(nf, np.pi / 2)
                for _ in range(50):
                    q = (u + v) / 2
                    u, v = np.where(f(ray(q)) > 0, q, u), np.where(f(ray(q)) > 0, v, q)
                es, ws = [], []
                for p, q in ((0 * u, u), (u, 0 * u + np.pi)):
                    t, w = quad.gauss01(self.nang // 2)
                    th = p + (q - p) * t[:, None]
                    es += [ray(k) for k in th]
                    ws += [k for k in w[:, None] * (q - p) * np.sin(th) * np.pi / self.nang]
                e, wa = np.concatenate(es), np.concatenate(ws)
            far = room.far(c, e)
            if len(B) == 2:
                t = planehits(c, e, mid)
                far = np.where(t > 0, np.minimum(far, t), far)
            br = [np.full(len(e), b.a), far] + [np.full(len(e), b.a + s) for s in S] + [planehits(c, e, q) for q in planes] + room.shells(c, e, S)
            for j, q in enumerate(B):
                if j != i:
                    br += [v for s in S for v in ballhits(c, e, q.c, q.a + s)]
                if m.fade:                              # where its share ends
                    br += list(ballhits(c, e, q.c, q.ends(new.D)))
            br = np.sort(np.clip(np.stack(br, 1), b.a, np.maximum(far, b.a)[:, None]), 1)
            X, W = along(c, e, wa, br, m.n, h)
            Xs.append(X)
            Ws.append(W)
        return np.concatenate(Xs), np.concatenate(Ws)


class Axis:
    """a screw on the axis of a round-ended tube: level rays from the axis, rays from the ends' centres. nt directions, pieces along cut at both lattices."""

    def __init__(self, nt=64):
        self.nt = nt

    def more(self):
        return Axis(self.nt + 8)

    def __call__(self, new, m):
        room, h, b, S, nt = new.room, new.h, new.bodies[0], m.shells, self.nt
        l, R = room.l, room.R
        assert abs(b.s["l"] - l) < 1e-12 and np.abs(b.c - room.c).max() < 1e-12 and abs(b.R[2, 2] - 1) < 1e-12
        th = 2 * np.pi * (np.arange(nt) + .37) / nt
        co, si = np.cos(th), np.sin(th)
        z = [-l, l] + [v - b.c[2] for v in new.o[2] + h * np.arange(new.nc[2] + 1)] + [k * h for k in range(-int(l / h) - 1, int(l / h) + 2)]
        z = np.unique(np.round([v for v in z if -l <= v <= l], 11))
        Z, V = [], []
        for u, v in zip(z[:-1], z[1:]):
            t, w = quad.gauss01(m.n + 1 + int(np.ceil(quad.RISE * (v - u) / h - .5)))
            Z.append(u + (v - u) * t)
            V.append((v - u) * w)
        Z, V = np.concatenate(Z), np.concatenate(V)
        T = np.repeat(np.arange(nt), len(Z))
        z = np.tile(Z, nt)
        e = np.stack([co[T], si[T], 0 * z], 1)
        an = np.arctan2(b.R[1, 0], b.R[0, 0])
        jobs = [(np.column_stack([0 * z, 0 * z, z]), e, np.tile(V, nt) * 2 * np.pi / nt, b.radius(th[T] - an, z), 1)]
        ca, wc = quad.gauss01(nt // 4)
        for s in (1, -1):
            C, T = np.repeat(ca, nt), np.tile(np.arange(nt), len(ca))
            q = np.sqrt(1 - C * C)
            jobs.append((np.tile([0, 0, s * l], (len(C), 1)), np.stack([q * co[T], q * si[T], s * C], 1), np.repeat(wc, nt) * 2 * np.pi / nt, np.full(len(C), b.s["r0"]), 2))
        Xs, Ws = [], []
        for c, e, W, r0, pw in jobs:
            c = c + b.c
            br = [r0, np.full(len(e), R)] + [r0 + s for s in S] + [np.full(len(e), R - s) for s in S]
            for q in new.planes() + new.cuts():
                if pw == 2 or abs(q[2]) < .5:
                    with np.errstate(divide="ignore", invalid="ignore"):
                        br.append(np.nan_to_num((q[3] - c @ np.array(q[:3])) / (e @ np.array(q[:3])), nan=0, posinf=0, neginf=0))
            br = np.sort(np.clip(np.stack(br, 1), r0[:, None], R), 1)
            X, V = along(c, e, W, br, m.n, h, pw)
            Xs.append(X)
            Ws.append(V)
        return np.concatenate(Xs), np.concatenate(Ws)


class Bricks:
    """level boxes in a box room: bricks between the lattices' planes and the walls' shells, cut at the faces and at the shells round, across and inside the edges of each box where a brick lies within the shell."""

    def __call__(self, new, m):
        room, h, S = new.room, new.h, m.shells
        cuts = new.cuts()
        assert all(np.abs(b.R - I3).max() < 1e-14 for b in new.bodies), "level boxes only"
        Xs, Ws = [], []
        for c in np.ndindex(*new.nc):
            lo = new.o + np.array(c) * h
            lo, hi = np.maximum(lo, room.lo), np.minimum(lo + h, room.hi)
            if np.any(hi - lo < 1e-9 * h):
                continue
            b = [quad.breaks(lo[i], hi[i], room.lo[i], room.hi[i], S, [q[3] / q[i] for q in cuts if abs(q[i]) > .5]) for i in range(3)]
            P = [np.array([[b[0][i], b[1][j], b[2][k]], [b[0][i + 1], b[1][j + 1], b[2][k + 1]]]) for i, j, k in np.ndindex(*[len(q) - 1 for q in b])]
            for s in new.bodies:
                P = self.cut(P, s, 0.0, [0.0], h)
            P = [p for p in P if not any(np.all(np.abs(p.mean(0) - s.c) < s.half) for s in new.bodies)]
            for g in sorted(S, reverse=True):
                for s in new.bodies:
                    P = self.cut(P, s, g, [-g, 0.0, g], h)
            for p in P:
                q = [quad.gauss01(quad.need(m.n, p[1, i] - p[0, i], h)) for i in range(3)]
                x = [p[0, i] + (p[1, i] - p[0, i]) * q[i][0] for i in range(3)]
                Xs.append(np.stack(np.meshgrid(*x, indexing="ij"), -1).reshape(-1, 3))
                Ws.append((np.prod(p[1] - p[0]) * q[0][1][:, None, None] * q[1][1][:, None] * q[2][1]).ravel())
        return np.concatenate(Xs), np.concatenate(Ws)

    @staticmethod
    def cut(P, s, g, at, h):
        """bricks nearer than g to the box, cut at its faces moved by `at`."""
        tol = 1e-10 * h
        for i in range(3):
            out = []
            v = [s.c[i] + e * (s.half[i] + a) for e in (-1, 1) for a in at if s.half[i] + a > 0]
            for p in P:
                if np.any(np.maximum(p[0] - s.c - s.half, s.c - s.half - p[1]) >= g - tol):
                    out.append(p)
                    continue
                z = [p[0, i]] + sorted(x for x in v if p[0, i] + tol < x < p[1, i] - tol) + [p[1, i]]
                for a, b in zip(z[:-1], z[1:]):
                    if b - a > tol:
                        q = p.copy()
                        q[0, i], q[1, i] = a, b
                        out.append(q)
            P = out
        return P
