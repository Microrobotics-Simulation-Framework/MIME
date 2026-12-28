"""Finned screw in a round-ended tube of about its own width, forms and functions of many.py.
python screw.py rest OUT.npz ANGLEINDEX 'dict(..)'    |    python screw.py count - ANGLEINDEX 'dict(..)'    |    python screw.py run OUT.npz screwrun-mid-b 'dict(..)' [steps]
dict: p, nt, nz (mesh), qt (points a panel round), n, h, nk, reach"""
import multiprocessing
import resource
import sys
import time

import numpy as np

import dist
import lean
import many
import quad
from lean import lengths
from scenes import DT, RHO, rot
from scenes2 import PLACES, SCREW_CEN, level, screw


class Screw:
    """closed surface of triangles: grid of nt x nz round and along the axis, round caps of nt x nc."""

    def __init__(self, c, R, s, nt=48, nz=48, mesh=None, fit=False):
        self.c, self.R, self.s, self.nt, self.nz = np.array(c, float), np.array(R, float), s, nt, nz
        self.fit = fit
        self.mesh = mesh or self.make()
        V, F = self.mesh[:2]
        a, b, d = V[F[:, 0]], V[F[:, 1]], V[F[:, 2]]
        n = np.cross(b - a, d - a)
        self.area = np.linalg.norm(n, axis=1).sum() / 2
        self.vol = (a * np.cross(b, d)).sum() / 6

    def make(self):
        s, nt, nz = self.s, self.nt, self.nz
        th, z = 2 * np.pi * np.arange(nt) / nt, np.linspace(-s["l"], s["l"], nz + 1)
        r = self.true(th[:, None], z[None])
        r0 = s["r0"]
        if self.fit:
            r, r0 = self.fitted()
        V = [np.stack([r * np.cos(th)[:, None], r * np.sin(th)[:, None], np.broadcast_to(z, r.shape)], -1).reshape(-1, 3)]
        F = []
        for i in range(nt):
            for j in range(nz):
                A, B, C, D = i * (nz + 1) + j, (i + 1) % nt * (nz + 1) + j, (i + 1) % nt * (nz + 1) + j + 1, i * (nz + 1) + j + 1
                F += [(A, B, C), (A, C, D)]             # each quad: below the way A to C, above it
        nc, N = max(4, nt // 6), nt * (nz + 1)
        for e in (1, -1):
            ring = [i * (nz + 1) + (nz if e > 0 else 0) for i in range(nt)]
            for k in range(1, nc):
                a = np.pi / 2 * k / nc
                V.append(np.stack([r0 * np.cos(a) * np.cos(th), r0 * np.cos(a) * np.sin(th), np.full(nt, e * (s["l"] + r0 * np.sin(a)))], -1))
                new = [N + i for i in range(nt)]
                N += nt
                for i in range(nt):
                    q = (ring[i], ring[(i + 1) % nt], new[(i + 1) % nt], new[i])
                    F += [(q[0], q[1], q[2]), (q[0], q[2], q[3])] if e > 0 else [(q[0], q[2], q[1]), (q[0], q[3], q[2])]
                ring = new
            V.append(np.array([[0, 0, e * (s["l"] + r0)]]))
            F += [(ring[i], ring[(i + 1) % nt], N) if e > 0 else (ring[i], N, ring[(i + 1) % nt]) for i in range(nt)]
            N += 1
        V, F = np.concatenate(V), np.array(F)
        P = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        P /= np.linalg.norm(P, axis=1)[:, None]
        return V, F, np.column_stack([P, (P * V[F[:, 0]]).sum(1)])

    def fitted(self):
        """corners so that the panels follow the surface in the mean (least squares), not from inside: radius linear on each
        triangle in angle and height, and a chord's mean way inside its arc put back."""
        import scipy.sparse as sp
        from scipy.sparse.linalg import spsolve
        nt, nz, l = self.nt, self.nz, self.s["l"]
        t, w = quad.gauss01(8)
        a, b = (v.ravel() for v in np.meshgrid(t, t, indexing="ij"))
        wq = np.outer(w, w).ravel()
        i, j = (v.ravel() for v in np.meshgrid(np.arange(nt), np.arange(nz), indexing="ij"))
        low = a > b                                     # triangle A B C (a: round, b: along), else A C D
        N = [1 - np.where(low, a, b), np.where(low, a - b, 0), np.where(low, b, a), np.where(low, 0, b - a)]
        ix = [i * (nz + 1) + j, (i + 1) % nt * (nz + 1) + j, (i + 1) % nt * (nz + 1) + j + 1, i * (nz + 1) + j + 1]
        f = self.true((i[:, None] + a) * 2 * np.pi / nt, -l + (j[:, None] + b) * 2 * l / nz)
        n = nt * (nz + 1)
        A = sum(sp.csr_matrix((np.full(len(i), wq @ (N[p] * N[q])), (ix[p], ix[q])), (n, n)) for p in range(4) for q in range(4))
        y = sum(np.bincount(ix[p], f @ (wq * N[p]), n) for p in range(4))
        e = np.arange(n) % (nz + 1) % nz == 0           # both end rings: the rod's own radius
        x = np.full(n, self.s["r0"])
        x[~e] = spsolve(A[~e][:, ~e].tocsc(), y[~e] - A[~e][:, e] @ x[e])
        g = 1 / (1 - (2 * np.pi / nt) ** 2 / 12)
        return x.reshape(nt, nz + 1) * g, self.s["r0"] * g

    def true(self, th, z):
        s = self.s
        return s["r0"] + s["a"] * (1 - (z / s["l"]) ** 4) ** 2 * ((1 + np.cos(th - 2 * np.pi * z / s["pitch"])) / 2) ** s["p"]

    def at(self, c, R):
        return Screw(c, R, self.s, self.nt, self.nz, self.mesh)

    def size(self):
        s = self.s
        return np.array([s["r0"] + s["a"], s["r0"] + s["a"], s["l"] + s["r0"]])

    def away(self, X):
        return np.zeros(len(X))

    def smooth(self, X):
        return dist.surface((X - self.c) @ self.R, self.mesh[0], self.mesh[1])

    def radius(self, th, z):
        """surface of the triangles seen from the axis, |z| < l (body axes)."""
        V, F, P = self.mesh
        nt, nz, l = self.nt, self.nz, self.s["l"]
        u = np.mod(th, 2 * np.pi) * nt / 2 / np.pi
        i = np.minimum(u.astype(int), nt - 1)
        j = np.clip(((z + l) / (2 * l) * nz).astype(int), 0, nz - 1)
        t = (z + l) / (2 * l) * nz - j
        A, C = V[i * (nz + 1) + j], V[(i + 1) % nt * (nz + 1) + j + 1]
        M = A + t[:, None] * (C - A)
        e = np.stack([np.cos(th), np.sin(th)], 1)
        up = M[:, 0] * e[:, 1] - M[:, 1] * e[:, 0] <= 0    # before the way A to C: the second triangle
        q = P[2 * (i * nz + j) + up]
        return (q[:, 3] - q[:, 2] * z) / (q[:, 0] * e[:, 0] + q[:, 1] * e[:, 1])

    def capradius(self, e, side):
        """from the cap's centre along e (body axes): the cap is convex."""
        n0 = 2 * self.nt * self.nz
        m = (len(self.mesh[1]) - n0) // 2
        P = self.mesh[2][n0:n0 + m] if side > 0 else self.mesh[2][n0 + m:]
        with np.errstate(divide="ignore"):
            q = (P[:, 3] - side * self.s["l"] * P[:, 2]) / np.maximum(e @ P[:, :3].T, 1e-9)
        return q.min(1)

    def inside(self, X):
        y = (X - self.c) @ self.R
        l = self.s["l"]
        o = np.zeros(len(X), bool)
        k = np.abs(y[:, 2]) < l
        o[k] = np.hypot(y[k, 0], y[k, 1]) < self.radius(np.arctan2(y[k, 1], y[k, 0]), y[k, 2])
        for e in (1, -1):
            k = e * y[:, 2] >= l
            if k.any():
                r = y[k] - [0, 0, e * l]
                d = np.maximum(np.linalg.norm(r, axis=1), 1e-300)
                o[k] = d < self.capradius(r / d[:, None], e)
        return o


class Tube:
    """all points within R of a segment along z."""

    def __init__(self, c, l, R):
        self.c, self.l, self.R = np.array(c, float), l, R
        self.lo, self.hi = self.c - (R, R, R + l), self.c + (R, R, R + l)
        self.vol = np.pi * R * R * 2 * l + 4 / 3 * np.pi * R ** 3

    def walls(self, X):
        y = X - self.c
        f = np.clip(y[:, 2], -self.l, self.l)
        r = np.column_stack([y[:, :2], y[:, 2] - f])
        q = np.maximum(np.sqrt((r * r).sum(1)), 1e-300)
        n = r / q[:, None]
        H = np.zeros((len(X), 3, 3))
        H[:, 0, 0] = H[:, 1, 1] = 1
        H[:, 2, 2] = np.abs(y[:, 2]) > self.l
        H = (H - n[:, :, None] * n[:, None, :]) / q[:, None, None]
        yield self.R - q, -n, -H


class Points:
    """rays from the axis (level with it) and from the caps' centres; directions fixed to the screw's mesh: qt Gauss points a panel."""

    def __init__(self, qt=2, n=4):
        self.qt, self.n = qt, n

    def __call__(self, new, old, shells, m):
        room, h, b = new.room, new.h, new.bodies[0]
        l, R = room.l, room.R
        t, w = quad.gauss01(self.qt)
        nt, nz = b.nt, b.nz
        th, wt = ((np.arange(nt)[:, None] + t) * 2 * np.pi / nt).ravel(), np.tile(w * 2 * np.pi / nt, nt)
        z, wz = ((np.arange(nz)[:, None] + t) * 2 * l / nz - l).ravel(), np.tile(w * 2 * l / nz, nz)
        planes = [[*np.eye(3)[i], new.o[i] + k * h] for i in range(3) for k in range(new.nc[i] + 1)] + new.cuts()
        T, Z = np.repeat(th, len(z)), np.tile(z, len(th))
        W = np.repeat(wt, len(z)) * np.tile(wz, len(th))
        e = np.stack([np.cos(T), np.sin(T), 0 * T], 1)
        jobs = [(np.column_stack([0 * T, 0 * T, Z]), e, W, b.radius(T, Z), 1)]
        ca, wa = quad.gauss01(max(12, nt // 2))
        for s in (1, -1):
            C, Q = np.repeat(ca, len(th)), np.tile(th, len(ca))
            S = np.sqrt(1 - C * C)
            e = np.stack([S * np.cos(Q), S * np.sin(Q), s * C], 1)
            jobs.append((np.tile([0, 0, s * l], (len(e), 1)), e, np.repeat(wa, len(th)) * np.tile(wt, len(ca)), b.capradius(e, s), 2))
        Xs, Ws = [], []
        for c, e, W, r0, pw in jobs:
            c, e = b.c + c @ b.R.T, e @ b.R.T
            br = [r0, np.full(len(e), R)] + [r0 + s for s in shells] + [np.full(len(e), R - s) for s in shells]
            br += [np.nan_to_num(self.plane(c, e, q)) for q in planes]
            if old is not None:                         # the old body from the same places
                a = old.bodies[0]
                y, f = (c - a.c) @ a.R, e @ a.R
                br.append(a.radius(np.arctan2(f[:, 1], f[:, 0]), y[:, 2]) if pw == 1 else a.capradius(f, np.sign(y[0, 2])))
            br = np.sort(np.clip(np.stack(br, 1), r0[:, None], R), 1)
            X, V = many.along(c, e, W, br, self.n, h, pw)
            Xs.append(X)
            Ws.append(V)
        yield from many.bycell(new, np.concatenate(Xs), np.concatenate(Ws))

    @staticmethod
    def plane(c, e, q):
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.nan_to_num((q[3] - c @ np.array(q[:3])) / (e @ np.array(q[:3])), nan=0, posinf=0, neginf=0)


def flow(m):
    """mean over |z| < 1.5 of the flow upward through the ring 1.7 < r < 2, its sign changed."""
    s = m.space
    z, wz = np.polynomial.legendre.leggauss(12)
    r, wr = np.polynomial.legendre.leggauss(10)
    r, wr = 1.85 + .15 * r, .15 * wr
    th = 2 * np.pi * (np.arange(64) + .5) / 64
    Z, A, T = np.meshgrid(1.5 * z, r, th, indexing="ij")
    W = (wz[:, None, None] / 2 * (wr * r)[:, None] * np.full(64, 2 * np.pi / 64)).ravel()
    X = np.stack([A * np.cos(T), A * np.sin(T), Z], -1).reshape(-1, 3) + s.room.c
    o = 0.0
    for c, Y, w, _ in many.bycell(s, X, W):
        o += w @ s.velocity(c, Y, m.x)[:, 2]
    return -o


def main(pool=None):
    mode, out, what = sys.argv[1:4]
    k = eval(sys.argv[4], {}) if len(sys.argv) > 4 else {}
    h, n, qt, p, nt, nz, fit = (k.pop(a, b) for a, b in (("h", 1.0), ("n", 4), ("qt", 2), ("p", 4), ("nt", 48), ("nz", 48), ("fit", False)))
    s = screw(p)
    room = Tube(SCREW_CEN, s["l"], s["R"])
    run = mode == "run"
    if run:
        _, d, t = what.split("-")
        rho, dt = RHO[d], DT[t]
        steps = int(sys.argv[5]) if len(sys.argv) > 5 else 16 if t == "a" else 32
        ang = lambda i: i * dt
    else:
        rho, dt, steps, ang = 0.0, None, 0, lambda i: PLACES[int(what)]
    L = lengths(1.0, rho / dt if run else 0.0, h, least=1 / 16)
    fine, q = [], 1.0
    while 2 * L[0] * q > .15:
        q /= 4
        fine.append(q)
    b = Screw(SCREW_CEN, rot((0, 0, 1), ang(0)), s, nt, nz, fit=fit)
    m = many.March(room, [b], h, Points(qt, n), layers=L, fine=fine, pool=pool, off=tuple(room.lo / h), **k)
    print("triangles", len(b.mesh[1]), "area %.3f volume %.4f" % (b.area, b.vol), "layers", L, "possible unknowns", m.space.n, flush=True)
    if mode == "count":
        t0 = time.time()
        N = g = v = 0
        use, big = set(), 0
        for c, X, w, _ in m.points(m.space, None, m.shells, m):
            v += w.sum()
            N += len(X)
            for q in m.space.groups(X):
                g += 1
                ids = np.concatenate([a[3] for a in m.space.lists(c, X[q[:: max(1, len(q) // 8)]])])
                big = max(big, len(ids))
                use.update(ids.tolist())
        print("points %.2f M" % (N / 1e6), "groups", g, "unknowns", len(use), "a group at most", big, "volume off %.1e" % ((v + b.vol) / room.vol - 1), "%.0f s" % (time.time() - t0))
        return
    say = lambda i, q, f: print(i, "torque %.3f thrust %.3f flow %.5f" % (q["fluid"][5], q["fluid"][2], f), "K %.5g D %.5g pts %.2fM unk %d big %d nnz %.1fM vol %.1e set %.0f solve %.0f s mem %.1f with helpers %.1f" % (
        q["K"], q["loss"], q["points"] / 1e6, q["unknowns"], q["biggest"], q["nnz"] / 1e6, q["volume"] / room.vol - 1, q["t_setup"], q["t_solve"], resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, many.memory(m.pool)), flush=True)
    V = np.array([0, 0, 0, 0, 0, 1.0])
    m.rho = rho
    r = m.step([b], None, V=V)
    f = flow(m)
    say("rest", r, f)
    first = dict(R=r["S"][None], flow0=np.array([f]))
    if not run:
        np.savez_compressed(out, place=int(what), flow=np.array([f]), R=r["S"][None], unknowns=r["unknowns"], points=r["points"], volerr=r["volume"] / room.vol - 1)
        return
    keep = {a: [] for a in "t F T flow K Kold Kdiff D sec unk vol".split()}
    for i in range(1, steps + 1):
        q = m.step([b.at(SCREW_CEN, rot((0, 0, 1), ang(i)))], dt, V=V)
        f = flow(m)
        say(i, q, f)
        for a, v in dict(t=i * dt, F=q["fluid"][:3], T=q["fluid"][3:], flow=f, K=q["K"], Kold=q["Kold"], Kdiff=q["Kdiff"], D=q["loss"], sec=q["t_step"], unk=q["unknowns"], vol=abs(q["volume"] / room.vol - 1)).items():
            keep[a].append(v)
        np.savez_compressed(out, warn=np.zeros(i), K0=r["K"], **first, **{a: np.array(v) for a, v in keep.items()})


if __name__ == "__main__":
    if sys.argv[1] == "count":
        main()
    else:
        with multiprocessing.get_context("spawn").Pool(4, many.one) as p:
            main(p)
