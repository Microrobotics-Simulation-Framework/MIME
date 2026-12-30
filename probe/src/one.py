"""One solve with no old flow, all six motions at once: S (6 x 6), the force a unit motion needs, at three weights density/time (0 and the two solves of a step).
The form's functions all keep volume and fit the walls, so S is never below the exact one (least energy): of two lattices the one with the lower S is nearer the truth, whatever the truth is. Only the points can break this: `more=1` reads again with one more point a way.
python one.py OUT.json body=box|ball|disc|egg half=a,b,c room=lo..|round c=x,y,z rho= dt= h= turn=0|.4|half|least|seedN|deg about z more=0|1"""
import os
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import json
import resource
import sys
import time

import numpy as np
import scipy.sparse as sp
from scipy.spatial.transform import Rotation as Ro

import mine
import quad
import rule
import run
import scenes
import shapes3
from lean import Ball, Box, Room, RoundRoom, SkewBox, Space, least, lengths
import lean


class Egg(SkewBox):
    """ellipsoid of flat pieces (a ball of 20 x 4^k triangles, stretched, volume of the true ellipsoid kept); points on rays from its centre, round room only."""
    def __init__(self, c, half, R, skew, k=2):
        self.c, self.half, self.R = np.array(c, float), np.array(half, float), np.array(R, float)
        self.skew = np.eye(3) if skew is None else skew
        self.S = self.R @ self.skew.T
        g = (1 + 5 ** .5) / 2
        V = np.array([[0, s, t * g] for s in (1, -1) for t in (1, -1)] + [[s, t * g, 0] for s in (1, -1) for t in (1, -1)] + [[t * g, 0, s] for s in (1, -1) for t in (1, -1)], float)
        V = V @ Ro.from_rotvec([.3, .5, .2]).as_matrix().T                        # no edge or corner in a special place
        V /= np.linalg.norm(V[0])
        from scipy.spatial import ConvexHull
        for _ in range(k):
            F = ConvexHull(V).simplices
            V = np.unique(np.round(np.concatenate([V] + [(V[F[:, i]] + V[F[:, j]]) / 2 for i, j in ((0, 1), (1, 2), (2, 0))]), 12), axis=0)
            V /= np.linalg.norm(V, axis=1)[:, None]
        V = V * self.half
        F = ConvexHull(V).simplices
        T = V[F]
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        out = (n * T.mean(1)).sum(1) > 0
        F = np.where(out[:, None], F, F[:, ::-1])
        v = np.abs(np.linalg.det(V[F])).sum() / 6
        V = V * (4 / 3 * np.pi * np.prod(self.half) / v) ** (1 / 3)
        T = V[F]
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        self.area = np.linalg.norm(n, axis=1).sum() / 2
        self.N = n / np.linalg.norm(n, axis=1)[:, None]
        self.b = (self.N * T[:, 0]).sum(1)
        self.vol = float((self.b * np.linalg.norm(n, axis=1) / 2).sum() / 3)
        self.V0, self.mesh = V, (V @ self.skew, F)
        self.wide = np.abs(V @ self.skew).max(0)

    def reach(self):
        return np.abs(self.V0 @ self.S.T).max(0)

    def planes(self):
        return [(self.S @ n, b + self.S @ n @ self.c) for n, b in zip(self.N, self.b)]

    def over(self, X):
        y = (X - self.c) @ self.S
        return np.concatenate([(q @ self.N.T - self.b).max(1) for q in np.array_split(y, len(y) // 20000 + 1)])

    def inside(self, X, tol=0.):
        return self.over(X) <= tol

    def dist(self, X):
        return np.maximum(self.over(X), 1e-300), None, None                      # never above the true way

    def inertia(self):
        """volume integral of r r^T: pyramids from the centre to the pieces."""
        T = self.V0[self.mesh[1]]
        v = np.abs(np.linalg.det(T)) / 6
        q = T.sum(1)
        return self.S @ (np.einsum("n,nij,nik->jk", v, T, T) + np.einsum("n,nj,nk->jk", v, q, q)) @ self.S.T / 20

    def ray(self, e):
        """way to the surface, and way per unit of distance from the face that is hit."""
        q = (e @ self.S) @ self.N.T
        r = np.where(q > 1e-12, self.b / np.maximum(q, 1e-12), np.inf)
        k = r.argmin(1)
        return r[range(len(e)), k], 1 / q[range(len(e)), k]


def starpoints(room, shells, new, old, origin, h, nang, nrad, more=()):
    """quad.ballpoints for a body seen whole from its centre."""
    if hasattr(new, "a"):
        return KEEP(room, shells, new, old, origin, h, nang, nrad, more)
    assert old is None
    ct, wt = np.polynomial.legendre.leggauss(nang)
    ph = (np.arange(2 * nang) + 0.37) * np.pi / nang
    st = np.sqrt(1 - ct ** 2)
    e = np.stack([(st[:, None] * np.cos(ph)).ravel(), (st[:, None] * np.sin(ph)).ravel(), np.repeat(ct, 2 * nang)], 1)
    wa = np.repeat(wt, 2 * nang) * np.pi / nang
    q = new.c - room.ball.c

    def far(a):
        B = e @ q
        return -B + np.sqrt(np.maximum(B * B - q @ q + a * a, 0))
    R = room.ball.a
    end, (ra, sl) = far(R), new.ray(e)
    br = [np.zeros(len(e)), end, ra] + [np.minimum(ra + s * np.minimum(sl, 4), end) for s in shells] + [far(R - s) for s in shells]
    with np.errstate(divide="ignore", invalid="ignore"):
        br += [np.nan_to_num((origin[i] + k * h - new.c[i]) / e[:, i], nan=0, posinf=0, neginf=0) for i in range(3) for k in range(int(np.ceil((room.hi[i] - origin[i]) / h)) + 1)]
        br += [np.nan_to_num((p[3] - new.c @ p[:3]) / (e @ np.array(p[:3])), nan=0, posinf=0, neginf=0) for p in more]
    br = np.sort(np.clip(np.stack(br, 1), 0, end[:, None]), 1)
    a, L = br[:, :-1], np.diff(br, axis=1)
    r, c = np.nonzero(L > 1e-10 * h)
    a, L = a[r, c], L[r, c]
    k = nrad + np.maximum(0, np.ceil(quad.RISE * L / h - .5)).astype(int)
    out = []
    for n in np.unique(k):
        z = k == n
        t, w = quad.gauss01(int(n))
        rr = a[z][:, None] + L[z][:, None] * t
        out.append(((new.c + rr[:, :, None] * e[r[z]][:, None, :]).reshape(-1, 3), (wa[r[z]][:, None] * L[z][:, None] * w * rr ** 2).ravel(), np.repeat(a[z] + L[z] / 2 < ra[r[z]], n)))
    return tuple(np.concatenate([o[i] for o in out]) for i in range(3))


KEEP = quad.ballpoints
quad.ballpoints = starpoints


def main():
    a = dict(body="box", half="1,.8,.6", room="5,4,4", c="1.9,2.07,1.9", rho="1000", dt=".1", h="1", turn="0", tilt="0", more="0", nang="60", k="2")
    out = sys.argv[1]
    for z in sys.argv[2:]:
        k, v = z.split("=")
        assert k in a, k
        a[k] = v
    print(a, flush=True)
    half, c = tuple(map(float, a["half"].split(","))), tuple(map(float, a["c"].split(",")))
    rho, dt, h, k = float(a["rho"]), float(a["dt"]), float(a["h"]), a["turn"]
    room = RoundRoom((3., 3., 3.), 3.) if a["room"] == "round" else Room((0., 0., 0.), tuple(map(float, a["room"].split(","))))
    if k == "least" and a["body"] == "egg":
        sys.path.insert(0, ".")
        import lattice
        Q = lattice.mins(*lattice.ell(*half))[1][0]
        Q = Q if np.linalg.det(Q) > 0 else -Q
    else:
        Q = None if k == "0" else mine.HALFTURN if k == "half" else run.apart(half) if k == "least" else Ro.random(random_state=int(k[4:])).as_matrix() if k.startswith("seed") else scenes.rot((0, 1, 0), float(k[1:])) if k[0] == "y" else scenes.rot((1, 0, 0), float(k[1:])) if k[0] == "x" else scenes.rot((0, 0, 1), float(k))
    P = scenes.rot((0, 0, 1), np.radians(float(a["tilt"])))                      # the body's own turn about z in the room
    if a["body"] == "ball":
        b = Ball(c, half[0])
        b = b if Q is None else b.at(c, Q)
    elif a["body"] == "disc":
        b = shapes3.Prism(c, half, P if Q is None else P @ Q, Q, "q2_16")
    elif a["body"] == "egg":
        b = Egg(c, half, P if Q is None else P @ Q, Q, int(a["k"]))
    else:
        b = Box(c, half, P) if Q is None else SkewBox(c, half, P @ Q, Q)
    g = .375 * dt
    round_ = a["room"] == "round"
    kw = dict(mu=1., rho=rho, extra=0., fields="ap", ntet=3 if round_ else 2, n=3, reach=1.5, gs=2, tensor=2, inward=True, rise=4, ends=True, nang=int(a["nang"]),
              layers=lengths(1., rho / g, h, 4., least(b, h)), sub=1, workers=4)
    m = rule.Base(room, b, h, carry="way", **kw)
    t0 = time.time()
    s = lean.Space(room, b, **m.arg)

    def both(m):
        K, M, _, MB, _, _ = m.assemble(s, None)
        return sp.csr_matrix(K), sp.csr_matrix(M), MB
    K, M, MB = both(m)
    t1 = time.time() - t0
    nf, res, Ys = s.nf, [], []

    def solve(al, ridge=1e-13):
        A = sp.csr_matrix(K + al * M)
        KR, KK = A[:nf][:, nf:].toarray(), A[nf:][:, nf:].toarray()
        KK = KK + np.triu(KK, 1).T
        m.ridge = ridge
        Y = m.solve(s, A, -KR)
        return KK + KR.T @ Y, Y
    full = lambda A, X: X.T @ (A @ X) + X.T @ (A.T @ X) - X.T @ (A.diagonal()[:, None] * X)
    for al in (0., rho / g, rho / (.25 * dt)):
        S, Y = solve(al)
        Ys.append(Y)
        res.append(dict(al=al, S=S.tolist(), energy=full(K + al * M, np.concatenate([Y, np.eye(6)])).tolist()))
        print("al %.0f" % al, "S", np.round(np.diag(S), 4), "unk", m.info["unknowns"], "solve %.0f" % m.info["t_solve"], flush=True)
        json.dump(dict(args=a, layers=m.arg["layers"], res=res), open(out, "w"))
    z = solve(rho / g, 1e-11)[0]
    move = (np.abs(np.diag(z) / np.diag(res[1]["S"]) - 1)).max()
    print("helper term x 100 moves S by %.1e" % move, flush=True)
    mem = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20
    o = dict(args=a, layers=m.arg["layers"], res=res, ridge100=z.tolist(), MB=MB.tolist(), points=int(m.info["points"]), unknowns=int(m.info["unknowns"]), nnz=int(m.info["nnz"]), set_s=t1, solve_s=m.info["t_solve"], GiB=mem, volume=float(m.info["volume"]))
    json.dump(o, open(out, "w"), default=float)
    print("points %d unknowns %d set-up %.0f s solve %.0f s memory %.2f GiB volume %.8f" % (o["points"], o["unknowns"], t1, o["solve_s"], mem, o["volume"]), flush=True)
    if a["more"] == "1":
        m.n, m.ntet, m.nang, m.cache, m.cacheq = m.n + 1, m.ntet + 1, m.nang + 8, {}, {}
        K, M, _ = both(m)
        for q, Y in zip(res, Ys):
            q["again"] = full(K + q["al"] * M, np.concatenate([Y, np.eye(6)])).tolist()
            print("read again, one more point: al %.0f" % q["al"], np.round(np.diag(q["again"]) / np.diag(q["S"]) - 1, 5), flush=True)
        json.dump(o, open(out, "w"), default=float)


if __name__ == "__main__":
    main()
