"""the carrying routine and the free solid alone: python alone.py OUT.json"""
import json
import os
import sys
import time

import numpy as np

import dist
import lean
import poses
import quick
import rule
import travel

out = {}
g = np.random.default_rng(5)
X = g.uniform(-2, 2, (2000, 3))
U = np.array([.3, -.7, 1.1])
out["uniform"] = {o: float(np.abs(travel.back(X, lambda Y, t: np.tile(U, (len(Y), 1)), .4, 1, o) - (X - .4 * U)).max()) for o in (1, 2, 4)}


def swirl(Y, t):
    f = np.exp(-(Y[:, 0] ** 2 + Y[:, 1] ** 2))
    return np.stack([-Y[:, 1] * f, Y[:, 0] * f, 0 * f], 1)


a = -np.exp(-(X[:, 0] ** 2 + X[:, 1] ** 2))
E = np.stack([np.cos(a) * X[:, 0] - np.sin(a) * X[:, 1], np.sin(a) * X[:, 0] + np.cos(a) * X[:, 1], X[:, 2]], 1)
out["swirl"] = {o: [float(np.abs(travel.back(X, swirl, 1., n, o) - E).max()) for n in (1, 2, 4, 8)] for o in (1, 2, 4)}
print(out, flush=True)

if "solid" not in sys.argv[2:]:
    room = lean.Room((0, 0, 0), (8, 6, 6))
    b = lean.Box(*poses.POSES["level"])
    for rho, dt, n in () if "gap" in sys.argv else ((10., .05, 3), (10., .05, 6), (10., .0125, 3), (1000., .05, 3)):
        m = rule.March(room, b, 1., mu=1., rho=rho, fields="ap", ntet=3, n=n, reach=1.5, gs=2, tensor=2, inward=True, layers=lean.lengths(1., rho / dt, 1., least=lean.least(b, 1.)), workers=4)
        V = np.array([1., 0, 0, 0, 0, .5])
        m.rest(b, V)
        old, xo, yo, last = m.space, m.x, m.y, m.last
        new = rule.moved(b, V, dt)
        way = travel.Told(b, new, dt)
        Y = np.concatenate([g.uniform(room.lo, room.hi, (3000, 3)), b.c + (np.sign(g.uniform(-1, 1, (3000, 3))) * g.uniform(0, 1.2, (3000, 3))) * b.half + g.normal(size=(3000, 3)) * .05])
        Y = Y[~new.inside(Y) & (Y > room.lo).all(1) & (Y < room.hi).all(1)]
        X, w, inn = [np.concatenate(v) for v in zip(*[(p[1], p[2], np.zeros(len(p[1]), bool) if p[3] is None else p[3]) for p in m.points(lean.Space(room, new, **m.arg), None)])]
        X, w = X[~inn], w[~inn]
        r = {}
        for follow, sub in (("numbers", 1), ("lift", 1), ("pull", 1), ("pull", 2), ("pull", 4))[:5 if n == 3 else 3]:
            m.follow, m.sub = follow, sub
            flow = m.blend([(1., old, xo, yo)], way)
            e = 1e-5
            flow(Y[:9], dt)
            t = time.time()
            travel.back(Y, flow, dt, sub)
            t = time.time() - t
            J = np.stack([(travel.back(Y + e * np.eye(3)[i], flow, dt, sub) - travel.back(Y - e * np.eye(3)[i], flow, dt, sub)) / 2 / e for i in range(3)], 2)
            q = np.abs(np.linalg.det(J) - 1)
            z = [travel.carried(q_, m.fluid(old, xo), ("speed",), flow, dt, sub) for q_ in np.array_split(X, len(X) // 20000 + 1)]
            p, off = np.concatenate([q_[0]["speed"] for q_ in z]), np.concatenate([q_[2] for q_ in z])
            r["%s%d" % (follow, sub)] = dict(volume=[float(np.quantile(q, z)) for z in (.5, .9, .99, 1)], us=1e6 * t / len(Y), astray=float(w[off].sum() / w.sum()), energy=float(w @ (p ** 2).sum(1) / last - 1))
            print(rho, dt, n, follow, sub, r["%s%d" % (follow, sub)], flush=True)
        p = np.concatenate([m.fluid(old, xo).holds["speed"](q_) for q_ in np.array_split(X, len(X) // 20000 + 1)])
        r["stand"] = dict(energy=float(w @ (p ** 2).sum(1) / last - 1), points=len(w))
        print("stand", r["stand"], flush=True)
        U = {}
        for follow in ("numbers", "lift", "pull"):
            m.follow = follow
            U[follow] = m.blend([(1., old, xo, yo)], way)(Y, dt)
        m.rest(new, np.concatenate([V[:3], V[3:]]))
        true = m.space.look(Y, m.x)
        for k, u in U.items():
            d = np.linalg.norm(u - true, axis=1)
            r["against slow flow there, " + k] = dict(worst=float(d.max()), q99=float(np.quantile(d, .99)), rms=float((d ** 2).mean() ** .5))
            print(k, r["against slow flow there, " + k], flush=True)
        out["flow%g_%g_%d" % (rho, dt, n)] = r


    # a box sliding over a wall and coming nearer, way .05 and .1, gap .1 and .3: the brought flow against the slow flow solved there
    for gap in (float(g_) for g_ in (os.environ.get('GAPS') or '.3').split(',')):
        b = lean.Box((1 + gap, 3.07, 2.9), poses.BOX)
        m = rule.March(room, b, 1., mu=1., rho=10., fields="ap", ntet=4, n=4, reach=1.5, gs=2, tensor=2, inward=True, layers=lean.lengths(1., 200., 1., least=lean.least(b, 1.)), workers=4, fine=(.25,))
        for name, V in (("slide", (0., 1, 0, 0, 0, 0)), ("nearer", (-1., 0, 0, 0, 0, 0)), ("turn about x", (0., 0, 0, 1, 0, 0))):
            V = np.array(V)
            for T in (.05, .1):
                if name == "nearer":
                    T *= gap / 2
                m.rest(b, V)
                old, xo, yo = m.space, m.x, m.y
                new = rule.moved(b, V, T)
                Y = np.concatenate([g.uniform(room.lo, room.hi, (2000, 3)), new.c + (np.sign(g.uniform(-1, 1, (3000, 3))) * g.uniform(0, 1.2, (3000, 3))) * b.half + g.normal(size=(3000, 3)) * .05,
                                    np.stack([g.uniform(0, new.c[0] - 1, 3000), g.uniform(-.9, .9, 3000) + new.c[1], g.uniform(-.7, .7, 3000) + new.c[2]], 1)])
                Y = Y[~new.inside(Y) & (Y > room.lo).all(1) & (Y < room.hi).all(1)]
                U = {}
                for follow in ("numbers", "lift", "pull"):
                    m.follow = follow
                    U[follow] = m.blend([(1., old, xo, yo)], travel.Told(b, new, T))(Y, T)
                m.rest(new, V)
                true = m.space.look(Y, m.x)
                r = {k: [float(np.quantile(np.linalg.norm(u - true, axis=1), z)) for z in (.5, .99, 1)] for k, u in U.items()}
                r["old left standing"] = [float(np.quantile(np.linalg.norm(old.velocity(None, Y, xo) - true, axis=1), z)) for z in (.5, .99, 1)]
                r["largest speed"] = float(np.linalg.norm(true, axis=1).max())
                print("gap", gap, name, "way", T, r, flush=True)
                out["gap%g %s %g" % (gap, name, T)] = r


def alone(b, V, n, e):
    """a free solid in empty space, one turn in n steps, by the formulas of rule.py: worst turning momentum error, energy rise, energy left, end pose."""
    dt = 2 * np.pi / n
    k = e or 1 / 16
    g1, g2 = (1 - k) * dt / 2, k * dt
    mom = lambda s: np.trace(s.inertia()) * np.eye(3) - s.inertia()
    en = lambda s, V: .5 * V[3:] @ mom(s) @ V[3:]
    H, E0, was, up, off, prev = mom(b) @ V[3:], en(b, V), None, -1e9, 0., V
    s, U = b, V
    was = E0
    before = None
    for _ in range(n):
        B = travel.Bits.rigid(U)
        if e == 0 and before:
            Ub, turn = before
            z = rule.moved(s, 1.5 * U - .5 * Ub, dt)
            Q = z.R @ s.R.T
            B = B.turned(Q).mix(4 / 3, travel.Bits.rigid(Ub).turned(Q @ turn), -1 / 3)
            before = U, Q
            s, U = z, np.concatenate([B.a, np.linalg.solve(mom(z), B.momentum(z.vol, z.inertia())[3:])])
            up, was, off = max(up, en(s, U) / was - 1), en(s, U), max(off, np.linalg.norm(mom(s) @ U[3:] - H) / np.linalg.norm(H))
            continue
        s_, U_ = s, U
        q, U1 = s, U
        if g1 > 0:
            q = rule.moved(s, 1.5 * U - .5 * prev, g1)
            B = B.turned(q.R @ s.R.T)
            U1 = np.concatenate([B.a, np.linalg.solve(mom(q), B.momentum(q.vol, q.inertia())[3:])])
            B = B.mirror(U1)
            U1, prev = 1.5 * U1 - .5 * U, U1
        z = rule.moved(q, U1, g1 + g2)
        B = B.turned(z.R @ q.R.T)
        s, U = z, np.concatenate([B.a, np.linalg.solve(mom(z), B.momentum(z.vol, z.inertia())[3:])])
        before = U_, s.R @ s_.R.T
        up, was, off = max(up, en(s, U) / was - 1), en(s, U), max(off, np.linalg.norm(mom(s) @ U[3:] - H) / np.linalg.norm(H))
    return off, up, was / E0, s.R


for name, half in (("box", (.75, .6, .5)), ("plate", (.5, .4, .025)), ("rod", (1.5, .15, .15))):
    b = lean.Box((0, 0, 0), half)
    for w0 in (np.array([.7, 1.3, 1.9]), np.array([1.9, .3, -.7])):
        V = np.concatenate([[0, 0, 0], w0 / np.linalg.norm(w0)])
        J, H, R, N = np.trace(b.inertia()) * np.eye(3) - b.inertia(), None, np.eye(3), 4000      # the truth: turning momentum held, fine steps
        H = J @ V[3:]
        f = lambda R: travel.hat(R @ np.linalg.solve(J, R.T @ H)) @ R
        d = 2 * np.pi / N
        for _ in range(N):
            k1 = f(R); k2 = f(R + d / 2 * k1); k3 = f(R + d / 2 * k2); k4 = f(R + d * k3); R = R + d / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        for e in (1., 1 / 4, 1 / 16, 0):
            for n in (50, 200, 800):
                off, up, left, Q = alone(b, V, n, e)
                out["free %s %s e%g n%d" % (name, w0.tolist(), e, n)] = z = dict(momentum=off, rise=up, left=left, pose=float(np.degrees(np.linalg.norm(travel.log(Q @ R.T)))))
                print(name, w0, e, n, {k: "%.1e" % v for k, v in z.items()}, flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=0, default=float)
