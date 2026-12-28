"""Is volume kept? After a few steps: divergence at random points, jump of the flow across cell faces, slip at the body and the room,
and the net flow out of every cell, by dense quadrature.   python leak.py SCENE h steps out"""
import json
import sys

import numpy as np

import scenes
from lean import Box, March, Room, lengths

name, h, n, out = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
s = scenes.scene(name)
rho, dt = s["rho"], s["dt"]


def box(t):
    c, R = scenes.pose(s, t)
    return Box(c, s["body"]["half"], R)


m = March(Room((0, 0, 0), (8, 6, 6)), box(0), h, mu=1.0, rho=0.0, fields="ap", ntet=0, n=6, layers=lengths(1.0, rho / dt, h, least=1 / 16))
V = np.concatenate(scenes.rate(s, 0.0))
m.step(box(0), None, V=V)
m.rho = rho
for i in range(1, n + 1):
    m.step(box(i * dt), dt, V=V)
S, x, b = m.space, m.x, m.body
g = np.random.default_rng(1)
o = dict(div=0.0, jump=0.0, net=0.0, netcut=0.0, slip_room=0.0)
t, w = np.polynomial.legendre.leggauss(40)
t, w = (t + 1) / 2, w / 2
A, B = [a.ravel() for a in np.meshgrid(t, t, indexing="ij")]
W = np.outer(w, w).ravel() * h * h
for c in S.cells():
    lo, hi = S.box(c)
    if np.any(hi - lo < 1e-6):
        continue
    X = lo + (hi - lo) * g.random((40, 3))
    X = X[~b.inside(X)]
    X = X[((X > lo + 3e-4) & (X < hi - 3e-4)).all(1)]
    if len(X):
        e, dv = 1e-4, 0.0
        for i in range(3):
            E = np.eye(3)[i] * e
            dv = dv + (8 * (S.velocity(c, X + E, x) - S.velocity(c, X - E, x)) - S.velocity(c, X + 2 * E, x) + S.velocity(c, X - 2 * E, x))[:, i] / (12 * e)
        o["div"] = max(o["div"], np.abs(dv).max())
    net, cut = 0.0, False
    for i in range(3):
        for e in (0, 1):
            Y = np.empty((len(A), 3))
            Y[:, i] = lo[i] if e == 0 else hi[i]
            Y[:, (i + 1) % 3] = lo[(i + 1) % 3] + h * A
            Y[:, (i + 2) % 3] = lo[(i + 2) % 3] + h * B
            wall = Y[0, i] <= 1e-9 or Y[0, i] >= S.room.hi[i] - 1e-9
            Y[:, i] += (1e-9 if e == 0 else -1e-9) * wall
            u = S.velocity(c, Y, x)
            q = b.inside(Y)
            cut |= bool(q.any() and not q.all())
            net += (2 * e - 1) * (W @ u[:, i])
            if wall:
                o["slip_room"] = max(o["slip_room"], np.abs(u).max())
            elif e == 1:
                d = list(c)
                d[i] += 1
                o["jump"] = max(o["jump"], np.abs(S.velocity(tuple(d), Y, x) - u).max())
    k = "netcut" if cut else "net"
    o[k] = max(o[k], abs(net) / h ** 2)
q = g.random((4000, 3)) * 2 - 1
f = g.integers(0, 3, 4000)
q[np.arange(4000), f] = np.where(g.random(4000) < .5, 1, -1) * (1 + 1e-9)
Y = (q * b.half) @ b.R.T + b.c
e = [np.abs(S.velocity(tuple(int(v) for v in np.floor((y - S.o) / h)), y[None], x)[0] - V[:3]).max() for y in Y]
o["slip_body"] = float(max(e))
print(name, h, o)
json.dump({k: float(v) for k, v in o.items()}, open(out, "w"))
