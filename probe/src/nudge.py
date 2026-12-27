"""March n - 1 steps, then place the body at the n-th pose moved by tiny amounts along its path, always from the same old flow.
The lattice is set so that at the n-th pose the foremost point of the body lies exactly in a lattice plane.
python nudge.py SCENE h n out"""
import json
import sys

import numpy as np

import scenes
from lean import Box, March, Room, lengths

name, h, n, out = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
s = scenes.scene(name)
rho, dt = s["rho"], s["dt"]


def box(t, e=0.0):
    c, R = scenes.pose(s, t)
    return Box(c + e * np.array(s["path"]["d"]), s["body"]["half"], R)


b = box(n * dt)
f = ((b.c + b.reach())[0] / h) % 1.0
off = ((1 - f) % 1.0, 0, 0)
m = March(Room((0, 0, 0), (8, 6, 6)), box(0), h, mu=1.0, rho=0.0, fields="ap", ntet=4, n=6, reach=2.0, off=off, layers=lengths(1.0, rho / dt, h, least=1 / 16))
V = np.concatenate(scenes.rate(s, 0.0))
m.step(box(0), None, V=V)
m.rho = rho
for i in range(1, n):
    q = m.step(box(i * dt), dt, V=V)
    print(i, np.round(q["fluid"], 5), flush=True)
keep = (m.space, m.x, m.body)
rows = []
for e in [x * y for x in (1, -1) for y in (3e-2, 1e-2, 3e-3, 1e-3, 1e-4, 1e-5, 1e-6, 1e-8)] + [0.0]:
    m.space, m.x, m.body = keep
    q = m.step(box(n * dt, e), dt, V=V)
    rows.append([e] + list(q["fluid"]) + [q["K"], q["loss"]])
    print("%9.1e" % e, np.round(q["fluid"], 6), flush=True)
    json.dump(dict(scene=name, h=h, off=off, rows=rows), open(out, "w"))
