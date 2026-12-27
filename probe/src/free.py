"""A box let go in its own slow flow, no load: energy may only fall. python free.py rho dt steps extra(density ratio - 1) out"""
import json
import sys

import numpy as np

from lean import Box, March, Room, lengths, rot

rho, dt, steps, ex, out = float(sys.argv[1]), float(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), sys.argv[5]
c, R = np.array([2.4, 3.07, 2.9]), rot((1, 2, 3), 0.6)
m = March(Room((0, 0, 0), (8, 6, 6)), Box(c, (1, 0.8, 0.6), R), 1.0, mu=1.0, rho=0.0, n=6, ntet=4, fields="ap",
          layers=lengths(1.0, rho / dt, 1.0, least=1 / 16))
V = np.array([1.0, 0.3, 0.2, 0.2, -0.3, 0.5])
q = m.step(m.body, None, V=V)
m.rho, m.extra = rho, ex * rho
rows = []
old = None
for i in range(steps):
    V = m.x[-6:]
    c = c + dt * V[:3]
    w = V[3:]
    a = np.linalg.norm(w)
    R = (rot(w, a * dt) if a > 1e-12 else np.eye(3)) @ R
    q = m.step(Box(c, (1, 0.8, 0.6), R), dt, F=np.zeros(6))
    rows.append(dict(E=q["kinetic"], V=q["V"], loss=q["loss"], total=q["total"], c=c.tolist()))
    print(i, f"E {q['kinetic']:.8g} change {0 if old is None else q['kinetic'] - old:.3e} loss*dt {q['loss'] * dt:.3e}", np.round(q["V"], 4), flush=True)
    old = q["kinetic"]
    json.dump(rows, open(out, "w"))
