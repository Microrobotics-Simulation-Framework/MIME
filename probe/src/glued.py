"""Control: the lattice moves with the body, so only the room slides through it. python glued.py SCENE h ntet out.npz steps"""
import sys

import numpy as np

import lean
import scenes
from carry import build
from lean import March, Room, lengths

plain = lean.Space.velocity


def anywhere(self, c, X, x):
    k = np.clip(np.floor((X - self.o) / self.h).astype(int), 0, self.nc - 1)
    key = (k[:, 0] * 1000 + k[:, 1]) * 1000 + k[:, 2]
    out = np.empty((len(X), 3))
    for u in np.unique(key):
        q = key == u
        out[q] = plain(self, tuple(int(v) for v in k[np.argmax(q)]), X[q], x)
    return out


lean.Space.velocity = anywhere
name, h, nt, out, steps = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), sys.argv[4], int(sys.argv[5])
s = scenes.scene(name)
rho, dt = s["rho"], s["dt"]
m = March(Room(s["room"]["lo"], s["room"]["hi"]), build(s, 0.0), h, mu=1.0, rho=0.0, fields="ap", ntet=nt, n=6,
          layers=lengths(1.0, rho / dt, h, least=1 / 16))
m.step(build(s, 0.0), None, V=np.concatenate(scenes.rate(s, 0.0)))
m.rho = rho
c0 = scenes.pose(s, 0.0)[0]
K = {k: [] for k in "t F T K D".split()}
for i in range(1, steps + 1):
    t = i * dt
    m.cache = {}
    m.arg["off"] = tuple(np.mod(-(scenes.pose(s, t)[0] - c0) / h, 1.0))
    q = m.step(build(s, t), dt, V=np.concatenate(scenes.rate(s, t)))
    for k, v in dict(t=t, F=q["fluid"][:3], T=q["fluid"][3:], K=q["K"], D=q["loss"]).items():
        K[k].append(v)
    print(i, np.round(q["fluid"], 3), round(q["K"], 3), m.info["t_step"], flush=True)
    np.savez(out, **{k: np.array(v) for k, v in K.items()})
