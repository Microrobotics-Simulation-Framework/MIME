"""slope jump of the steady force at every isolated event of a random path: (F(2s)-F(s) - F(-s)+F(-2s)) / s over the slope scale |F(3e-2)-F(-3e-2)|/6e-2, s = 1e-4, 1e-5
args: seed body out"""
import sys, json, numpy as np
from bf import *
from audit import BOD, events, state
seed, bname, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
FS = sys.argv[4].split(',') if len(sys.argv) > 4 else ('none', 'A', 'B', 'BS')
rg = np.random.default_rng(seed); me = Mesh(14, 14, [(4, 4, 8, 9), (10, 10, 14, 14)])
ang, off = BOD[bname]; body = (ang + rg.random() * 2 * np.pi, off * (0.9 + 0.2 * rg.random()))
c0 = np.array([7.4, 6.4]) + rg.random(2); th = rg.random() * 2 * np.pi; dr = np.array([np.cos(th), np.sin(th)]); ph = rg.random() * 2 * np.pi; U = np.array([np.cos(ph), np.sin(ph)])
ev = events(me, body, c0, dr, 1.0); Q = Quad(8); cache = {}; rec = []
F = lambda x, f: Sys(Pose(me, [polybody(c0 + x * dr, *body)], 1.0, f), Q, cache).drag(U)[0]
for k, (s, kd, ob) in enumerate(ev):
    if min([abs(s - e[0]) for j, e in enumerate(ev) if j != k] + [1.0]) < 1e-3: continue
    (w0, b0), (w1, b1) = (state(Pose(me, [polybody(c0 + (s + d) * dr, *body)], 1.0)) for d in (-1e-6, 1e-6))
    r = dict(s=s, kind='birth' if (w1 & ~w0).any() else 'death' if (w0 & ~w1).any() else kd, bits=any(a != b and a and b for a, b in zip(b0, b1)))
    for f in FS:
        sc = np.linalg.norm(F(s + 0.03, 'none') - F(s - 0.03, 'none')) / 0.06
        r[f] = [float(np.linalg.norm(F(s + 2 * x, f) - F(s + x, f) - F(s - x, f) + F(s - 2 * x, f)) / x / sc) for x in (1e-4, 1e-5)]
    rec.append(r); print(r, flush=True); json.dump(rec, open(out, 'w'))
