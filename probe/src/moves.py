"""Tiny moves through a lattice plane, at rest and as one dense step from still: python moves.py step along(0 x, 1 oblique) degrees out"""
import json
import sys

import numpy as np

from lean import Box, March, Room, lengths, rot

e, along, deg, out = float(sys.argv[1]), int(sys.argv[2]), float(sys.argv[3]), sys.argv[4]
nt = int(sys.argv[5]) if len(sys.argv) > 5 else 4
K = int(sys.argv[6]) if len(sys.argv) > 6 else 5
d = np.array([[1.0, 0, 0], [0.8, 0.48, 0.36]][along])
c0 = np.array([3.0, 3.07, 2.9])            # level: the front and back faces lie in lattice planes at c0
rows = []
for k in range(-K, K + 1):
    b = Box(c0 + e * (k + 0.137) * d, (1, 0.8, 0.6), rot((0, 0, 1), np.radians(deg)))
    r = {"k": k}
    for al in (0.0, 1e4):
        m = March(Room((0, 0, 0), (8, 6, 6)), b, 1.0, mu=1.0, rho=al, n=6, ntet=nt, fields="ap", layers=lengths(1.0, al, 1.0, least=1 / 16))
        q = m.step(b, 1.0 if al else None, V=np.concatenate([d, np.zeros(3)]))
        r[str(int(al))] = [q["fluid"], q["loss"], m.x @ np.zeros(m.space.n)]
    print(k, np.round(r["0"][0], 6), np.round(r["10000"][0], 4), flush=True)
    rows.append(r)
    json.dump(rows, open(out, "w"))
