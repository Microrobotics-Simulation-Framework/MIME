"""Ball radius 1 in a round room of radius 3 at rest or one step from still: python ballrest.py h gapindex nang nrad fields out"""
import json
import sys

import numpy as np

from lean import Ball, March, RoundRoom, lengths

h, g, na, nr, f, out = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6]
c = np.array([3.0, 3, 3]) + [0.0, 1.0, 1.9][g] * np.array([0.6, 0, 0.8])
rows = []
for al in (0.0, 1.0, 1e2, 1e4):
    b = Ball(c, 1)
    m = March(RoundRoom((3, 3, 3), 3), b, h, mu=1.0, rho=al, ntet=nr, nang=na, fields=f, layers=lengths(1.0, al, h, least=1 / 16))
    r = m.step(b, 1.0 if al else None, V=np.eye(6)[0])
    r["al"], r["gap"] = al, g
    print(al, r["unknowns"], r["points"], r["t_setup"], np.round(np.diag(np.array(r["S"])), 3), flush=True)
    rows.append(r)
json.dump(rows, open(out, "w"))
