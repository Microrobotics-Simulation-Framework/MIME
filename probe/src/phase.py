"""One step from still fluid (or rest: alpha 0), the lattice shifted, body and room fixed: the true answer does not change.
python phase.py out.json h ntet alpha split(0,1) shifts,.. axis(0..2 or 3 all) degrees [more]"""
import json
import sys

import numpy as np

from lean import Box, March, Room, lengths, rot

out, h, nt, al, sp, sh, ax, deg = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), int(sys.argv[5]), sys.argv[6], int(sys.argv[7]), float(sys.argv[8])
more = eval(sys.argv[9], {}) if len(sys.argv) > 9 else {}
import quad
quad.AIM = more.pop("aim", True)
rows = []
b = Box((3.0, 3.07, 2.9), (1.0, 0.8, 0.6), rot((0, 0, 1), np.radians(deg)))
for t in map(float, sh.split(",")):
    off = [t if ax in (i, 3) else 0.0 for i in range(3)]
    m = March(Room((0, 0, 0), (8, 6, 6)), b, h, mu=1.0, rho=al, n=6, ntet=nt, fields="ap", split=bool(sp), off=off,
              layers=lengths(1.0, al, h, least=1 / 16), **more)
    r = m.step(b, 1.0 if al else None, V=np.eye(6)[0])
    r.update(shift=t, h=h, al=al, split=sp, nt=nt)
    print(t, r["unknowns"], r["nnz"], r["points"], "setup %.1f solve %.1f" % (r["t_setup"], r["t_solve"]), np.round(np.diag(np.array(r["S"])), 4), flush=True)
    rows.append(r)
    json.dump(rows, open(out, "w"))
