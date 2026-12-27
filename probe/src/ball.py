"""Ball of radius 1 in a concentric round room: python ball.py R h nrad nang power fields reach offindex layers out"""
import json
import sys

import numpy as np

import exact
from lean import Ball, March, RoundRoom, lengths

R, h = float(sys.argv[1]), float(sys.argv[2])
n, na, p, f, rc, o, lay, out = int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6], float(sys.argv[7]), int(sys.argv[8]), int(sys.argv[9]), sys.argv[10]
off = [(0.31, 0.17, 0.44), (0.0, 0.0, 0.0), (0.73, 0.52, 0.08)][o]
rows = []
for al in (0.0, 1e2, 1e4):
    b = Ball((0, 0, 0), 1)
    m = March(RoundRoom((0, 0, 0), R), b, h, off, 1.0, al, ntet=n, nang=na, reach=rc, power=p, fields=f,
              layers=lengths(1.0, al, h) if lay else ())
    r = m.step(b, 1.0 if al else None, V=[1, 0, 0, 0, 0, 0])
    S = np.array(r.pop("S"))
    F, T = float(exact.push(1, R, 1, al)[0]), float(exact.spin(1, R, 1, al)[0])
    r.update(al=al, push=[100 * (S[i, i] / F - 1) for i in range(3)], spin=[100 * (S[i + 3, i + 3] / T - 1) for i in range(3)],
             off=float(np.abs(S - np.diag(np.diag(S))).max() / F))
    print(al, "push err %", np.round(r["push"], 3), "spin err %", np.round(r["spin"], 3), "offdiag", r["off"],
          "vol err", r["volume"] / (4 * np.pi * (R ** 3 - 1) / 3) - 1, {k: r[k] for k in ("points", "unknowns", "nnz", "t_setup", "t_solve", "factor_GB") if k in r}, flush=True)
    rows.append(r)
json.dump(rows, open(out, "w"))
