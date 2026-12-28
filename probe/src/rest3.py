"""Ball radius 1 in a round room of radius 3, one step from still fluid: resistance and kinetic matrices, six unit motions.
python rest3.py h gapindex nang nrad out [layers 1/0] [ox,oy,oz]"""
import json
import sys
import time

import numpy as np

from lean import Ball, March, RoundRoom, lengths

h, g, na, nr, out = float(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
off = tuple(float(v) for v in sys.argv[6].split(",")) if len(sys.argv) > 6 else (0, 0, 0)
c = np.array([3.0, 3, 3]) + [0.0, 1.0, 1.9][g] * np.array([0.6, 0, 0.8])
rows = []
for al in (0.0, 1.0, 1e2, 1e4):
    t = time.time()
    b = Ball(c, 1)
    m = March(RoundRoom((3, 3, 3), 3), b, h, mu=1.0, rho=al, ntet=nr, nang=na, fields="ap", off=off, reach=3.0, gs=2, layers=lengths(1.0, al, h, least=1 / 16))
    s = m.space
    K, M, *_ = m.assemble(s)
    A = (K + al * M).tocsr()
    nf = s.nf
    KR = A[:nf][:, nf:].toarray()
    Y = np.vstack([m.solve(s, A, -KR), np.eye(6)])
    q = lambda Z: Y.T @ (Z @ Y) + Y.T @ (Z.T @ Y) - Y.T @ (Z.diagonal()[:, None] * Y)
    R, T = q(A), q(M) / 2
    print(h, g, al, np.round(np.diag(R), 4), m.info["unknowns"], round(time.time() - t, 1), flush=True)
    rows.append(dict(h=h, gap=g, al=al, R=R.tolist(), K=T.tolist()))
    json.dump(rows, open(out, "w"))
