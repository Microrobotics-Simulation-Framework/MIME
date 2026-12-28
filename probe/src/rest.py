"""Six unit motions at rest: python rest.py out.json h ntet n 'dict(..)' pose.."""
import json
import resource
import sys
import time

import numpy as np

from lean import Box, March, Room, least, lengths
from poses import POSES

out, h, nt, n = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
more = eval(sys.argv[5], {})
al = more.pop("al", 0.0)
thin = more.pop("thin", True)
rows = {}
for k in sys.argv[6:]:
    c, half, R = POSES[k]
    b = Box(c, half, R)
    t = time.time()
    m = March(Room((0, 0, 0), (8, 6, 6)), b, h, rho=al, n=n, ntet=nt, layers=lengths(1.0, al, h, least=least(b, h) if thin else 1 / 16), **more)
    r = m.step(b, 1.0 if al else None, V=np.eye(6)[0])
    r["wall"] = time.time() - t
    r["mem"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
    rows[k] = r
    print(k, r["unknowns"], "nnz %.1f M" % (r["nnz"] / 1e6), "pts %.2f M" % (r["points"] / 1e6), "set %.0f solve %.0f s mem %.1f" % (r["t_setup"], r["t_solve"], r["mem"]),
          "vol %.1e" % (r["volume"] + r["volume_body"] - 288), np.round(np.diag(np.array(r["S"])), 3), flush=True)
    json.dump(rows, open(out, "w"))
