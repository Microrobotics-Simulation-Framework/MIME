"""A vertical face of the MOVING block crosses a lattice line (thin wall at rest, its end mid-cell)."""
import sys, json, os
import numpy as np
from et4 import Rig, VAR

arm, N, var, nc, seed = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
h = 1.0 / N
rng = np.random.default_rng(seed)
os.makedirs('out', exist_ok=True)
f = open('out/%s.jsonl' % arm, 'w')
for c in range(nc):
    y0, y1 = float(rng.uniform(.2, .35)), float(rng.uniform(.55, .75))
    w = float(rng.uniform(.2, .8)) * h + round(.3 * N) * h
    i = int(rng.integers(round(.35 * N), round(.45 * N) + 1))
    for kind in ('left', 'right'):
        xf = i * h if kind == 'left' else (i + round(.3 * N)) * h
        for dd in (1e-3, -1e-3, 1e-5, -1e-5, 1e-7, -1e-7):
            x = xf + dd * h
            mov = (x, x + w, y0, y1, 1) if kind == 'left' else (x - w, x, y0, y1, 1)
            wall = (1 + .37 * h, 1 + .67 * h, .55 * h + .5, 1.0, 0)
            opt = dict(VAR[var]); opt.pop('enr', None)
            R = Rig(N, 2.0, [(1.31, 1.62, 0.36, 0.67, 2), wall, mov], n=8, **opt)
            o = R.solve(ridge=1e-13)
            f.write(json.dumps(dict(mode='lat', N=N, var=var, kind=kind, c=c, seed=seed, dd=dd, drag=float(o['S'][0, 0]), res=o['res'], nR=R.nR)) + '\n'); f.flush()
