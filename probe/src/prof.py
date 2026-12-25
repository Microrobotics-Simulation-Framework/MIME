"""How fast the force moves after an event: |F(d) - F(0)| over F, against the step of the present rows."""
import sys, json, numpy as np
from geo import *; from one import *; from ev import make
out, N, kinds, seeds = sys.argv[1], int(sys.argv[2]), sys.argv[3].split(','), range(*map(int, sys.argv[4].split(':'))); h = 1 / N; res = []
ds = np.r_[1e-6, 10 ** np.linspace(-4, -.7, 12)]
for k in kinds:
    for sd in seeds:
        b, mov = make(k, sd, N); sides = {}
        for c in ['Ps'] + ['Ba/%g' % g for g in (1e-4, 1e-3, 1e-2, .1, 1.)]:
            fm, g = (c.split('/') + ['.01'])[:2]; f = lambda x: run(N, b(x * h), fm, g=float(g), mov=mov, nq=8).R[:2, :2]
            r = [[f(s * d) for d in ds] for s in (-1, 1)]; S = np.abs(r[0][0]).max()
            v = [[float(np.abs(z - q[0]).max() / S) for z in q] for q in r]; st = float(np.abs(r[1][0] - r[0][0]).max() / S)
            res.append(dict(kind=k, seed=sd, cfg=c, N=N, ds=ds.tolist(), v=v, step=st)); print(k, sd, c, '%.1e' % st, [' '.join('%.1e' % z for z in q) for q in v], flush=True)
        json.dump(res, open(out, 'w'))
