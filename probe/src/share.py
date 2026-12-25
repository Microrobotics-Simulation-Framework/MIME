"""share.py OUT FROM TO KIND : only the cut cells of a scene, no solve: how often, and how thin, a wall layer along a lattice plane or a cell inside a channel occurs.
KIND: a kind of scene.py; or free = parts parallel to the axes at places not matched to the lattice (align moved by a random part of a cell)."""
import json, sys, time
import numpy as np
import scene, run
from disc import Disc
out, a, b, kind = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
R = []
T0 = time.time()
for i in range(a, b):
    if time.time() - T0 > 3000:
        break
    c = scene.draw(88202, i, 'align' if kind == 'free' else kind)
    if kind == 'free':
        run.shifted(c, np.random.default_rng((88203, i)).uniform(0, 1, 3))
    c['order'] = 4
    r = scene.Scene(c)
    dc = Disc(r)
    lay, ins, sh = [], [], []
    for lf in dc.leaves:
        e, lo, hi = lf.l / lf.h, (lf.a - lf.x0) / lf.h > 1e-14, (lf.x0 + lf.h - lf.a - lf.l) / lf.h > 1e-14
        sh.append(lf.vol / lf.h**3)
        for d in range(3):
            oth = [e[k] for k in range(3) if k != d]
            if e[d] < 0.1 and min(oth) > 0.3 and (lo[d] ^ hi[d]):
                lay.append(e[d])
            if e[d] < 0.3 and lo[d] and hi[d] and any(not lo[k] and not hi[k] for k in range(3) if k != d):
                ins.append(e[d])
    R.append(dict(i=i, L=c['L'], leaves=len(sh), layers=len(lay), thinnest=min(lay, default=None), inside=len(ins), narrowest=min(ins, default=None), least=min(sh)))
    print(kind, R[-1], round(time.time() - T0), flush=True)
    json.dump(R, open('%s/share_%s_%d.json' % (out, kind, a), 'w'), default=float)
