import numpy as np
from lay3 import Slab
from t12 import tube
n = 4; res = {}
keys = [(ax, j, r) for ax in (0, 1) for j in range(n) for r in (1, 2)]
for e in (1e-3, 1e-5):
    s = Slab(n, [e, 1.0, 0.63]); st = s.stars(); tb = {k: tube(s, *k) for k in keys}
    res[('all', e)] = s.spectrum(st + list(tb.values()))
    for k in keys: res[(k, e)] = s.spectrum(st + [tb[q] for q in keys if q != k])
for k in ['all'] + keys:
    a, b = res[(k, 1e-3)], res[(k, 1e-5)]; r = a / b; f = (r > 50) & (r < 200)
    print('left out %-12s falling with e: %d, least other %.3f' % (str(k), f.sum(), b[~f].min()), flush=True)
