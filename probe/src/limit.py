"""distance to softness 0, full precision, 25 steps. python limit.py key=value ..."""
import sys, cases, numpy as np
x = dict((k, v if k == 'law' else float(v)) for k, v in (a.split('=') for a in sys.argv[1:])); R = {}
for e in (0., 1e-2, 1e-4, 1e-6, 1e-8, 1e-10, 1e-12):
    r = cases.build(dict(cases.D, **dict(x, soft=e)))[0]; [r.step() for _ in range(25)]; R[e] = [np.array([l[k] if np.ndim(l[k]) else [l[k]] for l in r.log]) for k in ('c', 'th', 'U', 'E')]
    if e: d = [np.abs(a - b).max() for a, b in zip(R[e], R[0.])]; print(x, 'softness %g: place %.1e angle %.1e twist %.1e (per softness %.3f) energy / start %.1e worst rise %.1e' % (e, *d[:3], d[2] / e, d[3] / r.E0, np.diff(R[e][3].ravel()).max() / r.E0), flush=True)
