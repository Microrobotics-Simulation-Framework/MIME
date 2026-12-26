"""Slide the lattice under a fixed scene: change of the drag for small moves, at three move sizes (jump = change that does not shrink)."""
import sys, json, numpy as np
from plane import lattice
kw = dict(a.split('=') for a in sys.argv[2:]); n = int(kw['n']); g = kw['gap']; gap = float(g[:-1]) / n if g.endswith('h') else float(g); arm = kw.get('arm', 'cg')
f = lambda o: np.diag(lattice(gap, n, arm, 2., off=(o, .21 + .6 * o), nx=int(kw.get('nx', 50)), nt=int(kw.get('nt', 200)))[0])
out = {}; base = f(.1)
for step, m in ((.05, 20), (.01, 24), (.001, 24)):
    V = np.array([f(.1 + step * k) for k in range(m + 1)]) / base; d = np.abs(np.diff(V, axis=0)).max(0); d2 = np.abs(np.diff(V, 2, axis=0)).max(0)
    out[step] = dict(change=[float('%.2e' % x) for x in 100 * d], bend=[float('%.2e' % x) for x in 100 * d2]); print(g, n, arm, step, out[step], flush=True)
json.dump(out, open(sys.argv[1], 'w'))
