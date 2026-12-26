"""largest change of a least energy between two gaps, halved: python bis.py H A G0 G1 [key=val]"""
import sys, numpy as np, vform, scenes
from wide import make
for z in sys.argv[5:]: k, v = z.split('='); vform.OPT[k] = type(vform.OPT[k])(float(v))
h, a, g0, g1 = map(float, sys.argv[1:5])
def E(g): po = vform.Pose(make('level', g), np.zeros((1, 3)), h, scenes.OFF, a); return po.solve(np.eye(3))
c = {g: E(g) for g in np.linspace(g0, g1, 10)}; k = sorted(c); s = c[k[0]]; i = int(np.argmax([abs((c[q]-c[p])/s).max() for p, q in zip(k[:-1], k[1:])])); p, q = k[i], k[i+1]
print('from %.6f to %.6f' % (g0, g1), 'total', np.round((c[g1]-c[g0])/s, 4))
while q-p > 1e-8:
    print('  between %.8f and %.8f (%.0e): change' % (p, q, q-p), *['%.1e' % z for z in (c[q]-c[p])/s], flush=True); X = np.linspace(p, q, 6); c.update({g: E(g) for g in X[1:-1]}); i = int(np.argmax([abs((c[v]-c[u])/s).max() for u, v in zip(X[:-1], X[1:])])); p, q = X[i], X[i+1]
