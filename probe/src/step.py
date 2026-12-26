"""what differs across a step: python step.py SCENE H PLACE MOVE"""
import sys, numpy as np, near, scenes, vform
sn, h, x, m = sys.argv[1], *map(float, sys.argv[2:5])
for z in sys.argv[5:]: k, v = z.split('='); vform.OPT[k] = type(vform.OPT[k])(float(v))
Q = [[[1., 0, 0]], [[0, 1., 0]], [[0, 0, 1.]], [[0., 0, 0]]]; w = [None]*3+[scenes.swirl]; o = []
for k in range(5):
    sc, P, off = scenes.MOVE[sn](x+k*m); po = vform.Pose(sc, P, h, off, 1e4, scenes.swirl); E = po.solve(np.array(Q).reshape(4, -1).T, 3); p = po.sp[0]; o.append((E, p)); print('%.8f' % (x+k*m), E, 'pieces', len(np.unique(p.w)), 'points', p.np, 'unknowns', len(p.act), 'rows', int(p.ok.sum()), 'least row %.1e' % np.sort(p.rn[p.ok])[:2].min(), 'least diag %.1e' % (1/p.sc**2).min(), 'res %.0e' % p.res, 'area %.12f' % p.w.sum(), 'per cell pts', dict(zip(map(tuple, p.cells), np.diff(p.cut))) if k == -1 else '')
a, b = [dict(zip(map(tuple, p.cells), np.diff(p.cut))) for _, p in (o[0], o[-1])]; print({c: (a.get(c), b.get(c)) for c in set(a) | set(b) if a.get(c) != b.get(c)})
