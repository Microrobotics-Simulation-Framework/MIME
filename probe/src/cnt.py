"""the pieces on the two sides of the six places: count, pieces with no partner on the other side, their area and distance to the nearest sharp corner"""
import numpy as np, scenes, vform, iface, sys
from scipy.spatial import cKDTree
for z in sys.argv[1:]: k, v = z.split('='); vform.OPT[k] = type(vform.OPT[k])(float(v))
for sn, h, x, m in (('lift', 1, .1333332, 2e-7), ('split', 1, .20428, 5e-7), ('split', 1, .0217557, 1e-6), ('along', 1, .4999995, 1e-6), ('riseplate', 1, .08946085, 1e-6), ('riseplate', .5, .09240389, 1e-6), ('corner', 1, .31234, 1e-6)):
    r = []
    for s in (x-m, x+m):
        sc, P, off = scenes.MOVE[sn](s); S = iface.placed(sc, P); key, inn = vform.bits(sc)[0]; b = vform.Bit(sc, S, key, inn); P_, c, _, _ = vform.pieces(b, h, np.array(off)); r.append((np.array([[*q.mean(0), q[:, 0].std(), q[:, 1].std()] for q in P_]), P_, b.C))
    o = [r[1-i][0] for i in (0, 1)]; bad = [np.flatnonzero(cKDTree(o[i]).query(r[i][0])[0] > 1e-4) for i in (0, 1)]
    print(sn, h, 'count', len(r[0][1]), len(r[1][1]), 'without partner', len(bad[0]), len(bad[1]), 'area %.2e %.2e' % tuple(sum(vform.area(r[i][1][j]) for j in bad[i]) for i in (0, 1)), 'corner distance', np.round([np.hypot(*(r[0][2][:, :2]-r[0][0][j, :2]).T).min() for j in bad[0][:4]], 3), flush=True)
