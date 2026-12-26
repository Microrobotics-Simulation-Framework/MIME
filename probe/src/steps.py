"""energy and flow across six places that stepped before repair 1: python steps.py [key=val]"""
import sys, time, numpy as np, scenes, vform, near
from t1 import points
for z in sys.argv[1:]: k, v = z.split('='); vform.OPT[k] = type(vform.OPT[k])(float(v))
X = points()[::4]; F = vform.Form(); w = [None]*3+[scenes.swirl]; Q = [[[1., 0, 0]], [[0, 1., 0]], [[0, 0, 1.]], [[0., 0, 0]]]
for sn, h, x, m in (('lift', 1, .1333332, 2e-7), ('split', 1, .20428, 5e-7), ('split', 1, .0217557, 1e-6), ('along', 1, .4999995, 1e-6), ('riseplate', 1, .08946085, 1e-6), ('riseplate', .5, .09240389, 1e-6)):
    t = time.time(); r = []
    for s in (x-m, x+m): sc, P, off = scenes.MOVE[sn](s); r.append(F.near(sc, P, off, h, Q, w, 1e4, X))
    (E0, V0), (E1, V1) = r; V0, V1 = [np.asarray(v).reshape(4, -1) for v in (V0, V1)]; print(sn, h, 'energy %.1e' % abs((E1-E0)/E0).max(), 'flow %.1e' % (np.sqrt(((V1-V0)**2).sum(1)/(V0**2).sum(1))).max(), 'push', round(E0[1], 1), 'points', F.info['points'], 'sec', round(time.time()-t, 1), flush=True)
