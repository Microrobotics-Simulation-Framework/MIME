"""dense fluid from rest: least energies against the cell size. python dense.py SCENE PLACE H,.."""
import sys, numpy as np, near, scenes, time, vform
for z in sys.argv[4:]: k, v = z.split("="); vform.OPT[k] = type(vform.OPT[k])(float(v))
F = near.FORMS['V'](); sc, P, off = scenes.MOVE[sys.argv[1]](float(sys.argv[2])); Q = [[[1., 0, 0]], [[0, 1., 0]], [[0, 0, 1.]], [[0., 0, 0]]]; w = [None]*3+[scenes.swirl]
for a in (1e2, 1e4):
    for h in map(float, sys.argv[3].split(',')): t = time.time(); E, _ = F.near(sc, P, off, h, Q, w, a, np.zeros((1, 2))); print(sys.argv[1:3], 'a %g h %g' % (a, h), np.round(E, 2), F.info['res'], round(time.time()-t, 1), flush=True)
