import sys, time, numpy as np
from core import *
# spline and jet check, then one box against the triangles
kn = knots(np.array([0, .3, 1, 1.7, 2.]), 3, (1.,)); x = np.linspace(.01, 1.99, 7); i, B = spl(kn, 3, x); e = 1e-5; j, C = spl(kn, 3, x+e); print('sum', abs(B[0].sum(1)-1).max(), 'slope', abs((C[0]-B[0])/e-B[1]).max(), abs((C[1]-B[1])/e-B[2]).max())
def near(b, lo, g=.35, hi=.5):
    P = b.world(.05)
    from scipy.spatial import cKDTree
    t = cKDTree(P); return lambda x: np.minimum(hi, lo+g*t.query(x)[0])
for name, bd in (('box', Body(boxshape(1.6, 1.2), Rigid((4.2, 3.1), .2), 100.)), ('bent', Body(boxshape(4., .05), Bend((4.2, 3.1), .2, .25), 100.)), ('disc ramp', Body(disc(.8), Rigid((4.2, 3.1), .2), 100., fit=False, share='box'))):
    t = time.time(); sc = Scene([bd]); L = loads(bd, 0); W = bd.world(.05); R = []
    for lo in (.05, .025): M = mesh([W], sc.room, near(bd, lo)); R.append(FEM(sc, M, L))
    print(name, 'truth unknowns', R[1].n, 'own change %', pct(R[0].P, R[1].P)[0].round(3), round(time.time()-t, 1)); t = time.time()
    M = mesh([W], sc.room, near(bd, .05, .4, .3)); x, w, lab = mpts(M, 5); sc.assemble(x, w, lab, L).solve(); print('  coat: N', sc.nlive, 'pts', len(x), 'res %.1e' % sc.res, 'err %', pct(sc.P, R[1].P), round(time.time()-t, 1))
