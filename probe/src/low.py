"""low readings: box tilted 2 degrees, gap 0.003, h = 1/2: panels, points, small pieces"""
import math, sys, numpy as np, zl
g, h = .003, .5; F = None
for name, ver, q, c, s, pan in (('N 12', 'N', 12, 1., .003, .25), ('N 10', 'N', 10, 1., .01, .25), ('S 10', 'S', 10, 1., .01, .25), ('S 14', 'S', 14, 1., .01, .25), ('S 10 fine', 'S', 10, 1., .001, .25), ('S 10 panels .1', 'S', 10, 1., .01, .1), ('S 8,3,.1,2', 'S', 8, 3., .1, .25)):
    zl.os.environ['PAN'] = str(pan); zl.BETA, zl.MAXW = (2., 1.) if c > 2 else (0., .5); Z = zl.assemble('box2', g, h, math.radians(25), (.37, .21), ver, q, c, s)
    print(name, Z['pts'], [[t] + np.array(zl.solve(Z, zl.LISTS[L], t)[0]).ravel().tolist() for L in ('V10', 'V13') for t in (1e-12, 1e-10, 1e-8)], flush=True)
