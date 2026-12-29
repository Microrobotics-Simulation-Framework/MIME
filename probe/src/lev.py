"""functions a level near one feature: a square corner, a flat face, a corner over 180 degrees (plane), for r 3, 5"""
import lad, numpy as np
P = {'corner 90': np.array([[0, 0], [2, 0], [2, 2], [0, 2.]]), 'face': np.array([[-2, 0], [2, 0], [2, 2], [-2, 2.]]), 'corner 270': np.array([[-2, -2], [2, -2], [2, 2], [0, 2], [0, 0], [-2, 0.]])}
for r in (3, 5):
    for n, q in P.items(): lad.SET.clear(); lad.SET.update(k=1e-3, r=r, gz=1); L, m = lad.ladder(q, np.array([-2.63, -2.71]), .5, [(0., 0., .5)], 0); print('r', r, n, [len(l.k) for l in L], m)
