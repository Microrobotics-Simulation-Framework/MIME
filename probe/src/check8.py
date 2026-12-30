"""check8.py: are the drawn scenes sound? python check8.py FIRST LAST : bodies inside the room, no outline crossing itself or another, map and its inverse agree, area kept"""
import sys, numpy as np
from gen8 import KINDS, make, dist
from scene8 import Scene, inpoly, area
def cross(P, Q, same):
    a, b, c, d = P, np.roll(P, -1, 0), Q, np.roll(Q, -1, 0); o = lambda p, q, r: (q[..., 0]-p[..., 0])*(r[..., 1]-p[..., 1])-(q[..., 1]-p[..., 1])*(r[..., 0]-p[..., 0]); A, B, C, D = a[:, None], b[:, None], c[None], d[None]; x = (o(A, B, C)*o(A, B, D) < -1e-24) & (o(C, D, A)*o(C, D, B) < -1e-24); return x.any()
bad = 0
for k in KINDS:
    for n in range(int(sys.argv[1]), int(sys.argv[2])):
        try:
            d = make(k, n); e = []; o = d.pop('old', None); S = Scene(d); W = [b.outline for b in S.bodies]
            for i, P in enumerate(W):
                b = S.bodies[i]
                if P.min() < 0 or (P > S.room).any(): e.append('outside')
                if b.area <= 0 or abs(b.area/area(b.rest)[0]-1) > 2e-3: e.append('area %.4f' % (b.area/area(b.rest)[0]))
                if cross(P, P, 1): e.append('crosses itself')
                if abs(b.inv(b.fwd(b.rest*.9)[0])-b.rest*.9).max() > 1e-8: e.append('inverse')
                for j in range(i):
                    if not S.welds and (cross(P, W[j], 0) or inpoly(P, W[j]).any() or inpoly(W[j], P).any()): e.append('overlap')
        except Exception as x: e = [repr(x)[:100]]
        if e: bad += 1; print(k, n, e)
print('bad', bad)
