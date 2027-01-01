# scenes: body b, p (its number), turned ang degrees, lowest point gap*.8 above the floor of an 8 x 6 room;
# or on=body2 (p2, ang2): a held second body, mid-room, and b above it at least distance gap*.8 (found by bisection)
import numpy as np
from outl import *
def inner(segs):  # a point inside
    P = sample(segs, 401); lo, hi = P.min(0), P.max(0); best = None
    from itertools import product
    X = np.array(list(product(np.linspace(lo[0], hi[0], 61), np.linspace(lo[1], hi[1], 61)))); ins = inside(segs, X); d = dist(segs, X)*np.where(ins, 1, -1); return X[d.argmax()]
def inside(segs, x):
    P = sample(segs, 2001); Q = np.roll(P, -1, 0); out = np.zeros(len(x), bool)
    for i in range(0, len(x), 500):
        a = x[i:i+500]; c = ((P[None, :, 1] > a[:, None, 1]) != (Q[None, :, 1] > a[:, None, 1])); 
        with np.errstate(all='ignore'): xx = P[None, :, 0]+(a[:, None, 1]-P[None, :, 1])/(Q[None, :, 1]-P[None, :, 1])*(Q[None, :, 0]-P[None, :, 0])
        out[i:i+500] = ((c & (a[:, None, 0] < xx)).sum(1) % 2) == 1
    return out
def scene(o):
    g = float(o.get('gap', .01))*.8; x0 = float(o.get('x', 4.03)); dx = float(o.get('dx', 0))
    b = body(o['b'], float(o.get('p', 0))); ang = float(o.get('ang', 0))*np.pi/180
    if 'on' not in o:
        b1 = move(b, ang, (0, 0)); y = float(o['y']) if 'y' in o else g-low(b1); g = y+low(b1); return dict(room=(8., 6.), bodies=[move(b, ang, (x0, y))], mid=[np.array([x0, y])], hole=[inner(move(b, ang, (x0, y)))], gap=g, move=[0], pose=[(b, ang, (x0, y))])
    b2 = body(o['on'], float(o.get('p2', 0))); a2 = float(o.get('ang2', 0))*np.pi/180; B2 = move(b2, a2, (0, 0)); P2 = sample(B2); c2 = np.array([x0-.0, 2.+float(o.get('dy', 0))]); c2 = c2-(P2.max(0)+P2.min(0))/2; B2 = move(b2, a2, c2)
    b1 = move(b, ang, (0, 0)); S1 = sample(b1, 2001); S2 = sample(B2, 2001); top = S2[:, 1].max(); xt = (S2[:, 0].max()+S2[:, 0].min())/2+dx
    def sep(y): sh = np.array([xt, y]); return min(dist(B2, S1+sh).min(), dist(move(b, ang, sh), S2).min())
    yh = top-S1[:, 1].min()+g+.5; 
    lo = yh
    while sep(lo) > g and lo > 0: lo -= min(.02, max(.5*(sep(lo)-g), 1e-7)) if sep(lo)-g > 1e-9 else 1e-7
    a, c = lo, yh
    for _ in range(50):
        m = (a+c)/2
        if sep(m) > g: c = m
        else: a = m
    m1 = np.array([xt, c]); B1 = move(b, ang, m1)
    return dict(room=(8., 6.), bodies=[B1, B2], mid=[m1, c2], hole=[inner(B1), inner(B2)], gap=g, move=[0], pose=[(b, ang, m1), (b2, a2, c2)])
