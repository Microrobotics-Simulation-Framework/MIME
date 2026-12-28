"""slope jumps of the skin's depth coordinate. 1: beside a corner's fan edge, exact normals, D read along the normal. 2: smoothed director at a corner (formula and direct inversion)"""
import sys, numpy as np
from skin import *
def eb(X, Q, room=(6., 4.5)):
    x, y = xy(X); d, nx, ny, s, f = dist(X, Q); W0, H0 = room; w = np.array([[0, 0], [W0, 0], [W0, H0], [0, H0]], float)[::-1]; return eta(d, front(x, y, nx, ny, [(w[i], w[(i+1) % 4]) for i in range(4)]))[0], d
for name, a in (('box gap .1', (1.6, .8, .1, 0.)), ('box turned .3, gap .1', (1.6, .8, .1, .3)), ('box gap .5', (1.6, .8, .5, 0.)), ('plate .05 turned .3 gap .03', (1.8, .05, .03, .3))):
    Q = np.array(scene(*a)['bodies'][0]['poly']); print(name)
    for i in range(4):
        A, B, C = Q[i-1], Q[i], Q[(i+1) % 4]
        for t in (B-A, B-C):
            t = t/np.hypot(*t); n = np.array([t[1], -t[0]]); n = n if n@(B-ms.cen(Q)) > 0 else -n; o = []
            for d in (.02, .05, .1, .3, .6):
                p = B+d*n
                if not (0 < p[0] < 6 and 0 < p[1] < 4.5): continue
                g = [(eb(np.array([p+z*1e-7*t]), Q)[0].a[:3, 0]) for z in (-1, 1)]; e0 = g[0][0]; P1 = 6*e0*(1-e0); o.append('d %.2f eta %.2f jump of d*grad(P) %.3f' % (d, e0, P1*d*np.hypot(*(g[1]-g[0])[1:])))
            print('  corner', i, 'normal', n.round(2), o[:5])
print('smoothed director over l each side of a right corner: jump of grad(depth) across the corner ray = 2c/(c+d k), c=cos45, k=(pi/4)/l')
c = np.sqrt(.5)
for l in (.25, .5, 1.):
    print(l, [(d, round(2*c/(c+d*np.pi/4/l), 2)) for d in (.05, .1, .3, .6, 1.)])
# direct inversion check, l = .5: sides along +x (s>0) and -y; director angle runs linearly
def X(s, d, l=.5): th = np.pi/4*(1+np.clip(-s/l, -1, 1)*-1) if s >= 0 else np.pi/4*(1+max(s/l, -1)); n = np.array([np.cos(th), np.sin(th)]); return (np.array([-s, 0]) if s >= 0 else np.array([0, s]))+d*n
from scipy.optimize import fsolve
for d in (.1, .3):
    p = X(0, d); e = np.array([1, 1])/2**.5; t = np.array([-1, 1])/2**.5; g = []
    for z in (-1e-4, 1e-4):
        q = p+z*t; r = fsolve(lambda v: X(v[0], v[1])-q, [z, d], xtol=1e-13); g.append((r[1]-d)/z)
    print('inverted: d', d, 'slopes along the cross direction', np.round(g, 3), 'jump', round(abs(g[0]-g[1]), 3))
