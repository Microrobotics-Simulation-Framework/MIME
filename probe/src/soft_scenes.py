"""Plane scenes with soft bodies, in words that know no mesh. Room 8 x 6, still water of viscosity 1 at first, no slip on the walls. A body: rest rectangle of half sizes h, centre c, turned th.
kind 'soft': rubber of stiffness G (energy G/2 (|F|^2 - 2)), density rb x the water's, no viscosity of its own; 'told': rigid, moves V sin^2(pi t/(2 tr)) up to tr, then V; 'head': rigid part welded to the body `on`.
push on soft body b, per area, room axes: f0 g(t) (a + A X), X = place in the block's own rest axes; g = sin^2(pi t/Tp) until Tp.
law: the rest shape of body b is a bend whose curvature travels, kap = K r(t) cos(k X1 - w t), rest stretch diag(s, 1/s), s = sqrt(1 - 2 kap X2), r = sin^2(pi t/P) up to P/2, then 1 (R7SWM's)."""
import numpy as np
ROOM = (8., 6.)
def soft(h, c, th=0., G=100., rb=1., **k): return dict(kind='soft', h=h, c=c, th=th, G=G, rb=rb, **k)
def told(h, c, th=0., V=(1., 0, 0), tr=.4): return dict(kind='told', h=h, c=c, th=th, V=V, tr=tr)
PUSH = dict(b=0, f0=25., a=(1., .3), A=((0, .5), (.5, 0)), Tp=.6)
C = dict(
    slow=dict(rho=.1, T=1., bodies=[soft((1., .8), (3.87, 3.06), .3, G=30.)], push=dict(PUSH, f0=8.)),
    mid=dict(rho=10., T=1., bodies=[soft((1., .8), (3.87, 3.06), .3)], push=PUSH),
    dense=dict(rho=100., T=1., bodies=[soft((1., .8), (3.87, 3.06), .3, G=1000.)], push=dict(PUSH, f0=250.)),
    pair=dict(rho=10., T=.6, bodies=[told((.6, .6), (2.3, 3.1), .2, (.6, 0, .5)), soft((.6, 1.), (4., 2.9), .1, G=20.)]),
    pair_dense=dict(rho=100., T=.6, bodies=[told((.6, .6), (2.3, 3.1), .2, (.6, 0, .5)), soft((.6, 1.), (4., 2.9), .1, G=100.)]),
    tail=dict(rho=10., T=.3, bodies=[soft((1.5, .15), (4.5, 3.), 0., G=1e4)], law=dict(b=0, K=.5, lam=3., P=1.)),
    swim3=dict(rho=10., T=.3, bodies=[soft((1.5, .15), (4.5, 3.), 0., G=1e3), dict(kind='head', h=(.4, .3), c=(2.6, 3.), th=0., rb=1., on=0)], law=dict(b=0, K=.5, lam=3., P=1.)),
    swim=dict(rho=10., T=.3, bodies=[soft((1.5, .15), (4.5, 3.), 0., G=1e4), dict(kind='head', h=(.4, .3), c=(2.6, 3.), th=0., rb=1., on=0)], law=dict(b=0, K=.5, lam=3., P=1.)),
    shift=dict(rho=10., T=1., bodies=[soft((1., .8), (3.6, 3.06), .3, U0=(.8, .1, 1.5))], push=dict(PUSH, f0=0.)))
C['planted'] = dict(C['mid'], bodies=[soft((1., .8), (3.87, 3.06), .3, G=110.)])
def g(o, t): T = o['push']['Tp']; return np.sin(np.pi*t/T)**2 if 0 < t < T else 0.
def ramp(b, t): r = b['tr']; return ((t/2-r/(2*np.pi)*np.sin(np.pi*t/r), np.sin(np.pi*t/(2*r))**2) if t < r else (t-r/2, 1.))
def pose(b, t): return np.array([*b['c'], b['th']])+ramp(b, t)[0]*np.array(b['V'])
def rate(b, t): return ramp(b, t)[1]*np.array(b['V'])
def wave(l, t): k, w = 2*np.pi/l['lam'], 2*np.pi/l['P']; r = l['K']*(np.sin(np.pi*t/l['P'])**2 if t < l['P']/2 else 1.); return k, r*np.cos(w*t), r*np.sin(w*t)
def rect(h): return np.array([[-h[0], -h[1]], [h[0], -h[1]], [h[0], h[1]], [-h[0], h[1]]])
PROBE = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1], [0, -1], [1, 0], [0, 1], [-1, 0], [0, 0], [-.5, 0], [.5, 0]])
F_REL = np.array([[1., .2], [0., 1.]])
C['release'] = dict(rho=100., T=2., bodies=[soft((1., .8), (3.87, 3.06), 0., G=1000., F0=F_REL)], start=lambda X: (X@F_REL.T, np.tile(F_REL, (len(X), 1, 1))))
C['hard'] = dict(rho=1000., T=1., bodies=[soft((1., .8), (3.87, 3.06), .3, G=1e4)], push=dict(PUSH, f0=2500.))
C['release_hard'] = dict(C['release'], rho=1000., bodies=[soft((1., .8), (3.87, 3.06), 0., G=1e4, F0=F_REL)])
C['softer'] = dict(rho=100., T=1., bodies=[soft((1., .8), (3.87, 3.06), .3, G=100.)], push=dict(PUSH, f0=250.))
C['turner'] = dict(rho=100., T=.6, bodies=[soft((1., .8), (3.87, 3.06), .3, G=1e5)], push=dict(b=0, f0=250., a=(0., 0.), A=((0, -1.), (1., 0)), Tp=.6))
C['turner_soft'] = dict(C['turner'], bodies=[soft((1., .8), (3.87, 3.06), .3, G=1000.)])
