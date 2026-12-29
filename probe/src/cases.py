"""The scenes, in words that know no mesh. Room 8 x 6 x 6, still water of thickness (viscosity) 1 at first, no slip on its walls.
One rubber block: half sizes h, centre c, turned by `tilt` about y; stiffness G, density rb x the water's.
Outside force on it, per volume, room axes: f0 g(t) (a + A X), X = place in the block's own rest axes; g = sin^2(pi t / Tp) until Tp, then nought."""
import numpy as np
ROOM = (8., 6., 6.); BA, BM = (1., 0, .3), ((0, 0, .5), (0, 0, 0), (.5, 0, 0))
def case(h=(1., 1., 1.), c=(3.87, 3., 3.06), tilt=0., G=100., rho=10., rb=1., f0=25., a=BA, A=BM, Tp=.6, T=1., yaw=0.): return dict(yaw=yaw, h=h, c=c, tilt=tilt, G=G, rho=rho, rb=rb, f0=f0, a=a, A=A, Tp=Tp, T=T)
C = dict(base=case(), planted=case(G=110.), push40=case(f0=40.), push60=case(f0=60.), soft10=case(G=10., f0=6.), soft10b=case(G=10., f0=12.),
         dense=case(G=1000., rho=100., f0=250.), dense_soft=case(G=100., rho=100., f0=40., T=1.5),
         bar=case(h=(1.3, .5, .4), tilt=.5, f0=40., a=(.3, 0, .1), A=((0, 0, 1.), (0, 0, 0), (-1., 0, 0))),
         wall15=case(h=(1., 1., .6), c=(3.87, 3., 1.057), tilt=.35, f0=25., a=(.6, 0, -1.), A=((0, 0, 0), (0, 0, 0), (0, 0, 0))),
         slant=case(h=(1.2, .6, .45), c=(3.87, 3.11, 2.9), tilt=.4, yaw=.5, f0=40., rho=20., a=(.4, .5, .2), A=((0, -.6, .6), (.6, 0, 0), (-.6, 0, 0))),
         wall=case(h=(1., 1., .6), c=(3.87, 3., 1.25), tilt=.35, f0=25., a=(.6, 0, -1.), A=((0, 0, 0), (0, 0, 0), (0, 0, 0))))
def fresh(seed, k):
    r = np.random.default_rng([seed, k]); u = lambda a, b: round(float(r.uniform(a, b)), 3); h = (u(.7, 1.3), u(.6, 1.1), u(.45, 1.)); G = round(float(10**r.uniform(1.3, 3)), 1); rho = round(float(10**r.uniform(0, 1.7)), 2); A = np.round(r.uniform(-.7, .7, (3, 3)), 2); A[[0, 1, 1, 2], [1, 0, 2, 1]] = 0
    return case(h, (u(3.4, 4.6), 3., u(2.6, 3.4)), u(-.6, .6), G, rho, u(.7, 2.), 0., (u(-1, 1), 0., u(-1, 1)), A.tolist())   # f0 is set by the card's rule
def get(name): 
    if name.startswith('fresh'): _, s, k, f = name.split('-'); return dict(fresh(int(s), int(k)), f0=float(f))
    return C[name]
def Q(o): c, s = np.cos(o['tilt']), np.sin(o['tilt']); a, b = np.cos(o.get('yaw', 0)), np.sin(o.get('yaw', 0)); return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]) @ np.array([[a, -b, 0], [b, a, 0], [0, 0, 1.]])
def even(o): return o['c'][1] == 3. and not o.get('yaw', 0)
def g(o, t): return np.sin(np.pi * t / o['Tp'])**2 if 0 < t < o['Tp'] else 0.
def G1(o, t): t = min(t, o['Tp']); return t / 2 - o['Tp'] / (4 * np.pi) * np.sin(2 * np.pi * t / o['Tp'])      # its integral
def probes(o): h = np.array(o['h']); return np.array([[a, b, c] for a in (-1, 1) for b in (-1, 0) for c in (-1, 1)] + [[-1, 0, 0], [1, 0, 0], [0, -1, 0], [0, 0, -1], [0, 0, 1], [0, 0, 0]]) * h
