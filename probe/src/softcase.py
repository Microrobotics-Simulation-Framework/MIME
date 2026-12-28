"""fresh soft scenes, one generator for the form and for the outside program. name = KIND_SEED: 'stf' a bar ten times stiffer than any run before, short push: its swing is hardly seen by a step; 'trn' a soft block pushed hard and turned"""
import numpy as np
def scene(name):
    k, s = name.split('_'); r = np.random.default_rng([('stf', 'trn').index(k), int(s)]); u = lambda a, b: round(float(r.uniform(a, b)), 3)
    if k == 'stf': hx, hy = u(.9, 1.2), u(.12, .18); G = round(u(2., 4.)*1e5); p = [u(-100, 100), 0., u(20, 60)*r.choice([-1, 1]), 0., u(1500, 2500)*r.choice([-1, 1])]; Tp = u(.2, .3)
    else: hx, hy = u(.55, .75), u(.35, .5); G = round(u(400, 900)); p = [u(150, 300)*r.choice([-1, 1]), u(500, 800), u(20, 80), -u(500, 800), 0.]; Tp = u(.4, .6)
    return dict(c=(u(2.6, 3.4), u(1.8, 2.2)), h=(hx, hy), G=float(G), p=[float(x) for x in p], Tp=Tp, rho=100., T=1.2)
def push(z, X, t):
    """per area, on the body's own points X from its centre"""
    a0, a1, b0, b1, w = z['p']; g = np.sin(np.pi*t/z['Tp'])**2 if 0 < t < z['Tp'] else 0.
    return g*np.stack([a0+a1*X[:, 1], b0+b1*X[:, 0]-w*np.cos(np.pi*X[:, 0]/z['h'][0])], 1)
