"""Scenes: ONE squeezable block with its own momentum in dense fluid of constant volume, closed plane room 6 x 4. Both programs read this file.
f(X, t): push per REST area on the body's own point X (from its middle at the start). K = (left half, right half). rhos: density at rest.
name = kind_K/G_density[_...]: push, cham; or fNN (fresh, drawn from SEED)"""
import math, numpy as np
SEED = 183477
SC = {100: 1., 10: .1, 1: .05}                       # loads and stiffness beside density 100: the same strain, about the same way
pulse = lambda t, T=.6: math.sin(math.pi*t/T)**2 if 0 < t < T else 0.
def moments(X, h):
    """weights of the squeeze readings M1..M4 (mean of (det F - 1) x weight over the body): along, middle against ends, the left half's own middle against its ends, across"""
    a, b = X[..., 0]/h[0], X[..., 1]/h[1]; return [a, np.cos(np.pi*a), np.where(a < 0, np.cos(2*np.pi*a), 0.), b]
def base(**k): return dict(dict(room=(6., 4.), mu=1., T=1.2), **k)
def push(kg, rho, L, G, c, q, rhos=None, kr=None, T=.6):
    """q: push x, its slope over Y, push y, its slope over X, squeeze from both ends to the middle"""
    s = SC[rho]; G = G*s; w = 2*math.pi/L[0]
    f = lambda X, t: s*pulse(t, T)*np.stack([q[0]+q[1]*X[:, 1]-q[4]*np.sin(w*X[:, 0]), q[2]+q[3]*X[:, 0]], 1)
    return base(c=c, h=(L[0]/2, L[1]/2), rho=float(rho), rhos=float(rhos or rho), G=G, K=(kg*G, (kr or kg)*G), f=f)
def get(n):
    p = n.split('_')
    if p[0] == 'push': return push(float(p[1]), int(p[2]), (1.4, .9), 800., (2.6, 2.1), (220, 200, 40, 60, 0))
    if p[0] == 'cham': return push(float(p[1]), int(p[2]), (1.4, .9), 1500., (2.6, 2.1), (150, 0, 30, 40, 1500), kr=float(p[3]))
    if p[0][0] == 'f': return fresh(int(p[0][1:]))
    raise SystemExit('no such scene')
def fresh(i):
    g = np.random.default_rng([SEED, i]); r = lambda a, b: float(g.uniform(a, b)); lr = lambda a, b: float(np.exp(g.uniform(np.log(a), np.log(b))))
    rho = [100, 10, 1, 100, 10, 1, 100, 10][i % 8]; L = (r(1.1, 1.8), r(.6, 1.1)); two = i % 2 == 1; kg = lr(1, 10) if two else lr(1, 1e3)
    return push(kg, rho, L, r(800, 1600), (r(2.2, 3.4), r(1.7, 2.3)), (r(120, 220)*g.choice([-1, 1]), r(-200, 200), r(-60, 60), r(-60, 60), r(700, 1500)*two), rhos=rho*r(.6, 2.5), kr=kg*lr(10, 100) if two else None)
