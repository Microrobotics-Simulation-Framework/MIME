"""Scenes of moving soft bodies in a closed plane room; numbers drawn once from SEED. Both programs read this file.
f(X, t): push per area on the body's own point X (from its middle at the start); mean(t0, t1): impulse of the push per area of body"""
import math, numpy as np
SEED = 738331510
def draw():
    g = np.random.default_rng(SEED); r = lambda a, b, n=2: round(float(g.uniform(a, b)), n); z = {}
    pulse = lambda T: (lambda t: math.sin(math.pi*t/T)**2 if 0 < t < T else 0.); hold = lambda T: (lambda t: 0. if t <= 0 else math.sin(math.pi*t/2/T)**2 if t < T else 1.)
    def add(n, c, size, G, rhos, f, T, **k): z[n] = dict(room=(6., 4.), c=c, h=(size[0]/2, size[1]/2), G=G, rho=100., rhos=rhos, mu=1., f=f, T=T, **k)
    p = r(150, 260, 0), r(200, 350, 0), r(-150, -60, 0), r(-90, 90, 0); g1 = pulse(.6)
    add('soft', (r(2.3, 3.6), r(1.8, 2.3)), (r(1., 1.4), r(.7, 1.)), r(90, 160, 0), 100., lambda X, t, p=p, g=g1: g(t)*np.stack([p[0]+p[1]*X[:, 1], p[2]+p[3]*X[:, 0]], 1), 1.5)
    w = r(-190, -120, 0), r(60, 200, 0); g2 = hold(.3)
    add('heavy', (r(2.2, 3.8), r(2.4, 2.7)), (r(.9, 1.3), r(.5, .8)), r(800, 2500, 0), r(220, 300, 0), lambda X, t, p=w, g=g2: g(t)*np.stack([0*X[:, 0], p[0]+p[1]*X[:, 0]], 1), 1.5)
    q = r(-200, -120, 0), r(200, 400, 0), r(50, 120, 0); g3 = pulse(.7)
    add('stiff', (r(2.6, 3.6), r(1.7, 2.2)), (r(1.1, 1.5), r(.5, .8)), 1e5, r(40, 60, 0), lambda X, t, p=q, g=g3: g(t)*np.stack([p[0]+p[1]*X[:, 1], p[2]-p[1]*X[:, 0]], 1), 1.5)
    a = r(900, 1200, 0); W = TURN
    def turn(X, t, a=a): b = W[1]*(t/1.5)**2*(3-2*t/1.5); k, s = math.cos(b), math.sin(b); return (a*W[0]*math.sin(math.pi*min(t/1., 1.))**2)*np.stack([-(s*X[:, 0]+k*X[:, 1]), k*X[:, 0]-s*X[:, 1]], 1)
    add('turn', (3.1, 2.05), (r(.6, .75), r(1., 1.2)), r(1000, 2500, 0), 100., turn, 1.5, twist=(.72, 1.9))
    gap = r(.15, .22); L = r(1.8, 2.3); u = r(60, 110, 0), r(350, 500, 0); g5 = pulse(.6)
    add('wallbar', (r(2.6, 3.4), round(gap+.15, 3)), (L, .3), r(8000, 15000, 0), 100., lambda X, t, p=u, g=g5, L=L: g(t)*np.stack([p[0]+0*X[:, 0], -20+p[1]*np.cos(2*math.pi*X[:, 0]/L)], 1), 1.5)
    k = r(100, 160, 0), r(-130, -80, 0), r(80, 200, 0)
    def kick(X, t, k=k): s = 1. if .1 < t < .4 else -.7 if .4 < t < .7 else 0.; return s*np.stack([k[0]+k[2]*X[:, 1], k[1]+0*X[:, 0]], 1)
    add('kick', (r(2.3, 3.6), r(1.8, 2.3)), (r(1., 1.4), r(.6, .9)), r(700, 1500, 0), 100., kick, 1., jumps=(.1, .4, .7))
    return z
TURN = (2.4, 3.14)                      # strength and turning of the driving push, chosen so that the reference body turns about half round
Z = draw()
def fell(n): return Z[n]
if __name__ == '__main__':
    for n, z in Z.items(): print(n, {k: v for k, v in z.items() if k != 'f'}, 'push at t .3', z['f'](np.array([[.1, .2]]), .3).round(1).tolist())
