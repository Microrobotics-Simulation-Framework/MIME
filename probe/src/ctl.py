"""controls with closed answers"""
import sys, time, numpy as np
from fem import *
def show(n, a, b): print('%-28s %.12g exact %.12g rel %.1e' % (n, a, b, a / b - 1), flush=True)
def ring(p, **k):
    a, b = .7, 2.; f = Flow(dict(room=('disc', (0, 0), b), bodies=[dict(shapes=[('disc', (0, 0), a)], c=(0, 0))]), p, **k); R = f.resist(); K = b / a
    show('ring spin p%d n%d' % (p, f.n), R[2, 2], 4 * np.pi / (1 / a ** 2 - 1 / b ** 2)); show('ring push', R[0, 0], 4 * np.pi / (np.log(K) - (K * K - 1) / (K * K + 1)))
def couette(p, g, **k):
    f = Flow(dict(room=('box', (0, 0), 2., 2.), ends=('per', 'wall'), bodies=[dict(shapes=[('box', (0, -.5 + g / 2), 3., 1. - g)], c=(0, -.5 + g / 2))]), p, **k); s = f.solve([1, 0, 0]); F = f.force(s); show('sliding plate gap %g n%d' % (g, f.n), -F[0], 2 / g + 2 / 1.)
def pois(p):
    f = Flow(dict(room=('box', (0, 0), 2., 1.), ends=('per', 'wall'), bodies=[]), p); u, v = f.X.TnT()[0][0], f.X.TnT()[1][0]; l = ng.LinearForm(f.X); l += v[0] * dx; l.Assemble(); s = f.solve(None, l); show('driven channel mean', ng.Integrate(s.components[0][0], f.m) / 2, 1 / 12)
if __name__ == '__main__':
    t = time.time()
    for p in (4, 6): ring(p)
    pois(4); couette(4, .1); couette(4, .01); print(time.time() - t)
