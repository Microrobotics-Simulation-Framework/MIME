"""put: a flow of the form put through its functions again must come back; then the same with the force of a step after it"""
import sys, numpy as np, mv3, lean
form, al = sys.argv[1], float(sys.argv[2]); room = lean.Room((0., 0, 0), (5., 4, 4)); b = lean.Ball((2.4, 2.07, 1.9), 1.); V = np.array([1., .2, -.1, .1, .3, .8])
m = mv3.March(room, b, 1., mu=1., rho=al, extra=0., fields='ap', ntet=2, n=3, reach=1.5, off=(0., 0, 0), gs=2, tensor=2, inward=True, rise=4, ends=True, nang=60, layers=(.25,), sub=1, workers=1); m.FORM = form; m.gput = 1.
z = lambda X: 0*X
class M0: holds = dict(speed=z)
s0, x, _, q = m.stage(b, 1., [(1., M0, lambda X: X)], None, V)
class M1: holds = dict(speed=lambda X: s0.look(X, x))
m.putting = True; s1, x1, _, q1 = m.stage(b, 1e-3, [(1., M1, lambda X: X)], None, V)
g = np.random.default_rng(1); X = g.uniform(0, 1, (40000, 3))*room.hi; X = X[~b.inside(X)]; u0, u1 = s0.look(X, x), s1.look(X, x1); print('miss share of energy %.2e, largest %.2e' % (((u1-u0)**2).sum()/(u0**2).sum(), abs(u1-u0).max()))
