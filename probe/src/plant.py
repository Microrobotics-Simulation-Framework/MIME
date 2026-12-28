"""Planted faults: every one must stop the run. Ten draws of each"""
import numpy as np, path, balance as Ba, leanb as L
g = np.random.default_rng(5); room = np.array([[0, 0], [1, 0], [1, 1], [0, 1.]]); own = path.own(lambda t: [room]); n = 400; r = {}
sh = lambda X: 2*np.pi*np.stack([np.sin(np.pi*X[:, 0])**2*np.sin(np.pi*X[:, 1])*np.cos(np.pi*X[:, 1]), -np.sin(np.pi*X[:, 0])*np.cos(np.pi*X[:, 0])*np.sin(np.pi*X[:, 1])**2], 1)      # keeps volume, at rest on the walls
def tryit(name, f):
    try: f(); r.setdefault(name, []).append(0)
    except path.Miss: r.setdefault(name, []).append(1)
for k in range(10):
    X = g.uniform(.01, .99, (n, 2)); j = g.integers(n); W = np.full(n, 1/n)
    tryit('control, no fault', lambda: path.follow(X, lambda Y, t: sh(Y), .3, 0., own)); tryit('control, two numbers', lambda: Ba.two(W, X[:, 0]+.001, W, X[:, 0]))
    Z = X.copy(); Z[j] = np.nan; tryit('one place not a number', lambda: path.follow(Z, lambda Y, t: sh(Y), .3, 0., own))
    c = g.uniform(.2, .8, 2); tryit('flow not a number in a spot of .05', lambda: path.follow(np.r_[X, c[None]], lambda Y, t: np.where(np.hypot(*(Y-c).T)[:, None] < .05, np.nan, sh(Y)), .3, 0., own))
    e = 10**g.uniform(-3, -1); tryit('flow leaks through a wall, speed .001 to .1', lambda: path.follow(np.r_[X, [[.99999, .5]]], lambda Y, t: sh(Y)-[e, 0], .3, 0., own))
    Z = X.copy(); Z[j] = [g.uniform(1, 1.5), .5]; tryit('one place outside', lambda: path.follow(Z, lambda Y, t: sh(Y), .3, 0., own))
    v = X[:, 0].copy(); v[j] = 1e6; tryit('one wild reading', lambda: Ba.two(W, v, W, X[:, 0])); v = X[:, 0].copy(); v[j] = np.inf; tryit('one infinite reading', lambda: Ba.two(W, v, W, X[:, 0])); tryit('a third of the stuff missed', lambda: Ba.two(W, X[:, 0]*(X[:, 0] < .8), W, X[:, 0]))
for k, v in r.items(): print('%-50s stopped %d of %d' % (k, sum(v), len(v)))
