"""tdist.py ID ARGS..: the answer with the true distance to an ellipsoid in place of the first-order rule (a control; d3.py unchanged)"""
import sys, runpy, numpy as np, geom, parts
old = parts.Ellipsoid.dist


def dist(e, X):
    s, g = old(e, X)
    if e.ball: return s, g
    y = (X - e.c) @ e.R; out = ((y / e.r)**2).sum(1) > 1 + 1e-7
    if out.any():
        x = y[out]; a = e.r; lo, hi = np.zeros(len(x)), np.linalg.norm(a * x, axis=1)
        for _ in range(100): t = .5 * (lo + hi); big = ((a * x / (a**2 + t[:, None]))**2).sum(1) > 1; lo, hi = np.where(big, t, lo), np.where(big, hi, t)
        v = x * (hi[:, None] / (a**2 + hi[:, None])); d = np.linalg.norm(v, axis=1); s, g = s.copy(), g.copy(); s[out] = d; g[out] = (v / d[:, None]) @ e.R.T
    return s, g


r = np.random.default_rng(0); e = parts.Ellipsoid([0, 0, 0], [1.5, 1.5, .1]); X = r.uniform(-3, 3, (2000, 3)); X = X[(X**2 / e.r**2).sum(1) > 1.01]; s, g = dist(e, X); D = np.stack([(dist(e, X + 1e-6 * v)[0] - dist(e, X - 1e-6 * v)[0]) / 2e-6 for v in np.eye(3)], 1); print('slope against differences', abs(D - g).max(), 'length of the slope', abs(np.linalg.norm(g, axis=1) - 1).max(), flush=True)
parts.Ellipsoid.dist = dist
if len(sys.argv) > 1: sys.argv = ['d3.py'] + sys.argv[1:]; runpy.run_path('d3.py', run_name='__main__')
