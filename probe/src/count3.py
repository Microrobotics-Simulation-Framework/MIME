"""Leaf count of placement rules for the finned helix in a tube, no solve (the random descent of countrule.py, its numbers made arguments).
Rule: leaf <= least over the leaf of s + beta * distance; s = rod radius / rho on the rod, half the fin's thickness / rho on the fin's faces (if thick),
gap / gamma at the rim, 0 on sharp edges down to the depth kmax.  rho = 6.4 / q, gamma = 2 / q.  python count3.py OUT"""
import json, math, sys
import numpy as np
from run import CASE, build
from countrule import edges


def count(g, tree, kmax, thick, rng, q, beta, kface=None, cap=60000):
    rho, gam = 6.4 / q, 2. / q
    slope = math.cos(math.atan(g.P / 2 / math.pi / g.rf)); gap = 1 - g.rf
    cur = np.array([I for I in np.ndindex(*tree.n)], float); wt, out = 1.0, []
    off = np.array([c for c in np.ndindex(2, 2, 2)], float)
    for k in range(kmax + 1):
        h = tree.hk(k); X = tree.org + h * (cur + .5); L = X[:, :2] - [g.ax, g.ay]
        near = np.linalg.norm(np.maximum(np.abs(L) - h / 2, 0), axis=1)
        wet = (near < 1) & (X[:, 2] + h / 2 > g.cap0) & (X[:, 2] - h / 2 < g.cap1)
        cur, X = cur[wet], X[wet]; half = h * math.sqrt(3) / 2
        df, dr, co = g.dists(X); fl = g.fluid(X)
        dry = ~fl & (np.minimum(np.minimum(df, co), dr) > half)
        cur, X, df, dr, co = cur[~dry], X[~dry], df[~dry], dr[~dry], co[~dry]
        low = lambda d: np.maximum(d - half, 0)
        lam = g.rc / rho + beta * low(co)
        if thick: lam = np.minimum(lam, g.tz * slope / 2 / rho + beta * low(df))
        lam = np.minimum(lam, gap / gam + beta * low(dr))
        lam = np.minimum(lam, beta * low(edges(g, X)))
        sp = (h > lam) & (k < kmax)
        out.append(float((~sp).sum() * wt)); nx = cur[sp]
        if len(nx) == 0: break
        if len(nx) > cap // 8: wt *= len(nx) / (cap // 8); nx = nx[rng.choice(len(nx), cap // 8, replace=False)]
        cur = (2 * nx[:, None] + off).reshape(-1, 3)
    return out


if __name__ == '__main__':
    rec = []
    for rf, tz in ((.9, .1), (.97, .03)):
        g, tree = build(dict(CASE, kind='hel', rf=rf, tz=tz, L=0), log=lambda *a: None)
        for q, beta in ((1., .125), (1., 1.), (2., .25), (2., 1.), (4., .5), (4., 1.), (4., 2.)):
            for thick in (1, 0):
                for kmax in (3, 4, 5, 7):
                    v = [sum(count(g, tree, kmax, thick, np.random.default_rng(s), q, beta)) for s in (1, 2, 3)]
                    rec.append(dict(gap=round(1 - rf, 3), tz=tz, q=q, beta=beta, thick=thick, kmax=kmax, least=tree.hk(kmax), pieces=float(np.mean(v)), spread=float(np.std(v) / np.mean(v)))); print(rec[-1], flush=True)
    json.dump(rec, open(sys.argv[1], 'w'), indent=1)
