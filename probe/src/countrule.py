"""Leaf count of the placement rule for the helix, no solve: levels descended with a random sample of the split cells (weights kept).
Rule: leaf <= least over the leaf of  s(y) + 0.125 |x - y|,  s = min(a / 6.4, max(gap / 2, D / 8)); a = half the fin's thickness on its faces,
0 on sharp edges (so edges take every level up to the depth limit). python countrule.py OUT"""
import json, math, sys
import numpy as np
from run import CASE, build

BETA = .125


def edges(g, X):
    r, th = g.polar(X)
    z = X[:, 2]
    d = np.full(len(X), 1e9)
    for zc in (g.z0, g.z1):
        d = np.minimum(d, np.hypot(r - g.rc, z - zc))
    un, ov = np.maximum(g.rc - r, 0), np.maximum(r - g.rf, 0)
    for n in range(g.N):
        d = np.minimum(d, np.hypot(r - g.rf, np.abs(z - g.zb - g.P * (th / 2 / math.pi + n)) - g.tz / 2))
    al = np.minimum(th, 2 * math.pi - th)
    la = np.where(al < math.pi / 2, r * np.sin(al), r)
    for c in (g.zb, g.zb + g.N * g.P):
        e = np.abs(z - c) - g.tz / 2
        d = np.minimum(d, np.sqrt(la**2 + e**2 + ov**2 + un**2))
        d = np.minimum(d, np.sqrt(la**2 + np.maximum(e, 0)**2 + (r - g.rf)**2))
    return d


def count(g, tree, kmax, thick, rng, cap=60000):
    slope = math.cos(math.atan(g.P / 2 / math.pi / g.rf))
    gap = 1 - g.rf
    cur = np.array([I for I in np.ndindex(*tree.n)], float)
    wt, out = 1.0, []
    off = np.array([c for c in np.ndindex(2, 2, 2)], float)
    for k in range(kmax + 1):
        h = tree.hk(k)
        X = tree.org + h * (cur + .5)
        L = X[:, :2] - [g.ax, g.ay]
        near = np.linalg.norm(np.maximum(np.abs(L) - h / 2, 0), axis=1)
        wet = (near < 1) & (X[:, 2] + h / 2 > g.cap0) & (X[:, 2] - h / 2 < g.cap1)
        cur, X = cur[wet], X[wet]
        half = h * math.sqrt(3) / 2
        # cells wholly in the solid are dry
        df, dr, co = g.dists(X)
        fl = g.fluid(X)
        dry = ~fl & (np.minimum(np.minimum(df, co), dr) > half)
        cur, X, df, dr, co = cur[~dry], X[~dry], df[~dry], dr[~dry], co[~dry]
        low = lambda d: np.maximum(d - half, 0)
        lam = g.rc / 6.4 + BETA * low(co)
        if thick:
            lam = np.minimum(lam, g.tz * slope / 2 / 6.4 + BETA * low(df))
        lam = np.minimum(lam, gap / 2 + BETA * low(dr))
        lam = np.minimum(lam, BETA * low(edges(g, X)))
        sp = (h > lam) & (k < kmax)
        out.append(float((~sp).sum() * wt))
        nx = cur[sp]
        if len(nx) == 0:
            break
        if len(nx) > cap // 8:
            wt *= len(nx) / (cap // 8)
            nx = nx[rng.choice(len(nx), cap // 8, replace=False)]
        cur = (2 * nx[:, None] + off).reshape(-1, 3)
    return out


if __name__ == '__main__':
    rec = []
    for rf in (.9, .97):
        for tz in (.1, .03):
            g, tree = build(dict(CASE, kind='hel', rf=rf, tz=tz, L=0))
            for thick in (1, 0):
                for kmax in (3, 4, 5, 6, 7, 8, 10):
                    v = [sum(count(g, tree, kmax, thick, np.random.default_rng(s))) for s in (1, 2, 3)]
                    rec.append(dict(gap=1 - rf, tz=tz, thick=thick, kmax=kmax, least=tree.hk(kmax), pieces=float(np.mean(v)), spread=float(np.std(v) / np.mean(v))))
                    print(rec[-1], flush=True)
    json.dump(rec, open(sys.argv[1], 'w'), indent=1)
