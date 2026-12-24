"""Where the levels go by the FORM's rule (its section 4), for one disc R over the bottom wall of the box (-18, 18) x (0, 24). Written from the rule's text.
Added: qf, a factor on every wanted size (the family "h q and wanted sizes q").
g(y): grow a ball from y into the fluid until it meets another piece. a: R on the disc, infinite on a wall. The size wanted in a cell: exact least of s(y) + beta dist(y, cell) over the samples."""
import numpy as np
class Rule:
    def __init__(q, g, R=6., rho=1.6, gam=2., kap=8., beta=.125, box=(-18., 18., 24.), qf=1.):
        H = R + g; x0, x1, y1 = box; t = np.r_[0, np.geomspace(1e-4, np.pi, 1500)]; th = np.unique(np.r_[-t, t]); e = np.stack([np.sin(th), -np.cos(th)], -1); D = np.array([0., H]) + R * e      # th = 0 at the bottom
        r = np.full(len(th), np.inf)
        for n, c in (((0., 1.), H), ((1., 0.), -x0), ((-1., 0.), x1), ((0., -1.), y1 - H)):      # wall with inner normal n, the disc's centre c away: c + (R + r) e.n = r
            k = e @ np.array(n); r = np.minimum(r, np.where(1 - k > 1e-14, (c + R * k) / np.maximum(1 - k, 1e-300), np.inf))
        P, G = [D], [2 * r]; S = [np.full(len(th), R)]; u = np.r_[0, np.geomspace(1e-4, 18., 1500)]
        for w, (o, tv, n, half) in enumerate((((0., 0.), (1., 0.), (0., 1.), 18.), ((x0, H), (0., 1.), (1., 0.), 24.), ((x1, H), (0., 1.), (-1., 0.), 24.), ((0., y1), (1., 0.), (0., -1.), 18.))):
            z = np.unique(np.r_[-u, u]); X = np.array(o) + z[:, None] * np.array(tv); X = X[(X[:, 1] >= 0) & (X[:, 1] <= y1) & (abs(X[:, 0]) <= 18)]; d = X - np.array([0., H]); k = d @ np.array(n); L2 = (d ** 2).sum(1)
            P.append(X); G.append(2 * (L2 - R * R) / (2 * (R - k))); S.append(np.full(len(X), np.inf))                 # |d + r n| = R + r
        P, G, S = np.concatenate(P), np.concatenate(G), np.concatenate(S); o = np.argsort(G); q.P, q.G, q.a = P, G, S
        from scipy.spatial import cKDTree
        D2 = np.full(len(P), np.inf)
        for b in np.array_split(o, 200):                                 # points of nearly equal g together, each checked against the exact threshold
            m = np.flatnonzero(G >= 2 * G[b].min())
            if not len(m): continue
            T = cKDTree(P[m]); dd, ii = T.query(P[b], k=min(64, len(m))); dd, ii = dd.reshape(len(b), -1), ii.reshape(len(b), -1); ok = G[m[ii]] >= 2 * G[b][:, None]; j = ok.argmax(1); D2[b] = np.where(ok.any(1), dd[np.arange(len(b)), j], dd[:, -1])
        q.s = qf * np.minimum(S / rho, np.maximum(G / gam, D2 / kap)); q.beta = beta; k = np.isfinite(q.s); q.P, q.s = P[k], q.s[k]
    def __call__(q, p, X, hp):
        """X: centres of cells of size hp in the lattice frame -> split?"""
        Y = p.g.L(q.P); k = q.s < hp; Y, s = Y[k], q.s[k]; on = np.zeros(len(X), bool)
        if not len(s): return on
        for b in range(0, len(X), 400): d = np.maximum(abs(X[b:b + 400, None] - Y[None]) - hp / 2, 0); on[b:b + 400] = (s + q.beta * np.hypot(d[..., 0], d[..., 1])).min(1) < hp
        return on
if __name__ == '__main__':
    for g in (1., .1, .01, .001):
        q = Rule(g); n = 1 + int(np.floor(np.log2(1 / q.s.min()))) if q.s.min() < 1 else 0; print(f"gap {g}: least wanted size {q.s.min():.4f} at x = {q.P[q.s.argmin()][0]:+.3f}; levels asked {n}")
