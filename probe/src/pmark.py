"""The placement rule's mark on a finished set of leaves: is any leaf larger than the rule asks (denser points, 1.25 slack, as in the rule's own mark).
Asks finer than half a leaf size are read as that; begun with the largest leaves, so that a scene is dropped as soon as one leaf is marked."""
import numpy as np, rule3
from rule3 import nr
N = lambda rho, gamma, kappa, eps, beta: dict(rho=rho, gamma=gamma, kappa=kappa, eps=eps, beta=beta)
SETS = dict(P5=N(1.2, 1, 5, 2, .7), P5c=N(1.2, 1, 5, 1.5, 1.))


class Oval:
    """an ellipsoid; curvature: the largest one, everywhere (asks for no larger cells than its own would)"""
    flat = False; edges = []
    def __init__(s, c, a, R): s.c, s.a, s.R = np.array(c, float), np.array(a, float), np.array(R, float); s.t = float(s.a.min()**2 / s.a.max()); s.k = 1 / s.t
    def foot(s, X):
        y = (X - s.c) @ s.R; a2 = s.a**2; f = lambda t: ((s.a * y / (a2 + t[:, None]))**2).sum(1) - 1; lo = np.full(len(y), -a2.min() * (1 - 1e-12)); hi = nr(y) * s.a.max() + 1e-12
        for _ in range(70): m = .5 * (lo + hi); g = f(m) > 0; lo = np.where(g, m, lo); hi = np.where(g, hi, m)
        z = a2 * y / (a2 + hi[:, None]); n = z / a2; n /= nr(n)[:, None]; return s.c + z @ s.R.T, n @ s.R.T, np.ones(len(X), bool)
    def d(s, X): z, n, _ = s.foot(X); return ((X - z) * n).sum(1)
    def patches(s): return [(lambda u, i=i, j=j: s.pt(u, i, j), 2 * s.a.max(), 2 * s.a.max()) for i in range(3) for j in (-1, 1)]
    def pt(s, u, i, j):
        v = np.empty((len(u), 3)); v[:, i], v[:, (i + 1) % 3], v[:, (i + 2) % 3] = j, *(np.tan(np.pi / 4 * (2 * u - 1)).T); v /= nr(v)[:, None]; n = v / s.a; n /= nr(n)[:, None]; return s.c + (s.a * v) @ s.R.T, n @ s.R.T


def shapes(c):
    sh, body, join = [], [], []
    for b, q in enumerate(c['bodies']):
        first = len(sh)
        for p in q['parts']:
            if p['kind'] == 'ellipsoid': a = np.array(p['axes']) * np.ones(3); sh.append(rule3.Ball(p['c'], a[0]) if np.ptp(a) == 0 else Oval(p['c'], a, p['R']))
            elif p['kind'] == 'capsule': sh.append(rule3.Capsule(p['p'], p['q'], p['r']))
            else: sh.append(rule3.Box(p['c'], p['half'], np.array(p['R'])))
            body.append(b)
        join += [(i, j) for i in range(first, len(sh)) for j in range(first, i)]
    sh.append(rule3.Ball(c['cavity']['c'], c['cavity']['r'], -1)); body.append(len(c['bodies'])); return sh, body, join


class Rule(rule3.Rule):
    def surface(s, i, fn, la, lb):
        """as the rule's own, but a point whose spacing has reached the least size of interest is kept, not lost"""
        m = [max(1, int(np.ceil(l / s.smax))) for l in (la, lb)]; a = np.stack(np.meshgrid(*[(np.arange(k) + .5) / k for k in m], indexing='ij'), -1).reshape(-1, 2); h = np.array([1 / k for k in m]); L = np.array([la, lb]); X, S = [], []
        for it in range(40):
            x, n = fn(a); b = s.buried(i, x); z = np.full(len(x), np.inf)
            if (~b).any(): z[~b] = np.maximum(s.ask(i, x[~b], n[~b]), s.smin)
            wide = .5 * (h * L).max(); big = np.minimum(z, s.smax) * s.sp < wide; near = b & (2 * wide > s.sp * max(s.smin, s.sh[i].t / s.num['rho'])) if s.join else b & False; k = ~big & ~b; X.append(x[k]); S.append(z[k]); go = (big & ~b) | near
            if not go.any(): break
            c = 1 if h[0] * L[0] < .5 * h[1] * L[1] else 0 if h[1] * L[1] < .5 * h[0] * L[0] else 2; O = {0: [(-1, 0), (1, 0)], 1: [(0, -1), (0, 1)], 2: [(-1, -1), (-1, 1), (1, -1), (1, 1)]}[c]
            a = (a[go][:, None] + np.array(O) * h / 4).reshape(-1, 2); h = h * np.array([.5 if c in (0, 2) else 1, .5 if c in (1, 2) else 1])
            if len(a) > 6e6: raise MemoryError('surface points')
        return np.concatenate(X), np.concatenate(S)

    def line(s, i, e):
        p = s.sh[i]; L = p.edgelen(e); m = max(2, int(np.ceil(L / s.smax))); u = (np.arange(m) + .5) / m; h = 1 / m; X, S = [], []
        for it in range(40):
            x = p.edge(e, u); d = np.full(len(x), p.across(e)); b = s.buried(i, x)
            for j in s.others(i): d = np.minimum(d, np.maximum(s.sh[j].d(x), 1e-12))
            z = np.maximum(d / s.num['eps'], s.smin); big = np.minimum(z, s.smax) * s.sp < .5 * h * L; k = ~big & ~b; X.append(x[k]); S.append(z[k])
            if not big.any(): break
            u = (u[big][:, None] + np.array([-1, 1]) * h / 4).ravel(); h /= 2
        return np.concatenate(X), np.concatenate(S)


def mark(c, leaves, name='P5', slack=1.25, sp=.25):
    """(marked, leaf size down to which asks were read, marked leaves there, wet leaves larger than that)"""
    sh, body, join = shapes(c); L = max(l.k for l in leaves); by = {k: np.array([l.x0 for l in leaves if l.k == k]) for k in range(L + 1)}; hs = {l.k: l.h for l in leaves}
    for k in range(L + 1):
        if not len(by[k]): continue
        H = hs[k]; r = Rule(sh, SETS[name], body, join, sp=sp, smin=H / 2); r.S = r.S * slack; r.classes(); n = sum(int(r.want(by[j], hs[j]).sum()) for j in range(k + 1) if len(by[j]))
        if n: return True, H, n, r.points
    return False, H, 0, r.points
