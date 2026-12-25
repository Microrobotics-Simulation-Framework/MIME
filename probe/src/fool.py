"""python fool.py OUT FIRST LAST: random scenes in a ball cavity (one large ball, thin rods, small balls, thin plates), no solves. What the placement
is given differs from what is there; the check (rule3.mark) is judged leaf by leaf by a separate search over points inside each leaf (Truth)."""
import json, sys, time
import numpy as np
import rule3 as R
from parts import Ellipsoid, Capsule, Box, rotation

ORG, N0, H0 = np.array([-8.] * 3), 16, 1.0
NUM = dict(rho=1.6, gamma=.5, kappa=2., beta=1.)
KIND = ('seen', 'left', 'cut', 'coarse', 'sampled')


def unit(g):
    v = g.standard_normal(3)
    return v / np.linalg.norm(v)


def gap(p, q):
    """distance of two pieces (accurate enough to keep them apart)"""
    if isinstance(q, Box) and not isinstance(p, Box):
        p, q = q, p
    if isinstance(p, Box):
        if isinstance(q, Box):
            t = np.linspace(0, 1, 200)[:, None]
            f = lambda a, b: min(b.dist(a.vert[i] + t * (a.vert[j] - a.vert[i]))[0].min() for i, j in a.edge)
            return min(f(p, q), f(q, p))
        a, b, r = R.axis(q)
        return float(R.boxseg(-p.hs[None], p.hs[None], (a - p.c) @ p.R, (b - p.c) @ p.R)[0]) - r
    a, b, r = R.axis(p)
    c, d, s = R.axis(q)
    t = np.linspace(0, 1, 400)[:, None]
    return float(R.axdist(a + t * (b - a), c, d).min()) - r - s


def scene(n):
    g = np.random.default_rng([77, n])
    off = g.random(3)
    cav = Ellipsoid(off, 6.0)
    P = [Ellipsoid(off + 2 * (g.random(3) - .5), g.uniform(.8, 1.6))]
    if n >= 1000:                                                  # a twin beside a thin piece, at a narrow gap: the one left out sits in the other's fine cells
        t, r = unit(g), 10**g.uniform(-1.3, -.6)
        while len(P) < 3:
            c = off + unit(g) * 4 * g.random()
            q = Capsule(c - .8 * t, c + .8 * t, r)
            u = np.cross(t, unit(g))
            u /= np.linalg.norm(u)
            d = u * (2 * r + 10**g.uniform(-2.5, -.7) * 1.0)
            e = Capsule(q.p0 + d, q.p1 + d, r) if n % 2 else Ellipsoid(c + d, r)
            if min(gap(P[0], q), gap(P[0], e)) > .003 and max(np.linalg.norm(z.farthest(off)[1] - off) for z in (q, e)) < 5.9:
                P += [q, e]
        return P, cav, g
    m = int(g.integers(3, 9))
    while len(P) < m + 1:
        k = g.integers(3)
        c = off + unit(g) * 5.5 * g.random()**(1 / 3)
        if g.random() < .35:                                       # close to a piece already there
            q = P[g.integers(len(P))]
            c = q.c + unit(g) * (extent(q) * g.uniform(.2, 1.3))
        if k == 0:
            r, s = 10**g.uniform(-1.7, -.6), 10**g.uniform(-.3, .3)
            t = unit(g)
            p = Capsule(c - s * t, c + s * t, r)
        elif k == 1:
            p = Ellipsoid(c, 10**g.uniform(-2.5, -.6))
        else:
            hs = [10**g.uniform(-.5, .1), 10**g.uniform(-.5, .1), 10**g.uniform(-1.5, -.8)]
            Q = rotation(g) if g.random() < .7 else np.eye(3)[:, g.permutation(3)]      # a third along the lattice
            c = np.round(c * 4) / 4 if g.random() < .3 else c
            p = Box(c, hs, Q)
        if np.linalg.norm(p.farthest(off)[1] - off) > 5.99 or min(gap(p, q) for q in P) < .003:
            continue
        P.append(p)
    return P, cav, g


def extent(p):
    return p.r[0] if isinstance(p, Ellipsoid) else p.len / 2 if isinstance(p, Capsule) else p.hs.max()


def cloud(p, d):
    """points on a surface about d apart"""
    if isinstance(p, Box):
        o = []
        for a in range(3):
            i, j = (a + 1) % 3, (a + 2) % 3
            u, v = (np.linspace(-p.hs[k], p.hs[k], max(3, int(np.ceil(2 * p.hs[k] / d)) + 1)) for k in (i, j))
            u, v = (z.ravel() for z in np.meshgrid(u, v))
            for s in (-1, 1):
                y = np.empty((len(u), 3))
                y[:, i], y[:, j], y[:, a] = u, v, s * p.hs[a]
                o.append(p.c + y @ p.R.T)
        return np.concatenate(o)
    a, b, r = R.axis(p)
    L = np.linalg.norm(b - a)
    t = (b - a) / L if L else np.array([0, 0, 1.])
    e = np.linalg.svd(t[None])[2][1:]
    n = max(8, int(np.ceil(2 * np.pi * r / d)))
    th = np.arange(n) * 2 * np.pi / n
    ring = np.cos(th)[:, None] * e[0] + np.sin(th)[:, None] * e[1]
    o = [a + z * t + r * ring for z in np.linspace(0, L, int(np.ceil(L / d)) + 1)]
    for ph in np.linspace(0, np.pi / 2, max(3, int(np.ceil(np.pi * r / 2 / d))))[1:]:
        o += [a - r * np.sin(ph) * t + r * np.cos(ph) * ring, b + r * np.sin(ph) * t + r * np.cos(ph) * ring]
    return np.concatenate(o)


class Sampled(R.Rule):
    """the same rule with every surface read at sample points half an asked cell apart (how the older placement reads it)"""

    def size(s, lo, hi):
        if not hasattr(s, 'Y'):
            s.Y = {i: cloud(s.parts[i], a / 2) for i, _, a, _ in s.feat}
        from scipy.spatial import cKDTree
        if not hasattr(s, 'T'):
            s.T = {i: cKDTree(y) for i, y in s.Y.items()}
        out = np.full((len(lo), len(s.parts)), np.inf)
        c, hd = 0.5 * (lo + hi), 0.8660254 * (hi - lo)[:, 0].max()
        for i, _, a, _ in s.feat:
            d = s.T[i].query(c)[0]
            near = np.nonzero(d < 6 * hd)[0]                          # cell to nearest sample, exact among the near samples
            v = np.maximum(d - hd, 0)
            for m in near:
                q = s.Y[i][s.T[i].query_ball_point(c[m], d[m] + 2 * hd)]
                v[m] = np.sqrt((np.maximum(np.maximum(lo[m] - q, q - hi[m]), 0)**2).sum(1)).min()
            out[:, i] = np.minimum(out[:, i], a + s.beta * v)
        return out


class Truth:
    """is a leaf asked to split? Pointwise sizes from the pieces' own distances (parts.py), least value by random points, then a shrinking search."""

    def __init__(s, rule, seed):
        s.r, s.g = rule, np.random.default_rng([5, seed])
        s.a = [min(a for i, _, a, _ in rule.feat if i == n) for n in range(len(rule.parts))]

    def ask(s, lo, H, n=48, rounds=26):
        """(leaves, pieces) bool"""
        r, out = s.r, np.zeros((len(lo), len(s.r.parts)), bool)
        fs = [(i, None, lambda X, p=p, a=a: a + r.beta * np.abs(p.dist(X)[0]), H) for i, (p, a) in enumerate(zip(r.parts, s.a))]
        if r.films:
            for i, j, Rc, L in r.pairs:
                p, q = r.parts[i], r.cav if j < 0 else r.parts[j]
                sg = -1 if j < 0 else 1
                fs.append((i, j, lambda X, p=p, q=q, sg=sg: np.maximum(p.dist(X)[0], 0) + np.maximum(sg * q.dist(X)[0], 0), r.least_gap(H, Rc, L)))
        for i, j, f, lim in fs:
            c = lo + .5 * H
            m = np.nonzero((f(c) - 2 * .87 * H < lim) & ~(out[:, i] if j is None or j < 0 else out[:, i] & out[:, j]))[0]
            if len(m) == 0:
                continue
            x, w = c[m], np.full(len(m), H)
            v = f(x)
            for k in range(rounds):
                X = np.clip(x[:, None] + (s.g.random((len(m), n, 3)) - .5) * (2 if k < 3 else 1) * w[:, None, None], lo[m][:, None], lo[m][:, None] + H)
                V = f(X.reshape(-1, 3)).reshape(len(m), n)
                b = V.argmin(1)
                u = V[np.arange(len(m)), b]
                q = u < v
                x[q], v[q] = X[np.arange(len(m)), b][q], u[q]
                w = np.where(q, w, w * .6)
            y = v < lim * (1 - 1e-6)
            out[m[y], i] = True
            if j is not None and j >= 0:
                out[m[y], j] = True
        return out


def one(n):
    t0 = time.time()
    P, cav, g = scene(n)
    kind = KIND[n % 5] if n < 1000 else 'twin'
    full = R.Rule(P, cav, **NUM)
    rec = dict(n=n, kind=kind, pieces=[type(p).__name__ for p in P], size=[float(R.axis(p)[2]) if not isinstance(p, Box) else float(p.hs.min()) for p in P],
               least_gap=min([gap(P[i], P[j]) for i in range(len(P)) for j in range(i)]), hit=[])
    lim = None
    use = full
    if kind == 'left':
        out = sorted(g.choice(np.arange(1, len(P)), int(g.integers(1, len(P))), replace=False).tolist())
        rec['hit'] = out
        use = R.Rule([p for i, p in enumerate(P) if i not in out], cav, **NUM)
    elif kind == 'twin':
        rec['hit'] = [2]
        use = R.Rule(P[:2], cav, **NUM)
    elif kind == 'cut':
        lim = int(g.integers(2, 5))
    elif kind == 'coarse':
        out = sorted(g.choice(np.arange(len(P)), int(g.integers(1, len(P))), replace=False).tolist())
        rec['hit'] = out
        use = R.Rule(P, cav, own={i: dict(rho=NUM['rho'] / 2) for i in out}, **NUM)
    elif kind == 'sampled':
        use = Sampled(P, cav, **NUM)
    S = R.place(use, cav, ORG, H0, N0, limit=lim)
    t1 = time.time()
    M = R.mark(full, S, N0, ORG, H0)
    t2 = time.time()
    T, tru = Truth(full, n), np.zeros(len(P), int)
    agree = dict(both=0, only_mark=0, only_truth=0, neither=0)
    worst = []
    shared = np.zeros(len(P), int)
    sm = Sampled(P, cav, **NUM)
    big = np.zeros(len(P))
    nl = 0
    for k, C in enumerate(R.leaves(S, N0)):
        C = C[R.wet(C, k, P, cav, ORG, H0)]
        if len(C) == 0:
            continue
        nl += len(C)
        H = H0 / 2**k
        lo = ORG + H * C
        a, b = full.asks(lo, H), T.ask(lo, H)
        tru += b.sum(0)
        agree['both'] += int((a & b).sum())
        agree['only_mark'] += int((a & ~b).sum())
        agree['only_truth'] += int((b & ~a).sum())
        for q in np.argwhere(b & ~a)[:3]:
            worst.append(dict(level=k, piece=int(q[1]), box=lo[q[0]].tolist()))
        shared += sm.asks(lo, H).sum(0)
    rec.update(limit=lim, levels=len(S), leaves=nl, mark=M, truth=tru.tolist(), agree=agree, only_truth=worst, sampled_check=shared.tolist(), t_place=t1 - t0, t_mark=t2 - t1, t_all=time.time() - t0)
    return rec


if __name__ == '__main__':
    o = []
    for n in range(int(sys.argv[2]), int(sys.argv[3])):
        r = one(n)
        o.append(r)
        json.dump(o, open(sys.argv[1], 'w'))
        print(n, r['kind'], 'leaves', r['leaves'], 'hit', r['hit'], 'mark', r['mark']['leaves'], r['mark']['missing'], 'truth', r['truth'], 'sampled check', r['sampled_check'], r['agree'], '%.0f s' % r['t_all'], flush=True)
