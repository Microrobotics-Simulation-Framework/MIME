"""plan.py: where the tile planes may lie. A region's surface carries functions of the coarser cells only, but its finer cells cut each coarse square of it into four parts.
Where such a surface lies on a tile face and reaches from tile edge to tile edge in one direction, the values on the two edges are corner values: 2n - 1 functions a line are left on the face for 2n parts, so the flows through
the parts cannot be set one by one. hits() names every such place in whole numbers, from the regions and the planes alone."""
import itertools, numpy as np


def boxes(rig):
    """finer regions as (level, low corner, high corner) in lengths"""
    o = []
    for k in range(1, rig.L + 1):
        h = rig.h / 2.**k
        lo = rig.org + h * np.asarray(rig.o[k]); o.append((k, lo, lo + h * rig.n[k]))
    return o


def three(planes): return [tuple(float(v) for v in planes)] * 3 if np.ndim(planes[0]) == 0 else [tuple(float(v) for v in p) for p in planes]


def hits(rig, planes):
    P = three(planes); H = []
    for k, lo, hi in boxes(rig):
        for d in range(3):
            for v in (lo[d], hi[d]):
                if v not in P[d]: continue
                for e in range(3):
                    if e != d: H += [(k, d, float(v), e, a, b) for a, b in zip(P[e][:-1], P[e][1:]) if lo[e] <= a and hi[e] >= b]
    B = boxes(rig)
    for (k, lo, hi), (q, l2, h2) in zip(B[:-1], B[1:]):                  # two surfaces in one plane: sixteen parts a coarse square, never fewer than its functions
        for d in range(3): H += [(q, d, float(v), -1, 0., 0.) for u, v in ((lo[d], l2[d]), (hi[d], h2[d])) if u == v and v in P[d]]
    return H


def choose(s, rig, cen):
    """the planes with the least counted work among those without a hit. Counted from the leaves alone: for every tile the numbers of inner, face and corner values, then the cubes the set-up does with them. No tile is built for it"""
    lo, hi = np.array([[cen[q, d].min() for q in s.gs] for d in range(3)]), np.array([[cen[q, d].max() for q in s.gs] for d in range(3)]); w = np.array([3 * g.n for g in s.dc.sp.g], float); a, b = np.floor(cen.min(0)), np.ceil(cen.max(0))
    cand = []
    for d in range(3):
        c = []; v = np.arange(a[d] + 2, b[d] - 1)                        # every tile at least two of the coarsest cells wide, so a leaf lies on one of two opposite faces only
        for m in (1, 2, 3, 4):
            for p in itertools.combinations(v, m):
                if all(y - x >= 2 for x, y in zip(p[:-1], p[1:])) and max(np.diff([a[d], *p, b[d]])) <= 6: c.append(tuple(map(float, p)))
        cand.append(c)
    s.asked = 0
    def tiles(d, p): return np.searchsorted(p, lo[d]), np.searchsorted(p, hi[d])
    lv = [np.asarray(cen[:, d]) for d in range(3)]
    def work(P):
        s.asked += 1
        if hits(rig, P): return np.inf
        nt = [len(p) + 1 for p in P]; I = [tiles(d, P[d]) for d in range(3)]; wide = [(j - i) for i, j in I]; k = sum(wide); N = nt[0] * nt[1] * nt[2]; at = lambda e: np.ravel_multi_index([np.minimum(I[d][0] + (e[d] if np.ndim(e[d]) else e[d]) * (wide[d] > 0), nt[d] - 1) for d in range(3)], nt)
        inn = np.bincount(at((0, 0, 0))[k == 0], w[k == 0], N); fa = np.zeros(N); co = np.zeros(N); f = k == 1; c = k > 1
        lowt, uppt = at((0, 0, 0)), at((1, 1, 1)); fa += np.bincount(lowt[f], w[f], N) + np.bincount(uppt[f], w[f], N)
        for e in itertools.product((0, 1), repeat=3):
            z = c & np.all([(wide[d] > 0) | (e[d] == 0) for d in range(3)], 0); co += np.bincount(at(e)[z], w[z], N)
        lf = np.bincount(np.ravel_multi_index([np.searchsorted(P[d], lv[d]) for d in range(3)], nt), minlength=N); nb = fa + co + lf; m = w[c].sum() + CHOSEN * fa.sum()
        return 2.2 * (fa**3).sum() + (inn * nb**2).sum() * .6 + 80 * .5 * ((co + 3 * CHOSEN * fa)**2 * lf).sum() + min(1, 7.3 / max(nt)**2) * m**3 / 3
    best = (np.inf, None)
    for m in (2, 3):
        P = []
        for d in range(3):                                               # start: the evenest set of m planes
            c = [p for p in cand[d] if len(p) == m]; P.append(min(c, key=lambda p: (np.diff([a[d], *p, b[d]])**2).sum()))
        old = np.inf
        while True:
            for d in range(3): v = [work(P[:d] + [p] + P[d + 1:]) for p in cand[d]]; P[d] = cand[d][int(np.argmin(v))] if np.isfinite(min(v)) else P[d]
            if not min(v) < old: break
            old = min(v)
        if old < best[0]: best = (old, list(P))
    s.guess = best[0] / s.n / 3300
    return three(best[1]) if best[1] else three((-2, 2))
CHOSEN = .06                                                             # share of a tile's face values expected to be chosen: moves the guess of the work only, never an answer
