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
    """(level, direction of the face, its place, direction of the line, its two ends) for every line of a region's surface that lies on a tile plane and whose two ends are both lost to the face: an end is lost where it is a tile edge,
    or the region's edge on the surface of another region; and every surface of two regions in one tile plane (line -1)"""
    P = three(planes); H = []; B = boxes(rig)
    if not B: return H
    share = [[[any((B[j][s + 1][e] == B[i][s + 1][e]) for j in range(len(B)) if j != i) for s in (0, 1)] for e in range(3)] for i in range(len(B))]
    for i, (k, lo, hi) in enumerate(B):
        for d in range(3):
            for s, v in enumerate((lo[d], hi[d])):
                if v not in P[d]: continue
                if share[i][d][s]: H.append((k, d, float(v), -1, 0., 0.))
                for e in range(3):
                    if e == d: continue
                    c = [lo[e]] + [x for x in P[e] if lo[e] < x < hi[e]] + [hi[e]]
                    for m, (a, b) in enumerate(zip(c[:-1], c[1:])):
                        la = m > 0 or a in P[e] or share[i][e][0]; lb = m < len(c) - 2 or b in P[e] or share[i][e][1]
                        if la and lb: H.append((k, d, float(v), e, float(a), float(b)))
    return H


def choose(s, rig, cen):
    """the planes with the least counted work among those without a hit. Counted from the leaves alone: for every tile the numbers of inner, face and corner values, then the cubes the set-up does with them. No tile is built for it"""
    lo, hi = np.array([[cen[q, d].min() for q in s.gs] for d in range(3)]), np.array([[cen[q, d].max() for q in s.gs] for d in range(3)]); w = np.array([3 * g.n for g in s.dc.sp.g], float); vol = np.array([l.vol / l.h**3 for l in s.dc.leaves]); thin = w * np.array([vol[q].min() < .1 for q in s.gs]); a, b = np.floor(cen.min(0)), np.ceil(cen.max(0))
    cand = []
    for d in range(3):
        c = []; v = np.arange(a[d] + 2, b[d] - 1)                        # every tile at least two of the coarsest cells wide, so a leaf lies on one of two opposite faces only
        for m in (1, 2, 3, 4):
            for p in itertools.combinations(v, m):
                if all(y - x >= 2 for x, y in zip(p[:-1], p[1:])) and max(np.diff([a[d], *p, b[d]])) <= 6: c.append(tuple(map(float, p)))
        cand.append(c)
    s.asked = 0; seen = s.seen = {}
    def tiles(d, p): return np.searchsorted(p, lo[d]), np.searchsorted(p, hi[d])
    lv = [np.asarray(cen[:, d]) for d in range(3)]
    def work(P):
        s.asked += 1
        nh = len(hits(rig, P))
        nt = [len(p) + 1 for p in P]; I = [tiles(d, P[d]) for d in range(3)]; wide = [(j - i) for i, j in I]; k = sum(wide); N = nt[0] * nt[1] * nt[2]; at = lambda e: np.ravel_multi_index([np.minimum(I[d][0] + (e[d] if np.ndim(e[d]) else e[d]) * (wide[d] > 0), nt[d] - 1) for d in range(3)], nt)
        inn = np.bincount(at((0, 0, 0))[k == 0], w[k == 0], N); fa = np.zeros(N); co = np.zeros(N); f = k == 1; c = k > 1
        lowt, uppt = at((0, 0, 0)), at((1, 1, 1)); fa += np.bincount(lowt[f], w[f], N) + np.bincount(uppt[f], w[f], N); ch = .055 * fa + .35 * (np.bincount(lowt[f], thin[f], N) + np.bincount(uppt[f], thin[f], N))
        for e in itertools.product((0, 1), repeat=3):
            z = c & np.all([(wide[d] > 0) | (e[d] == 0) for d in range(3)], 0); co += np.bincount(at(e)[z], w[z], N)
        lf = np.bincount(np.ravel_multi_index([np.searchsorted(P[d], lv[d]) for d in range(3)], nt), minlength=N); nb = fa + co + lf; m = w[c].sum() + ch.sum()
        v = 1.6 * (fa**3).sum() + (6 * fa**2 * ch).sum() + (inn * nb**2).sum() * .6 + 80 * .5 * ((co + 3 * ch)**2 * lf).sum() + min(1, 7.3 / max(nt)**2) * m**3 / 3 + 1e30 * nh; seen[tuple(P)] = v; return v
    best = (np.inf, None)
    for m in (2, 3):
        P = []
        for d in range(3):                                               # start: the evenest set of m planes
            c = [p for p in cand[d] if len(p) == m]; P.append(min(c, key=lambda p: (np.diff([a[d], *p, b[d]])**2).sum()))
        old = np.inf
        while True:
            for d in range(3): v = [work(P[:d] + [p] + P[d + 1:]) for p in cand[d]]; P[d] = cand[d][int(np.argmin(v))]
            if not min(v) < old: break
            old = min(v)
        if old < best[0]: best = (old, list(P))
    s.guess = best[0] / s.n / 3300
    return three(best[1])


def other(s, tried):
    """the cheapest set looked at that has no direction in common with those tried"""
    o = [(v, P) for P, v in s.seen.items() if v < 1e30 and all(a != b for T in tried for a, b in zip(P, map(tuple, T)))]
    return three(min(o)[1]) if o else None
