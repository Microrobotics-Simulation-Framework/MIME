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
    return H


def choose(s, rig, cen): return three((-2, 2))
