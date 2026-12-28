"""Points for the applied form: cells that feel no body are uncut and sorted out; tetrahedra by a rule of 35 points (degree 7)."""
import itertools

import numpy as np

import dist
import quad

X35 = [0.09548528946413043, 0.04232958120996692, 0.31570114977820274, 0.03189692783285746, 0.4495101774016038, 0.008110770829903429, 0.02126547254148367,
       0.14663881381848493, 0.03720713072833467, 0.18883383102600143, 0.04716070036099795]


def rule35():
    """weights and places in barycentric numbers; orbits 1 + 4 + 6 + 12 + 12, made by solving the 11 moment equations to 4e-16."""
    x = X35
    P, W = [np.full(4, .25)], [x[0]]
    for w, v in ((x[1], (x[2],) * 3 + (1 - 3 * x[2],)), (x[3], (x[4],) * 2 + (.5 - x[4],) * 2), (x[5], (x[6],) * 2 + (x[7], 1 - 2 * x[6] - x[7])), (x[8], (x[9],) * 2 + (x[10], 1 - 2 * x[9] - x[10]))):
        for q in sorted(set(itertools.permutations(v))):
            P.append(np.array(q))
            W.append(w)
    return np.array(P), np.array(W)


_old = quad.tetrule


def tetrule(n):
    """n = 35: the rule above; else as before."""
    return rule35() if n == 35 else _old(n)


quad.tetrule = tetrule


def nearest(b, lo, hi, k=6):
    """least smooth distance over a cell, on k^3 places."""
    g = [np.linspace(lo[i], hi[i], k) for i in range(3)]
    X = np.stack(np.meshgrid(*g, indexing="ij"), -1).reshape(-1, 3)
    if b.inside(X).any():
        return 0.0
    return b.smooth(X)[:, 0].min()


def points(m, new, old=None):
    """yields cell, X, w, inside flag, still flag. m: a March (its settings); a still cell feels neither pose."""
    room, h = m.room, m.h
    if room.round:
        for c, X, w, i, f in m.points(new, old):
            yield c, X, w, i, False
        return
    spaces = [new] + ([old] if old is not None else [])
    solids = [s.body for s in spaces]
    own, top = new.cuts(), max(m.shells, default=0.0)
    up = m.tensor == 2 and quad.upright(solids)
    near, tags = [], []
    for c in new.cells():
        lo, hi = new.box(c)
        if np.any(hi - lo < 1e-9 * h):
            continue
        g = [np.linalg.norm(np.maximum(np.maximum(lo - s.c - s.reach(), s.c - s.reach() - hi), 0)) for s in solids]
        if all(a >= new.far or nearest(s, lo, hi) > new.D for a, s in zip(g, solids)):
            yield c, lambda lo=lo, hi=hi: quad.tensorpoints(lo, hi, room, m.shells, m.n, h), None, None, True
        elif not up and min(g) > top and nearest(new.body, lo, hi) > new.D:
            X, w = quad.tensorpoints(lo, hi, room, m.shells, m.n, h)
            yield c, X, w, np.zeros(len(X), bool), False
        else:
            near.append((lo, hi))
            tags.append(c)
    if near and up:
        for c, X, w, inn in quad.columnpoints(tags, near, room, m.shells, new.body, None if old is None else old.body, m.n, h, own):
            yield c, X, w, inn, False
    elif near:
        X, w, g, inn = quad.boxpoints(near, range(len(near)), room, m.shells, new.body, None if old is None else old.body, m.ntet, h,
                                      [q for q in m.shells if q <= m.oldcut * h], own, new.near)
        o = np.argsort(g, kind="stable")
        for q in np.split(o, np.nonzero(np.diff(g[o]))[0] + 1):
            yield tags[g[q[0]]], X[q], w[q], inn[q], False
