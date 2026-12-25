"""placement rules on a quadtree: variants of the surface rule, the one-level balance, the check of a tree against the rule.
A tree is a list of integer arrays, one a level: the cells of level k (edge h / 2^k) are the children of the split cells of level k - 1."""
import numpy as np, place as Pl


def balance(C):
    """neighbours, also by corner, at most one level apart: a coarser cell is split until the parent of every cell has its eight neighbours"""
    S = [set(map(tuple, np.asarray(c).reshape(-1, 2).tolist())) for c in C]
    for k in range(len(S) - 1, 1, -1):
        par = {(i >> 1, j >> 1) for i, j in S[k]}
        need = {(i + a, j + b) for i, j in par for a in (-1, 0, 1) for b in (-1, 0, 1)}
        for i, j in need:
            if (i, j) in S[k - 1] or (i >> (k - 1), j >> (k - 1)) not in S[0]:
                continue
            p, q = i >> 1, j >> 1
            S[k - 1].update(((2 * p + a, 2 * q + b) for a in (0, 1) for b in (0, 1)))
    return [np.array(sorted(s), dtype=np.int64).reshape(-1, 2) for s in S]


def wanted(P, own, h, rho=6.4, gamma=2.0, kappa=8.0, beta=0.125, K_max=14, acap=0.0, zones=()):
    """the surface rule; acap: the inner radius is never taken smaller than this (ends the levels at a sharp corner);
    zones: (x, y, radius, rho) gives the surface points inside a disc their own rho"""
    w = Pl.Wanted(P, own, h, int(K_max), rho=rho, gamma=gamma, kappa=kappa, beta=beta)
    r = np.full(len(w.a), float(rho))
    for x, y, R, q in zones:
        r[np.hypot(w.X[:, 0] - x, w.X[:, 1] - y) < R] = q
    w.s = np.minimum(np.maximum(w.a, acap) / r, np.maximum(w.g / gamma, w.D / kappa))
    k = np.flatnonzero(w.s < h)
    k = k[np.argsort(w.s[k])]
    w.Y, w.S = w.X[k], w.s[k]
    w.own = np.asarray(own)[w.J]
    return w


def leaves(C):
    """(level, i, j) of the leaves"""
    o = []
    for k, c in enumerate(C):
        if k + 1 < len(C) and len(C[k + 1]):
            ch = set(map(tuple, (np.asarray(C[k + 1]) >> 1).tolist()))
            m = np.array([tuple(q) not in ch for q in c.tolist()], bool)
        else:
            m = np.ones(len(c), bool)
        o.append(np.c_[np.full(m.sum(), k), c[m]])
    return np.concatenate(o)


def split(C, L):
    """split the leaves L (level, i, j)"""
    C = [np.asarray(c) for c in C] + [np.zeros((0, 2), np.int64)]
    for k in np.unique(L[:, 0]):
        c = L[L[:, 0] == k, 1:]
        C[k + 1] = np.concatenate([C[k + 1]] + [2 * c + np.array(q) for q in ((0, 0), (0, 1), (1, 0), (1, 1))])
    return [c for c in C if len(c)]


def mark(tr, w, h):
    """the tree against the rule, from the surface's side: at every surface point the level given and the level its own piece asks.
    -> levels missing at each point (0: seen), the leaf index of each point"""
    q = tr.locate(w.X)
    ask = np.ceil(np.log2(h / np.minimum(w.s, h)) - 1e-6)
    return np.maximum(ask - tr.lev[q], 0).astype(int), q


def owners_in_leaf(q, own):
    """how many leaves hold surface points of two or more pieces, and the most pieces in one leaf (the count the older pages proposed)"""
    d = {}
    for a, b in zip(q.tolist(), own.tolist()):
        d.setdefault(a, set()).add(b)
    m = [len(v) for v in d.values()]
    return int(sum(k >= 2 for k in m)), max(m, default=0), {a for a, v in d.items() if len(v) >= 2}


def mark_leaves(C, w, h):
    """the rule run again as a check: the leaves the rule would still split, given every piece.  -> their number, the levels missing at the worst"""
    L = leaves(C); n = 0; worst = 0.0
    for k in np.unique(L[:, 0]):
        H = h / 2.0 ** k
        c = L[L[:, 0] == k, 1:]
        q = w.lam(c * H, H) if len(w.S) else np.full(len(c), np.inf)
        m = q < H * (1 - 1e-09)
        n += int(m.sum())
        if m.any():
            worst = max(worst, float(np.log2(H / max(q.min(), 1e-300))))
    return n, worst
