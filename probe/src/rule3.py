"""Where the cells go, by geometry alone (no sample points). A piece is a set of features: a surface or an edge line, each with a size a.
A cell of edge H is asked to split when H > a / rho + beta * (exact distance cell - feature) for one feature, or when it holds a point whose
distances to two pieces add to less than G*(H) = max of the two readings below (a narrow place): H > max(G / gamma, sqrt(2 R G) / kappa)."""
import itertools
import numpy as np
from parts import Ellipsoid, Capsule, Box

OCT = np.array(list(itertools.product((0, 1), repeat=3)))
NB = np.array([v for v in itertools.product((-1, 0, 1), repeat=3) if v != (0, 0, 0)])


def boxpt(lo, hi, x):
    return np.sqrt((np.maximum(np.maximum(lo - x, x - hi), 0)**2).sum(-1))


def boxseg(lo, hi, a, b, it=40):
    """least distance, boxes to the segments a b (arrays or one segment): convex along the segment"""
    n = len(lo)
    u, v = np.zeros(n), np.ones(n)
    if np.any(a != b):
        for _ in range(it):
            m, w = u + (v - u) * 0.382, u + (v - u) * 0.618
            fm, fw = (boxpt(lo, hi, a + q[:, None] * (b - a)) for q in (m, w))
            u, v = np.where(fm > fw, m, u), np.where(fm > fw, v, w)
    return np.minimum(np.minimum(boxpt(lo, hi, a + (0.5 * (u + v))[:, None] * (b - a)), boxpt(lo, hi, a)), boxpt(lo, hi, b))


def axdist(x, a, b):
    d = b - a
    t = np.clip((x - a) @ d / max(d @ d, 1e-300), 0, 1)
    return np.linalg.norm(x - a - t[:, None] * d, axis=1)


def axis(p):
    return (p.c, p.c, p.r[0]) if isinstance(p, Ellipsoid) else (p.p0, p.p1, p.rad)


def corners(lo, hi):
    return [np.where(s.astype(bool), hi, lo) for s in OCT]


def round_dist(lo, hi, p):
    """cell to the surface of a ball or capsule"""
    a, b, r = axis(p)
    far = np.max([axdist(x, a, b) for x in corners(lo, hi)], 0)
    return np.maximum(np.maximum(boxseg(lo, hi, a, b) - r, r - far), 0)


def plate_dist(lo, hi, p):
    """cell to the solid plate: over the plate's edges against the cell and the cell's edges against the plate (all pairs of faces of two boxes)"""
    d = np.min([boxseg(lo, hi, p.vert[i], p.vert[j]) for i, j in p.edge], 0)
    C = [(x - p.c) @ p.R for x in corners(lo, hi)]
    n = len(lo)
    l, h = np.tile(-p.hs, (n, 1)), np.tile(p.hs, (n, 1))
    for i in range(8):
        for j in range(i):
            if abs(OCT[i] - OCT[j]).sum() == 1:
                d = np.minimum(d, boxseg(l, h, C[i], C[j]))
    return d


def edge_dist(lo, hi, p):
    return np.min([boxseg(lo, hi, p.vert[i], p.vert[j]) for i, j in p.edge], 0)


def extent(p):
    return p.r[0] if isinstance(p, Ellipsoid) else p.len / 2 + p.rad if isinstance(p, Capsule) else np.sort(p.hs)[1]


class Rule:
    """parts: ball, capsule, box. num: rho, gamma, kappa, beta; edge: size of a sharp edge as a share of the half thickness (0: no end);
    face: size of a flat face over its half thickness (inf: a face asks nothing); own: {piece: dict(rho=..)}, other numbers for one piece"""

    def __init__(s, parts, cav, rho, gamma, kappa, beta, edge=1.0, face=1.0, films=True, own=None):
        s.parts, s.cav, s.gamma, s.kappa, s.beta, s.films, s.own = parts, cav, gamma, kappa, beta, films, own or {}
        s.feat = []
        for i, p in enumerate(parts):
            r = s.own.get(i, {}).get('rho', rho)
            if isinstance(p, Box):
                t = p.hs.min()
                s.feat.append((i, 'face', face * t / r, plate_dist))
                if edge != face:
                    s.feat.append((i, 'edge', edge * t / r, edge_dist))
            else:
                s.feat.append((i, 'round', axis(p)[2] / r, round_dist))
        s.pairs = []
        for i, p in enumerate(parts):
            for j in list(range(i)) + [-1]:
                q = cav if j < 0 else parts[j]
                k = lambda z: 0.0 if isinstance(z, Box) else 1 / axis(z)[2]
                c = k(p) + (-1 / cav.r[0] if j < 0 else k(q))
                if j < 0 and isinstance(p, Box) or c <= 0:
                    c = np.inf                                     # a corner against the wall, two flat faces: the gap alone speaks
                s.pairs.append((i, j, 1 / c, min(extent(p), 1e9 if j < 0 else extent(q))))

    def size(s, lo, hi):
        """per piece: least size asked in the cell by its surfaces and edges"""
        out = np.full((len(lo), len(s.parts)), np.inf)
        for i, _, a, f in s.feat:
            if np.isfinite(a):
                m = slice(None)
                out[m, i] = np.minimum(out[m, i], a + s.beta * f(lo[m], hi[m], s.parts[i]))
        return out

    def least_gap(s, H, R, L):
        return s.gamma * H if s.kappa * H >= L or R == 0 else min(s.gamma * H, (s.kappa * H)**2 / (2 * R))

    def narrow(s, lo, H, i, j, R, L, depth=6):
        """does the cell hold a point with d_i + d_j < G*(H)? Yes for certain: a point found (the middle of a sub-cell, or that point carried
        to one of the two surfaces, kept in the cell). No for certain: a lower bound over the sub-cell, from the slope at its middle and the
        curvature of the two distances. What is open after the last halving counts as yes. -> yes, open"""
        G = s.least_gap(H, R, L)
        p, q = s.parts[i], s.cav if j < 0 else s.parts[j]

        def f(X):
            a, n = p.dist(X)
            b, m = q.dist(X)
            return (a, -b, n, -m) if j < 0 else (a, b, n, m)

        def bend(z, X, d, hd, wall=False):
            """greatest curvature of the distance to z within hd of X"""
            if isinstance(z, Box):
                y = np.abs((X - z.c) @ z.R)
                k = (y - z.hs).argmax(1)
                y[np.arange(len(y)), k] = 0
                return np.where((y + hd < z.hs).all(1) & (d > hd), 0.0, np.inf)
            far = axis(z)[2] - d if wall else axis(z)[2] + d       # distance to the centre or axis
            return np.where(far > hd, 1 / np.maximum(far - hd, 1e-300), np.inf)
        yes, late = np.zeros(len(lo), bool), np.zeros(len(lo), bool)
        c, id_, e = lo + 0.5 * H, np.arange(len(lo)), H
        val = lambda a, b: np.maximum(a, 0) + np.maximum(b, 0)
        for k in range(depth + 1):
            a, b, n, m = f(c)
            v = val(a, b)
            l, h = lo[id_], lo[id_] + H
            for d, g in ((a, n), (b, m)):
                t = f(np.clip(c - d[:, None] * g, l, h))
                v = np.minimum(v, val(t[0], t[1]))
            yes[id_[v < G]] = True
            hd = 0.8660254037844387 * e
            with np.errstate(over='ignore', invalid='ignore'):
                low = a + b - np.minimum(2 * hd, hd * np.linalg.norm(n + m, axis=1) + 0.5 * hd * hd * (bend(p, c, a, hd) + bend(q, c, b, hd, j < 0)))
            low = np.maximum(low, np.maximum(a, b) - hd)
            z = ~yes[id_] & (low < G)
            c, id_ = c[z], id_[z]
            if len(c) == 0:
                break
            if k == depth or len(c) > 250000:
                late[id_] = True
                break
            e = 0.5 * e
            c = (c[:, None] + (OCT[None] - 0.5) * e).reshape(-1, 3)
            id_ = np.repeat(id_, 8)
        return yes | late, late

    def asks(s, lo, H):
        """per piece: is the cell asked to split"""
        hi = lo + H
        A = H > s.size(lo, hi) * (1 + 1e-12)
        if s.films:
            for i, j, R, L in s.pairs:
                m = np.nonzero(~(A[:, i] & (j < 0 or A[:, j])))[0]
                if len(m):
                    y = s.narrow(lo[m], H, i, j, R, L)[0]
                    A[m[y], i] = True
                    if j >= 0:
                        A[m[y], j] = True
        return A

    def missing(s, lo, H, most=14):
        """per piece: how many halvings the cell still lacks (0: none)"""
        n = np.zeros((len(lo), len(s.parts)), int)
        # by surfaces: closed form over the sub-cells is the same least size, so the count follows from it
        z = s.size(lo, lo + H)
        n = np.maximum(np.ceil(np.log2(H / z) - 1e-9), 0).astype(int)
        n = np.minimum(n, most)
        if s.films:
            for i, j, R, L in s.pairs:
                m, h = np.arange(len(lo)), H
                k = 0
                while len(m) and k < most:
                    # a place inside the cell that a sub-cell of edge h would still have to resolve
                    y = s.narrow_any(lo[m], H, h, i, j, R, L, 6 + k)
                    m = m[y]
                    k += 1
                    h = h / 2
                    n[m, i] = np.maximum(n[m, i], k)
                    if j >= 0:
                        n[m, j] = np.maximum(n[m, j], k)
        return n

    def narrow_any(s, lo, H, h, i, j, R, L, depth):
        g = s.least_gap
        s.least_gap = lambda _, R_, L_: g(h, R_, L_)
        try:
            y, late = s.narrow(lo, H, i, j, R, L, depth)
            return y & ~late                                       # only what is found for certain: a count from below
        finally:
            del s.least_gap


def balance(S, n0):
    """every neighbour (also by corner) of a split cell exists at its level"""
    for k in range(len(S) - 1, 0, -1):
        n = (S[k][:, None] + NB[None]).reshape(-1, 3)
        n = n[((n >= 0) & (n < n0 * 2**k)).all(1)]
        S[k - 1] = np.unique(np.concatenate([S[k - 1], n >> 1]), axis=0)
    return S


def grid(n0):
    return np.stack(np.meshgrid(*[np.arange(n0)] * 3, indexing='ij'), -1).reshape(-1, 3)


def place(rule, cav, org, h, n0, K=14, limit=None):
    """split sets by level, from the top down, then balanced"""
    C, S = grid(n0), []
    for k in range(K if limit is None else limit):
        H = h / 2**k
        lo = org + H * C
        C, lo = (z[boxpt(lo, lo + H, cav.c) < cav.r[0]] for z in (C, lo))
        s = C[rule.asks(lo, H).any(1)] if len(C) else C
        if len(s) == 0:
            break
        S.append(s)
        C = (2 * s[:, None] + OCT[None]).reshape(-1, 3)
    return balance(S, n0)


def key(A, k, n0):
    n = n0 * 2**k
    return (A[:, 0] * n + A[:, 1]) * n + A[:, 2]


def leaves(S, n0):
    out, C = [], grid(n0)
    for k in range(len(S) + 1):
        if k == len(S):
            out.append(C)
            break
        out.append(C[~np.isin(key(C, k, n0), key(S[k], k, n0))])
        C = (2 * S[k][:, None] + OCT[None]).reshape(-1, 3)
    return out


def wet(C, k, parts, cav, org, h):
    """cells that hold fluid: not wholly outside the cavity, not wholly inside one (convex) piece, by their corners"""
    H = h / 2**k
    lo = org + H * C
    ok = boxpt(lo, lo + H, cav.c) < cav.r[0]
    X = corners(lo, lo + H)
    for p in parts:
        ok &= np.max([p.dist(x)[0] for x in X], 0) > 0
    return ok


def mark(rule, S, n0, org, h, top=None):
    """the rule run again on the finished tree, with every piece: per piece the number of leaves asked to split, the most halvings missing,
    and the middle of the worst leaf. Leaves that can be all solid are left out."""
    n = len(rule.parts)
    cnt, mis, at = np.zeros(n, int), np.zeros(n, int), [None] * n
    for k, C in enumerate(leaves(S, n0)):
        C = C[wet(C, k, rule.parts, rule.cav, org, h)]
        H = h / 2**k
        lo = org + H * C
        A = rule.asks(lo, H)
        q = np.nonzero(A.any(1))[0]
        cnt += A.sum(0)
        if len(q):
            M = np.where(A[q], rule.missing(lo[q], H), 0)
            for i in range(n):
                j = int(M[:, i].argmax())
                if M[j, i] > mis[i]:
                    mis[i], at[i] = M[j, i], (lo[q[j]] + 0.5 * H).tolist()
    return dict(leaves=cnt.tolist(), missing=mis.tolist(), at=at)


def tosets(S):
    return [np.asarray(sorted(s), dtype=np.int64).reshape(-1, 3) for s in S]


def refine(S, L, n0):
    """split the leaves L [(level, (i, j, k))] of the tree S, then balance"""
    S = [np.asarray(s) for s in S]
    for k in sorted({k for k, _ in L}):
        a = np.array([I for q, I in L if q == k], dtype=np.int64).reshape(-1, 3)
        while len(S) <= k:
            S.append(np.zeros((0, 3), np.int64))
        S[k] = np.unique(np.concatenate([S[k], a]), axis=0)
    return balance(S, n0)
