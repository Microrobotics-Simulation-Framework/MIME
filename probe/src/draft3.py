"""Where the levels go, for balls and capsules in a ball cavity. s(y) = min(a / rho, max(g / gamma, D / kappa)); lam(x) = min_y s(y) + beta |x - y|;
a cell is split while it is larger than the least lam inside it. Then neighbours (also by corner) are made to differ by one level at most."""
import itertools
import numpy as np
from parts import Ellipsoid, Capsule

NUM = dict(rho=6.4, gamma=2.0, kappa=8.0, beta=0.125)
NB = np.array([v for v in itertools.product((-1, 0, 1), repeat=3) if v != (0, 0, 0)])


def seg(p):
    return (p.c, p.c, p.r[0]) if isinstance(p, Ellipsoid) else (p.p0, p.p1, p.rad)


def boxpt(lo, hi, x):
    return np.sqrt((np.maximum(np.maximum(lo - x, x - hi), 0)**2).sum(-1))


def box_surface(lo, hi, p, it=44):
    """least distance from each box to the surface of p (0 if it meets it)."""
    a, b, r = seg(p)
    n = len(lo)
    u, v = np.zeros(n), np.ones(n)
    if (a != b).any():
        for _ in range(it):                                       # distance box - point of the axis is convex along the axis
            m, w = u + (v - u) * 0.382, u + (v - u) * 0.618
            fm, fw = (boxpt(lo, hi, a + q[:, None] * (b - a)) for q in (m, w))
            u, v = np.where(fm > fw, m, u), np.where(fm > fw, v, w)
    dn = np.minimum(np.minimum(boxpt(lo, hi, a + (0.5 * (u + v))[:, None] * (b - a)), boxpt(lo, hi, a)), boxpt(lo, hi, b))
    dx = np.zeros(n)
    for s in itertools.product((0, 1), repeat=3):
        x = np.where(np.array(s, bool), hi, lo)
        dx = np.maximum(dx, axdist(x, a, b))
    return np.maximum(np.maximum(dn - r, r - dx), 0)


def axdist(x, a, b):
    d = b - a
    t = np.clip((x - a) @ d / max(d @ d, 1e-300), 0, 1)
    return np.linalg.norm(x - a - t[:, None] * d, axis=1)


def closest(p, q):
    """closest points of two axes (segments)."""
    a, b, _ = seg(p)
    c, d, _ = seg(q)
    u, v = 0.0, 1.0
    f = lambda t: axdist((a + t * (b - a))[None], c, d)[0]
    for _ in range(80):
        m, w = u + (v - u) * 0.382, u + (v - u) * 0.618
        u, v = (m, v) if f(m) > f(w) else (u, w)
    x = a + min((0.0, 1.0, 0.5 * (u + v)), key=f) * (b - a)
    e = d - c
    t = np.clip((x - c) @ e / max(e @ e, 1e-300), 0, 1)
    return x, c + t * e


def onto(p, x, cav=False):
    a, b, r = seg(p)
    d = b - a
    t = np.clip((x - a) @ d / max(d @ d, 1e-300), 0, 1)
    f = a + t[:, None] * d
    n = (x - f) / np.linalg.norm(x - f, axis=1)[:, None]
    return f + r * n, -n if cav else n


def film(parts, cav, owner):
    """samples on every surface near each narrow place: points, s-values without the factors: g and D."""
    S = parts + [cav]
    own = list(owner) + [-1]
    out = []
    for i in range(len(S)):
        for j in range(len(S)):
            if own[i] == own[j]:
                continue
            ci, cj = i == len(parts), j == len(parts)
            if ci or cj:                                          # body against the cavity: at the end of the axis farthest from the centre
                p = S[j if ci else i]
                a, b, r = seg(p)
                x = max((a, b), key=lambda z: np.linalg.norm(z - cav.c))
                gap = cav.r[0] - np.linalg.norm(x - cav.c) - r
                y0 = x + (x - cav.c)                              # off the axis, towards the wall
            else:
                x, z = closest(S[i], S[j])
                gap = np.linalg.norm(x - z) - seg(S[i])[2] - seg(S[j])[2]
                y0 = z
            y, n = onto(S[i], y0[None], ci)
            R = min(seg(S[i])[2], seg(S[j])[2])
            if gap > 2 * R:                                       # the surface's own radius already asks for as much
                continue
            l = np.sqrt(gap * R)
            t1 = np.cross(n[0], np.eye(3)[np.argmin(abs(n[0]))])
            t1 /= np.linalg.norm(t1)
            t2 = np.cross(n[0], t1)
            rad = l * 1.2**np.arange(-14, 18)
            th = np.arange(24) * np.pi / 12
            P = np.concatenate([y0[None] * 0 + y] + [y + q * (np.cos(th)[:, None] * t1 + np.sin(th)[:, None] * t2) for q in rad])
            Y, N = onto(S[i], P, ci)

            def oth(X):
                d = np.full(len(X), np.inf)
                for k in range(len(S)):
                    if own[k] != own[i]:
                        q = S[k].dist(X)[0]
                        d = np.minimum(d, -q if k == len(parts) else q)
                return d
            u, v = np.zeros(len(Y)), np.full(len(Y), 4 * cav.r[0])
            for _ in range(50):
                m = 0.5 * (u + v)
                ok = oth(Y + m[:, None] * N) >= m
                u, v = np.where(ok, m, u), np.where(ok, v, m)
            g = 2 * u
            d2 = np.linalg.norm(Y[:, None] - Y[None], axis=2)
            d2[~(g[None] >= 2 * g[:, None])] = np.inf
            out.append((Y, g, d2.min(1)))
    if not out:
        return np.zeros((0, 3)), np.zeros(0), np.zeros(0)
    return tuple(np.concatenate([o[k] for o in out]) for k in range(3))


def split_sets(parts, owner, cav, org, h, n0, q, K=12, seen=None, films=True, limit=None, bq=None):
    """S[k]: cells of level k that are split, as (m,3) arrays. seen: the parts the rule sees (all by default)."""
    N = dict(rho=NUM['rho'] / q, gamma=NUM['gamma'] / q, kappa=NUM['kappa'] / q, beta=NUM['beta'] * (bq or q))
    seen = list(range(len(parts))) if seen is None else seen
    ps, ow = [parts[i] for i in seen], [owner[i] for i in seen]
    Y, g, D = film(ps, cav, ow) if films else film([], cav, [])
    sy = np.maximum(g / N['gamma'], D / N['kappa'])
    ok = np.isfinite(sy) & (sy < max([seg(p)[2] for p in ps] + [0]) / N['rho'])
    Y, sy = Y[ok], sy[ok]
    C = np.stack(np.meshgrid(*[np.arange(n0)] * 3, indexing='ij'), -1).reshape(-1, 3)
    S, asked = [], []
    for k in range(K):
        hk = h / 2**k
        lo = org + hk * C
        hi = lo + hk
        far = np.linalg.norm(np.maximum(np.maximum(lo - cav.c, cav.c - hi), 0), axis=1) > cav.r[0]     # wholly outside the cavity
        lam = np.full(len(C), np.inf)
        for p in ps:
            lam = np.minimum(lam, seg(p)[2] / N['rho'] + N['beta'] * box_surface(lo, hi, p))
        for i in range(0, len(Y), 400):
            d = np.sqrt((np.maximum(np.maximum(lo[:, None] - Y[None, i:i + 400], Y[None, i:i + 400] - hi[:, None]), 0)**2).sum(-1)) if len(C) < 200000 else np.stack([boxpt(lo, hi, y) for y in Y[i:i + 400]], 1)
            lam = np.minimum(lam, (sy[None, i:i + 400] + N['beta'] * d).min(1))
        s = C[(hk > lam) & ~far]
        if len(s) == 0:
            break
        if limit is not None and k >= limit:
            break
        S.append(s)
        C = (2 * s[:, None] + np.array(list(itertools.product((0, 1), repeat=3)))[None]).reshape(-1, 3)
    # grading: every neighbour of a split cell must exist at its level
    for k in range(len(S) - 1, 0, -1):
        n = (S[k][:, None] + NB[None]).reshape(-1, 3)
        n = n[((n >= 0) & (n < n0 * 2**k)).all(1)]
        S[k - 1] = np.unique(np.concatenate([S[k - 1], n >> 1]), axis=0)
    return S, dict(samples=len(Y), film_least=float(sy.min()) if len(sy) else None)


def leaves(S, n0):
    """leaf cells by level from the split sets."""
    out = []
    oct_ = np.array(list(itertools.product((0, 1), repeat=3)))
    C = np.stack(np.meshgrid(*[np.arange(n0)] * 3, indexing='ij'), -1).reshape(-1, 3)
    for k in range(len(S) + 1):
        if k == len(S):
            out.append(C)
            break
        key = lambda A: A[:, 0] * (n0 * 2**k)**2 + A[:, 1] * (n0 * 2**k) + A[:, 2]
        out.append(C[~np.isin(key(C), key(S[k]))])
        C = (2 * S[k][:, None] + oct_[None]).reshape(-1, 3)
    return out
