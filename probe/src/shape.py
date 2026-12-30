"""Plane outlines made of straight lines and circle arcs: exact union of overlapping solids, room minus solids, distances, clipping by a square lattice."""
import numpy as np
TAU = 2 * np.pi


class Seg:
    """a line p -> q, or an arc about c with radius R from angle a0 to a1 (|a1 - a0| <= 2 pi); the solid lies to the LEFT of the direction of travel"""
    def __init__(s, p=None, q=None, c=None, R=None, a0=None, a1=None, own=None, img=(0., 0.)):
        s.arc = c is not None; s.own = own; s.img = img
        if s.arc: s.c = np.array(c, float); s.R = float(R); s.a0 = float(a0); s.a1 = float(a1); s.L = abs(a1 - a0) * R; s.p, s.q = s.at(np.array([0., 1.]))
        else: s.p = np.array(p, float); s.q = np.array(q, float); s.L = float(np.hypot(*(s.q - s.p)))
    def at(s, t):
        t = np.asarray(t, float)
        if s.arc: a = s.a0 + t * (s.a1 - s.a0); return s.c + s.R * np.stack([np.cos(a), np.sin(a)], -1)
        return s.p + t[..., None] * (s.q - s.p)
    def tan(s, t):
        t = np.asarray(t, float)
        if s.arc: a = s.a0 + t * (s.a1 - s.a0); return np.sign(s.a1 - s.a0) * np.stack([-np.sin(a), np.cos(a)], -1)
        return np.broadcast_to((s.q - s.p) / s.L, t.shape + (2,))
    def cut(s, t0, t1):
        if s.arc: return Seg(c=s.c, R=s.R, a0=s.a0 + t0 * (s.a1 - s.a0), a1=s.a0 + t1 * (s.a1 - s.a0), own=s.own, img=s.img)
        return Seg(s.p + t0 * (s.q - s.p), s.p + t1 * (s.q - s.p), own=s.own, img=s.img)
    def moved(s, d):
        i = (s.img[0] + d[0], s.img[1] + d[1])
        if s.arc: return Seg(c=s.c + d, R=s.R, a0=s.a0, a1=s.a1, own=s.own, img=i)
        return Seg(s.p + d, s.q + d, own=s.own, img=i)
    def par(s, x):
        """places of points known to lie on the carrier"""
        if s.arc:
            a = np.arctan2(x[1] - s.c[1], x[0] - s.c[0]); w = s.a1 - s.a0; k = np.arange(-3, 4) * TAU + a; t = (k - s.a0) / w; return t[(t > -1e-12) & (t < 1 + 1e-12)]
        t = (x - s.p) @ (s.q - s.p) / s.L ** 2; return np.array([t]) if -1e-12 < t < 1 + 1e-12 else np.empty(0)
    def dist(s, x):
        """distance of points (n, 2)"""
        if s.arc:
            d = x - s.c; r = np.hypot(d[:, 0], d[:, 1]); m = .5 * (s.a0 + s.a1); w = .5 * abs(s.a1 - s.a0); a = abs((np.arctan2(d[:, 1], d[:, 0]) - m + np.pi) % TAU - np.pi); e = np.minimum(np.hypot(*(x - s.p).T), np.hypot(*(x - s.q).T)); return np.where(a <= w, abs(r - s.R), e)
        e = s.q - s.p; t = np.clip((x - s.p) @ e / s.L ** 2, 0, 1); return np.hypot(*(x - s.p - t[:, None] * e).T)


def poly(V, own=None):
    V = np.array(V, float); a = .5 * np.sum(V[:, 0] * np.roll(V[:, 1], -1) - np.roll(V[:, 0], -1) * V[:, 1]); V = V if a > 0 else V[::-1]; return [Seg(V[i], V[(i + 1) % len(V)], own=own) for i in range(len(V)) if np.hypot(*(V[(i + 1) % len(V)] - V[i])) > 1e-13]


def disc(c, R, own=None): return [Seg(c=c, R=R, a0=k * np.pi / 2, a1=(k + 1) * np.pi / 2, own=own) for k in range(4)]


def flip(S): return [Seg(c=s.c, R=s.R, a0=s.a1, a1=s.a0, own=s.own, img=s.img) if s.arc else Seg(s.q, s.p, own=s.own, img=s.img) for s in S]


def meet(a, b):
    """common points of two pieces; ends of overlapping collinear or co-circular pieces count"""
    P = []
    if a.arc and b.arc:
        d = b.c - a.c; D = np.hypot(*d)
        if D < 1e-13 or D > a.R + b.R + 1e-13 or D < abs(a.R - b.R) - 1e-13: P = [b.p, b.q, a.p, a.q] if D < 1e-13 and abs(a.R - b.R) < 1e-13 else []
        else: x = (D * D + a.R ** 2 - b.R ** 2) / 2 / D; y = np.sqrt(max(a.R ** 2 - x * x, 0)); e = d / D; n = np.array([-e[1], e[0]]); P = [a.c + x * e + y * n, a.c + x * e - y * n]
    elif not a.arc and not b.arc:
        e, f = a.q - a.p, b.q - b.p; D = e[0] * f[1] - e[1] * f[0]
        if abs(D) < 1e-13 * a.L * b.L: P = [b.p, b.q, a.p, a.q] if abs(e[0] * (b.p - a.p)[1] - e[1] * (b.p - a.p)[0]) < 1e-12 * a.L else []
        else: w = b.p - a.p; P = [a.p + e * (w[0] * f[1] - w[1] * f[0]) / D]
    else:
        l, c = (b, a) if a.arc else (a, b); e = (l.q - l.p) / l.L; w = l.p - c.c; B = w @ e; q = B * B - (w @ w - c.R ** 2)
        if q > -1e-15: r = np.sqrt(max(q, 0)); P = [l.p + (-B - r) * e, l.p + (-B + r) * e]
    return P


def within(loop, x):
    """winding count of closed pieces about points: +1 inside a solid"""
    w = np.zeros(len(x))
    for s in loop:
        if s.arc:
            for k in range(0, 8): t0, t1 = k / 8, (k + 1) / 8; w += turn(s.at(t0), s.at(t1), x); w += lens(s, t0, t1, x)
        else: w += turn(s.p, s.q, x)
    return w / TAU
def turn(p, q, x): a, b = p - x, q - x; return np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1))
def lens(s, t0, t1, x):
    """2 pi for points between the chord and the arc"""
    p, q = s.at(t0), s.at(t1); o = np.sign(s.a1 - s.a0); d = x - s.c; r = d[:, 0] ** 2 + d[:, 1] ** 2 < s.R ** 2; e = q - p; z = (e[0] * (x - p)[:, 1] - e[1] * (x - p)[:, 0]) * o < 0; return o * TAU * (r & z)


def union(shapes):
    """outline of the union of closed solids (lists of pieces). A room is given flipped, with its solid outside. Coincident pieces: same way kept once, opposite ways dropped."""
    out = []
    for i, A in enumerate(shapes):
        for a in A:
            t = [0., 1.]
            for j, B in enumerate(shapes):
                if j == i: continue
                for b in B:
                    for x in meet(a, b):
                        if len(b.par(x)): t += list(a.par(x))
            t = np.unique(np.clip(t, 0, 1)); t = t[np.r_[True, np.diff(t) * a.L > 1e-11]]; t[-1] = 1.
            for u, v in zip(t[:-1], t[1:]):
                m = .5 * (u + v); x = a.at(m); n = a.tan(m); ok = True
                for j, B in enumerate(shapes):
                    if j == i or not ok: continue
                    d = [b.dist(x[None])[0] for b in B]; k = int(np.argmin(d))
                    if d[k] < 1e-11: ok = n @ B[k].tan(B[k].par(x)[0] if len(B[k].par(x)) else .5) > 0 and i < j
                    elif within(B, x[None])[0] + getattr(B, 'base', 0) > .5: ok = False
                if ok: out.append(a.cut(u, v))
    return out


class Room(list): base = 1                      # everything outside the outline is solid


def loops(S):
    """order pieces into closed curves"""
    S = list(S); o = []
    while S:
        c = [S.pop(0)]
        while np.hypot(*(c[-1].q - c[0].p)) > 1e-9:
            d = [np.hypot(*(s.p - c[-1].q)) for s in S]; k = int(np.argmin(d)) if d else -1
            if k < 0 or d[k] > 1e-9: raise ValueError('outline not closed')
            c.append(S.pop(k))
        o.append(c)
    return o


def area(S):
    """area and first moments enclosed by closed pieces (boundary integrals, exact)"""
    z, w = np.polynomial.legendre.leggauss(12); z = .5 * (z + 1); w = .5 * w; A = 0; M = np.zeros(2)
    for s in S:
        x = s.at(z); t = s.tan(z) * s.L; A += .5 * (w * (x[:, 0] * t[:, 1] - x[:, 1] * t[:, 0])).sum(); M += [.5 * (w * x[:, 0] ** 2 * t[:, 1]).sum(), -.5 * (w * x[:, 1] ** 2 * t[:, 0]).sum()]
    return A, M


def common(S, box):
    """area and first moments of a closed solid within a rectangle: complement of the union of complements"""
    x0, y0, x1, y1 = box; b = np.array([[*(s.c - s.R), *(s.c + s.R)] if s.arc else [*np.minimum(s.p, s.q), *np.maximum(s.p, s.q)] for s in S]); lo, hi = b[:, :2].min(0), b[:, 2:].max(0)
    if lo[0] >= x1 or lo[1] >= y1 or hi[0] <= x0 or hi[1] <= y0: return 0., np.zeros(2)
    a = Room(flip(S)); r = Room(flip(poly([[x0, y0], [x1, y0], [x1, y1], [x0, y1]]))); A, M = area(union([a, r])); return -A, -M
