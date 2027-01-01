"""shape.py: outlines made of straight sides and round arcs (convex), placed over a point. Used by both programs."""
import numpy as np
class Line:
    def __init__(s, p, q): s.p, s.q = np.array(p, float), np.array(q, float); s.len = np.hypot(*(s.q - s.p)); s.e = (s.q - s.p) / s.len
    def at(s, t): return s.p + np.outer(t, s.q - s.p)
    def dist(s, X): t = np.clip((X - s.p) @ s.e, 0, s.len); return np.hypot(*(X - s.p - np.outer(t, s.e)).T)
class Arc:
    """anticlockwise from angle a by w (at most a full turn)"""
    def __init__(s, c, R, a, w): s.c, s.R, s.a, s.w = np.array(c, float), R, a, w; s.len = R * w; s.full = w > 6.28; s.p, s.q = s.at(np.array([0., 1.])); h = a + w / 2; s.n = np.array([np.cos(h), np.sin(h)]); s.off = s.n @ s.p
    def at(s, t): h = s.a + np.asarray(t) * s.w; return s.c + s.R * np.stack([np.cos(h), np.sin(h)], 1)
    def deep(s, X): return X @ s.n - s.off if not s.full else np.ones(X.shape[:-1])          # > 0: on the arc's side of its chord
    def dist(s, X): d = X - s.c; on = np.mod(np.arctan2(d[:, 1], d[:, 0]) - s.a, 2 * np.pi) <= s.w; return np.where(on, abs(np.hypot(*d.T) - s.R), np.minimum(np.hypot(*(X - s.p).T), np.hypot(*(X - s.q).T)))
class Shape:
    """pieces anticlockwise; corners: joints where the direction jumps"""
    def __init__(s, name, ang, low):
        """name: disc | half | flat | bullet | box | lens | pie (a 30 degree slice); ang: degrees; low: place of the lowest point"""
        R = .8; pi = np.pi; A, L = Arc, Line
        P, s.mid, s.star = dict(disc=lambda: ([A([0, 0], R, 0, 2 * pi)], [0, 0], [0, 0]), half=lambda: ([L([-R, 0], [R, 0]), A([0, 0], R, 0, pi)], [0, 0], [0, .35 * R]),
            flat=lambda: ([L([-.8 * R, -.6 * R], [.8 * R, -.6 * R]), A([0, 0], R, -np.arcsin(.6), pi + 2 * np.arcsin(.6))], [0, 0], [0, .1]),
            bullet=lambda: ([L([-.4, -.6], [.4, -.6]), L([.4, -.6], [.4, .4]), A([0, .4], .4, 0, pi), L([-.4, .4], [-.4, -.6])], [0, 0], [0, 0]),
            box=lambda: ([L([-.8, -.6], [.8, -.6]), L([.8, -.6], [.8, .6]), L([.8, .6], [-.8, .6]), L([-.8, .6], [-.8, -.6])], [0, 0], [0, 0]),
            pie=lambda: ([L([0, 0], 1.2 * np.array([np.sin(pi / 12), np.cos(pi / 12)])), A([0, 0], 1.2, 5 * pi / 12, pi / 6), L(1.2 * np.array([-np.sin(pi / 12), np.cos(pi / 12)]), [0, 0])], [0, .6], [0, .9]),
            lens=lambda: ([A([0, .4], R, -5 * pi / 6, 2 * pi / 3), A([0, -.4], R, pi / 6, 2 * pi / 3)], [0, 0], [0, .01]))[name]()
        t = np.radians(ang); Q = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]); turn = lambda p, o: L(Q @ p.p + o, Q @ p.q + o) if isinstance(p, L) else A(Q @ p.c + o, p.R, p.a + t, p.w)
        P = [turn(p, 0.) for p in P]; low0 = min([p.p for p in P] + [p.c - [0, p.R] for p in P if isinstance(p, A) and np.mod(-pi / 2 - p.a, 2 * pi) <= p.w], key=lambda v: round(v[1], 12)); o = np.array(low, float) - low0
        if name == 'box' or ang == 0: o[0] = low[0]
        s.P = [L(p.p + o, p.q + o) if isinstance(p, L) else A(p.c + o, p.R, p.a, p.w) for p in P]; s.mid = Q @ s.mid + o; s.star = Q @ s.star + o; s.name = name; s.cor = []; s.curved = []
        def tang(p, end): return p.e if isinstance(p, L) else np.array([-np.sin(p.a + end * p.w), np.cos(p.a + end * p.w)])
        for i, p in enumerate(s.P):
            q = s.P[(i + 1) % len(s.P)]; a, b = tang(p, 1), tang(q, 0)
            if abs(a[0] * b[1] - a[1] * b[0]) > 1e-9: s.cor.append(q.p); s.curved.append(isinstance(p, A) and isinstance(q, A))
        s.cor = np.array(s.cor).reshape(-1, 2); s.arcs = [p for p in s.P if isinstance(p, A)]; s.lines = [p for p in s.P if isinstance(p, L)]
    def dist(s, X): return np.min([p.dist(X) for p in s.P], 0)
    def inside(s, X):
        """polygon through the joints, plus what lies between chord and arc"""
        J = np.array([p.p for p in s.P]); o = np.zeros(len(X), bool)
        if len(J) > 2: e = np.roll(J, -1, 0) - J; o = np.all([e[i, 0] * (X[:, 1] - J[i, 1]) - e[i, 1] * (X[:, 0] - J[i, 0]) > 0 for i in range(len(J))], 0)
        for a in s.arcs: o |= (np.hypot(*(X - a.c).T) < a.R) & (a.deep(X) > 0)
        return o
    def corner(s, X): return np.min(np.hypot(X[:, None, 0] - s.cor[:, 0], X[:, None, 1] - s.cor[:, 1]), 1) if len(s.cor) else np.full(len(X), 9.)
    def walk(s, size):
        """outline cut to size(X): corners of a polygon on the true skin, joints kept"""
        out = []
        for p in s.P:
            u = np.linspace(0, 1, 4001); u = .5 - .5 * np.cos(np.pi * u); g = 1 / size(p.at(u)); G = np.r_[0, np.cumsum((g[1:] + g[:-1]) / 2 * np.diff(u) * p.len)]; k = max(2 if not getattr(p, 'full', 0) else 8, int(np.ceil(G[-1]))); out.append(p.at(np.interp(np.arange(k) * G[-1] / k, G, u)))
        return np.concatenate(out)
    def area(s):
        J = np.array([p.p for p in s.P]); K = np.roll(J, -1, 0); return .5 * (J[:, 0] * K[:, 1] - J[:, 1] * K[:, 0]).sum() + sum(a.R**2 * (a.w - np.sin(a.w)) / 2 for a in s.arcs)
