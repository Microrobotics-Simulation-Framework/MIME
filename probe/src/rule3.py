"""Where the cells go in space, from the surfaces alone. Every wall point asks for a size s; a cell of edge H is split if H > s + beta * (its distance to the point).
s = the least of:  t / rho                     t: least radius of curvature; between flat faces the solid's thickness
                   max(g / gamma, l / kappa)   g: diameter of the largest ball of fluid touching the wall there (any other wall, the same body's too);
                                               l: length over which the gap doubles: gap = tilt * l + K l^2 / 2
                   e / eps  at an edge         e: distance from the edge to the nearest wall that does not meet in it, through fluid or solid
A body is a list of shapes; shapes of one body that touch are named in `join`. Points are placed until their spacing is under `sp` of what they ask."""
import numpy as np
from scipy.spatial import cKDTree
O8 = np.array([(a, b, c) for a in (0, 1) for b in (0, 1) for c in (0, 1)])
N26 = np.array([(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)])
nr = lambda v: np.sqrt((v * v).sum(-1))


def frame(n):
    a = np.eye(3)[np.argmin(abs(n))]; u = np.cross(n, a); u /= np.linalg.norm(u); return u, np.cross(n, u)


class Ball:
    """sg +1 a solid ball, -1 a cavity"""
    def __init__(s, c, r, sg=1): s.c, s.r, s.sg, s.k, s.t, s.flat = np.array(c, float), float(r), sg, sg / r, float(r), False
    def d(s, X): return s.sg * (nr(X - s.c) - s.r)
    def foot(s, X):
        v = X - s.c; q = np.maximum(nr(v), 1e-300)[:, None]; return s.c + s.r * v / q, s.sg * v / q, np.ones(len(X), bool)
    def patches(s): return [(lambda a, s=s, i=i, j=j: s.pt(a, i, j), 2 * s.r, 2 * s.r) for i in range(3) for j in (-1, 1)]
    def pt(s, a, i, j):
        v = np.empty((len(a), 3)); v[:, i], v[:, (i + 1) % 3], v[:, (i + 2) % 3] = j, *(np.tan(np.pi / 4 * (2 * a - 1)).T); v /= nr(v)[:, None]; return s.c + s.r * v, s.sg * v
    edges = []


class Capsule:
    def __init__(s, p, q, r):
        s.p, s.q, s.r, s.k, s.t, s.flat = np.array(p, float), np.array(q, float), float(r), 1 / r, float(r), False; s.L = np.linalg.norm(s.q - s.p); s.ax = (s.q - s.p) / s.L; s.u, s.v = frame(s.ax)
    def d(s, X): return nr(X - s.p - np.clip((X - s.p) @ s.ax, 0, s.L)[:, None] * s.ax) - s.r
    def foot(s, X):
        m = s.p + np.clip((X - s.p) @ s.ax, 0, s.L)[:, None] * s.ax; v = X - m; v = v / np.maximum(nr(v), 1e-300)[:, None]; return m + s.r * v, v, np.ones(len(X), bool)
    def patches(s): return [(lambda a, j=j: s.pt(a, j), np.pi / 2 * s.r, s.L + 2 * s.r) for j in range(4)]
    def pt(s, a, j):
        f = np.pi / 2 * (a[:, 0] + j); w = np.cos(f)[:, None] * s.u + np.sin(f)[:, None] * s.v; z = a[:, 1] * (s.L + 2 * s.r) - s.r; e = np.where(z < 0, z, np.where(z > s.L, z - s.L, 0)) / s.r; n = np.sqrt(np.maximum(1 - e * e, 0))[:, None] * w + e[:, None] * s.ax
        return s.p + np.clip(z, 0, s.L)[:, None] * s.ax + s.r * n, n
    edges = []


class Box:
    """noedge: edges (axis, side, side) that are seams inside a flat face of the body"""
    def __init__(s, c, hs, R=np.eye(3), t=None, noedge=()):
        s.c, s.hs, s.R, s.k, s.flat = np.array(c, float), np.array(hs, float), np.array(R, float), 0., True; s.t = t or 2 * s.hs.min(); s.no = set(noedge); s.edges = [(k, i, j) for k in range(3) for i in (-1, 1) for j in (-1, 1) if (k, i, j) not in s.no]
    def d(s, X): e = abs((X - s.c) @ s.R) - s.hs; return np.where((e > 0).any(1), nr(np.maximum(e, 0)), e.max(1))
    def foot(s, X):
        y = (X - s.c) @ s.R; e = abs(y) - s.hs; out = e > 0; z = np.clip(y, -s.hs, s.hs); ins = ~out.any(1); j = e.argmax(1); r = np.arange(len(X)); z[r[ins], j[ins]] = np.sign(y[r[ins], j[ins]]) * s.hs[j[ins]]
        n = np.zeros_like(y); n[r, j] = np.sign(y[r, j]); return s.c + z @ s.R.T, n @ s.R.T, out.sum(1) <= 1
    def patches(s): return [(lambda a, k=k, j=j: s.pt(a, k, j), 2 * s.hs[(k + 1) % 3], 2 * s.hs[(k + 2) % 3]) for k in range(3) for j in (-1, 1)]
    def pt(s, a, k, j):
        y = np.empty((len(a), 3)); y[:, k] = j * s.hs[k]
        for m in (0, 1): i = (k + 1 + m) % 3; y[:, i] = (2 * a[:, m] - 1) * s.hs[i]
        return s.c + y @ s.R.T, np.tile(j * s.R[:, k], (len(a), 1))
    def edge(s, e, u):
        k, i, j = e; y = np.empty((len(u), 3)); y[:, k] = (2 * u - 1) * s.hs[k]; y[:, (k + 1) % 3] = i * s.hs[(k + 1) % 3]; y[:, (k + 2) % 3] = j * s.hs[(k + 2) % 3]; return s.c + y @ s.R.T
    def edgelen(s, e): return 2 * s.hs[e[0]]
    def across(s, e): return 2 * min(s.hs[(e[0] + 1) % 3], s.hs[(e[0] + 2) % 3])


class Prism:
    """convex polygon V (corners anticlockwise, in the plane of the columns u, v of R), half length hz along the third column: wedges, blades. Faces that meet at a tip are asked for the solid between them"""
    def __init__(s, c, V, hz, R=np.eye(3)):
        s.c, s.V, s.hz, s.R, s.k, s.flat = np.array(c, float), np.array(V, float), float(hz), np.array(R, float), 0., True; T = np.roll(s.V, -1, 0) - s.V; s.L = np.hypot(*T.T); s.T = T / s.L[:, None]; s.N = np.c_[s.T[:, 1], -s.T[:, 0]]; s.m = len(s.V); s.t = np.inf
        s.edges = [('l', i, 0) for i in range(s.m)] + [('e', i, j) for i in range(s.m) for j in (-1, 1)]       # l: along the axis at corner i; e: side i at the end j
        s.wide = np.array([min([s.plane(s.V[i], j) for j in range(s.m) if j not in (i, i - 1 if i else s.m - 1)] + [s.L[i], s.L[i - 1]]) for i in range(s.m)])       # corner i to the nearest side that does not meet in it; far ends of its own two sides count
    def plane(s, y, i): a = np.clip((y - s.V[i]) @ s.T[i], 0, s.L[i]); return np.linalg.norm(y - s.V[i] - a * s.T[i])
    def sd2(s, y):
        """signed distance to the polygon, nearest point, side of it"""
        D = np.einsum('nmd,md->nm', y[:, None] - s.V, s.N); i = D.argmax(1); ins = D.max(1) <= 0; a = np.clip(np.einsum('nmd,md->nm', y[:, None] - s.V, s.T), 0, s.L); P = s.V + a[..., None] * s.T; r = np.linalg.norm(y[:, None] - P, axis=2); j = np.where(ins, i, r.argmin(1)); q = np.arange(len(y)); f = P[q, j]; f = np.where(ins[:, None], y - D[q, i][:, None] * s.N[i], f); return np.where(ins, D.max(1), r.min(1)), f, j
    def d(s, X): y = (X - s.c) @ s.R; a = s.sd2(y[:, :2])[0]; b = abs(y[:, 2]) - s.hz; return np.where((a > 0) | (b > 0), np.hypot(np.maximum(a, 0), np.maximum(b, 0)), np.maximum(a, b))
    def foot(s, X):
        y = (X - s.c) @ s.R; a, f, j = s.sd2(y[:, :2]); b = abs(y[:, 2]) - s.hz; z = np.c_[f, np.clip(y[:, 2], -s.hz, s.hz)]; cap = (a <= 0) & ((b > 0) | (b > a)); z[cap, :2] = y[cap, :2]; z[cap, 2] = np.sign(y[cap, 2]) * s.hz; n = np.c_[s.N[j], 0 * a]; n[cap] = 0; n[cap, 2] = np.sign(y[cap, 2])
        corner = np.minimum(np.linalg.norm(f - s.V[j], axis=1), np.linalg.norm(f - s.V[(j + 1) % s.m], axis=1)) < 1e-12; return s.c + z @ s.R.T, n @ s.R.T, cap | ((b <= 0) & ~corner)
    def patches(s): return [(lambda a, i=i: s.side(a, i), s.L[i], 2 * s.hz) for i in range(s.m)] + [(lambda a, i=i, j=j: s.cap(a, i, j), .5 * (s.L[i] + s.L[0]), max(s.L[i], np.linalg.norm(s.V[(i + 1) % s.m] - s.V[0]))) for i in range(1, s.m - 1) for j in (-1, 1)]
    def side(s, a, i): y = np.c_[s.V[i] + a[:, :1] * s.L[i] * s.T[i], (2 * a[:, 1] - 1) * s.hz]; return s.c + y @ s.R.T, np.tile(np.r_[s.N[i], 0] @ s.R.T, (len(a), 1))
    def cap(s, a, i, j): u = np.sqrt(a[:, :1]); P = (1 - u) * s.V[0] + u * ((1 - a[:, 1:]) * s.V[i] + a[:, 1:] * s.V[(i + 1) % s.m]); return s.c + np.c_[P, np.full(len(a), j * s.hz)] @ s.R.T, np.tile(j * s.R[:, 2], (len(a), 1))
    def edge(s, e, u):
        k, i, j = e; y = np.c_[np.tile(s.V[i], (len(u), 1)), (2 * u - 1) * s.hz] if k == 'l' else np.c_[s.V[i] + u[:, None] * s.L[i] * s.T[i], np.full(len(u), j * s.hz)]; return s.c + y @ s.R.T
    def edgelen(s, e): return 2 * s.hz if e[0] == 'l' else s.L[e[1]]
    def across(s, e): return min(s.wide[e[1]], 2 * s.hz) if e[0] == 'l' else 2 * s.hz
    def tips(s, y, i, tip):
        """the solid at points y (plane) of side i: diameter of the ball inside that touches another side; near a tip no less than at the distance tip(corner, y) from it"""
        t = np.full(len(y), np.inf); at_ = (y[:, :2] - s.V[i]) @ s.T[i]
        for j in range(s.m):
            if j == i: continue
            co = s.N[i] @ s.N[j]; z = at_; near = j in ((i + 1) % s.m, (i - 1) % s.m)
            if near:
                if tip is None: continue                         # the older rule: faces that meet are never asked
                if co > -1e-9: continue                          # they do not face each other
                c = (i + 1) % s.m if j == (i + 1) % s.m else i; r0 = tip(c, y); z = np.minimum(z, s.L[i] - r0) if c != i else np.maximum(z, r0)
            P = s.V[i] + z[:, None] * s.T[i]; d = -(P - s.V[j]) @ s.N[j]; r = d / np.maximum(1 - co, 1e-300); a = ((P - r[:, None] * s.N[i]) - s.V[j]) @ s.T[j]; t = np.where((a >= 0) & (a <= s.L[j]) & (d > 0), np.minimum(t, 2 * r), t)
        return np.minimum(t, 2 * s.hz)


class Plane:
    """a wall; solid behind it; size: half length drawn round c"""
    def __init__(s, c, n, size): s.c, s.n, s.k, s.t, s.flat, s.size = np.array(c, float), np.array(n, float), 0., np.inf, True, size; s.u, s.v = frame(s.n)
    def d(s, X): return (X - s.c) @ s.n
    def foot(s, X): return X - ((X - s.c) @ s.n)[:, None] * s.n, np.tile(s.n, (len(X), 1)), np.ones(len(X), bool)
    def patches(s): return [(lambda a: (s.c + s.size * ((2 * a[:, :1] - 1) * s.u + (2 * a[:, 1:] - 1) * s.v), np.tile(s.n, (len(a), 1))), 2 * s.size, 2 * s.size)]
    edges = []


class Tube:
    """inside of a round tube of radius r along z, |z| < half"""
    def __init__(s, r, half): s.r, s.half, s.k, s.t, s.flat = r, half, -1 / r, r, False
    def d(s, X): return s.r - nr(X[:, :2])
    def foot(s, X):
        q = np.maximum(nr(X[:, :2]), 1e-300)[:, None]; n = np.c_[-X[:, :2] / q, 0 * q]; return np.c_[s.r * X[:, :2] / q, X[:, 2]], n, np.ones(len(X), bool)
    def patches(s): return [(lambda a, j=j: s.pt(a, j), np.pi / 2 * s.r, 2 * s.half) for j in range(4)]
    def pt(s, a, j): f = np.pi / 2 * (a[:, 0] + j); c = np.c_[np.cos(f), np.sin(f)]; return np.c_[s.r * c, (2 * a[:, 1] - 1) * s.half], np.c_[-c, 0 * f]
    edges = []


class Rule:
    """shapes: list; body: number of each shape's body; join: pairs of shapes that touch by design. own=0, edge=0: the older rule (a body's own walls make no gap; an edge asks by the body's thickness / 4 only)"""
    def __init__(s, shapes, num, body=None, join=(), own=1, edge=1, tip=1, sp=.35, smin=0., smax=1.):
        s.sh, s.num, s.join, s.own, s.edge, s.tip, s.sp, s.smin, s.smax = shapes, num, {tuple(sorted(j)) for j in join}, own, edge, tip, sp, smin, smax; s.body = list(range(len(shapes))) if body is None else body; X, S, s.stat = [], [], {}
        for i, q in enumerate(shapes):
            for f, la, lb in q.patches(): x, z = s.surface(i, f, la, lb); X.append(x); S.append(z)
            for e in q.edges: x, z = s.line(i, e); X.append(x); S.append(z)
        s.X, s.S = np.concatenate(X), np.concatenate(S); s.classes()

    def others(s, i): return [j for j in range(len(s.sh)) if j != i and tuple(sorted((i, j))) not in s.join and (s.own or s.body[j] != s.body[i])]

    def buried(s, i, X):
        """on or in another shape of the same body"""
        b = np.zeros(len(X), bool)
        for a, c in s.join:
            if i in (a, c): b |= s.sh[a + c - i].d(X) < 1e-9
        return b

    def ask(s, i, X, N):
        """size asked at the points X of shape i with the normals N (into the fluid)"""
        rho, gam, kap = s.num['rho'], s.num['gamma'], s.num['kappa']; p = s.sh[i]; g = np.full(len(X), np.inf); f = np.full(len(X), np.inf)
        for j in s.others(i):
            q = s.sh[j]; r = np.full(len(X), 4 * s.smax * gam); live = np.arange(len(X)); r0 = r[0]; F, M, ok = np.empty_like(X), np.empty_like(X), np.zeros(len(X), bool)
            for _ in range(60):                              # the ball shrinks until nothing of q is in it
                y, m, o = q.foot(X[live] + r[live, None] * N[live]); v = y - X[live]; vn = (v * N[live]).sum(1); F[live], M[live], ok[live] = y, m, o; new = np.where(vn > 0, (v * v).sum(1) / np.maximum(2 * vn, 1e-300), np.inf); k = new < r[live] * (1 - 1e-6); r[live[k]] = new[k]; live = live[k]
                if not len(live): break
            G = 2 * r; near = (r < r0) & (G < g)
            if not near.any(): continue
            K = abs(p.k + q.k); tilt = nr(N + M) if p.flat and q.flat else np.zeros(len(X)); l = np.full(len(X), np.inf)
            if p.flat and q.flat: l = np.where(tilt > 1e-9, G / np.maximum(tilt, 1e-300), np.inf)
            elif K > 1e-9: l = np.sqrt(2 * G / K)
            f = np.where(near, np.where(ok, np.maximum(G / gam, l / kap), np.inf), f); g = np.where(near, G, g)
        return np.minimum(s.thick(i, X, N) / rho, f)

    def thick(s, i, X, N):
        p = s.sh[i]
        if not hasattr(p, 'tips'): return p.t
        y = (X - p.c) @ p.R; n = N @ p.R; t = np.full(len(X), 2 * p.hz)
        def tip(c, y):                                       # what the tip edge asks at its nearest point
            x = p.c + np.c_[np.tile(p.V[c], (len(y), 1)), y[:, 2]] @ p.R.T; e = np.full(len(y), min(p.wide[c], 2 * p.hz))
            for j in s.others(i): e = np.minimum(e, np.maximum(s.sh[j].d(x), 1e-12))
            return e / s.num['eps']
        for k in range(p.m):
            m = n[:, :2] @ p.N[k] > 1 - 1e-9
            if m.any(): t[m] = p.tips(y[m], k, tip if s.tip else None)
        return t

    def surface(s, i, fn, la, lb):
        m = [max(1, int(np.ceil(l / s.smax))) for l in (la, lb)]; a = np.stack(np.meshgrid(*[(np.arange(k) + .5) / k for k in m], indexing='ij'), -1).reshape(-1, 2); h = np.array([1 / k for k in m]); L = np.array([la, lb]); X, S = [], []
        for it in range(40):
            x, n = fn(a); b = s.buried(i, x); z = np.empty(len(x)); z[~b] = s.ask(i, x[~b], n[~b]) if (~b).any() else 0; z[b] = np.inf; big = np.minimum(z, s.smax) * s.sp < .5 * (h * L).max(); near = b & ((h * L).max() > s.sp * s.sh[i].t / s.num['rho']) if s.join else b & False
            k = ~big & ~b; X.append(x[k]); S.append(z[k]); go = (big & ~b) | near
            if not go.any() or max(h * L) < s.smin * s.sp: break
            c = 1 if h[0] * L[0] < .5 * h[1] * L[1] else 0 if h[1] * L[1] < .5 * h[0] * L[0] else 2; O = {0: [(-1, 0), (1, 0)], 1: [(0, -1), (0, 1)], 2: [(-1, -1), (-1, 1), (1, -1), (1, 1)]}[c]
            a = (a[go][:, None] + np.array(O) * h / 4).reshape(-1, 2); h = h * np.array([.5 if c in (0, 2) else 1, .5 if c in (1, 2) else 1])
            if len(a) > 6e6: raise MemoryError('surface points')
        return (np.concatenate(X), np.concatenate(S)) if X else (np.zeros((0, 3)), np.zeros(0))

    def line(s, i, e):
        p = s.sh[i]; L = p.edgelen(e); m = max(2, int(np.ceil(L / s.smax))); u = (np.arange(m) + .5) / m; h = 1 / m; X, S = [], []
        for it in range(40):
            x = p.edge(e, u); d = np.full(len(x), p.across(e)); b = s.buried(i, x)
            for j in (s.others(i) if s.edge else []): d = np.minimum(d, np.maximum(s.sh[j].d(x), 1e-12))
            if hasattr(p, 'tips') and e[0] == 'e': d = np.minimum(d, s.thick(i, x, np.tile(np.r_[p.N[e[1]], 0] @ p.R.T, (len(x), 1))))
            z = d / s.num['eps'] if s.edge else np.full(len(x), .25 * p.t / s.num['rho']); big = (np.minimum(z, s.smax) * s.sp < .5 * h * L); k = ~big & ~b; X.append(x[k]); S.append(z[k]); go = big
            if not go.any() or h * L < s.smin * s.sp: break
            u = (u[go][:, None] + np.array([-1, 1]) * h / 4).ravel(); h /= 2
        return (np.concatenate(X), np.concatenate(S)) if X else (np.zeros((0, 3)), np.zeros(0))

    def classes(s):
        S = np.maximum(s.S, s.smin); k = S < 4 * s.smax; X, S = s.X[k], S[k]; c = np.floor(np.log(S) / np.log(1.15)).astype(int); s.cl = [(S[c == v].min(), cKDTree(X[c == v], leafsize=32)) for v in np.unique(c)]; s.points = len(X)

    def want(s, lo, H):
        """must the cells [lo, lo + H] be split"""
        out = np.zeros(len(lo), bool); beta = s.num['beta']; c = lo + .5 * H; r = np.sqrt(3) / 2 * H
        for z, T in s.cl:
            if z >= H * (1 - 1e-9): break
            D = (H - z) / beta; t = np.flatnonzero(~out)
            if not len(t): break
            y = c[t]; d, j = T.query(y, distance_upper_bound=D + r); f = np.isfinite(d); t, y, j = t[f], y[f], j[f]
            for it in range(4):                              # nearest point of the cell to the points: back and forth
                if not len(t): break
                P = T.data[j]; y = np.clip(P, lo[t], lo[t] + H); hit = nr(P - y) < D * (1 - 1e-9); out[t[hit]] = True; t, y = t[~hit], y[~hit]
                if not len(t) or it == 3: break
                d, j = T.query(y, distance_upper_bound=D + r); f = np.isfinite(d); t, y, j = t[f], y[f], j[f]
        return out

    def wet(s, lo, H):
        X = lo + .5 * H; r = np.sqrt(3) / 2 * H; w = np.ones(len(lo), bool)
        for q in s.sh: w &= q.d(X) > -r
        return w


def tree(rule, org, h, n0, Kmax=26, most=4e6, wet=None):
    """split sets, level by level, then one level between neighbours; count of wet cells"""
    wet = wet or rule.wet; n0 = np.array(n0) * np.ones(3, int); C = np.stack(np.meshgrid(*[np.arange(n) for n in n0], indexing='ij'), -1).reshape(-1, 3); S = []; tot = 0
    for k in range(Kmax):
        H = h / 2**k; lo = org + H * C; C = C[wet(lo, H)]; m = rule.want(org + H * C, H); tot += len(C)
        if not m.any(): break
        S.append(C[m]); C = (2 * C[m][:, None] + O8).reshape(-1, 3)
        if len(C) > most: return S, None
    for k in range(len(S) - 1, 0, -1):
        q = np.unique((S[k][:, None] + N26).reshape(-1, 3), axis=0); q = np.unique(q[((q >= 0) & (q < n0 * 2**k)).all(1)] >> 1, axis=0); S[k - 1] = np.unique(np.concatenate([S[k - 1], q]), axis=0)
    return S, sum(int(wet(org + h / 2**k * c, h / 2**k).sum()) for k, c in enumerate(leaves(S, n0)))


def leaves(S, n0):
    n0 = np.array(n0) * np.ones(3, int); C = np.stack(np.meshgrid(*[np.arange(n) for n in n0], indexing='ij'), -1).reshape(-1, 3); out = []
    for k in range(len(S) + 1):
        if k == len(S): out.append(C); break
        n = n0 * 2**k; key = lambda z: (z[:, 0].astype(np.int64) * n[1] + z[:, 1]) * n[2] + z[:, 2]; out.append(C[~np.isin(key(C), key(S[k]))]); C = (2 * S[k][:, None] + O8).reshape(-1, 3)
    return out


def mark(rule, S, org, h, n0):
    n = 0; w = 0
    for k, c in enumerate(leaves(S, n0)):
        H = h / 2**k; lo = org + H * c; c = c[rule.wet(lo, H)]; m = rule.want(org + H * c, H); n += int(m.sum())
        if m.any():
            z = min((v for v, T in rule.cl), default=H); w = max(w, k)
    return n
