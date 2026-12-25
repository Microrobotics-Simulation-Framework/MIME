"""sec.py: a flat section with straight walls, exactly cut by a graded square lattice; the third direction is periodic.
Fluid = convex quadrilaterals of a mapped tensor grid. Per lattice cell: the connected bits of fluid, their polygons, the wet common segments of neighbours, wall segments with tags."""
import numpy as np
from numba import njit

class Fluid:
    """xs, ys: grid lines; tag[i, j]: 0 fluid, > 0 solid body, < 0 a held wall; outside the grid: a held wall. fmap: (x, y) -> plane. per: second index periodic"""
    def __init__(s, xs, ys, tag, fmap=lambda x, y: (x, y), per=False):
        nx, ny = len(xs) - 1, len(ys) - 1; s.tag = tag; num = -np.ones((nx, ny), int); num[tag == 0] = np.arange((tag == 0).sum()); s.poly, s.nb, s.wall, s.wt = [], [], [], []
        V = np.array([[fmap(x, y) for y in ys] for x in xs], float)
        if per: V[:, -1] = V[:, 0]
        for i, j in np.argwhere(tag == 0):
            q = [(i, j), (i + 1, j), (i + 1, j + 1), (i, j + 1)]; s.poly.append(np.array([V[a] for a in q]))
            for e, (di, dj) in enumerate(((0, -1), (1, 0), (0, 1), (-1, 0))):
                a, b = i + di, (j + dj) % ny if per else j + dj; t = tag[a, b] if 0 <= a < nx and 0 <= b < ny else -1
                if t == 0:
                    if num[i, j] < num[a, b]: s.nb.append((num[i, j], num[a, b], *V[q[e]], *V[q[(e + 1) % 4]]))
                else: s.wall.append((*V[q[e]], *V[q[(e + 1) % 4]])); s.wt.append(t)
        s.wall = np.array(s.wall); s.wt = np.array(s.wt); s.box = np.array([[*p.min(0), *p.max(0)] for p in s.poly]); s.nb = np.array(s.nb).reshape(-1, 6)
        A = np.array([area(p) for p in s.poly]); assert (A > 0).all(); s.area = A.sum()
        import scipy.sparse as sp, scipy.sparse.csgraph as cg
        n = len(s.poly); s.room = cg.connected_components(sp.csr_matrix((np.ones(len(s.nb)), (s.nb[:, 0].astype(int), s.nb[:, 1].astype(int))), (n, n)), directed=False)[1]

def area(p): x, y = p.T; return .5 * float(x @ np.roll(y, -1) - y @ np.roll(x, -1))

def clip(p, x0, y0, h):
    for d, c, sg in ((0, x0, 1), (0, x0 + h, -1), (1, y0, 1), (1, y0 + h, -1)):
        v = sg * (p[:, d] - c); inn = v >= 0
        if inn.all(): continue
        if not (v > 0).any(): return None
        q = []
        for i in range(len(p)):
            j = (i + 1) % len(p)
            if inn[i]: q.append(p[i])
            if (v[i] > 0 and v[j] < 0) or (v[i] < 0 and v[j] > 0): t = v[i] / (v[i] - v[j]); z = p[i] + t * (p[j] - p[i]); z[d] = c; q.append(z)
        if len(q) < 3: return None
        p = np.array(q)
    return p

def cutseg(a, b, x0, y0, h):
    lo, hi = 0., 1.
    for d, c in ((0, x0), (1, y0)):
        e = b[d] - a[d]
        if e == 0:
            if not c < a[d] < c + h: return 0.
            continue
        t = sorted(((c - a[d]) / e, (c + h - a[d]) / e)); lo, hi = max(lo, t[0]), min(hi, t[1])
    return max(0., hi - lo)

@njit(cache=False)
def phi(X, W, body, P, D):
    """P[i, t]: half the sum over straight walls of (s2 / r2 - s1 / r1) / d for tag t; D its gradient. (1 / pi times the integral of 1 / r^4 over the solid behind, which is endless along the third axis)"""
    for i in range(len(X)):
        for k in range(len(W)):
            tx, ty = W[k, 2] - W[k, 0], W[k, 3] - W[k, 1]; L = np.sqrt(tx * tx + ty * ty); tx /= L; ty /= L; nx, ny = ty, -tx                 # fluid to the left: n leaves the fluid
            ax, ay = W[k, 0] - X[i, 0], W[k, 1] - X[i, 1]; d = ax * nx + ay * ny; s1 = ax * tx + ay * ty; s2 = s1 + L; r1 = np.sqrt(d * d + s1 * s1); r2 = np.sqrt(d * d + s2 * s2)
            # q = (s2/r2 - s1/r1)/d ; with S(s) = s / r: dq/dd = -q/d + (-s2/r2^3 + s1/r1^3) ; dq/ds1 (both ends move) = d (1/r2^3 - 1/r1^3)
            if s1 * s2 > 0: q = d * (s2 * s2 - s1 * s1) / (r1 * r2 * (s2 * r1 + s1 * r2))
            elif d == 0: q = 0.
            else: q = (s2 / r2 - s1 / r1) / d
            if s1 * s2 > 0:
                # q = d g(d): dq/dd = q / d + d g'; g = (s2^2-s1^2)/(r1 r2 (s2 r1 + s1 r2))
                u = s2 * r1 + s1 * r2; g = (s2 * s2 - s1 * s1) / (r1 * r2 * u); dg = -g * (d / (r1 * r1) + d / (r2 * r2) + (s2 * d / r1 + s1 * d / r2) / u); qd = g + d * dg
            else: qd = 0. if d == 0 else -q / d + (s1 / r1**3 - s2 / r2**3)
            qs = d * (1 / r2**3 - 1 / r1**3); t = body[k]; P[i, t] += q / 2; D[i, t, 0] += (-nx * qd - tx * qs) / 2; D[i, t, 1] += (-ny * qd - ty * qs) / 2

class Cuts:
    """org: corner of the lattice, h0, n0 cells a side; want(k, x0, y0, h) -> refine?; L levels at most. split: one leaf a connected bit, else one a cell"""
    def __init__(s, fl, org, h0, n0, L, want, split):
        s.fl, s.org, s.h0, s.n0, s.split = fl, np.array(org, float), h0, n0, split; cells = {(0, i, j) for i in range(n0) for j in range(n0)}
        todo = sorted(cells)
        while todo:
            new = []
            for c in todo:
                if c not in cells: continue
                k, i, j = c; h = h0 / 2**k
                if k < L and want(k, s.org[0] + h * i, s.org[1] + h * j, h): new += s.cut(cells, c)
            todo = new
        cells = sorted(cells); s.cell, s.k, s.I, s.P, s.room = [], [], [], [], []; seg = {}
        at = {}; s.both = 0; s.bits = np.zeros(len(cells), int)
        for ic, (k, i, j) in enumerate(cells):
            h = h0 / 2**k; x0, y0 = s.org[0] + h * i, s.org[1] + h * j; b = fl.box; w = np.flatnonzero((b[:, 0] < x0 + h) & (b[:, 2] > x0) & (b[:, 1] < y0 + h) & (b[:, 3] > y0)); P = {}
            for q in w:
                p = clip(fl.poly[q], x0, y0, h)
                if p is not None and area(p) > 0: P[int(q)] = p
            if not P: continue
            par = {q: q for q in P}
            def root(q):
                while par[q] != q: q = par[q]
                return q
            for r in fl.nb[np.isin(fl.nb[:, 0], list(P)) & np.isin(fl.nb[:, 1], list(P))]:
                if cutseg(r[2:4], r[4:6], x0, y0, h) > 0: par[root(int(r[0]))] = root(int(r[1]))
            g = {}
            for q in P: g.setdefault(root(q), []).append(q)
            s.bits[ic] = len(g); s.both += len({int(fl.room[q]) for q in P}) > 1
            for qs in (g.values() if split else [list(P)]):
                e = len(s.k); s.k.append(k); s.I.append((i, j)); s.P.append([P[q] for q in qs]); s.room.append(int(fl.room[qs[0]])); at.setdefault((k, i, j), []).append(e)
                for q in qs:                                                   # wet pieces of the cell's sides
                    p = P[q]
                    for a in range(len(p)):
                        u, v = p[a], p[(a + 1) % len(p)]
                        for d, c, sd in ((0, x0, 0), (0, x0 + h, 1), (1, y0, 0), (1, y0 + h, 1)):
                            if u[d] == c and v[d] == c and u[1 - d] != v[1 - d]: seg.setdefault((d, float(c), sd), []).append((min(u[1 - d], v[1 - d]), max(u[1 - d], v[1 - d]), e))
        s.k = np.array(s.k); s.I = np.array(s.I); s.n = len(s.k); s.face = []; s.lost = 0.
        for (d, c, sd), A in seg.items():                                      # leaf on the low side, leaf on the high side
            if sd == 0: continue
            B = sorted(seg.get((d, c, 0), []))
            lo = np.array([b[0] for b in B])
            for (a0, a1, e) in A:
                got = 0.
                for (b0, b1, f) in B:
                    if b0 >= a1: break
                    l, r = max(a0, b0), min(a1, b1)
                    if r - l > 1e-14: s.face.append((d, c, l, r, e, f)); got += r - l
                s.lost = max(s.lost, a1 - a0 - got)
        s.box = np.array([[np.min([p.min(0) for p in P], 0), np.max([p.max(0) for p in P], 0)] for P in s.P]); s.area = np.array([sum(area(p) for p in P) for P in s.P])
        # wall segments cut to the leaves: the polygon sides that lie on a wall, found by the polygon's own source quadrilateral
        s.wall = [[] for _ in range(s.n)]
        for e in range(s.n):
            h = h0 / 2**s.k[e]; x0, y0 = s.org + h * s.I[e]
            for p in s.P[e]:
                for a in range(len(p)):
                    u, v = p[a], p[(a + 1) % len(p)]; m = (u + v) / 2; l = np.hypot(*(v - u))
                    if l < 1e-15: continue
                    if (u[0] == v[0] and u[0] in (x0, x0 + h)) or (u[1] == v[1] and u[1] in (y0, y0 + h)): continue
                    W = fl.wall; t = W[:, 2:] - W[:, :2]; L_ = np.hypot(*t.T); t = t / L_[:, None]; r = m - W[:, :2]; ds = abs(r[:, 0] * t[:, 1] - r[:, 1] * t[:, 0]); al = (r * t).sum(1); on = np.flatnonzero((ds < 1e-12) & (al > -1e-12) & (al < L_ + 1e-12) & (abs((v - u) @ t.T) > l * (1 - 1e-6)))
                    if len(on): s.wall[e].append((u, v, int(fl.wt[on[0]])))
    def cut(s, cells, c):
        k, i, j = c; out = []; m = s.n0 * 2**k
        for a in (-1, 0, 1):                                                    # neighbours at most one level coarser, corners too
            for b in (-1, 0, 1):
                if (a or b) and 0 <= i + a < m and 0 <= j + b < m and k > 0:
                    q = (k - 1, (i + a) >> 1, (j + b) >> 1)
                    if q in cells: out += s.cut(cells, q)
        cells.discard(c); new = [(k + 1, 2 * i + a, 2 * j + b) for a in (0, 1) for b in (0, 1)]; cells.update(new); return out + new

def distseg(x0, y0, h, S):
    """distance of a square to segments, from its centre less half its diagonal (a lower bound)"""
    c = np.array([x0 + h / 2, y0 + h / 2]); t = S[:, 2:] - S[:, :2]; q = np.clip(((c - S[:, :2]) * t).sum(1) / np.maximum((t**2).sum(1), 1e-300), 0, 1); return np.hypot(*(S[:, :2] + q[:, None] * t - c).T) - h / np.sqrt(2)
