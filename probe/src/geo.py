"""Exact cutting of a square lattice on the unit box by convex polygons (2-D): trapezoids, bits, faces, ways round.
Bodies: list of (group, vertices counter-clockwise). Group 0 is the outer wall; polygons of one group form one body."""
import numpy as np


class UF:
    def __init__(s, n): s.p = list(range(n))
    def f(s, a):
        while s.p[a] != a: s.p[a] = s.p[s.p[a]]; a = s.p[a]
        return a
    def u(s, a, b): s.p[s.f(a)] = s.f(b)


def segdist(a, b, c, d):
    def pt(p, a, b):
        L = b - a; t = np.clip(np.dot(p - a, L) / max(np.dot(L, L), 1e-300), 0, 1); return np.linalg.norm(p - a - t * L)
    def cr(u, v): return u[0] * v[1] - u[1] * v[0]
    r = b - a; s = d - c; q = cr(r, s)
    if abs(q) > 1e-300:
        t = cr(c - a, s) / q; w = cr(c - a, r) / q
        if 0 <= t <= 1 and 0 <= w <= 1: return 0.0
    return min(pt(a, c, d), pt(b, c, d), pt(c, a, b), pt(d, a, b))


class Geo:
    def __init__(s, N, bodies, off=(0., 0.)):
        s.N = N; s.h = h = 1.0 / N; s.bodies = [(g, np.asarray(v, float)) for g, v in bodies]
        s.ng = 1 + max([g for g, _ in bodies], default=0)
        P = s.bodies; T = []; s.vw = []          # vw: vertical wall pieces (left trap or -1, right trap or -1, group, x, y0, y1)
        fv, fh, adj = [], [], []                 # wet faces on lattice lines and adjacency (a, b, kind, portal)
        prev = None
        allx = sorted({x for _, v in P for x in v[:, 0]})
        for i in range(N):
            xl, xr = i * h, (i + 1) * h
            br = [xl, xr] + [x for x in allx if xl < x < xr]
            ed = []
            for g, v in P:
                for k in range(len(v)):
                    a, b = v[k], v[(k + 1) % len(v)]
                    if max(a[0], b[0]) <= xl or min(a[0], b[0]) >= xr: continue
                    ed.append((a, b))
                    if a[1] != b[1]:
                        lo, hi = sorted((a[1], b[1]))
                        for j in range(int(np.ceil(lo / h)), int(np.floor(hi / h)) + 1):
                            x = a[0] + (j * h - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
                            if xl < x < xr: br.append(x)
            for m in range(len(ed)):
                for n in range(m):
                    a, b = ed[m]; c, d = ed[n]; r = b - a; q = d - c; den = r[0] * q[1] - r[1] * q[0]
                    if abs(den) < 1e-15: continue
                    t = ((c - a)[0] * q[1] - (c - a)[1] * q[0]) / den; w = ((c - a)[0] * r[1] - (c - a)[1] * r[0]) / den
                    if 0 < t < 1 and 0 < w < 1:
                        x = a[0] + t * r[0]
                        if xl < x < xr: br.append(x)
            br = sorted(br); bb = [br[0]]
            for x in br[1:]:
                if x - bb[-1] > 1e-14 * h: bb.append(x)
            bb[-1] = xr
            for k in range(len(bb) - 1):
                xa, xb = bb[k], bb[k + 1]; xm = .5 * (xa + xb); iv = []
                for pn, (g, v) in enumerate(P):
                    c = []
                    for m in range(len(v)):
                        a, b = v[m], v[(m + 1) % len(v)]
                        if min(a[0], b[0]) < xm < max(a[0], b[0]):
                            sl = (b[1] - a[1]) / (b[0] - a[0]); c.append((a[1] + (xa - a[0]) * sl, a[1] + (xb - a[0]) * sl))
                    if len(c) >= 2:
                        c.sort(key=lambda z: z[0] + z[1]); iv.append([c[0], c[-1], pn + 1, pn + 1])
                iv.sort(key=lambda z: z[0][0] + z[0][1]); mg = []
                for z in iv:
                    if mg and z[0][0] + z[0][1] <= mg[-1][1][0] + mg[-1][1][1]:
                        if z[1][0] + z[1][1] > mg[-1][1][0] + mg[-1][1][1]: mg[-1][1] = z[1]; mg[-1][3] = z[2]
                    else: mg.append(list(z))
                bounds = [((0., 0.), 0)] ; cur = []
                lo, og = (0., 0.), 0; gaps = []
                for z in mg:
                    gaps.append((lo, z[0], og, z[2])); lo, og = z[1], z[3]
                gaps.append((lo, (1., 1.), og, 0)); new = []
                for (a, b, ga, gb) in gaps:
                    if a[0] + a[1] >= b[0] + b[1]: continue
                    j0 = max(int(np.floor(.5 * (a[0] + a[1]) / h)) - 1, 0); last = None
                    for j in range(j0, N):
                        if j * h >= .5 * (b[0] + b[1]): break
                        am, bm = .5 * (a[0] + a[1]), .5 * (b[0] + b[1])
                        l, o1 = (a, ga) if am >= j * h else ((j * h,) * 2, -1)
                        u, o2 = (b, gb) if bm <= (j + 1) * h else (((j + 1) * h,) * 2, -1)
                        if .5 * (u[0] + u[1]) - .5 * (l[0] + l[1]) <= 0: continue
                        t = len(T); T.append((i, j, xa, xb, l[0], l[1], u[0], u[1], o1, o2)); new.append(t)
                        if last is not None and o1 == -1:
                            fh.append((last, t, xa, xb, j * h)); adj.append((last, t, (xa, xb, j * h, j * h)))
                        last = t
                L = prev if prev is not None else []
                for t in L:                       # vertical line x = xa: overlaps are portals, the rest is wall
                    a0, a1 = T[t][5], T[t][7]
                    for r in new:
                        if T[r][1] != T[t][1]: continue
                        y0, y1 = max(a0, T[r][4]), min(a1, T[r][6])
                        if y1 - y0 > 1e-15:
                            adj.append((t, r, (xa, xa, y0, y1)))
                            if k == 0: fv.append((t, r, y0, y1, xa))
                mgx = [(z[0][0], z[1][0], z[2]) for z in mg]; pgx = s.pm if prev is not None else [(0., 1., 0)]
                for t in L: s._wall(t, 0, T[t][5], T[t][7], mgx, xa)
                for r in new: s._wall(r, 1, T[r][4], T[r][6], pgx, xa)
                s.pm = [(z[0][1], z[1][1], z[2]) for z in mg]; prev = new
        for t in prev: s._wall(t, 0, T[t][5], T[t][7], [(0., 1., 0)], 1.0)
        s.T = np.array(T, float); s.fv, s.fh, s.adj = fv, fh, adj
        s.cell = [(int(t[0]), int(t[1])) for t in T]
        u = UF(len(T)); s.nb = [[] for _ in T]
        for a, b, p in adj:
            s.nb[a].append((b, p)); s.nb[b].append((a, p))
            if s.cell[a] == s.cell[b]: u.u(a, b)
        roots = {}; s.bit = np.array([roots.setdefault(u.f(t), len(roots)) for t in range(len(T))])
        s.nbit = len(roots); s.bcell = [None] * s.nbit
        for t, b in enumerate(s.bit): s.bcell[b] = s.cell[t]
        s.area = np.bincount(s.bit, .5 * (s.T[:, 3] - s.T[:, 2]) * (s.T[:, 6] - s.T[:, 4] + s.T[:, 7] - s.T[:, 5]), s.nbit)
        s.cb = {}
        for b, c in enumerate(s.bcell): s.cb.setdefault(c, []).append(b)
        u = UF(s.nbit)
        for a, b, p in adj: u.u(s.bit[a], s.bit[b])
        s.region = np.array([u.f(b) for b in range(s.nbit)])
        s.touch = [set() for _ in T]
        for t in range(len(T)): s.touch[t] |= {int(o) for o in (s.T[t, 8], s.T[t, 9]) if o >= 0}
        for t, side, g, x, a, b in s.vw: s.touch[t].add(g)
        # clearance of each group: distance to the nearest other group (touching ones must share a group)
        E = [(g, v[k], v[(k + 1) % len(v)]) for g, v in P for k in range(len(v))]
        c = [np.array(z, float) for z in ((0, 0), (1, 0), (1, 1), (0, 1))]; W4 = [(0, c[k], c[(k + 1) % 4]) for k in range(4)]; E += W4
        s.E = E; s.pg = [0] + [g for g, _ in P]; F = [(pn + 1, v[k], v[(k + 1) % len(v)]) for pn, (g, v) in enumerate(P) for k in range(len(v))] + W4
        np_ = len(P) + 1; dm = np.full((np_, np_), np.inf)
        for m in range(len(F)):
            for n in range(m):
                p, q = F[m][0], F[n][0]
                if p != q and dm[p, q] > 0: dm[p, q] = dm[q, p] = min(dm[p, q], segdist(F[m][1], F[m][2], F[n][1], F[n][2]))
        for m in range(1, np_):                          # one polygon inside another counts as touching
            for n in range(1, np_):
                if m != n and s._in(P[m - 1][1][0], P[n - 1][1]): dm[m, n] = dm[n, m] = 0
        uu = UF(np_); [uu.u(m, n) for m in range(np_) for n in range(m) if dm[m, n] < 1e-13]
        cl = [uu.f(m) for m in range(np_)]
        s.clear = [min([dm[m, n] for m in range(np_) if cl[m] == cl[p] for n in range(np_) if cl[n] != cl[p]] or [np.inf]) for p in range(np_)]

    @staticmethod
    def _in(p, v):
        w = np.roll(v, -1, 0) - v; r = p - v; return bool(np.all(w[:, 0] * r[:, 1] - w[:, 1] * r[:, 0] >= 0))

    def _wall(s, t, side, a, b, solid, x):
        for lo, hi, g in solid:
            y0, y1 = max(a, lo), min(b, hi)
            if y1 - y0 > 0: s.vw.append((t, side, g, x, y0, y1))

    def ways(s, setA, setB, box, allowed=None):
        """least over all ways through the fluid from traps A to traps B of the farthest distance from box; inf when sealed"""
        import heapq
        x0, x1, y0, y1 = box; D = {t: 0.0 for t in setA}; Q = [(0.0, t) for t in setA]; heapq.heapify(Q); B = set(setB)
        while Q:
            d, t = heapq.heappop(Q)
            if d > D.get(t, np.inf): continue
            if t in B: return d
            for r, (a, b, c, e) in s.nb[t]:
                q = max(d, np.hypot(max(x0 - b, a - x1, 0), max(y0 - e, c - y1, 0)))
                if q < D.get(r, np.inf): D[r] = q; heapq.heappush(Q, (q, r))
        return np.inf


def disc(c, r, n=48, a=1.0, th=0.0):
    t = 2 * np.pi * (np.arange(n) + .37) / n; r = r * np.sqrt(2 * np.pi / n / np.sin(2 * np.pi / n)); p = np.c_[r * np.cos(t), a * r * np.sin(t)]
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]); return p @ R.T + np.asarray(c)


def box(c, L, W, th):
    p = np.array([[-L, -W], [L, -W], [L, W], [-L, W]]) / 2; R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    return p @ R.T + np.asarray(c)
