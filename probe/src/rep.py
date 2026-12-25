"""tie of two bits of one cell that a body separates: strength/gam = h^2 (h / t)^2 (o / (o + h))^3, t = length of the body's outline outside the cell between
the two bits (0 at the moment of the cut), o = least clearance of that outline to any other wall. Sealed: the outline leaves the box, no tie."""
import numpy as np, f2
def arcs(S, c, xs, ys, bodies):
    T, lab, id_, ks = S.cells[c]; X0, X1, Y0, Y1 = xs[c[0]], xs[c[0] + 1], ys[c[1]], ys[c[1] + 1]; out = []
    for b, p in enumerate(bodies):
        n = len(p); ins = []
        for e in range(n):
            a = p[e]; d = p[(e + 1) % n] - a; t0, t1 = 0.0, 1.0
            for q, r in ((-d[0], a[0] - X0), (d[0], X1 - a[0]), (-d[1], a[1] - Y0), (d[1], Y1 - a[1])):
                if q == 0:
                    if r < 0: t0, t1 = 1, 0
                elif q < 0: t0 = max(t0, r / q)
                else: t1 = min(t1, r / q)
            if t1 <= t0: continue
            g = None
            for t in range(len(T)):
                if (b, e) in lab[t] or (d[0] == 0 and (T[t, 0] == a[0] or T[t, 1] == a[0])): g = ks[id_[t]]; break
            if g is not None: ins.append((e, t0, t1, g))
        for i in range(len(ins)):
            e, t0, t1, g = ins[i]; f, s0, s1, k = ins[(i + 1) % len(ins)]
            if g == k: continue
            if t1 >= 1 and s0 <= 0 and (e + 1) % n == f: continue
            pts = [p[e] + t1 * (p[(e + 1) % n] - p[e])]; j = (e + 1) % n
            pts += [p[j]]
            while j != f: j = (j + 1) % n; pts.append(p[j])
            pts.append(p[f] + s0 * (p[(f + 1) % n] - p[f])); out.append((b, g, k, np.array(pts)))
    return out
def way(S, c, a, b, xs, ys, bodies, h, pw=2, op=True, depth=False):
    if not hasattr(S, 'arc'): S.arc = {}
    if c not in S.arc: S.arc[c] = arcs(S, c, xs, ys, bodies)
    r = 0.0; P, off = np.vstack(bodies), np.array([0] + list(np.cumsum([len(q) for q in bodies])), dtype=np.int64); L = xs[-1]
    for z, g, k, p in S.arc[c]:
        if {g, k} != {a, b}: continue
        q = p; o = min(q.min(), (L - q).min())
        for w in range(len(bodies)):
            if w != z: o = min(o, min(f2.dist(P, off, w, *v)[0] for v in q))
        if o <= 0: continue
        t = np.hypot(*(p[1:] - p[:-1]).T).sum()
        if depth: i, j = c; t = np.maximum(np.maximum(xs[i] - p[:, 0], p[:, 0] - xs[i + 1]), np.maximum(ys[j] - p[:, 1], p[:, 1] - ys[j + 1])).max()
        r += h * h * (h / max(t, 1e-300)) ** pw * ((o / (o + h)) ** 3 if op else 1)
    return r
def R2(*a): return way(*a)
def R1(*a): return way(*a, pw=1)
def R2n(*a): return way(*a, op=False)
def R3(*a): return way(*a, depth=True)

def fties(gam, pw=2):
    """the two unknowns of one node, split by a body that leaves the node's support by the depth t: energy gam (h / t)^pw (o / (o + h))^3 |Ua - Ub|^2"""
    def go(S, nodes, xs, ys, bodies, h):
        by = {}; out = []; P, off = np.vstack(bodies), np.array([0] + list(np.cumsum([len(q) for q in bodies])), dtype=np.int64); L = xs[-1]; done = {}
        for g, (c, k) in enumerate(S.bits):
            for q, n in enumerate(nodes(c)): by.setdefault(n, {})[g] = S.dof[g][q]
        for n, m in by.items():
            if len(set(m.values())) < 2: continue
            cs = sorted(set(S.bits[g][0] for g in m)); i0, j0 = (n[0] - 1) // 2, (n[1] - 1) // 2; i1, j1 = n[0] // 2 + 1, n[1] // 2 + 1
            i0, j0 = max(i0, 0), max(j0, 0); i1, j1 = min(i1, len(xs) - 1), min(j1, len(ys) - 1); X0, X1, Y0, Y1 = xs[i0], xs[i1], ys[j0], ys[j1]; key = (i0, i1, j0, j1)
            if key not in done:
                lst = []
                for b, p in enumerate(bodies):
                    N = len(p); ins = []
                    for e in range(N):
                        a = p[e]; d = p[(e + 1) % N] - a; t0, t1 = 0.0, 1.0
                        for q, r in ((-d[0], a[0] - X0), (d[0], X1 - a[0]), (-d[1], a[1] - Y0), (d[1], Y1 - a[1])):
                            if q == 0:
                                if r < 0: t0, t1 = 1, 0
                            elif q < 0: t0 = max(t0, r / q)
                            else: t1 = min(t1, r / q)
                        if t1 > t0: ins.append((e, t0, t1))
                    def bit(e, w):
                        x = p[e] + w * (p[(e + 1) % N] - p[e]); best = (1e9, None); vert = p[e][0] == p[(e + 1) % N][0]
                        for c in cs:
                            T, lab, id_, ks = S.cells[c]
                            for t in range(len(T)):
                                if (b, e) in lab[t]: dd = max(T[t, 0] - x[0], x[0] - T[t, 1], 0) + max(ys[c[1]] - x[1], x[1] - ys[c[1] + 1], 0)
                                elif vert and T[t, 0 if p[(e + 1) % N][1] > p[e][1] else 1] == x[0]: dd = max(min(T[t, 2:4]) - x[1], x[1] - max(T[t, 4:6]), 0)
                                else: continue
                                if dd < best[0]: best = (dd, ks[id_[t]])
                        return best[1]
                    for i in range(len(ins)):
                        e, t0, t1 = ins[i]; f, s0, s1 = ins[(i + 1) % len(ins)]
                        if t1 >= 1 and s0 <= 0 and (e + 1) % N == f: continue
                        A, B = bit(e, t1), bit(f, s0)
                        if A is None or B is None or A == B: continue
                        q = [p[e] + t1 * (p[(e + 1) % N] - p[e]), p[(e + 1) % N]]; j = (e + 1) % N
                        while j != f: j = (j + 1) % N; q.append(p[j])
                        q.append(p[f] + s0 * (p[(f + 1) % N] - p[f])); q = np.array(q); o = min(q.min(), (L - q).min())
                        for w in range(len(bodies)):
                            if w != b: o = min(o, min(f2.dist(P, off, w, *v)[0] for v in q))
                        if o <= 0: continue
                        t = np.maximum(np.maximum(X0 - q[:, 0], q[:, 0] - X1), np.maximum(Y0 - q[:, 1], q[:, 1] - Y1)).max(); lst.append((A, B, (h / max(t, 1e-300)) ** pw * (o / (o + h)) ** 3))
                done[key] = lst
            for A, B, k in done[key]:
                if A in m and B in m and m[A] != m[B]:
                    for z in (0, S.nn): out.append((m[A] + z, m[B] + z, gam * k))
        return out
    return go
