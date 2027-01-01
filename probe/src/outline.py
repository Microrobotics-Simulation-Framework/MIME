"""outline.py: the closed film law for ANY convex outlines in the plane (discs, polygons, flat walls). For a pair: n = from the nearest point of one to that of the other; at every x across n the film runs from one outline to the other, h(x);
through-flow from the two bodies' stream functions, its constant least; friction 12 D^2 / h^3 + shear^2 / h. Bodies {'R': r} or {'box': [w, h]}; places (x, y, angle)"""
import numpy as np
GX, GW = np.polynomial.legendre.leggauss(12); GS, WS = np.polynomial.legendre.leggauss(16); GS, WS = (GS + 1) / 2, WS / 2; SC = np.ones(6)
def corners(b, q): c, s = np.cos(q[2]), np.sin(q[2]); w, h = b['box']; return np.array([[-w, -h], [w, -h], [w, h], [-w, h]]) / 2 @ np.array([[c, s], [-s, c]]) + q[:2]
def seg(p, a, b): d = b - a; t = np.clip(((p - a) @ d) / (d @ d), 0, 1); return a + t * d
def near(b1, q1, b2, q2):
    """nearest points of two bodies"""
    def onto(p, b, q): z = [seg(p, *e) for e in (lambda c: zip(c, np.roll(c, -1, 0)))(corners(b, q))]; return min(z, key=lambda v: np.hypot(*(v - p)))
    D1, D2 = 'R' in b1, 'R' in b2
    if D1 and D2: r = q2[:2] - q1[:2]; r = r / np.hypot(*r); return q1[:2] + b1['R'] * r, q2[:2] - b2['R'] * r
    if D1: z = onto(q1[:2], b2, q2); r = z - q1[:2]; return q1[:2] + b1['R'] * r / np.hypot(*r), z
    if D2: a, b = near(b2, q2, b1, q1); return b, a
    L = [(p, onto(p, b2, q2)) for p in corners(b1, q1)] + [(onto(p, b1, q1), p) for p in corners(b2, q2)]; return min(L, key=lambda v: np.hypot(*(v[1] - v[0])))
def edge(b, q, t, n, o, side):
    """outline as a height along n over x along t, seen from o: function of x -> height; its range; its kinks"""
    if 'wall' in b: return (lambda x: 0 * x), (-99., 99.), []
    if 'R' in b: c = q[:2] - o; cx, cy = c @ t, c @ n; return (lambda x: cy + side * np.sqrt(np.maximum(b['R']**2 - (x - cx)**2, 0))), (cx - b['R'], cx + b['R']), [cx]
    P = corners(b, q) - o; X, Y = P @ t, P @ n; xs = np.sort(X)
    def f(x):
        y = np.full_like(x, -np.inf * side)
        for i in range(4):
            j = (i + 1) % 4; a, c = X[i], X[j]
            if abs(c - a) < 1e-12: continue
            z = Y[i] + (x - a) / (c - a) * (Y[j] - Y[i]); k = (x >= min(a, c) - 1e-13) & (x <= max(a, c) + 1e-13); y = np.where(k, np.maximum(y, z) if side > 0 else np.minimum(y, z), y)
        return y
    return f, (xs[0], xs[-1]), list(xs)
def film(b1, q1, b2, q2, gu=None, dg=None, way=None, only=None):
    """6 x 6 (b2 a wall: {'wall': n outward from the room, 'e': n.x there}: 3 x 3 part counts)"""
    if 'wall' in b2:
        n = np.array(b2['wall'], float); p = corners(b1, q1) if 'box' in b1 else q1[None, :2] + b1['R'] * n; a = p[(p @ n).argmax()]; c = a + (b2['e'] - a @ n) * n; q2 = np.r_[c, 0]
    else: a, c = near(b1, q1, b2, q2); n = c - a; n = n / np.hypot(*n)
    g = (c - a) @ n; r1, r2 = a - q1[:2], c - q2[:2]; G = np.r_[-n, -(r1[0] * n[1] - r1[1] * n[0]), n, r2[0] * n[1] - r2[1] * n[0]]      # slope of the least gap by the places
    if gu is not None and way is None: return n if only else g
    t = np.array([n[1], -n[0]]); f1, r1, k1 = edge(b1, q1, t, n, a, 1); f2, r2, k2 = edge(b2, q2, t, n, a, -1)
    if 'wall' in b2: f2 = lambda x: g + 0 * x
    lo, hi = max(r1[0], r2[0]), min(r1[1], r2[1]); lo, hi = max(lo, -3.), min(hi, 3.); m = g * 2.**np.arange(-2, 22); K = np.unique(np.round(np.r_[lo, hi, [v + s for v in k1 + k2 + [0.] for s in np.r_[-m, 0, m] if lo < v + s < hi]], 14)); K = K[np.r_[True, np.diff(K) > 1e-13]]; A, B = K[:-1], K[1:]; x = ((A + B)[:, None] / 2 + (B - A)[:, None] / 2 * GX).ravel(); w = ((B - A)[:, None] / 2 * GW).ravel()
    y1, y2 = f1(x), f2(x); h = y2 - y1 + (0 if gu is None else gu - g); z, o_ = 0 * x, 1 + 0 * x; D = np.zeros((len(x), 6)); U = np.zeros((len(x), 6)); S = np.zeros((len(x), 6))
    for k, (q, y, s) in enumerate(((q1, y1, -1), (q2, y2, 1))):
        c_ = q[:2] - a; X, Y = x - c_ @ t, y - c_ @ n; D[:, 3 * k:3 * k + 3] += s * np.stack([Y, -X, -(X * X + Y * Y) / 2], 1); u = np.stack([o_, z, -Y], 1); U[:, 3 * k:3 * k + 3] = u / 2; S[:, 3 * k:3 * k + 3] = s * u; S[:, 3 * k + 2] += h / 2
    T = np.zeros((6, 6)); T[:3, :3] = T[3:, 3:] = np.array([[*t, 0], [*n, 0], [0, 0, 1]])
    if gu is not None: D = D - x[:, None] * (T @ ((dg - G @ way) / max(way @ (SC * way), 1e-300) * SC * way))      # opening speed: way / step gives exactly the change of gap
    D = D - h[:, None] * U; e = 12 * w / h**3; D = D - (e @ D) / e.sum(); M = (D * e[:, None]).T @ D + (S * (w / h)[:, None]).T @ S; return T.T @ M @ T
def table(bodies, room, C):
    C = np.asarray(C, float); n = len(bodies); A = np.zeros((3 * n, 3 * n)); W = [dict(wall=(-1, 0), e=0), dict(wall=(1, 0), e=room[0]), dict(wall=(0, -1), e=0), dict(wall=(0, 1), e=room[1])]
    for i in range(n):
        for j in range(i): k = np.r_[3 * j:3 * j + 3, 3 * i:3 * i + 3]; A[np.ix_(k, k)] += film(bodies[j], C[j], bodies[i], C[i])
        for v in W: k = np.r_[3 * i:3 * i + 3]; A[np.ix_(k, k)] += film(bodies[i], C[i], v, None)[:3, :3]
    return A
def walls(room): return [dict(wall=(-1, 0), e=0), dict(wall=(1, 0), e=room[0]), dict(wall=(0, -1), e=0), dict(wall=(0, 1), e=room[1])]
def pairway(b1, p0, p1, b2, q0, q1):
    """mean of a pair's table over the step: bodies on the straight way, moved apart or together so that the least gap runs evenly from g0 to g1 (places even in log g); opening speed put right by the least change along the way"""
    W = 'wall' in b2; g0, g1 = film(b1, p0, b2, q0, 0.), film(b1, p1, b2, q1, 0.); L = np.log(g1 / g0); g = g0 * np.exp(L * GS); w = WS * np.exp(L * GS) * (L / np.expm1(L) if abs(L) > 1e-12 else 1.); u = (g - g0) / (g1 - g0) if abs(L) > 1e-9 else GS; way = np.r_[p1 - p0, 0 * p0 if W else q1 - q0]
    n = [film(b1, p, b2, q, 0., only='n') for p, q in ((p0, q0), (p1, q1))]; n = sum(n) / np.hypot(*sum(n)); M = 0.; far = np.hypot(*(way[3:5] - way[:2])) + max(g0, g1)
    for e, v, z in zip(w, u, g):                 # the second body stands off along the mean direction until the least gap is z
        P, Q = p0 + v * (p1 - p0), None if W else q0 + v * (q1 - q0); d = 0. if W or film(b1, P, b2, Q, 0.) > 0 and film(b1, P, b2, Q, 0., only='n') @ n > .5 else far; f = lambda d: Q if W else Q + np.r_[d * n, 0]
        for _ in range(12):
            r = film(b1, P, b2, f(d), 0.) - z
            if W or abs(r) < 1e-3 * z: break
            d -= r / (film(b1, P, b2, f(d), 0., only='n') @ n)
        M = M + e * film(b1, P, b2, f(d), z, g1 - g0, way)
    return M
def swing(bodies, room, C0, C1):
    """mean over the step less the end: what is added to the bodies' own 3n x 3n matrix"""
    C0, C1 = np.asarray(C0, float), np.asarray(C1, float); n = len(bodies); A = -table(bodies, room, C1)
    for i in range(n):
        for j in range(i): k = np.r_[3 * j:3 * j + 3, 3 * i:3 * i + 3]; A[np.ix_(k, k)] += pairway(bodies[j], C0[j], C1[j], bodies[i], C0[i], C1[i])
        for v in walls(room): k = np.r_[3 * i:3 * i + 3]; A[np.ix_(k, k)] += pairway(bodies[i], C0[i], C1[i], v, None, None)[:3, :3]
    return A
