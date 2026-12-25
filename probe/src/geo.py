"""BUILD25 geometry: closed curves as segments and arcs, in the lattice frame (lines at h i, h j).
Piece row: [kind, owner, a0..a5].  kind 0 segment p -> q (a0..a3); kind 1 arc: centre, r, th0 < th1, sg (+1 the solid is inside the circle).  The SOLID is on the left of a segment.
Phi's closed form (segments) and near-root quadrature (arcs) are copied from levels24/phi.py, first power only."""
import numpy as np, numba as nb
from scipy.interpolate import CubicSpline
jit = nb.njit(cache=True, error_model='numpy')
_NS = [16, 24, 32, 48, 64, 96, 128, 176, 256]; _X = np.zeros((9, 256)); _W = np.zeros((9, 256)); _NA = np.array(_NS)
for _k, _n in enumerate(_NS): _X[_k, :_n], _W[_k, :_n] = np.polynomial.legendre.leggauss(_n)

@jit
def seg_phi(px, py, qx, qy, x, y):
    L = np.hypot(qx - px, qy - py); tx, ty = (qx - px) / L, (qy - py) / L; nx, ny = -ty, tx; wx, wy = px - x, py - y; d = nx * wx + ny * wy; d = 1e-15 if abs(d) < 1e-15 else d; t1 = tx * wx + ty * wy; t2 = t1 + L; r1, r2 = np.hypot(d, t1), np.hypot(d, t2)
    I3 = (t2 * t2 - t1 * t1) / (r1 * r2 * (t2 * r1 + t1 * r2)) if t1 * t2 > 0 else (t2 / r2 - t1 / r1) / (d * d)
    gn = I3 + (t2 / r2 ** 3 - t1 / r1 ** 3); gt = -d * (r2 ** -3 - r1 ** -3); return d * I3, gn * nx + gt * tx, gn * ny + gt * ty
@jit
def _rule(a, b, t0, t1):
    c, h = .5 * (t0 + t1), .5 * (t1 - t0); z = complex((a - c) / h, b / h); s = np.sqrt(z * z - 1); rho = max(abs(z + s), abs(z - s)); k = 0
    if rho > 1.9:
        n = 17 / np.log(rho) * 1.05
        while _NA[k] < n and k < 8: k += 1
        return 0, k, t0, t1
    u0, u1 = np.arcsinh((t0 - a) / b), np.arcsinh((t1 - a) / b); n = 17 / np.arcsinh(np.pi / (u1 - u0)) * 1.05
    while _NA[k] < n and k < 8: k += 1
    return 1, k, u0, u1
@jit
def arc_phi(cx, cy, r, th0, th1, sg, x, y):
    dx, dy = x - cx, y - cy; D = np.hypot(dx, dy)
    if D < 1e-12 * r: dx = 1e-12 * r; D = np.hypot(dx, dy)
    d = D - r; d = 1e-15 if abs(d) < 1e-15 else d; am = .5 * (th0 + th1); a = np.arctan2(dy, dx); a = am + (a - am + np.pi) % (2 * np.pi) - np.pi; b = max(abs(np.log(D / r)), 1e-14); mode, k, u0, u1 = _rule(a, b, th0, th1)
    f = gr = gt = 0.; c, h = .5 * (u0 + u1), .5 * (u1 - u0)
    for i in range(_NA[k]):
        u = c + h * _X[k, i]; w = h * _W[k, i] * r
        if mode: ph = b * np.sinh(u); w *= b * np.cosh(u)
        else: ph = u - a
        s2 = np.sin(.5 * ph) ** 2; R2 = d * d + 4 * D * r * s2; m = sg * (d - 2 * D * s2); i3 = w / (R2 * np.sqrt(R2)); yr, yt = -(d + 2 * r * s2), r * np.sin(ph); nr, nt = -sg * (1 - 2 * s2), -sg * np.sin(ph); f += m * i3; q = 3 * m / R2; gr += i3 * (q * yr - nr); gt += i3 * (q * yt - nt)
    ex, ey = dx / D, dy / D; return f, gr * ex - gt * ey, gr * ey + gt * ex
@jit
def phi(P, nown, X):
    """-> A[N, nown, 3]: Phi of each owner and its gradient, (1/2) int n.r / r^3 ds"""
    A = np.zeros((len(X), nown, 3))
    for i in range(len(X)):
        for j in range(len(P)):
            p = P[j]; f, gx, gy = seg_phi(p[2], p[3], p[4], p[5], X[i, 0], X[i, 1]) if p[0] == 0 else arc_phi(p[2], p[3], p[4], p[5], p[6], p[7], X[i, 0], X[i, 1])
            k = int(p[1]); A[i, k, 0] += .5 * f; A[i, k, 1] += .5 * gx; A[i, k, 2] += .5 * gy
    return A
@jit
def ends(p):
    if p[0] == 0: return p[2], p[3], p[4], p[5]
    a, b = (p[5], p[6]) if p[7] > 0 else (p[6], p[5]); return p[2] + p[4] * np.cos(a), p[3] + p[4] * np.sin(a), p[2] + p[4] * np.cos(b), p[3] + p[4] * np.sin(b)
@jit
def dist1(p, x, y):
    """unsigned distance to one piece and the foot"""
    if p[0] == 0:
        dx, dy = p[4] - p[2], p[5] - p[3]; t = min(1., max(0., ((x - p[2]) * dx + (y - p[3]) * dy) / (dx * dx + dy * dy))); fx, fy = p[2] + t * dx, p[3] + t * dy; return np.hypot(x - fx, y - fy), fx, fy
    vx, vy = x - p[2], y - p[3]; D = np.hypot(vx, vy); am = .5 * (p[5] + p[6]); a = np.arctan2(vy, vx); a = am + (a - am + np.pi) % (2 * np.pi) - np.pi
    if p[5] <= a <= p[6]:
        if D == 0: return p[4], p[2] + p[4], p[3]
        return abs(D - p[4]), p[2] + p[4] * vx / D, p[3] + p[4] * vy / D
    x0, y0, x1, y1 = ends(p); d0, d1 = np.hypot(x - x0, y - y0), np.hypot(x - x1, y - y1); return (d0, x0, y0) if d0 < d1 else (d1, x1, y1)
@jit
def wind(P, lo, hi, x, y):
    """winding of pieces lo..hi about the point, in turns"""
    w = 0.
    for j in range(lo, hi):
        p = P[j]; x0, y0, x1, y1 = ends(p); ax, ay, bx, by = x0 - x, y0 - y, x1 - x, y1 - y; cr = ax * by - ay * bx; w += np.arctan2(cr, ax * bx + ay * by)
        if p[0] == 1 and np.hypot(x - p[2], y - p[3]) < p[4]:
            s = p[7]                                                         # arcs span < pi: the point lies between chord and arc when the chord, seen along the travel, has it on the outer side
            if cr * s < 0: w += 2 * np.pi * s
    return w / (2 * np.pi)
@jit
def owner_at(P, st, X):
    """index of the closed curve that holds the point (-1 none); st: piece ranges of the curves"""
    o = np.full(len(X), -1)
    for i in range(len(X)):
        for c in range(len(st) - 1):
            if abs(wind(P, st[c], st[c + 1], X[i, 0], X[i, 1])) > .5: o[i] = c
    return o
@jit
def sdist(P, st, X):
    """distance to the curves st, positive outside all of them"""
    o = np.empty(len(X))
    for i in range(len(X)):
        d = np.inf; s = 1.
        for c in range(len(st) - 1):
            for j in range(st[c], st[c + 1]): d = min(d, dist1(P[j], X[i, 0], X[i, 1])[0])
            if abs(wind(P, st[c], st[c + 1], X[i, 0], X[i, 1])) > .5: s = -1.
        o[i] = s * d
    return o

# ------------------------------------------------------------------ curves -> pieces (world frame), counter-clockwise, solid on the left
def split_arc(c, r, a0, a1, sg, m=.8):
    lo, hi = min(a0, a1), max(a0, a1); n = max(1, int(np.ceil((hi - lo) / m))); return [[1, 0, c[0], c[1], r, lo + (hi - lo) * i / n, lo + (hi - lo) * (i + 1) / n, sg] for i in (range(n) if sg > 0 else range(n)[::-1])]
def biarcs(P, T):
    """points and unit tangents of a closed (or open) run -> arcs; third-order close to a smooth curve"""
    out = []
    for p, q, a, b in zip(P[:-1], P[1:], T[:-1], T[1:]):
        v = q - p; t = a + b; vt, tt, vv = v @ t, t @ t, v @ v; den = 2 * (1 - a @ b); d = vv / (2 * vt) if den < 1e-14 else (-vt + np.sqrt(vt * vt + den * vv)) / den; m = .5 * (p + q + d * (a - b))
        for s, e, u in ((p, m, a), (m, q, None)):
            w = e - s; L = np.hypot(*w)
            if L < 1e-15: continue
            n = np.array([-u[1], u[0]]) if u is not None else np.array([-b[1], b[0]]); k = 2 * (w @ n) / (L * L) * (1 if u is not None else -1)
            if abs(k) * L < 1e-7: out.append([0, 0, *s, *e, 0, 0]); continue
            r = 1 / k; o = (s if u is not None else e) + n * r; a0 = np.arctan2(*(s - o)[::-1]); da = np.arctan2(*(e - o)[::-1]) - a0; da = (da + np.pi) % (2 * np.pi) - np.pi; out.append([1, 0, *o, abs(r), min(a0, a0 + da), max(a0, a0 + da), 1. if k > 0 else -1.])
    return out
def from_points(Z, corner=.6):
    """any closed curve given by its points (counter-clockwise): periodic cubic spline between corners, then biarcs"""
    Z = np.asarray(Z, float); Z = Z[np.hypot(*(Z - np.roll(Z, 1, 0)).T) > 1e-12]; A = .5 * np.sum(Z[:, 0] * np.roll(Z[:, 1], -1) - Z[:, 1] * np.roll(Z[:, 0], -1)); Z = Z if A > 0 else Z[::-1]
    e = np.roll(Z, -1, 0) - Z; a = np.arctan2(e[:, 1], e[:, 0]); turn = (a - np.roll(a, 1) + np.pi) % (2 * np.pi) - np.pi; K = np.flatnonzero(abs(turn) > corner)
    def run(Q, per):
        s = np.r_[0, np.cumsum(np.hypot(*np.diff(Q, axis=0).T))]
        if len(Q) == 2: return [[0, 0, *Q[0], *Q[1], 0, 0]]
        f = CubicSpline(s, Q, bc_type='periodic' if per else 'not-a-knot'); T = f(s, 1); return biarcs(Q, T / np.hypot(*T.T)[:, None])
    if not len(K): Q = np.r_[Z, Z[:1]]; return run(Q, True)
    out = []; n = len(Z)
    for i, k in enumerate(K): m = K[(i + 1) % len(K)]; m = m if m > k else m + n; out += run(Z[np.arange(k, m + 1) % n], False)
    return out
def pieces(B):
    """a shape of the cases file -> list of closed curves (lists of pieces), world frame.  Lines and arcs are taken as they are; anything else through its points."""
    if hasattr(B, 'segs'):                                                     # cases25.Curve: solid on the left already
        out = []
        for i, q in enumerate(B.segs):
            if q[0] == 'l': a, b = B.world(q[1]), B.world(q[2]); out += [[0, 0, *a, *b, 0, 0]] if np.hypot(*(b - a)) > 1e-12 else []
            elif q[0] == 'a': out += split_arc(B.world(q[1]), q[2], q[3] + B.th, q[4] + B.th, 1. if q[4] > q[3] else -1.)
            else: n = max(4, int(np.ceil(float(np.max(B.speed(i + np.linspace(0, .999, 33)))) * 8))); t = i + np.linspace(1e-13, 1 - 1e-13, 2 * n + 1); out += biarcs(B.point(t), B.tangent(t))
        return [out]
    if hasattr(B, 'parts'): return [c for q in B.parts for c in pieces(q)]
    if hasattr(B, 'r') and hasattr(B, 'c') and not hasattr(B, 'p'): return [split_arc(B.c, B.r, 0., 2 * np.pi, 1.)]
    if hasattr(B, 'p') and hasattr(B, 'world'):
        out = []
        for q in B.p:
            if q[0] == 'l':
                a, b = B.world(q[1]), B.world(q[2])
                if np.hypot(*(b - a)) > 1e-12: out.append([0, 0, *a, *b, 0, 0])
            elif q[2] > 1e-12: out += split_arc(B.world(q[1]), q[2], q[3] + B.th, q[4] + B.th, float(q[5]))
        return [out]
    return [from_points(B.curve())]
def turn(L, a, o):
    """pieces from world to the lattice frame: X = R(-a) x - o"""
    P = np.array(L, float).copy(); k, m = np.cos(a), np.sin(a); f = lambda x, y: (k * x + m * y - o[0], -m * x + k * y - o[1]); P[:, 2], P[:, 3] = f(P[:, 2], P[:, 3]); s = P[:, 0] == 0; P[s, 4], P[s, 5] = f(P[s, 4], P[s, 5]); P[~s, 5] -= a; P[~s, 6] -= a; return P
def move(P, c0, c1, th):
    """rigid motion of pieces: turn by th about c0, then shift to c1"""
    P = P.copy(); k, m = np.cos(th), np.sin(th); f = lambda x, y: (c1[0] + k * (x - c0[0]) - m * (y - c0[1]), c1[1] + m * (x - c0[0]) + k * (y - c0[1])); P[:, 2], P[:, 3] = f(P[:, 2], P[:, 3]); s = P[:, 0] == 0; P[s, 4], P[s, 5] = f(P[s, 4], P[s, 5]); P[~s, 5] += th; P[~s, 6] += th; return P
def area_moments(P):
    """area, centroid, polar moment about the centroid of a closed curve, by Green on 24-point panels"""
    t, w = np.polynomial.legendre.leggauss(24); A = 0.; M = np.zeros(2); J = 0.
    for p in P:
        if p[0] == 0: a, b = p[2:4], p[4:6]; X = .5 * (a + b) + .5 * t[:, None] * (b - a); n = np.array([(b - a)[1], -(b - a)[0]]) * .5 * w[:, None]
        else: th = .5 * (p[5] + p[6]) + .5 * (p[6] - p[5]) * t; e = np.stack([np.cos(th), np.sin(th)], 1); X = p[2:4] + p[4] * e; n = p[7] * e * (p[4] * .5 * (p[6] - p[5]) * w)[:, None]
        A += .5 * (X * n).sum(); r2 = (X * X).sum(1); M += .5 * (r2[:, None] * n).sum(0); J += .25 * (r2 * (X * n).sum(1)).sum()
    c = M / A; return A, c, J - A * (c @ c)
