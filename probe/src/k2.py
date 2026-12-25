"""2-D edge kinematics, no solve.  A smooth field sampled on a lattice of bilinear hats (size h = 1), a disc of radius R as a polygon of
edge H.  The medium's energy rate at the moving edge when the medium is carried by the lattice field and the edge by its nodes:
rate = integral over the edge of |u|^2 / 2 (u - w).n, n out of the disc, w the edge's own velocity (linear along each chord).
Ties: 'node' w = u at the nodes; 'l2' w = the chord-linear field nearest to u along the edge; 'exact' w = u (identity 0).
Also one finite step: the hand-over by the two slivers, and the same by brute quadrature.  python k2.py"""
import numpy as np, json, sys
R = 3.0
KIND = 'smooth'
def field(x, y, c):
    if KIND == 'kink':   # the disc's own motion inside, a flow falling off as (R / r)^2 outside: continuous, with a jump of slope on the edge
        r2 = np.maximum((x - c[0]) ** 2 + (y - c[1]) ** 2, 1e-30); g = np.minimum(1., R * R / r2); k = np.pi / (2 * R); return g * (1 + .5 * np.sin(k * x) * np.cos(k * y)), g * (-.5 * np.cos(k * x) * np.sin(k * y))
    r4 = (((x - c[0]) ** 2 + (y - c[1]) ** 2) / (2 * R) ** 2) ** 2; g = np.exp(-r4); k = np.pi / (2 * R); return g * (1 + .5 * np.sin(k * x) * np.cos(k * y)), g * (-.5 * np.cos(k * x) * np.sin(k * y))
class Lat:
    def __init__(s, c, n=24): s.n = n; g = np.arange(-n, n + 1.); s.X, s.Y = np.meshgrid(g, g, indexing='ij'); s.U, s.V = field(s.X, s.Y, c)
    def at(s, x, y, grad=False):
        i = np.clip(np.floor(x).astype(int), -s.n, s.n - 1); j = np.clip(np.floor(y).astype(int), -s.n, s.n - 1); a, b = x - i, y - j; i += s.n; j += s.n; o = []
        for F in (s.U, s.V):
            f00, f10, f01, f11 = F[i, j], F[i + 1, j], F[i, j + 1], F[i + 1, j + 1]; o.append((1 - a) * (1 - b) * f00 + a * (1 - b) * f10 + (1 - a) * b * f01 + a * b * f11)
            if grad: o.append((1 - b) * (f10 - f00) + b * (f11 - f01)); o.append((1 - a) * (f01 - f00) + a * (f11 - f10))
        return o
GT, GW = np.polynomial.legendre.leggauss(8); GT = .5 * (GT + 1); GW = .5 * GW
def poly(c, H, ph): n = max(3, int(round(2 * np.pi * R / H))); th = ph + 2 * np.pi * np.arange(n) / n; return np.stack([c[0] + R * np.cos(th), c[1] + R * np.sin(th)], 1)
def chords(P):
    """each chord cut at the lattice lines: start, end, chord index, parameters of the ends"""
    out = []
    for k in range(len(P)):
        a, b = P[k], P[(k + 1) % len(P)]; t = [0., 1.]
        for d in (0, 1):
            lo, hi = sorted((a[d], b[d]))
            for g in range(int(np.ceil(lo)), int(np.floor(hi)) + 1):
                if abs(b[d] - a[d]) > 1e-14: t.append((g - a[d]) / (b[d] - a[d]))
        t = np.unique(np.clip(t, 0, 1))
        for t0, t1 in zip(t[:-1], t[1:]):
            if t1 - t0 > 1e-14: out.append((k, t0, t1))
    return out
def rate(L, P, tie):
    n = len(P); un = np.stack(L.at(P[:, 0], P[:, 1]), 1); ch = chords(P)
    if tie == 'l2':     # nearest chord-linear field along the edge
        M = np.zeros((n, n)); rh = np.zeros((n, 2))
        for k, t0, t1 in ch:
            a, b = P[k], P[(k + 1) % n]; l = np.linalg.norm(b - a); t = t0 + (t1 - t0) * GT; w = (t1 - t0) * l * GW; x = a[None] + t[:, None] * (b - a)[None]; u = np.stack(L.at(x[:, 0], x[:, 1]), 1); k1 = (k + 1) % n
            M[k, k] += w @ ((1 - t) ** 2); M[k1, k1] += w @ (t ** 2); M[k, k1] += w @ (t * (1 - t)); M[k1, k] += w @ (t * (1 - t)); rh[k] += (w * (1 - t)) @ u; rh[k1] += (w * t) @ u
        un = np.linalg.solve(M, rh)
    tot = 0.; ms = 0.; mn = 0.; ln = 0.
    for k, t0, t1 in ch:
        a, b = P[k], P[(k + 1) % n]; l = np.linalg.norm(b - a); nrm = np.array([b[1] - a[1], -(b[0] - a[0])]) / l; t = t0 + (t1 - t0) * GT; w = (t1 - t0) * l * GW; x = a[None] + t[:, None] * (b - a)[None]; u = np.stack(L.at(x[:, 0], x[:, 1]), 1); wv = (1 - t)[:, None] * un[k][None] + t[:, None] * un[(k + 1) % n][None]; d = (u - wv) @ nrm
        tot += w @ (.5 * (u ** 2).sum(1) * d); ms += w @ d ** 2; mn += w @ (u @ nrm) ** 2; ln += w.sum()
    return tot, np.sqrt(ms / mn)
def inside(P, x, y):
    c = np.zeros(x.shape, bool); n = len(P)
    for k in range(n):
        a, b = P[k], P[(k + 1) % n]; m = ((a[1] > y) != (b[1] > y)); xi = a[0] + (y - a[1]) * (b[0] - a[0]) / (b[1] - a[1] + 1e-300); c ^= m & (x < xi)
    return c
def energy(L, P, m=1600, foot=None):
    """brute: |field|^2 / 2 outside the polygon, midpoint rule on m x m points; foot = dt: the carried field sqrt(det) u(x - dt u(x))"""
    g = (np.arange(m) + .5) / m * 2 * L.n - L.n; tot = 0.; hh = (2 * L.n / m) ** 2
    for i in range(0, m, 200):
        x, y = np.meshgrid(g[i:i + 200], g, indexing='ij'); x = x.ravel(); y = y.ravel(); o = ~inside(P, x, y)
        if foot is None: u, v = L.at(x, y); tot += hh * np.sum(.5 * (u * u + v * v)[o])
        else:
            u, ux, uy, v, vx, vy = L.at(x, y, True); J = (1 - foot * ux) * (1 - foot * vy) - foot * foot * uy * vx; u2, v2 = L.at(x - foot * u, y - foot * v); tot += hh * np.sum(.5 * (J * (u2 * u2 + v2 * v2))[o])
    return tot
if __name__ == '__main__':
    rng = np.random.default_rng(int(sys.argv[1]) if len(sys.argv) > 1 else 0); res = []; KIND = sys.argv[2] if len(sys.argv) > 2 else 'smooth'; print(json.dumps(dict(field=KIND)))
    for H in (2., 1., .5, .25, .125, .0625):
        for tie in ('node', 'l2'):
            v = []; ms = []
            for s in range(16):
                c = rng.uniform(0, 1, 2); ph = rng.uniform(0, 6.3); L = Lat(c); P = poly(c, H, ph); K = energy(L, P, 400); r, m = rate(L, P, tie); v.append(r / K); ms.append(m)
            res.append(dict(H=H, tie=tie, mean=float(np.mean(v)), rms=float(np.sqrt(np.mean(np.square(v)))), lo=float(np.min(v)), hi=float(np.max(v)), mismatch=float(np.mean(ms)))); print(json.dumps(res[-1]), flush=True)
    # uniform field: the rate must be 0 (control of the code); and one finite step by brute quadrature
    c = np.array([.31, .77]); L = Lat(c); L.U[:] = 1.; L.V[:] = .3; print(json.dumps(dict(control='uniform field', rate=rate(L, poly(c, 1., .2), 'node')[0])))
    for H in (1., .5):
        for dt in (.2, .1, .05):
            L = Lat(c); P = poly(c, H, .2); un = np.stack(L.at(P[:, 0], P[:, 1]), 1); P1 = P + dt * un; m = 3200; K0 = energy(L, P, m); K1 = energy(L, P1, m, foot=dt); Kb = energy(L, P1, m); r = rate(L, P, 'node')[0]
            print(json.dumps(dict(H=H, dt=dt, brute_handover_per_dt_over_K=(K1 - K0) / dt / K0, rate_over_K=r / K0, no_transport_per_dt_over_K=(Kb - K0) / dt / K0, K=K0)), flush=True)
