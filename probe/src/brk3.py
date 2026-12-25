"""The lower side with an exact rule: the lid is replaced by a polygon that lies ABOVE it (a superset of the fluid), and the
integral of |dev S|^2 over that polygon region is exact for the biquadratic fields (Gauss, parts split where the polygon meets a lattice line).
So the value as solved is a floor of the true force up to rounding, with no re-integration.  Also: a kinked factor in the lid weight (test of the upper side)."""
import numpy as np, brk
PER = brk.PER


class Poly:
    def __init__(s, geo, n, K, side=+1):
        assert geo.kind == 'sin'
        s.base = geo; s.nseg = n * K; s.seg = PER / s.nseg; s.X = np.arange(s.nseg + 1) * s.seg
        k = 2 * np.pi * geo.m / PER; d = geo.g0 * abs(geo.eps) * k * k * s.seg ** 2 / 8
        s.G = geo.g(s.X)[0] + side * d * (1 + 1e-9); s.gmax = s.G.max(); s.g0 = geo.g0; s.m = geo.m; s.kind = 'poly'

    def g(s, x):
        i = np.minimum((x / s.seg).astype(int), s.nseg - 1); sl = (s.G[i + 1] - s.G[i]) / s.seg
        return s.G[i] + sl * (x - s.X[i]), sl, 0 * x

    def breaks(s): return list(s.X[:-1])

    def crossings(s, y0, hy):
        out = []
        for i in range(s.nseg):
            a, b = s.G[i], s.G[i + 1]
            if a == b: continue
            for l in range(int(np.floor((min(a, b) - y0) / hy)), int(np.ceil((max(a, b) - y0) / hy)) + 1):
                yl = y0 + l * hy
                if min(a, b) < yl < max(a, b): out.append(s.X[i] + (yl - a) / (b - a) * s.seg)
        return out


def lower_exact(geo, n, hy=None, y0=0.0, K=4, check=True):
    hy = PER / n if hy is None else hy; pg = Poly(geo, n, K)
    Q = brk.quad(pg, n, hy, y0, 1, 6, 4, xb=pg.crossings(y0, hy))
    A, Fc, f0 = brk.lower_rows(pg, Q); u, val = brk.lsq(A, Fc, f0)
    out = dict(n=n, hy=hy, y0=y0, K=K, Lx=1 / val, area_over=float(Q['w'].sum() / (geo.g0 * PER) - 1))
    Q2 = brk.quad(pg, n, hy, y0, 3, 8, 6, xb=pg.crossings(y0, hy)); out['Lx2'] = 1 / brk.value(*brk.lower_rows(pg, Q2), u)   # the same integral by a richer rule: must agree to rounding
    if check:   # the same field on the true region with a fine rule: must be >= Lx (a smaller region)
        if (pg.gmax - y0) // hy == (geo.gmax - y0) // hy:
            Qc = brk.quad(geo, n, hy, y0, 32, 6, 10); out['Ltrue'] = 1 / brk.value(*brk.lower_rows(geo, Qc), u)
    return out
