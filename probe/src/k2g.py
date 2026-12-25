"""Least-|grad w|^2 choice (k2c.py has least |w|^2) of the stream function's constant for one moving disc among fixed plane walls,
then the midpoint rule's limit with it (see k2.limit). Kinematics only."""
import sys, json
import numpy as np
import k2

def scene(name, g):
    R = 1.0; box = [k2.Wall((-6, 0), (1, 0)), k2.Wall((6, 0), (-1, 0))]
    top = dict(slide=8.0, chan=2 * R + 2 * g, off=2 * R + 4 * g)[name]
    return [k2.Disc((0, R + g), R, (1, 0)), k2.Wall((0, 0), (0, 1)), k2.Wall((0, top), (0, -1))] + box

NU = 160
def grad(fun, x):
    e = 1e-30
    return np.stack([fun(x + np.array([1j * e, 0])).imag / e, fun(x + np.array([0, 1j * e])).imag / e], -1)

def cstar(B, nth=3000, nu=NU):
    d = B[0]; d.mid(0.0)
    # rays from the face to the first wall; angles crowded where the ray is short
    th0 = np.linspace(0, 2 * np.pi, 20001)[:-1]
    def length(th):
        e = np.stack([np.cos(th), np.sin(th)], -1); p = d.c + d.R * e
        L = np.full(len(th), np.inf)
        for b in B[1:]:
            dist = (p - b.p) @ b.n; rate = -(e @ b.n)
            L = np.where(rate > 1e-12, np.minimum(L, dist / np.where(rate > 1e-12, rate, 1)), L)
        return e, p, L
    _, _, L0 = length(th0)
    cdf = np.cumsum(1 / np.sqrt(L0)); cdf = cdf / cdf[-1]
    th = np.interp((np.arange(nth) + 0.5) / nth, cdf, th0)
    dth = np.gradient(th)
    e, p, L = length(th)
    u = (np.arange(nu) + 0.5) / nu
    x = p[:, None, :] + (L[:, None] * u[None, :])[..., None] * e[:, None, :]
    r = d.R + L[:, None] * u[None, :]
    wq = (r * L[:, None] * dth[:, None] / nu).ravel(); x = x.reshape(-1, 2)
    U, om = d.U.copy(), d.om
    g = min(float(b.dist(d.c[None, :])[0]) for b in B[1:]) - d.R; de = 1e-5 * g
    ok = (r - d.R > 3 * de).ravel(); x = x[ok]; wq = wq[ok]
    J = lambda: k2.Dw(B, x, de).reshape(len(x), 4)
    d.cc = 0.0; g1 = J()                            # share x psi_1
    d.U = 0 * U; d.om = 0.0; d.cc = 1.0; g0 = J()   # share alone
    d.U, d.om, d.cc = U, om, 0.0
    return float(-(wq * (g1 * g0).sum(-1)).sum() / (wq * (g0 * g0).sum(-1)).sum()), float(wq.sum())

def limit(B, g, rng):
    out = None
    for s in np.geomspace(0.002, 8.0, 73):
        dt = s * g
        x = k2.sample(B, g, dt, rng)
        det, J = k2.detD(B, x, dt, 1e-5 * g)
        D = 1 + (dt / 2) ** 2 * det
        if D.min() <= 0:
            return float(s), float(np.abs(k2.w(B, x)).max())
        out = float(np.abs(k2.w(B, x)).max())
    return None, out

if __name__ == '__main__':
    rng = np.random.default_rng(5); res = []
    for name in ('slide', 'chan', 'off'):
        for g in (0.1, 0.03, 0.01):
            B = scene(name, g)
            c, area = cstar(B); c2 = cstar(B, 1500, 80)[0]
            row = dict(case=name, g=g, c=c, c_coarse=c2, area=area)
            for tag, cc in (('c0', 0.0), ('cstar', c)):
                B[0].cc = cc
                row[tag] = limit(B, g, rng)
            res.append(row); print(row, flush=True)
    json.dump(res, open(sys.argv[1], 'w'))
