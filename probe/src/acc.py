"""accuracy at rest.  args: mode seed0 count forms out
mode drag: a square or triangle body at random poses in a 12 x 12 box, one refined region; steady drag at H = 1, 1/2, 1/4 (weight's cap delta fixed at 1)
mode exact: a half-plane wall through a 4 x 4 box with a refined region, polynomial solution u = curl(d^2 B^2), p = 0: energy error"""
import sys, json, time, numpy as np
from bf import *

Q = Quad(8)


def mesh(N, r, H):
    """box N x N physical, coarse cell H, region r (physical) refined once"""
    n = int(round(N / H)); s = int(round(1 / H))
    return Mesh(n, n, [tuple(int(v * s) for v in r)], H)


class Psi1Mesh(Mesh):
    pass


def drag(seed, forms, body=None):
    rg = np.random.default_rng(seed)
    tri = seed % 2
    ang, off = ((np.array([0.1, 2.3, 4.4]), np.array([0.7, 0.7, 0.7])) if tri else (np.pi / 2 * np.arange(4), np.full(4, 1.1)))
    if body == 'gon':
        ang, off = 2 * np.pi / 16 * np.arange(16), np.full(16, 1.2)
    ang = ang + rg.random() * 2 * np.pi; c = np.array([5.5, 5.5]) + rg.random(2)
    th = rg.random() * 2 * np.pi; U = np.array([np.cos(th), np.sin(th)])
    r = dict(seed=seed, body=body or ('tri' if tri else 'square'))
    for f in forms:
        for H in (1.0, 0.5, 0.25, 0.125):
            if H == 0.125 and f == "B":
                continue
            me = mesh(12, (3, 3, 6, 6), H)
            # lift: the same physical function on every lattice: the coarse one's nodal rule in units of 1
            x, y = me.xy[:, 0] * me.q, me.xy[:, 1] * me.q
            g = lambda v: np.minimum(np.minimum(v, 12 - v), 1.0)
            me.psi = g(x) * (2 - g(x)) * g(y) * (2 - g(y)); me.psil = np.stack([me.T[n] @ me.psi[me.Tid[n]] for n in range(me.nl)])
            me.psi1 = (np.abs(me.psil - 1) < 1e-14).all(1)
            S = Sys(Pose(me, [polybody(c, ang, off)], 1.0, f), Q, {})
            F = S.drag(U)[0]
            r['%s_%g' % (f, H)] = float(-F @ U); r['%s_%g_n' % (f, H)] = S.nk
    return r


def poly(c, X, d):
    """value/derivative helpers for 1-D polynomials (numpy order)"""
    p = np.poly1d(c)
    for _ in range(d):
        p = p.deriv()
    return p(X)


def exact(seed, forms, Hs=(1.0, 0.5, 0.25)):
    rg = np.random.default_rng(seed)
    th = rg.random() * 2 * np.pi; n = np.array([np.cos(th), np.sin(th)]); c = np.array([2.0, 2.0]) + (rg.random(2) - 0.5)
    b = np.poly([0, 0, 4, 4]) / 16.0                               # (x (4 - x))^2 / 16
    P = [np.poly1d(b)]
    for _ in range(4): P.append(P[-1].deriv())
    a0 = -(n @ c)
    def phi(i, j, x, y):
        """d_x^i d_y^j of d^2 P(x) P(y), d = a0 + n.x"""
        from math import comb
        d = a0 + n[0] * x + n[1] * y; s = 0
        for k in range(min(i, 2) + 1):
            for l in range(min(j, 2 - k) + 1):
                m = k + l
                D = (d * d, 2 * d, 2.0)[m] * n[0] ** k * n[1] ** l
                s = s + comb(i, k) * comb(j, l) * D * P[i - k](x) * P[j - l](y)
        return s
    load = lambda x, y: (-(phi(2, 1, x, y) + phi(0, 3, x, y)), phi(3, 0, x, y) + phi(1, 2, x, y))     # -lap u, u = (phi_y, -phi_x)
    r = dict(seed=seed)
    for H in Hs:
        me = mesh(4, (1, 1, 3, 3), H)
        for f in forms:
            p = Pose(me, [(np.array([a0]), n[None])], 1.0, f); S = Sys(p, Q, {}, load)
            v, lam = S.solve(S.F, np.zeros(3 * me.nl)); vv = v.reshape(-1, 2)
            err = nrm = 0.0; ediv = 0.0
            for k in np.where(p.wet)[0]:
                h = me.hc[k]
                Z = p.geo[k] if not p.far[k] else [(np.array([[0, 0], [h, 0], [h, h], [0, h]], float), [np.array([1.0, 0, 0])])]
                Z = split(Z, p.blines(k)); x, y, wq, ix = Q.pts(Z); w, wx, wy = weight(Z, ix, x, y)
                V, GX, GY = p.local(k, x, y); T, ids = p.gather(k); co = T @ vv[ids]
                ux = (V * wx[:, None] + GX * w[:, None]) @ co; uy = (V * wy[:, None] + GY * w[:, None]) @ co
                X, Y = x + me.i0[k, 0] * me.q, y + me.i0[k, 1] * me.q
                e = [[phi(1, 1, X, Y), phi(0, 2, X, Y)], [-phi(2, 0, X, Y), -phi(1, 1, X, Y)]]
                a, b_, c_ = ux[:, 0] - e[0][0], uy[:, 1] - e[1][1], uy[:, 0] + ux[:, 1] - e[0][1] - e[1][0]
                err += wq @ (2 * a * a + 2 * b_ * b_ + c_ * c_)
                nrm += wq @ (2 * e[0][0] ** 2 + 2 * e[1][1] ** 2 + (e[0][1] + e[1][0]) ** 2)
            r['%s_%g' % (f, H)] = float(np.sqrt(err / nrm)); r['%s_%g_n' % (f, H)] = S.nk
            r['%s_%g_E' % (f, H)] = float(S.F @ v / nrm - 1)
    return r


if __name__ == '__main__':
    mode, s0, cnt, forms, out = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), sys.argv[4].split(','), sys.argv[5]
    R = []
    for s in range(s0, s0 + cnt):
        t = time.time(); R.append(drag(s, forms, 'gon') if mode == 'gon' else (drag if mode == 'drag' else exact)(s, forms)); print({k: (round(v, 8) if isinstance(v, float) else v) for k, v in R[-1].items()}, '%.0f s' % (time.time() - t), flush=True)
        json.dump(R, open(out, 'w'))
