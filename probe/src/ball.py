"""Exact control: soft ball (radius 1, stiffness lam) in the middle of a closed ball of water (radius 3); push, spin, stretch at rest and push in dense water.
Forces per volume inside: push e/V, spin SPIN_Z x/V, stretch E x/V (V the ball's volume). usage: ball.py METHOD ORDER HOUT HIN LAM AL"""
import sys
import numpy as np
R = 3.; V = 4 * np.pi / 3


def exact(lam, al=0.):
    """work of each load on its answer: unknown amplitudes of closed fields, joined by speed and traction at r = 1, speed 0 at r = R.
    Fields u = a(r) e + b(r) (e.x) x, pressure q(r) (e.x); found by a small linear system"""
    import mpmath as mp; mp.mp.dps = 40; lam, al = mp.mpf(lam), mp.mpf(al); F = 1 / (mp.mpf(4) * mp.pi / 3); d = mp.diff
    def traction(f, nu):                       # sigma n = (t e + s (e.n) n): from grad u of a e + b (e.x) x
        a, b, q = f; return lambda r: (nu * (d(a, r) + b(r) * r), nu * (d(a, r) + b(r) * r + 2 * r * r * d(b, r) + 2 * r * b(r)) - q(r) * r)
    def fields(nu, inside):
        one = (lambda r: mp.mpf(1), lambda r: mp.mpf(0), lambda r: -al)
        dip = (lambda r: r ** -3, lambda r: -3 * r ** -5, lambda r: -al * r ** -3)
        if al == 0:
            grow = (lambda r: 2 * r * r, lambda r: mp.mpf(-1), lambda r: 10 * nu); sto = (lambda r: 1 / r, lambda r: r ** -3, lambda r: 2 * nu * r ** -3); return [one, grow] if inside else [one, grow, sto, dip]
        k = mp.sqrt(al / nu); zero = lambda r: mp.mpf(0)
        def helm(sg, r0):
            f = (lambda r: mp.sinh(k * r) / r / mp.exp(k * r0)) if sg == 0 else (lambda r: mp.exp(sg * k * (r - r0)) / r)
            f1 = lambda r: d(f, r); f2 = lambda r: k * k * f(r) - 2 * f1(r) / r           # Helmholtz: f'' = k^2 f - 2 f'/r
            return (lambda r: f1(r) / r - k * k * f(r), lambda r: (f2(r) - f1(r) / r) / r ** 2, zero)
        return [one, helm(0, 1)] if inside else [one, dip, helm(1, mp.mpf(R)), helm(-1, 1)]
    I, O = fields(lam, True), fields(mp.mpf(1), False); M = mp.zeros(6, 6); b = mp.zeros(6, 1)
    for j, (f, sg, nu) in enumerate([(f, 1, lam) for f in I] + [(f, -1, mp.mpf(1)) for f in O]):
        t = traction(f, nu)(mp.mpf(1)); M[0, j], M[1, j], M[2, j], M[3, j] = sg * f[0](mp.mpf(1)), sg * f[1](mp.mpf(1)), sg * t[0], sg * t[1]
        if sg < 0: M[4, j], M[5, j] = f[0](mp.mpf(R)), f[1](mp.mpf(R))
    b[3] = F                                   # the even force F e is carried by the pressure F (e.x) inside: traction -F (e.n) n moved to the right
    c = mp.lu_solve(M, b); a = lambda r: sum(c[j] * I[j][0](r) for j in range(2)); bb = lambda r: sum(c[j] * I[j][1](r) for j in range(2))
    out = {'push': float(F * mp.quad(lambda r: 4 * mp.pi * r * r * (a(r) + bb(r) * r * r / 3), [0.001, .5, .9, 1]))}
    if al == 0:                                # spin: u = g w x x; inside g = A - F r^2/(10 lam), outside B (1/r^3 - 1/R^3); couple: g' continuous times nu
        B = F / 15; A = B * (1 - mp.mpf(R) ** -3) + F / (10 * lam); out['spin'] = float(F * mp.quad(lambda r: 8 * mp.pi / 3 * r ** 4 * (A - F * r * r / (10 * lam)), [0, 1]))
        # stretch: u = a(r) E x + b(r) (x.E x) x, pressure q(r) x.E x
        nu = 1; r1 = mp.mpf(1); G = lambda nu: [(lambda r: mp.mpf(1), lambda r: mp.mpf(0), lambda r: mp.mpf(0)), (lambda r: 5 * r * r, lambda r: mp.mpf(-2), lambda r: 21 * nu * mp.mpf(1))]
        Dc = [(lambda r: mp.mpf(0), lambda r: r ** -5, lambda r: 2 * r ** -5), (lambda r: 2 * r ** -5, lambda r: -5 * r ** -7, lambda r: mp.mpf(0))]
        def tr(f, nu, r): a, b, q = f; return nu * (2 * a(r) / r + d(a, r) + 2 * b(r) * r) * r, nu * (d(a, r) * r + 2 * r ** 3 * d(b, r) + 4 * b(r) * r * r) - q(r) * r * r
        M = mp.zeros(6, 6); b = mp.zeros(6, 1)
        for j, (f, sg, n) in enumerate([(f, 1, lam) for f in G(lam)] + [(f, -1, mp.mpf(1)) for f in G(mp.mpf(1)) + Dc]):
            t = tr(f, n, r1); M[0, j], M[1, j], M[2, j], M[3, j] = sg * f[0](r1), sg * f[1](r1), sg * t[0], sg * t[1]
            if sg < 0: M[4, j], M[5, j] = f[0](mp.mpf(R)), f[1](mp.mpf(R))
        b[3] = F / 2; c = mp.lu_solve(M, b); g = G(lam); E2 = 6; a = lambda r: sum(c[j] * g[j][0](r) for j in range(2)); bb = lambda r: sum(c[j] * g[j][1](r) for j in range(2))
        out['stretch'] = float(F * mp.quad(lambda r: 4 * mp.pi * r * r * E2 * (a(r) * r * r / 3 + bb(r) * r ** 4 * 2 / 15), [0, 1]))
    return out


if __name__ == '__main__':
    from netgen.occ import *
    from ngsolve import Mesh, Integrate, CF, x, y, z, dx
    import solve, shapes, json
    meth, k, ho, hi, lam, al = sys.argv[1], int(sys.argv[2]), *map(float, sys.argv[3:7]); ex = exact(lam, al)
    b = Sphere((0, 0, 0), 1); w = Sphere((0, 0, 0), R); w.faces.name = 'wall'; b.faces.name = 'skin'; w = w - b; w.mat('water'); b.mat('ball'); b.faces.maxh = hi; b.maxh = hi
    m = Mesh(OCCGeometry(Glue([w, b])).GenerateMesh(maxh=ho, **solve.layers(False))); m.Curve(k); o = np.zeros(3)
    L = dict(push=[(['ball'], np.eye(3)[2], shapes.Z3, o, V)], spin=[(['ball'], o, shapes.SPIN_Z, o, V)], stretch=[(['ball'], o, shapes.STRETCH, o, V)]); L = {g: L[g] for g in ex}
    C, K, D, info = solve.run(m, [('water', 1.), ('ball', lam)], {g: solve.load_cf(m, p) for g, p in L.items()}, al, [(list(L), None)], meth, k)
    print(' '.join(sys.argv[1:]), {g: (round(ex[g], 8), f'{C[i, i] / ex[g] - 1:+.2e}') for i, g in enumerate(L)}, json.dumps(info), flush=True)
