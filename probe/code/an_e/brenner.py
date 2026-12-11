#!/usr/bin/env python3
"""wt3: the reference for SYN90's T3, a sphere (radius a = 1) translating normal to a plane wall, gap h = eps a.
- lam_series(eps): Brenner's series as printed in Avni, Komura and Andelman, arXiv:2012.07070 eq. (9) (citing Brenner,
  Chem. Eng. Sci. 16, 242, 1961; the original not opened): F = 6 pi mu a U lam, lam = (4/3) sinh z sum_n n(n+1)/((2n-1)(2n+3))
  [(2 sinh((2n+1)z) + (2n+1) sinh 2z) / (4 sinh^2((n+1/2)z) - (2n+1)^2 sinh^2 z) - 1], z = arccosh(1 + eps).
- Field: my own Stimson-Jeffery solution in bispherical coordinates (plane xi = 0, sphere xi = al, c = a sinh al), the
  stream function psi = D^-3/2 sum_n U_n(xi) C_{n+1}^{-1/2}(mu), D = cosh xi - mu, mu = cos eta, the four constants of each U_n
  from U_n = U_n' = 0 on the plane and U_n = U G_n, U_n' = U G_n' on the sphere, G_n the expansion of rho^2 D^{3/2} / 2.
  Its force (2 sqrt2 pi mu / c) sum (A + B + C + D) is checked against lam_series, its velocity against the sphere's and the
  plane's data, and the expansion G_n against the function it expands.
- Shape correction (the reference on the declared skin): to first order in the skin's radial departure delta (into the fluid
  positive), dF = (mu / U) int_S delta |d_n u'|^2 dS (Hadamard; u' = u - U, the wall shear), checked against dF/da at fixed
  centre height from lam_series. Exact to first order for the unbounded problem; see the driver for R's own problem.
Coordinates: Brenner's z is the height above the plane, rho the distance from the axis; the sphere moves at U e_z (away from
the wall for U > 0). numpy only."""
import numpy as np


def lam_series(eps, nmax=None):
    z = np.arccosh(1.0 + eps); N = nmax or int(60 / z) + 20; n = np.arange(1, N + 1, dtype=float)
    # in scaled form: divide numerator and denominator by e^{(2n+1) z} where large
    num = 2 * np.sinh((2 * n + 1) * z) + (2 * n + 1) * np.sinh(2 * z)
    den = 4 * np.sinh((n + 0.5) * z) ** 2 - (2 * n + 1) ** 2 * np.sinh(z) ** 2
    t = n * (n + 1) / ((2 * n - 1) * (2 * n + 3)) * (num / den - 1.0)
    return float(4.0 / 3.0 * np.sinh(z) * t.sum()), float(abs(t[-1]) / abs(t.sum()))


def legendre(mu, N):
    """P_0..P_N and P'_0..P'_N at mu (array), by recurrence"""
    mu = np.asarray(mu, float); P = np.zeros((N + 1,) + mu.shape); dP = np.zeros_like(P); P[0] = 1.0
    if N >= 1:
        P[1] = mu; dP[1] = 1.0
    for k in range(1, N):
        P[k + 1] = ((2 * k + 1) * mu * P[k] - k * P[k - 1]) / (k + 1); dP[k + 1] = dP[k - 1] + (2 * k + 1) * P[k]
    return P, dP


class Brenner:
    def __init__(self, eps, U=1.0, mu=1.0, N=None):
        self.eps, self.U, self.mu = float(eps), float(U), float(mu)
        al = np.arccosh(1.0 + eps); self.al = al; self.c = c = np.sinh(al); self.N = N = N or int(45 / al) + 20
        n = np.arange(1, N + 1, dtype=float); self.n = n; k, m = n - 0.5, n + 1.5
        K = c * c / np.sqrt(2) * n * (n + 1)
        G = lambda x: K * (np.exp(-k * x) / (2 * n - 1) - np.exp(-m * x) / (2 * n + 3))                   # noqa: E731
        dG = lambda x: K * (-k * np.exp(-k * x) / (2 * n - 1) + m * np.exp(-m * x) / (2 * n + 3))         # noqa: E731
        self.G, self.dG = G, dG
        self.k, self.m = k, m
        # the plane's two conditions leave U_n = A g1 + B g2, g1 = e^{-m al} (cosh k xi - cosh m xi), g2 = e^{-m al} (sinh k xi
        # - (k / m) sinh m xi) (scaled so that no exponent is positive on [0, al]); the sphere's two conditions fix A, B
        g, dg, _ = self._g(np.array([al]))
        co = np.zeros((N, 2))
        for i in range(N):
            co[i] = np.linalg.solve(np.array([[g[0][i, 0], g[1][i, 0]], [dg[0][i, 0], dg[1][i, 0]]]), [U * G(al)[i], U * dG(al)[i]])
        self.co = co
        # Stimson and Jeffery's force, (2 sqrt2 pi mu / c) sum (A + B + C + D) in the unscaled constants: A + C = 0 and
        # B + D = B (1 - k / m) = 2 B / m, B = B_scaled e^{-m al}
        self.F_sj = float(2 * np.sqrt(2) * np.pi * mu / c * (co[:, 1] * np.exp(-m * al) * 2 / m).sum())

    def _g(self, xi):
        xi = np.asarray(xi, float)[None]; k, m, al = self.k[:, None], self.m[:, None], self.al
        e1, e2, e3, e4 = np.exp(k * xi - m * al), np.exp(-k * xi - m * al), np.exp(m * xi - m * al), np.exp(-m * xi - m * al)
        g1 = 0.5 * (e1 + e2 - e3 - e4); g2 = 0.5 * (e1 - e2) - 0.5 * (k / m) * (e3 - e4)
        d1 = 0.5 * k * (e1 - e2) - 0.5 * m * (e3 - e4); d2 = 0.5 * k * (e1 + e2) - 0.5 * k * (e3 + e4)
        s1 = 0.5 * k * k * (e1 + e2) - 0.5 * m * m * (e3 + e4); s2 = 0.5 * k * k * (e1 - e2) - 0.5 * k * m * (e3 - e4)
        return (g1, g2), (d1, d2), (s1, s2)

    def Un(self, xi):
        """U_n(xi), U_n'(xi), U_n''(xi): arrays (N, npts)"""
        g, d, s = self._g(xi); A, B = self.co[:, 0][:, None], self.co[:, 1][:, None]
        return A * g[0] + B * g[1], A * d[0] + B * d[1], A * s[0] + B * s[1]

    def to_bisph(self, z, rho):
        """(xi, eta) of points at height z > 0 above the plane, distance rho from the axis"""
        c = self.c; w = (z + 1j * rho)
        # z + i rho = i c cot((eta + i xi)/2)  <=>  (eta + i xi) = 2 arccot((z + i rho)/(i c))
        s = 2 * np.arctan(1j * c / w)            # arccot(x) = arctan(1/x); 1/((z + i rho)/(i c)) = i c / (z + i rho)
        eta = np.real(s); xi = np.imag(s)
        eta = np.where(eta < 0, eta + 2 * np.pi, eta)
        return xi, eta

    def velocity(self, z, rho):
        """u_z, u_rho at (z, rho); arrays"""
        z = np.asarray(z, float); rho = np.asarray(rho, float); xi, eta = self.to_bisph(z, rho)
        mu_ = np.cos(eta); se = np.sin(eta); D = np.cosh(xi) - mu_; c = self.c
        P, dP = legendre(mu_, self.N + 1); nn = self.n[:, None]
        u, du, _ = self.Un(xi)
        S0 = (u * dP[1:self.N + 1] / (nn * (nn + 1))).sum(0); S1 = (du * dP[1:self.N + 1] / (nn * (nn + 1))).sum(0)
        S2 = (u * P[1:self.N + 1]).sum(0)
        X = -1.5 * D ** -2.5 * np.sinh(xi) * S0 + D ** -1.5 * S1
        Y = -1.5 * D ** -2.5 * se ** 2 * S0 + D ** -1.5 * S2
        A_ = 1 - np.cosh(xi) * mu_
        uz = D * (-np.sinh(xi) * se ** 2 * X - A_ * Y) / c ** 2
        ur = -D * se * (A_ * X - np.sinh(xi) * Y) / c ** 2
        return uz, ur

    def psi(self, z, rho):
        xi, eta = self.to_bisph(np.asarray(z, float), np.asarray(rho, float)); mu_ = np.cos(eta); D = np.cosh(xi) - mu_
        P, dP = legendre(mu_, self.N + 1); nn = self.n[:, None]; u, _, _ = self.Un(xi)
        return D ** -1.5 * np.sin(eta) ** 2 * (u * dP[1:self.N + 1] / (nn * (nn + 1))).sum(0)

    def wall_shear2(self, th, s=None):
        """|d_n u'|^2 on the sphere at polar angle th from the axis's wall side (th = 0 the point nearest the wall), by a
        one-sided second-order difference of the field along the outward normal (u' = u - U e_z is 0 on the sphere)"""
        th = np.asarray(th, float); s = s or 1e-4 * min(self.eps, 1.0); d = 1.0 + self.eps
        nz, nr = -np.cos(th), np.sin(th)                   # outward normal of the sphere (into the fluid)
        out = []
        for h in (s, 2 * s):
            uz, ur = self.velocity(d + (1 + h) * nz, (1 + h) * nr); out.append(np.stack([uz - self.U, ur]))
        g = (4 * out[0] - out[1]) / (2 * s)
        return (g ** 2).sum(0)


def stokes_free(X, U=1.0, a=1.0):
    """the unbounded translating sphere (centre 0, velocity U e_x), at points X (n x 3): u = U [3a/4r (I + xx/r^2) + a^3/4r^3 (I - 3xx/r^2)] e_x"""
    r = np.linalg.norm(X, axis=1); xh = X / r[:, None]; e = np.array([1.0, 0, 0])
    xe = xh @ e
    return U * ((0.75 * a / r + 0.25 * a ** 3 / r ** 3)[:, None] * e[None] + ((0.75 * a / r - 0.75 * a ** 3 / r ** 3) * xe)[:, None] * xh)


def checks(eps_list=(0.001, 0.0027, 0.01, 0.05, 0.1, 0.26, 0.6, 1.0, 3.0, 30.0)):
    """the source against its limits and my own solution; returns records"""
    recs = []
    for e in eps_list:
        lam, tail = lam_series(e); br = Brenner(e)
        lub = 1 / e + 0.2 * np.log(1 / e) + 0.971264           # Cox and Brenner (1967) inner expansion [memory: not opened]
        d = 1 + e; far = 1 + 9 / (8 * d)                       # Lorentz's first reflection [memory]
        # the field against its data: on the sphere (u = U e_z) and on the plane (u = 0)
        th = np.linspace(0.01, np.pi - 0.01, 41); uz, ur = br.velocity(d - np.cos(th), np.sin(th))
        rp = np.linspace(0.0, 5.0, 41); pz, pr = br.velocity(np.full_like(rp, 1e-12), rp)
        # G_n against the function it expands: rho^2 D^{3/2} / 2 = c^2 sin^2 eta D^{-1/2} / 2
        xi0, eta0 = 0.7 * br.al, np.linspace(0.1, 3.0, 7); mu0 = np.cos(eta0); P, dP = legendre(mu0, br.N + 1); nn = br.n[:, None]
        lhs = 0.5 * br.c ** 2 * np.sin(eta0) ** 2 * (np.cosh(xi0) - mu0) ** -0.5
        rhs = (br.G(xi0)[:, None] * np.sin(eta0) ** 2 * dP[1:br.N + 1] / (nn * (nn + 1))).sum(0)
        recs.append(dict(eps=e, lam=lam, tail=tail, lam_sj=br.F_sj / (6 * np.pi), sj_rel=abs(abs(br.F_sj) / (6 * np.pi) / lam - 1),
                         lam_eps=lam * e, lub=lub, lub_rel=lam / lub - 1, far=far, far_rel=lam / far - 1,
                         sphere_bc=float(max(np.abs(uz - 1).max(), np.abs(ur).max())), plane_bc=float(max(np.abs(pz).max(), np.abs(pr).max())),
                         G_rel=float(np.abs(rhs / lhs - 1).max()), N=br.N))
    return recs


def hadamard_check(eps, da=1e-6):
    """dF/da at fixed centre height d = 1 + eps (lam_series), against (mu/U) int delta |d_n u'|^2 dS, delta = da uniform"""
    d = 1 + eps; Fp = 6 * np.pi * (1 + da) * lam_series(d / (1 + da) - 1)[0]; Fm = 6 * np.pi * (1 - da) * lam_series(d / (1 - da) - 1)[0]
    dFda = (Fp - Fm) / (2 * da)
    br = Brenner(eps); x, w = shear_rule(eps); I = (br.wall_shear2(x) * 2 * np.pi * np.sin(x) * w).sum()
    return dict(eps=eps, dFda_series=dFda, hadamard=float(I), rel=float(I / dFda - 1))


def shear_rule(eps, nq=400):
    """a quadrature rule in th on [0, pi], graded towards th = 0 (the film) by th = pi s^2"""
    g, w = np.polynomial.legendre.leggauss(nq); s = 0.5 * (g + 1); w = 0.5 * w
    # split [0, pi] at the footprint: [0, 6 sqrt(2 eps)] and the rest
    t1 = min(6 * np.sqrt(2 * eps), 1.0)
    x = np.r_[t1 * s, t1 + (np.pi - t1) * s]; ww = np.r_[t1 * w, (np.pi - t1) * w]
    return x, ww


if __name__ == '__main__':
    import json, sys
    out = dict(checks=checks(), hadamard=[hadamard_check(e) for e in (0.003, 0.01, 0.05, 0.26, 1.0)])
    for r in out['checks']:
        print('eps %-7g lam %.10g tail %.1e | SJ rel %.1e | lam*eps %.5f lub_rel %+.2e far_rel %+.2e | bc sphere %.1e plane %.1e | G %.1e N %d'
              % (r['eps'], r['lam'], r['tail'], r['sj_rel'], r['lam_eps'], r['lub_rel'], r['far_rel'], r['sphere_bc'], r['plane_bc'], r['G_rel'], r['N']))
    for r in out['hadamard']:
        print('hadamard eps %g: dF/da %.8g, int %.8g, rel %+.2e' % (r['eps'], r['dFda_series'], r['hadamard'], r['rel']))
    if len(sys.argv) > 1:
        json.dump(out, open(sys.argv[1], 'w'), indent=1)
