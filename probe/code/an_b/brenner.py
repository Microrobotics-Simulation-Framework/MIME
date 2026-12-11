"""Brenner (1961): a sphere (radius 1) moving normal to a plane wall, Stokes flow.

lam(eps): the force series as printed in Zhang et al. arXiv:2307.05991 eq. (3.14) (coord_work/block3_refs/zhang2023/).
Field(eps): the velocity field, derived here (block3) from the bispherical Stokes stream function
  psi = (cosh xi - mu)^(-3/2) sum_n U_n(xi) V_n(mu),  V_n = C_{n+1}^{-1/2} = (P_{n-1} - P_{n+1}) / (2n + 1),
  U_n = a cosh(k1 xi) + b sinh(k1 xi) + c cosh(k2 xi) + d sinh(k2 xi), k1 = n - 1/2, k2 = n + 3/2,
with the wall (xi = 0) at rest (U_n = U_n' = 0) and the sphere (xi = alpha) translating with V = 1 along +z_B (away from the
wall): psi = rho^2/2 there with its xi-derivative. Brenner frame: wall z_B = 0, fluid z_B > 0, centre at z_B = d = 1 + eps.
Velocity convention: u_z = (1/rho) d psi/d rho, u_rho = -(1/rho) d psi/d z.  Checked by checks() against (3.14)."""
import math
import numpy as np


def lam(eps):
    a = math.acosh(1.0 + eps); s = 0.0; n = 1
    while True:
        num = 2 * math.sinh((2 * n + 1) * a) + (2 * n + 1) * math.sinh(2 * a)
        den = 4 * math.sinh((n + 0.5) * a) ** 2 - ((2 * n + 1) * math.sinh(a)) ** 2
        t = n * (n + 1) / ((2 * n - 1) * (2 * n + 3)) * (num / den - 1)
        s += t
        if (abs(t) < 1e-17 * abs(s) and n > 50) or (2 * n + 3) * a > 650:
            break
        n += 1
    return 4.0 / 3.0 * math.sinh(a) * s


def W(n, xi, c):
    """the sphere's data psi_V (cosh xi - mu)^(3/2) = (c^2/2)(1 - mu^2)(cosh xi - mu)^(-1/2) on V_n, and its xi-derivative
    [closed form of the Gegenbauer expansion; checked by quadrature in checks()]"""
    k1, k2 = n - 0.5, n + 1.5; f = c * c / math.sqrt(2.0) * n * (n + 1)
    return (f * (math.exp(-k1 * xi) / (2 * n - 1) - math.exp(-k2 * xi) / (2 * n + 3)),
            f * (-k1 * math.exp(-k1 * xi) / (2 * n - 1) + k2 * math.exp(-k2 * xi) / (2 * n + 3)))


class Field:
    def __init__(self, eps, tail=60.0):
        self.eps = eps; self.d = 1.0 + eps; self.al = al = math.acosh(self.d); self.c = c = math.sinh(al)
        self.N = N = int(math.ceil(tail / al)) + 5
        # U_n = A f1s + B f2s with f1 = cosh k1 xi - cosh k2 xi, f2 = sinh k1 xi - (k1/k2) sinh k2 xi, both scaled by 2 e^{-k2 al}
        self.A = np.zeros(N + 1); self.B = np.zeros(N + 1); self.res = 0.0; self.coef = np.zeros((N + 1, 4))
        for n in range(1, N + 1):
            k1, k2 = n - 0.5, n + 1.5
            F = self._fs(n, al)
            w, wp = W(n, al, c)
            M = np.array([[F[0], F[1]], [F[2], F[3]]]); x = np.linalg.solve(M, [w, wp])
            self.res = max(self.res, float(np.abs(M @ x - [w, wp]).max() / max(abs(w), abs(wp), 1e-300)))
            self.A[n], self.B[n] = x
            sc = 2 * math.exp(-k2 * al)                                  # unscaled a, b, c, d (for the force check)
            a_, b_ = x[0] * sc, x[1] * sc
            self.coef[n] = (a_, b_, -a_, -(k1 / k2) * b_)

    def _fs(self, n, xi):
        """f1, f2 and their xi-derivatives at xi, each times 2 e^{-k2 alpha} (no overflow for xi <= alpha)"""
        k1, k2 = n - 0.5, n + 1.5; al = self.al
        e = lambda k, s: np.exp(s * k * xi - k2 * al)                   # 2 e^{-k2 al} * (e^{s k xi})/2 * 2
        ch = lambda k: e(k, 1) + e(k, -1); sh = lambda k: e(k, 1) - e(k, -1)
        f1 = ch(k1) - ch(k2); f2 = sh(k1) - (k1 / k2) * sh(k2)
        f1p = k1 * sh(k1) - k2 * sh(k2); f2p = k1 * ch(k1) - k1 * ch(k2)
        return f1, f2, f1p, f2p

    def force_from_coef(self):
        """Stimson-Jeffery: F = (2 sqrt2 pi mu / c) sum (a + b + c + d); lam = F / (6 pi)"""
        s = self.coef[1:].sum()
        return 2 * math.sqrt(2) * math.pi / self.c * s / (6 * math.pi)

    def Psi(self, xi, mu):
        """sum U_n V_n (arrays)"""
        P0 = np.ones_like(mu); P1 = mu.copy(); Pm, Pc = P0, P1          # P_{n-1}, P_n
        out = np.zeros_like(mu)
        for n in range(1, self.N + 1):
            Pn1 = ((2 * n + 1) * mu * Pc - n * Pm) / (n + 1)             # P_{n+1}
            V = (Pm - Pn1) / (2 * n + 1)
            f1, f2, _, _ = self._fs(n, xi)
            out += (self.A[n] * f1 + self.B[n] * f2) * V
            Pm, Pc = Pc, Pn1
        return out

    def psi(self, rho, z):
        c = self.c
        xi = 0.5 * np.log((rho ** 2 + (z + c) ** 2) / (rho ** 2 + (z - c) ** 2))
        eta = np.arctan2(2 * c * rho, rho ** 2 + z ** 2 - c ** 2); mu = np.cos(eta)
        return (np.cosh(xi) - mu) ** -1.5 * self.Psi(xi, mu)

    def vel_B(self, rho, z, h=1e-4):
        """(u_rho, u_z) in the Brenner frame; 4th-order central differences of psi; on the axis by psi(s) = A s + B s^2, s = rho^2/2"""
        rho = np.asarray(rho, float); z = np.asarray(z, float); ur = np.zeros_like(rho); uz = np.zeros_like(rho)
        ax = rho < 1e-6; o = ~ax
        if o.any():
            r, zz = rho[o], z[o]; hr = np.minimum(h, 0.25 * r)
            dpr = (-self.psi(r + 2 * hr, zz) + 8 * self.psi(r + hr, zz) - 8 * self.psi(r - hr, zz) + self.psi(r - 2 * hr, zz)) / (12 * hr)
            dpz = (-self.psi(r, zz + 2 * h) + 8 * self.psi(r, zz + h) - 8 * self.psi(r, zz - h) + self.psi(r, zz - 2 * h)) / (12 * h)
            uz[o] = dpr / r; ur[o] = -dpz / r
        if ax.any():
            zz = z[ax]; s = 1e-6
            p1 = self.psi(np.full_like(zz, math.sqrt(2 * s)), zz); p2 = self.psi(np.full_like(zz, math.sqrt(4 * s)), zz)
            uz[ax] = (4 * p1 - p2) / (2 * s)
        return ur, uz

    def vel(self, X):
        """velocity at points X (n, 3) in block3's frame: sphere centre at 0, wall z = d, fluid z < d; z_B = d - z.
        The sphere moves with (0, 0, -1) (away from the wall)."""
        X = np.asarray(X, float); rho = np.hypot(X[:, 0], X[:, 1]); zB = self.d - X[:, 2]
        ur, uzB = self.vel_B(rho, zB)
        with np.errstate(invalid='ignore', divide='ignore'):
            cx = np.where(rho > 0, X[:, 0] / np.where(rho > 0, rho, 1), 0.0); cy = np.where(rho > 0, X[:, 1] / np.where(rho > 0, rho, 1), 0.0)
        return np.stack([ur * cx, ur * cy, -uzB], 1)



def checks():
    out = {}
    # the closed-form W_n against Gauss-Legendre quadrature of the orthogonality projection
    xg, wg = np.polynomial.legendre.leggauss(400); mx = 0.0
    for xi in (0.5, 1.0):
        c = 1.0
        for n in range(1, 9):
            P = [np.ones_like(xg), xg.copy()]
            for k in range(1, n + 1):
                P.append(((2 * k + 1) * xg * P[k] - k * P[k - 1]) / (k + 1))
            V = (P[n - 1] - P[n + 1]) / (2 * n + 1)
            proj = n * (n + 1) * (2 * n + 1) / 2 * np.sum(wg * (c * c / 2) * (np.cosh(xi) - xg) ** -0.5 * V)
            mx = max(mx, abs(proj - W(n, xi, c)[0]) / abs(W(n, xi, c)[0]))
    out['W_closed_vs_quad'] = mx
    rows = []
    for eps in (1e-3, 2.362e-3, 1e-2, 5.905e-2, 0.3, 1.0, 19.0):
        F = Field(eps); L = lam(eps); Lc = F.force_from_coef()
        # boundary data: wall (z_B = 0) and sphere (xi = alpha) at sample points
        t = np.linspace(0.05, 3.0, 7); u_w = F.vel_B(t, np.zeros_like(t))
        th = np.linspace(0.1, 3.0, 9); Xs = np.stack([np.sin(th), 0 * th, np.cos(th)], 1); us = F.vel(Xs)
        sph = float(np.abs(us - [0, 0, -1]).max())
        rows.append(dict(eps=eps, lam_series=L, lam_coef=Lc, rel=(Lc - L) / L, wall=float(np.abs(np.r_[u_w[0], u_w[1]]).max()),
                         sphere=sph, solve_res=F.res, N=F.N,
                         asym=(1 / eps + 0.2 * math.log(1 / eps) + 0.971264 - L) / L if eps < 0.1 else None,
                         far=(1 + 9 / 8 / (1 + eps) - L) / L if eps > 10 else None))
    out['rows'] = rows
    # divergence of the field at interior points (central differences in x, y, z)
    F = Field(0.05); P = np.array([[0.3, 0.1, 0.9], [1.2, -0.4, 0.2], [0.0, 0.5, -1.5], [2.0, 1.0, 0.5]]); h = 1e-4; dv = []
    for p in P:
        g = 0.0
        for k in range(3):
            e = np.zeros(3); e[k] = h
            g += (F.vel((p + e)[None])[0, k] - F.vel((p - e)[None])[0, k]) / (2 * h)
        dv.append(g)
    out['div'] = [float(x) for x in dv]
    return out


if __name__ == '__main__':
    import json, sys
    r = checks(); print(json.dumps(r, indent=1))
