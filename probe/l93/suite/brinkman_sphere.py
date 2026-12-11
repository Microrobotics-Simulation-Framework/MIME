"""hk (wave 84): the exact field of a sphere (radius a, centre c) translating with velocity e_mode through unbounded fluid at rest, for
the step's equation  s u - mu Lap u + grad p = 0,  div u = 0,  u = e_mode on |x - c| = a,  u -> 0 at infinity  (s > 0).

Derived here (the record's section 2): u = grad(U . grad g) - lam^2 U f_A, g = f_A + f_B, lam = sqrt(s / mu),
  f_A = E exp(-lam (r - a)) / r  (Yukawa: Lap f_A = lam^2 f_A, so its part is a homogeneous solution with no pressure),
  f_B = -B / r                    (harmonic: the potential dipole, carried by p = -s U . grad f_B),
  E = -3 a / (2 lam^2),  B = -(a / (2 lam^2)) (lam^2 a^2 + 3 lam a + 3)   (the two no-slip conditions at r = a).
The drag on the body, F = 6 pi mu a U (1 + lam a + lam^2 a^2 / 9) (Landau & Lifshitz, Fluid Mechanics, section 24 problem 5, with
-i omega rho -> s), is checked by `selfcheck` against the traction of this field, not assumed."""
import numpy as np


def coeffs(lam, a=1.0):
    E = -3.0 * a / (2.0 * lam ** 2); B = -(a / (2.0 * lam ** 2)) * (lam ** 2 * a ** 2 + 3.0 * lam * a + 3.0)
    return E, B


def field(X, c, mode, s, a=1.0, mu=1.0):
    """u (n x 3), p (n) at points X for translation mode 0, 1, 2 (U = e_mode)"""
    lam = np.sqrt(s / mu); E, B = coeffs(lam, a)
    d = np.atleast_2d(X) - np.asarray(c)[None, :]; r = np.linalg.norm(d, axis=1); xh = d / r[:, None]
    U = np.zeros(3); U[mode] = 1.0; ex = np.exp(-lam * (r - a))
    fA = E * ex / r; fA1 = -E * ex * (lam * r + 1.0) / r ** 2; fA2 = E * ex * (lam ** 2 * r ** 2 + 2.0 * lam * r + 2.0) / r ** 3
    g1 = fA1 + B / r ** 2; g2 = fA2 - 2.0 * B / r ** 3
    u = (g1 / r - lam ** 2 * fA)[:, None] * U[None, :] + ((g2 - g1 / r) * (xh @ U))[:, None] * xh
    p = -s * B * (d @ U) / r ** 3
    return u, p


def drag(s, a=1.0, mu=1.0):
    """the closed form: F = 6 pi mu a (1 + alpha + alpha^2 / 9), alpha = a sqrt(s / mu)"""
    al = a * np.sqrt(s / mu)
    return 6.0 * np.pi * mu * a * (1.0 + al + al ** 2 / 9.0)


def _grad(fun, X, h=1e-5):
    """central differences of a vector field: G[n, i, j] = d u_i / d x_j"""
    G = np.zeros((len(X), 3, 3))
    for j in range(3):
        e = np.zeros(3); e[j] = h
        G[:, :, j] = (fun(X + e)[0] - fun(X - e)[0]) / (2 * h)
    return G


def selfcheck(s_list=(1e-6, 1.0, 100.0, 1381.0), mu=1.0, a=1.0, seed=0):
    """(1) traction drag at r = a against the closed form; (2) the PDE and divergence residuals off the body; (3) no-slip at r = a;
    (4) at s -> 0 the field tends to the Stokes field (ref/stokes_sphere.py). Returns a dict of relative errors."""
    import numpy.polynomial.legendre as npl
    out = {}; c = np.zeros(3); rng = np.random.default_rng(seed)
    xg, wg = npl.leggauss(48); th = np.arccos(xg); ph = np.arange(96) * 2 * np.pi / 96
    T, P = np.meshgrid(th, ph, indexing='ij'); W = np.outer(wg, np.full(96, 2 * np.pi / 96)).ravel()
    n = np.stack([np.sin(T) * np.cos(P), np.sin(T) * np.sin(P), np.cos(T)], -1).reshape(-1, 3)
    for s in s_list:
        lam = np.sqrt(s / mu); rec = {}
        for mode in range(3):
            fun = lambda X, mode=mode: field(X, c, mode, s, a, mu)
            Xs = a * n; u, p = fun(Xs); G = _grad(fun, Xs, h=min(1e-5, 1e-3 / max(lam, 1.0)))
            sig = -p[:, None, None] * np.eye(3)[None] + mu * (G + G.transpose(0, 2, 1)); t = np.einsum('nij,nj->ni', sig, n)
            F = -(W[:, None] * t).sum(0) * a ** 2   # the force the body exerts on the fluid = minus the fluid's traction on the body
            rec['drag_rel_err_m%d' % mode] = float((F[mode] - drag(s, a, mu)) / drag(s, a, mu))
            rec['off_axis_rel_m%d' % mode] = float(np.abs(np.delete(F, mode)).max() / drag(s, a, mu))
            rec['noslip_max_m%d' % mode] = float(np.abs(u - np.eye(3)[mode]).max())
            Xr = rng.normal(size=(64, 3)); Xr = c + Xr / np.linalg.norm(Xr, axis=1)[:, None] * (a + rng.uniform(0.02, 3.0, 64))[:, None]
            hh = 1e-4 / max(1.0, lam / 10); u0, p0 = fun(Xr); lap = np.zeros_like(u0); gp = np.zeros_like(u0); dv = np.zeros(len(Xr))
            for j in range(3):
                e = np.zeros(3); e[j] = hh; up, pp = fun(Xr + e); um, pm = fun(Xr - e)
                lap += (up - 2 * u0 + um) / hh ** 2; gp[:, j] = (pp - pm) / (2 * hh); dv += (up[:, j] - um[:, j]) / (2 * hh)
            res = s * u0 - mu * lap + gp; scale = s * np.abs(u0) + mu * np.abs(lap) + np.abs(gp) + 1e-300
            rec['pde_res_rel_max_m%d' % mode] = float((np.abs(res) / scale.max(1, keepdims=True)).max())
            rec['div_max_m%d' % mode] = float(np.abs(dv).max() / (np.abs(_grad(fun, Xr, hh)).max() + 1e-300))
        out['s=%g' % s] = rec
    try:
        import stokes_sphere as SS
        Xr = c + np.array([[2.0, 0.3, -0.4], [0.1, -1.7, 0.9], [1.2, 1.1, 1.3]])
        out['stokes_limit'] = {('s=%g' % s): float(max(np.abs(field(Xr, c, k, s)[0] - SS.field(Xr, c, k)[0]).max() for k in range(3)))
                               for s in (1e-4, 1e-6, 1e-8)}
    except ImportError:
        out['stokes_limit'] = None
    return out


if __name__ == '__main__':
    import json, os, sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    print(json.dumps(selfcheck(), indent=1))
