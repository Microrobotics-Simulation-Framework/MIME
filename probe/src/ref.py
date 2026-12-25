"""Exact drag of a disc (radius a) moving at unit speed inside a concentric fixed circle (radius R).
Energy 2 Pi = mu * integral [4 psi_xy^2 + (psi_yy - psi_xx)^2 + alpha^2 |grad psi|^2], psi = f(r) sin(theta)."""
import numpy as np, scipy.special as ss
from zc import T


def basis(alpha):
    if alpha == 0:
        return [lambda r: (r, 1 + 0 * r, 0 * r, 0 * r),
                lambda r: (1 / r, -1 / r**2, 2 / r**3, -6 / r**4),
                lambda r: (r**3, 3 * r**2, 6 * r, 6 + 0 * r),
                lambda r: (r * np.log(r), np.log(r) + 1, 1 / r, -1 / r**2)]
    al = alpha
    return [lambda r: (r, 1 + 0 * r, 0 * r, 0 * r),
            lambda r: (1 / r, -1 / r**2, 2 / r**3, -6 / r**4),
            lambda r: tuple(al**n * ss.ivp(1, al * r, n) * np.exp(-al * 0) for n in range(4)),
            lambda r: tuple(al**n * ss.kvp(1, al * r, n) for n in range(4))]


def exact(a, R, alpha=0.0, nr=400, ng=8):
    bs = basis(alpha)
    # scale the Bessel functions to avoid overflow
    sc = [1.0, 1.0, 1.0, 1.0]
    if alpha > 0:
        sc[2] = 1.0 / ss.iv(1, alpha * R); sc[3] = 1.0 / ss.kv(1, alpha * a)
    M = np.array([[sc[k] * bs[k](np.array(a))[0] for k in range(4)], [sc[k] * bs[k](np.array(a))[1] for k in range(4)],
                  [sc[k] * bs[k](np.array(R))[0] for k in range(4)], [sc[k] * bs[k](np.array(R))[1] for k in range(4)]])
    co = np.linalg.solve(M, np.array([a, 1.0, 0.0, 0.0])) * np.array(sc)
    gx, gw = np.polynomial.legendre.leggauss(ng)
    # panels graded to both walls (boundary layers when alpha is large)
    t = np.linspace(0, 1, nr + 1); t = 0.5 * (1 - np.cos(np.pi * t))
    ed = a + (R - a) * t
    rr = (0.5 * (ed[:-1] + ed[1:])[:, None] + 0.5 * np.diff(ed)[:, None] * gx[None, :]).ravel()
    rw = (0.5 * np.diff(ed)[:, None] * gw[None, :]).ravel()
    nth = 32; th = 2 * np.pi * (np.arange(nth) + 0.5) / nth
    Rg, Tg = np.meshgrid(rr, th, indexing="ij")
    X = (Rg * np.cos(Tg)).ravel(); Y = (Rg * np.sin(Tg)).ravel()
    Xt, Yt = T.var(X, 0), T.var(Y, 1)
    rt = (Xt * Xt + Yt * Yt).sqrt()
    r0 = rt.c[0]
    f = [sum(co[k] * bs[k](r0)[n] for k in range(4)) for n in range(4)]
    psi = rt.comp(*f) * Yt / rt
    v, px, py, pxx, pxy, pyy = psi.d()
    dens = 4 * pxy**2 + (pyy - pxx)**2 + alpha**2 * (px**2 + py**2)
    wq = (rw[:, None] * Rg.reshape(len(rr), nth) * (2 * np.pi / nth)).ravel()
    return float(np.sum(dens * wq))


if __name__ == "__main__":
    # closed form, statics: F = 4 pi mu U / (ln(R/a) - (R^2 - a^2)/(R^2 + a^2))
    a, R = 1.0, 2.0
    print(exact(a, R), 4 * np.pi / (np.log(R / a) - (R**2 - a**2) / (R**2 + a**2)))
    for al in (1.0, 10.0, 100.0):
        print(al, exact(a, R, al), exact(a, R, al, nr=800))
