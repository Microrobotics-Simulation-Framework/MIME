"""Exact slow flow round one or two balls on the axis (z) of a round room: series of harmonic functions about each ball's and the room's centre,
u = grad(x.B + B0) - 2 B, speeds fitted on all surfaces by least squares. Returns the matrix of forces and torques ON THE FLUID (6 a ball).
python slow.py : checks against known values"""
import numpy as np


def leg(n, m, c):
    """P_k^m(c), k = m .. n+1 (no sign (-1)^m), rows k."""
    s = np.sqrt(1 - c * c)
    P = np.zeros((n + 2, len(c)))
    P[m] = 1.0 if m == 0 else s
    if n + 1 > m:
        P[m + 1] = (2 * m + 1) * c * P[m]
    for k in range(m + 1, n + 1):
        P[k + 1] = ((2 * k + 1) * c * P[k] - (k + m) * P[k - 1]) / (k - m + 1)
    return P


def solid(n, m, q, z, out, a):
    """harmonic functions (over cos m phi), their slopes along rho and z; scaled by a: k = m .. n."""
    r = np.hypot(q, z)
    P = leg(n, m, z / r)
    k = np.arange(n + 2)[:, None]
    if out:
        f = P * (a / r) ** (k + 1)
        d = -(k[:-1] - m + 1) * f[1:] / a
        g = -(k[:-1] + 1)
    else:
        f = P * (r / a) ** k
        d = np.zeros((n + 1, len(q)))
        d[1:] = (k[1:-1] + m) * f[:-2] / a
        g = k[:-1]
    f = f[:-1]
    fq = (g * f - z * d) / q
    return f[m:], fq[m:], d[m:]


def matrix(z0, a, R, n=80, npt=None):
    """balls: centres z0, radii a on the axis of a room of radius R about 0. (6 nb, 6 nb); and how well the speeds fit."""
    z0, a = np.atleast_1d(z0).astype(float), np.atleast_1d(a).astype(float)
    nb = len(a)
    npt = npt or 3 * n
    t = (np.arange(npt) + .5) * np.pi / npt
    S = [(b * np.sin(t), z + b * np.cos(t)) for z, b in zip(z0, a)] + [(R * np.sin(t), R * np.cos(t))]
    q, z = (np.concatenate(v) for v in zip(*S))
    src = [(z_, b, True) for z_, b in zip(z0, a)] + [(0.0, R, False)]
    N = len(q)

    def fit(cols, rhs):
        A = np.array(cols).T
        s = np.linalg.norm(A, axis=0)
        s[s == 0] = 1
        x, *_ = np.linalg.lstsq(A / s, rhs, rcond=1e-14)
        return x / s[:, None], np.abs(A / s @ (x) - rhs).max()
    M, err = np.zeros((6 * nb, 6 * nb)), 0.0
    on = lambda b: slice(b * npt, (b + 1) * npt)
    # along the axis
    C, at = [], []
    for c, b, o in src:
        y = z - c
        f, fq, fz = solid(n, 0, q, y, o, b)
        at.append(len(C))
        C += [np.r_[y * fq[k], y * fz[k] - f[k]] for k in range(len(f))]            # B = f ez
        C += [np.r_[fq[k], fz[k]] for k in range(len(f))]
    rhs = np.zeros((2 * N, nb))
    for b in range(nb):
        rhs[N:][on(b), b] = 1
    x, e = fit(C, rhs)
    err = max(err, e)
    for b in range(nb):
        M[6 * b + 2, 2::6] = -8 * np.pi * x[at[b]] * a[b]
    # across, and turning about y: speeds (rho, z) cos phi, phi: -sin phi
    C, at = [], []
    for c, b, o in src:
        y = z - c
        f, fq, fz = solid(n, 0, q, y, o, b)
        at.append(len(C))
        C += [np.r_[q * fq[k] - f[k], q * fz[k], -f[k]] for k in range(len(f))]      # B = f ex: potential rho f cos phi; (phi part: +f - 2 f over sin phi)
        f, fq, fz = solid(n, 1, q, y, o, b)
        C += [np.r_[y * fq[k], y * fz[k] - f[k], y * f[k] / q] for k in range(len(f))]
        C += [np.r_[fq[k], fz[k], f[k] / q] for k in range(len(f))]
    rhs = np.zeros((3 * N, 2 * nb))
    for b in range(nb):
        for k in (0, 2 * N):
            rhs[k:][on(b), 2 * b] = 1
            rhs[k:][on(b), 2 * b + 1] = z[on(b)] - z0[b]
        rhs[N:][on(b), 2 * b + 1] = -q[on(b)]
    x, e = fit(C, rhs)
    err = max(err, e)
    m = len(solid(n, 0, q[:1] + 1, z[:1], True, 1.)[0])
    for b in range(nb):
        F = -8 * np.pi * a[b] * x[at[b]]
        T = -8 * np.pi * a[b] ** 2 * (x[at[b] + 1] - x[at[b] + m])                    # n = 1: z / r^3 in Bx, x / r^3 in Bz
        for g in range(nb):
            M[6 * b, 6 * g], M[6 * b, 6 * g + 4], M[6 * b + 4, 6 * g], M[6 * b + 4, 6 * g + 4] = F[2 * g], F[2 * g + 1], T[2 * g], T[2 * g + 1]
            M[6 * b + 1, 6 * g + 1], M[6 * b + 1, 6 * g + 3], M[6 * b + 3, 6 * g + 1], M[6 * b + 3, 6 * g + 3] = F[2 * g], -F[2 * g + 1], -T[2 * g], T[2 * g + 1]
    # turning about the axis
    C, at = [], []
    for c, b, o in src:
        f = solid(n, 1, q, z - c, o, b)[0]
        at.append(len(C))
        C += list(f)
    rhs = np.zeros((N, nb))
    for b in range(nb):
        rhs[on(b), b] = q[on(b)]
    x, e = fit(C, rhs)
    err = max(err, e)
    for b in range(nb):
        M[6 * b + 5, 5::6] = 8 * np.pi * a[b] ** 2 * x[at[b]]
    return M, err


if __name__ == "__main__":
    np.set_printoptions(precision=5, suppress=True, linewidth=160)
    M, e = matrix(0., 1., 3., 20)
    l = 1 / 3
    print("middle", M[2, 2] / 6 / np.pi, "known", (1 - l ** 5) / (1 - 9 / 4 * l + 5 / 2 * l ** 3 - 9 / 4 * l ** 5 + l ** 6), "turning", M[3, 3] / 8 / np.pi, M[5, 5] / 8 / np.pi, "known", 1 / (1 - l ** 3), e)
    for g, k in ((.5431, "Brenner 1.5431: 3.0361, Goldman slide 1.5675, spin 1.0998?, torque at sliding .0146"), (.1276, "Brenner 1.1276: 9.2518; slide 2.1514, torque .073; spin 1.3877 (Goldman)")):
        R = 400.
        M, e = matrix(-(R - 1 - g), 1., R, 160, 1500)
        print(g, M[2, 2] / 6 / np.pi, M[0, 0] / 6 / np.pi, M[4, 0] / 8 / np.pi, M[4, 4] / 8 / np.pi, "sym", abs(M - M.T).max(), "fit", e, k)
    M, e = matrix([-1.05, 1.05], [1., 1.], 3., 80)
    print(M[2, 2], M[2, 8], M[0, 0], M[0, 6], abs(M - M.T).max(), e)
