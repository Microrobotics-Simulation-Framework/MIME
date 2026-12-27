"""Ball in a concentric round room: exact force and torque for (alpha - mu lap) u + grad p = 0, no slip, ball speed 1."""
import mpmath as mp
import numpy as np


def push(a, R, mu, al):
    mp.mp.dps = 40
    a, R, mu, al = map(mp.mpf, (a, R, mu, al))
    if al == 0:
        f = [lambda r: r, lambda r: r ** -2, lambda r: r ** 3, lambda r: mp.mpf(1)]
        pr = [lambda r: 0, lambda r: 0, lambda r: 20 * mu * r, lambda r: 2 * mu / r ** 2]
    else:
        k = mp.sqrt(al / mu)
        f = [lambda r: r, lambda r: r ** -2,
             lambda r: (mp.cosh(k * r) / (k * r) - mp.sinh(k * r) / (k * r) ** 2) * mp.exp(-k * R),
             lambda r: (1 / (k * r) + 1 / (k * r) ** 2) * mp.exp(-k * (r - a))]
        pr = [lambda r: -al * 2 * r, lambda r: al / r ** 2, lambda r: 0, lambda r: 0]
    D = lambda g, r, n=1: mp.diff(g, r, n)
    rows = [[g(a) for g in f], [g(a) + a * D(g, a) for g in f], [g(R) for g in f], [g(R) + R * D(g, R) for g in f]]
    c = mp.lu_solve(mp.matrix(rows), mp.matrix([a / 2, a, 0, 0]))
    psi = lambda r: sum(c[i] * f[i](r) for i in range(4))
    p = sum(c[i] * pr[i](a) for i in range(4))
    ur = lambda r: 2 * psi(r) / r
    ut = lambda r: -(psi(r) / r + D(psi, r))
    trr = 2 * mu * D(ur, a)
    trt = mu * (D(ut, a) - ut(a) / a - ur(a) / a)
    F = 4 * mp.pi * a ** 2 / 3 * (-p + trr) - 8 * mp.pi * a ** 2 / 3 * trt
    return -F, ur, ut


def spin(a, R, mu, al):
    mp.mp.dps = 40
    a, R, mu, al = map(mp.mpf, (a, R, mu, al))
    if al == 0:
        f = [lambda r: r, lambda r: r ** -2]
    else:
        k = mp.sqrt(al / mu)
        f = [lambda r: (mp.cosh(k * r) / (k * r) - mp.sinh(k * r) / (k * r) ** 2) * mp.exp(-k * R),
             lambda r: (1 / (k * r) + 1 / (k * r) ** 2) * mp.exp(-k * (r - a))]
    c = mp.lu_solve(mp.matrix([[g(a) for g in f], [g(R) for g in f]]), mp.matrix([a, 0]))
    u = lambda r: c[0] * f[0](r) + c[1] * f[1](r)
    return -mu * (mp.diff(u, a) - u(a) / a) * a ** 3 * 8 * mp.pi / 3, u


if __name__ == "__main__":
    for R in (3, 4):
        for al in (0, 1, 1e2, 1e4):
            F, ur, ut = push(1, R, 1, al)
            T, u = spin(1, R, 1, al)
            # second way: the power, by integration
            D = mp.diff
            q = lambda r: (al * (ur(r) ** 2 / 3 + 2 * ut(r) ** 2 / 3) + 2 * (D(ur, r) ** 2 / 3 + 2 * ((ur(r) + ut(r)) / r) ** 2 / 3)
                           + (D(ut, r) - ut(r) / r - ur(r) / r) ** 2 * 2 / 3) * 4 * mp.pi * r ** 2
            d = 1 / (1 + mp.sqrt(al))
            pts = sorted({mp.mpf(1), 1 + min(d * 3, 1), 1 + min(9 * d, mp.mpf(3) / 2), R - min(d * 5, mp.mpf(1) / 4), mp.mpf(R)})
            mp.mp.dps = 20
            P = mp.quad(q, pts)
            print(R, al, mp.nstr(F, 10), mp.nstr(P, 10), mp.nstr(T, 10), flush=True)
