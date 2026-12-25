"""Closed-form drags: ball in a ball along the line of centres; two equal balls approaching each other in free space."""
import math


def f_exact(e, a=3, b=7):
    import mpmath as mp
    mp.mp.dps = 40
    a, b, e = mp.mpf(a), mp.mpf(b), mp.mpf(repr(e))
    z2 = (b * b - a * a + e * e) / (2 * e)
    z1 = z2 - e
    c = mp.sqrt(z1 * z1 - a * a)
    al, be = mp.asinh(c / a), mp.asinh(c / b)
    S = mp.mpf(0)
    ex = mp.exp
    for n in range(1, 5000):
        P, Q = n - mp.mpf(1) / 2, n + mp.mpf(3) / 2
        k = -(c * c / 2) * n * (n + 1) / (2 * mp.mpf(2 * n + 1)) * mp.sqrt(2)
        g = k * (2 * ex(-P * al) / (2 * n - 1) - 2 * ex(-Q * al) / (2 * n + 3))
        gp = k * (-2 * P * ex(-P * al) / (2 * n - 1) + 2 * Q * ex(-Q * al) / (2 * n + 3))

        def row(x):
            f = [ex(P * (x - al)), ex(-P * (x - be)), ex(Q * (x - al)), ex(-Q * (x - be))]
            return f, [P * f[0], -P * f[1], Q * f[2], -Q * f[3]]
        ra, rad = row(al)
        rb, rbd = row(be)
        X = mp.lu_solve(mp.matrix([ra, rad, rb, rbd]), mp.matrix([g, gp, 0, 0]))
        t = 2 * (2 * n + 1) * (X[0] * ex(-P * al) + X[2] * ex(-Q * al))
        S += t
        if n > 5 and abs(t) < mp.mpf('1e-14') * abs(S):
            break
    return float(abs(2 * mp.sqrt(2) * mp.pi * S / c))


def approach(xi):
    """two equal balls, radius a, gap xi a, each moving at U towards the other: force / (6 pi mu a U) (bispherical series)."""
    al = math.acosh(1 + xi / 2)
    s, n = 0.0, 1
    while True:
        p = 2 * n + 1
        if p * al > 600:
            break
        t = n * (n + 1) / ((2 * n - 1) * (2 * n + 3)) * ((4 * math.cosh((n + .5) * al)**2 + p * p * math.sinh(al)**2) / (2 * math.sinh(p * al) - p * math.sinh(2 * al)) - 1)
        s += t
        if abs(t) < 1e-15 * abs(s) and n > 5:
            break
        n += 1
    return 4 / 3 * math.sinh(al) * s
