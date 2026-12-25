"""Third-order plane jets (normalised Taylor coefficients 1 | x y | xx xy yy | xxx xxy xyy yyy) and wall potentials."""
import numpy as np
from numba import njit

EX = [(0, 0), (1, 0), (0, 1), (2, 0), (1, 1), (0, 2), (3, 0), (2, 1), (1, 2), (0, 3)]
IX = {e: i for i, e in enumerate(EX)}
PAIR = [[(i, j) for i in range(10) for j in range(10) if (EX[i][0] + EX[j][0], EX[i][1] + EX[j][1]) == EX[k]] for k in range(10)]


def mul(a, b, n=10):
    c = np.zeros((n,) + np.broadcast_shapes(a.shape[1:], b.shape[1:]))
    for k in range(n):
        for i, j in PAIR[k]:
            c[k] += a[i] * b[j]
    return c


def rec(a, n=10):
    e = a[:n] / a[0]; e[0] = 0; r = -e; r[0] += 1
    p = e
    for sgn in ((1, -1) if n == 10 else (1,)):
        p = mul(p, e, n); r += sgn * p
    return r / a[0]


def dx(a): return np.stack([a[1], 2 * a[3], a[4], 3 * a[6], 2 * a[7], a[8]])
def dy(a): return np.stack([a[2], a[4], 2 * a[5], a[7], 2 * a[8], 3 * a[9]])


@njit(cache=True)
def seg_pot(P, S):
    """(1 / pi) integral over the segments of 1 / distance^2, as jets: (10, npts)."""
    n = len(P); out = np.zeros((10, n)); c = np.zeros(10); th = np.zeros(10); iy = np.zeros(4)
    for s in range(len(S)):
        ax, ay, bx, by = S[s]; L = np.hypot(bx - ax, by - ay); tx = (bx - ax) / L; ty = (by - ay) / L
        for i in range(n):
            rx = P[i, 0] - ax; ry = P[i, 1] - ay; x = rx * tx + ry * ty; y = -rx * ty + ry * tx
            sg = 1.; 
            if y < 0: y = -y; sg = -1.
            u = x - L; m = min(abs(x), abs(u))
            if x * u > 0 and y < .25 * m:
                c[:] = 0.                           # series in y^2 beyond the ends
                for k in range(16):
                    q = 2 * k + 1; a = (-1.) ** k / q
                    U = u ** -q; X = x ** -q
                    d0 = X - U if False else -(U - X) * -1.
                    # integral_0^L dt / (x - t)^(2k+2) = [ (x - L)^-q - x^-q ] / q
                    f0 = U - X; f1 = -q * (U / u - X / x); f2 = q * (q + 1) * (U / u / u - X / x / x) / 2
                    f3 = -q * (q + 1) * (q + 2) * (U / u ** 3 - X / x ** 3) / 6
                    Y0 = y ** (2 * k); e = 2 * k
                    Y1 = e * y ** (e - 1) if e >= 1 else 0.
                    Y2 = e * (e - 1) / 2 * y ** (e - 2) if e >= 2 else 0.
                    Y3 = e * (e - 1) * (e - 2) / 6 * y ** (e - 3) if e >= 3 else 0.
                    c[0] += a * f0 * Y0; c[1] += a * f1 * Y0; c[2] += a * f0 * Y1; c[3] += a * f2 * Y0; c[4] += a * f1 * Y1; c[5] += a * f0 * Y2
                    c[6] += a * f3 * Y0; c[7] += a * f2 * Y1; c[8] += a * f1 * Y2; c[9] += a * f0 * Y3
                c /= np.pi
            else:
                if y < 1e-9: y = 1e-9                     # rounding guard on a wall
                z = complex(x, y); v = complex(u, y); iz = 1 / z; iv = 1 / v
                g1 = iv - iz; g2 = -(iv * iv - iz * iz) / 2; g3 = (iv ** 3 - iz ** 3) / 3
                th[0] = np.arctan2(y, u) - np.arctan2(y, x)
                th[1] = g1.imag; th[2] = g1.real; th[3] = g2.imag; th[4] = 2 * g2.real; th[5] = -g2.imag
                th[6] = g3.imag; th[7] = 3 * g3.real; th[8] = -3 * g3.imag; th[9] = -g3.real
                iy[0] = 1 / y / np.pi; iy[1] = -iy[0] / y; iy[2] = -iy[1] / y; iy[3] = -iy[2] / y
                c[0] = th[0] * iy[0]; c[1] = th[1] * iy[0]; c[2] = th[2] * iy[0] + th[0] * iy[1]
                c[3] = th[3] * iy[0]; c[4] = th[4] * iy[0] + th[1] * iy[1]; c[5] = th[5] * iy[0] + th[2] * iy[1] + th[0] * iy[2]
                c[6] = th[6] * iy[0]; c[7] = th[7] * iy[0] + th[3] * iy[1]; c[8] = th[8] * iy[0] + th[4] * iy[1] + th[1] * iy[2]
                c[9] = th[9] * iy[0] + th[5] * iy[1] + th[2] * iy[2] + th[0] * iy[3]
            # local x = tx X + ty Y ; y = sg(-ty X + tx Y)
            a = tx; b = ty; p = -ty * sg; q = tx * sg
            out[0, i] += c[0]
            out[1, i] += c[1] * a + c[2] * p; out[2, i] += c[1] * b + c[2] * q
            out[3, i] += c[3] * a * a + c[4] * a * p + c[5] * p * p
            out[4, i] += 2 * c[3] * a * b + c[4] * (a * q + b * p) + 2 * c[5] * p * q
            out[5, i] += c[3] * b * b + c[4] * b * q + c[5] * q * q
            out[6, i] += c[6] * a ** 3 + c[7] * a * a * p + c[8] * a * p * p + c[9] * p ** 3
            out[7, i] += 3 * c[6] * a * a * b + c[7] * (a * a * q + 2 * a * b * p) + c[8] * (b * p * p + 2 * a * p * q) + 3 * c[9] * p * p * q
            out[8, i] += 3 * c[6] * a * b * b + c[7] * (b * b * p + 2 * a * b * q) + c[8] * (a * q * q + 2 * b * p * q) + 3 * c[9] * p * q * q
            out[9, i] += c[6] * b ** 3 + c[7] * b * b * q + c[8] * b * q * q + c[9] * q ** 3
    return out


def circ_pot(P, c):
    """(1 / pi) integral over the circle of 1 / distance^2 = 2 R / (r^2 - R^2)."""
    x = P[:, 0] - c[0]; y = P[:, 1] - c[1]; o = np.ones(len(P)); z = 0 * o; R = c[2]
    r = np.hypot(x, y)
    return rec(np.stack([(r - R) * (r + R), 2 * x, 2 * y, o, z, o, z, z, z, z]) / (2 * R))


def root(a):
    e = a / a[0]; e[0] = 0; e2 = mul(e, e); r = .5 * e - .125 * e2 + .0625 * mul(e2, e); r[0] += 1; return r * np.sqrt(a[0])


def seg_pot3(P, S):
    """(half the integral of 1 / distance^3)^(1/2): also 1 / distance over a long wall, more local."""
    n = len(P); I = np.zeros((10, n))
    def lin(c, ax, ay): r = np.zeros((10, n)); r[0] = c; r[1] = ax; r[2] = ay; return r
    for ax, ay, bx, by in S:
        L = np.hypot(bx - ax, by - ay); tx, ty = (bx - ax) / L, (by - ay) / L; rx, ry = P[:, 0] - ax, P[:, 1] - ay
        x = lin(rx * tx + ry * ty, tx, ty); y = lin(-rx * ty + ry * tx, -ty, tx); u = x.copy(); u[0] -= L; y2 = mul(y, y)
        q = []
        for t in (x, u):
            r = root(mul(t, t) + y2); q.append(rec(mul(r, r + np.sign(t[0]) * t)))
        inn = (x[0] > 0) & (u[0] < 0); a = np.sign(x[0]); d = np.where(a > 0, 1, -1) * (q[1] - q[0])
        z = y.copy(); z[0] = np.where(abs(z[0]) < 1e-9, 1e-9, z[0]); I += np.where(inn, 2 * rec(mul(z, z)) - q[0] - q[1], d)
    return root(I / 2)


def potentials(sc, P, power=2):
    out = []
    for q in sc.solids:
        S = q.segs(); f = (seg_pot(P, S) if power == 2 else seg_pot3(P, S)) if len(S) else np.zeros((10, len(P)))
        for c in q.circ: f = f + circ_pot(P, c)
        out.append(f)
    return out
