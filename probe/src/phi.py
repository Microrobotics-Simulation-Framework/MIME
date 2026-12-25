"""Phi_p (p = 1, 2) as boundary integrals over analytic curve pieces, value and gradient. numba.
Pieces: rows [kind, body, a0..a7]. kind 0 segment p->q: closed form. kind 1 arc: centre, r, th0, th1, sg (n = -sg e_r points out of the fluid): quadrature.
Near targets: the complex root of |y(th) - x|^2 is th0 + i b; substitution th = a + b sinh(u). Generic curves: gen_phi (same rule, Newton root)."""
import numpy as np
import numba as nb
C1, C2 = 2.0, np.pi / 2
_NS = [16, 24, 32, 48, 64, 96, 128, 176, 256]
_X = np.zeros((len(_NS), 256)); _W = np.zeros((len(_NS), 256))
for _k, _n in enumerate(_NS): _X[_k, :_n], _W[_k, :_n] = np.polynomial.legendre.leggauss(_n)
_NA = np.array(_NS)

@nb.njit(cache=True, error_model='numpy')
def seg(px, py, qx, qy, x, y):
    L = np.hypot(qx - px, qy - py); tx, ty = (qx - px) / L, (qy - py) / L; nx, ny = -ty, tx          # left normal = into the body (ccw curve)
    wx, wy = px - x, py - y; d = nx * wx + ny * wy; d = 1e-15 if abs(d) < 1e-15 else d; t1 = tx * wx + ty * wy; t2 = t1 + L
    r1, r2 = np.hypot(d, t1), np.hypot(d, t2)
    if t1 * t2 > 0:
        I3 = (t2 * t2 - t1 * t1) / (r1 * r2 * (t2 * r1 + t1 * r2))
    else: I3 = (t2 / r2 - t1 / r1) / (d * d)
    m = min(abs(t1), abs(t2))
    if t1 * t2 > 0 and abs(d) < 0.12 * m:
        s, z, f = 0.0, d * d, 1.0
        for k in range(12):
            e = 3 + 2 * k; s += f * (k + 1) * (t1 ** (-e) - t2 ** (-e)) / e; f *= -z
        I4 = s
    else: I4 = (t2 / (2 * r2 * r2) - t1 / (2 * r1 * r1)) / (d * d) + (np.arctan(t2 / d) - np.arctan(t1 / d)) / (2 * d ** 3)
    f1, f2 = d * I3, d * I4
    g1n = I3 + (t2 / r2 ** 3 - t1 / r1 ** 3); g1t = -d * (r2 ** -3 - r1 ** -3)
    g2n = 2 * I4 + (t2 / r2 ** 4 - t1 / r1 ** 4); g2t = -d * (r2 ** -4 - r1 ** -4)
    return f1, g1n * nx + g1t * tx, g1n * ny + g1t * ty, f2, g2n * nx + g2t * tx, g2n * ny + g2t * ty

@nb.njit(cache=True, error_model='numpy')
def rule(a, b, t0, t1):
    """which rule for the range [t0, t1] with the root a + i b: (mode, table row, u0, u1)"""
    c, h = 0.5 * (t0 + t1), 0.5 * (t1 - t0); z = complex((a - c) / h, b / h); s = np.sqrt(z * z - 1); rho = max(abs(z + s), abs(z - s)); k = 0
    if rho > 1.9:
        n = 17 / np.log(rho) * 1.05
        while _NA[k] < n and k < 8: k += 1
        return 0, k, t0, t1
    u0, u1 = np.arcsinh((t0 - a) / b), np.arcsinh((t1 - a) / b); n = 17 / np.arcsinh(np.pi / (u1 - u0)) * 1.05
    while _NA[k] < n and k < 8: k += 1
    return 1, k, u0, u1

@nb.njit(cache=True, error_model='numpy')
def arc(cx, cy, r, th0, th1, sg, x, y):
    dx, dy = x - cx, y - cy; D = np.hypot(dx, dy); d = D - r; d = 1e-15 if abs(d) < 1e-15 else d; am = 0.5 * (th0 + th1); a = np.arctan2(dy, dx); a = am + (a - am + np.pi) % (2 * np.pi) - np.pi
    b = max(abs(np.log(D / r)), 1e-14); mode, k, u0, u1 = rule(a, b, th0, th1)
    f1 = f2 = g1r = g1t = g2r = g2t = 0.0; c, h = 0.5 * (u0 + u1), 0.5 * (u1 - u0)
    for i in range(_NA[k]):
        u = c + h * _X[k, i]; w = h * _W[k, i] * r
        if mode: ph = b * np.sinh(u); w *= b * np.cosh(u)
        else: ph = u - a
        s2 = np.sin(0.5 * ph) ** 2; R2 = d * d + 4 * D * r * s2; m = sg * (d - 2 * D * s2)
        R = np.sqrt(R2); i3 = w / (R2 * R); i4 = w / (R2 * R2); yr, yt = -(d + 2 * r * s2), r * np.sin(ph); nr, nt = -sg * (1 - 2 * s2), -sg * np.sin(ph)
        f1 += m * i3; f2 += m * i4; q1, q2 = 3 * m / R2, 4 * m / R2
        g1r += i3 * (q1 * yr - nr); g1t += i3 * (q1 * yt - nt); g2r += i4 * (q2 * yr - nr); g2t += i4 * (q2 * yt - nt)
    ex, ey = dx / D, dy / D
    return f1, g1r * ex - g1t * ey, g1r * ey + g1t * ex, f2, g2r * ex - g2t * ey, g2r * ey + g2t * ex

@nb.njit(cache=True, parallel=True, error_model='numpy')
def phi(P, nbody, X):
    """-> A[N, nbody, 3] = Phi_1 of each body and its gradient; B[N, 3] = Phi_2 and gradient"""
    N = X.shape[0]; A = np.zeros((N, nbody, 3)); B = np.zeros((N, 3))
    for i in nb.prange(N):
        for j in range(P.shape[0]):
            p = P[j]; v = seg(p[2], p[3], p[4], p[5], X[i, 0], X[i, 1]) if p[0] == 0 else arc(p[2], p[3], p[4], p[5], p[6], p[7], X[i, 0], X[i, 1])
            k = int(p[1])
            for q in range(3): A[i, k, q] += v[q] / C1; B[i, q] += v[3 + q] / C2
    return A, B

def gen_phi(z, dz, X, npan=16):
    """any smooth closed curve: z(t), dz(t) analytic on [0, 2 pi) (complex t allowed), counter-clockwise. Value only (check of the rule on a general curve).
    The two components are continued separately: z = x + i y, zb = x - i y as functions."""
    out = np.zeros((len(X), 2)); e = np.linspace(0, 2 * np.pi, npan + 1)
    for i, x in enumerate(X):
        q = complex(*x)
        for t0, t1 in zip(e[:-1], e[1:]):
            s = np.linspace(t0, t1, 9); t = complex(s[np.argmin(abs(z(s)[0] - q))]) + 1e-3j
            for _ in range(40):
                dt = (z(t)[0] - q) / dz(t)[0]; t -= dt
                if abs(dt) < 1e-15: break
            a, b = t.real, max(abs(t.imag), 1e-14)
            if not (abs(a - .5 * (t0 + t1)) < 4): a, b = t0 - 9., 9.
            md, k, u0, u1 = rule(a, b, t0, t1); n = _NA[k]; u = .5 * (u0 + u1) + .5 * (u1 - u0) * _X[k, :n]; w = .5 * (u1 - u0) * _W[k, :n]; tt = a + b * np.sinh(u) if md else u; w = w * b * np.cosh(u) if md else w
            Z, dZ = z(tt)[0], dz(tt)[0]; r = Z - q; m = (np.conj(dZ) * 1j).conjugate().real * 0 + ((1j * dZ) * np.conj(r)).real       # n ds = left normal * |dz|
            out[i, 0] += np.sum(w * m / abs(r) ** 3) / C1; out[i, 1] += np.sum(w * m / abs(r) ** 4) / C2
    return out
