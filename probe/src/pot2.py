"""the inverse-distance potential of every piece with first and second derivatives: p_b(x) = 1/2 int over solid b of |y - x|^-3, as boundary integrals"""
import numpy as np, numba as nb
from geo import jit
_NS = [4, 6, 8, 10, 12, 16, 24, 32, 48, 64, 96, 128, 176, 256]            # Gauss rules; the choice (17 digits by the ellipse of analyticity) is geo's, with shorter rules for far arcs
_X, _W, _NA = np.zeros((14, 256)), np.zeros((14, 256)), np.array(_NS)
for _k, _n in enumerate(_NS): _X[_k, :_n], _W[_k, :_n] = np.polynomial.legendre.leggauss(_n)

@jit
def _rule(a, b, t0, t1):
    c, h = .5 * (t0 + t1), .5 * (t1 - t0); z = complex((a - c) / h, b / h); s = np.sqrt(z * z - 1); rho = max(abs(z + s), abs(z - s)); k = 0
    if rho > 1.9:
        n = 17 / np.log(rho) * 1.05 + (3 if rho > 4 else 0)
        while _NA[k] < n and k < 13: k += 1
        return 0, k, t0, t1
    u0, u1 = np.arcsinh((t0 - a) / b), np.arcsinh((t1 - a) / b); n = max(16., 17 / np.arcsinh(np.pi / (u1 - u0)) * 1.05)
    while _NA[k] < n and k < 13: k += 1
    return 1, k, u0, u1

@nb.njit(cache=True, error_model='numpy', fastmath={'contract'})
def pot2(P, nown, X):
    """out[i, b] = p, p_x, p_y, p_xx, p_xy, p_yy; P[:, 1] is the owner; the solid lies to the left of a straight piece"""
    A = np.zeros((len(X), nown, 6)); m = len(P); T = np.zeros((m, 6, 16, 5)); far = np.zeros((m, 3))            # far, flat arcs: the rules' points once and for all
    for j in range(m):
        p = P[j]
        if p[0] == 0 or p[6] - p[5] > .6: continue
        c, h, r = .5 * (p[5] + p[6]), .5 * (p[6] - p[5]), p[4]; far[j] = (p[2] + r * np.cos(c), p[3] + r * np.sin(c), 1 / (h * r))
        for k in range(6):
            for q in range(_NA[k]): t = c + h * _X[k, q]; e, f = np.cos(t), np.sin(t); T[j, k, q] = (p[2] + r * e, p[3] + r * f, -p[7] * e * h * r * _W[k, q], -p[7] * f * h * r * _W[k, q], 0.)
    for i in range(len(X)):
        x, y = X[i, 0], X[i, 1]
        for j in range(m):
            p = P[j]; o = int(p[1])
            if far[j, 2] > 0:
                t = np.sqrt((x - far[j, 0])**2 + (y - far[j, 1])**2) * far[j, 2]
                if t > 2.05:
                    k = 5 if t < 2.6 else 4 if t < 4. else 3 if t < 7 else 2 if t < 20 else 1 if t < 300 else 0; f = gx = gy = hx = hy = hz = 0.
                    for q in range(_NA[k]):
                        u, v, nx, ny = T[j, k, q, 0] - x, T[j, k, q, 1] - y, T[j, k, q, 2], T[j, k, q, 3]; R2 = u * u + v * v; i3 = 1 / (R2 * np.sqrt(R2)); i5 = 3 * i3 / R2
                        f += (u * nx + v * ny) * i3; gx += nx * i3; gy += ny * i3; hx += nx * u * i5; hy += .5 * (nx * v + ny * u) * i5; hz += ny * v * i5
                    A[i, o, 0] += .5 * f; A[i, o, 1] += .5 * gx; A[i, o, 2] += .5 * gy; A[i, o, 3] += .5 * hx; A[i, o, 4] += .5 * hy; A[i, o, 5] += .5 * hz; continue
            if p[0] == 0:
                L = np.hypot(p[4] - p[2], p[5] - p[3]); tx, ty = (p[4] - p[2]) / L, (p[5] - p[3]) / L; nx, ny = -ty, tx
                wx, wy = p[2] - x, p[3] - y; d = nx * wx + ny * wy; d = 1e-15 if abs(d) < 1e-15 else d
                t1 = tx * wx + ty * wy; t2 = t1 + L; r1, r2 = np.hypot(d, t1), np.hypot(d, t2)
                I3 = (t2 * t2 - t1 * t1) / (r1 * r2 * (t2 * r1 + t1 * r2)) if t1 * t2 > 0 else (t2 / r2 - t1 / r1) / (d * d)
                I5 = I3 * (.5 * (1 / r1**2 + 1 / r2**2) + d * d * I3 * I3 / 6); J5 = -(r2**-3 - r1**-3) / 3
                a, b = tx * J5 + nx * d * I5, ty * J5 + ny * d * I5
                A[i, o, 0] += .5 * d * I3; A[i, o, 1] += .5 * nx * I3; A[i, o, 2] += .5 * ny * I3
                A[i, o, 3] += 1.5 * nx * a; A[i, o, 4] += .75 * (nx * b + ny * a); A[i, o, 5] += 1.5 * ny * b
            else:
                r, sg = p[4], p[7]; dx, dy = x - p[2], y - p[3]; D = np.hypot(dx, dy)
                if D < 1e-12 * r: dx = 1e-12 * r; D = np.hypot(dx, dy)
                d = D - r; d = 1e-15 if abs(d) < 1e-15 else d
                am = .5 * (p[5] + p[6]); a = np.arctan2(dy, dx); a = am + (a - am + np.pi) % (2 * np.pi) - np.pi
                b = max(abs(np.log(D / r)), 1e-14); mode, k, u0, u1 = _rule(a, b, p[5], p[6])
                c, h = .5 * (u0 + u1), .5 * (u1 - u0); f = gr = gt = hrr = hrt = htr = htt = 0.
                for q in range(_NA[k]):
                    u = c + h * _X[k, q]; w = h * _W[k, q] * r
                    if mode: ph = b * np.sinh(u); w *= b * np.cosh(u)
                    else: ph = u - a
                    s2 = np.sin(.5 * ph)**2; R2 = d * d + 4 * D * r * s2; i3 = w / (R2 * np.sqrt(R2)); i5 = 3 * i3 / R2
                    yr, yt = -(d + 2 * r * s2), r * np.sin(ph); nr, nt = -sg * (1 - 2 * s2), -sg * np.sin(ph)
                    f += sg * (d - 2 * D * s2) * i3; gr += nr * i3; gt += nt * i3
                    hrr += nr * yr * i5; hrt += .5 * (nr * yt + nt * yr) * i5; htt += nt * yt * i5
                ex, ey = dx / D, dy / D
                A[i, o, 0] += .5 * f; A[i, o, 1] += .5 * (gr * ex - gt * ey); A[i, o, 2] += .5 * (gr * ey + gt * ex)
                A[i, o, 3] += .5 * (hrr * ex * ex - 2 * hrt * ex * ey + htt * ey * ey)
                A[i, o, 4] += .5 * ((hrr - htt) * ex * ey + hrt * (ex * ex - ey * ey)); A[i, o, 5] += .5 * (hrr * ey * ey + 2 * hrt * ex * ey + htt * ex * ex)
    return A
