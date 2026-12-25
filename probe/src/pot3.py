"""distance-like potential of every piece with first and second derivatives: S_b(x) = 1/2 int over the outline of b of |y - x|^-3 ds; S^-1/2 has unit slope on a wall and does not know how thick the solid is"""
import numpy as np, numba as nb
from pot2 import _X, _W, _NA, _rule
_GL, _GW = np.array([.5 - np.sqrt(.15), .5, .5 + np.sqrt(.15)]), np.array([5 / 18, 8 / 18, 5 / 18])

@nb.njit(cache=True, error_model='numpy', fastmath={'contract'})
def pot3(P, nown, X):
    A = np.zeros((len(X), nown, 6)); m = len(P); T = np.zeros((m, 6, 16, 3)); far = np.zeros((m, 3))
    for j in range(m):
        p = P[j]
        if p[0] == 0 or p[6] - p[5] > .6: continue
        c, h, r = .5 * (p[5] + p[6]), .5 * (p[6] - p[5]), p[4]; far[j] = (p[2] + r * np.cos(c), p[3] + r * np.sin(c), 1 / (h * r))
        for k in range(6):
            for q in range(_NA[k]): t = c + h * _X[k, q]; T[j, k, q] = (p[2] + r * np.cos(t), p[3] + r * np.sin(t), h * r * _W[k, q])
    for i in range(len(X)):
        x, y = X[i, 0], X[i, 1]
        for j in range(m):
            p = P[j]; o = int(p[1]); f = gx = gy = hx = hy = hz = 0.
            if far[j, 2] > 0:
                t = np.sqrt((x - far[j, 0])**2 + (y - far[j, 1])**2) * far[j, 2]
                if t > 2.05:
                    k = 5 if t < 2.6 else 4 if t < 4. else 3 if t < 7 else 2 if t < 20 else 1 if t < 300 else 0
                    for q in range(_NA[k]):
                        u, v = T[j, k, q, 0] - x, T[j, k, q, 1] - y; R2 = u * u + v * v; i3 = T[j, k, q, 2] / (R2 * np.sqrt(R2)); i5 = 3 * i3 / R2; i7 = 5 * i5 / R2
                        f += i3; gx += u * i5; gy += v * i5; hx += u * u * i7 - i5; hy += u * v * i7; hz += v * v * i7 - i5
                    A[i, o, 0] += .5 * f; A[i, o, 1] += .5 * gx; A[i, o, 2] += .5 * gy; A[i, o, 3] += .5 * hx; A[i, o, 4] += .5 * hy; A[i, o, 5] += .5 * hz; continue
            if p[0] == 0:
                L = np.hypot(p[4] - p[2], p[5] - p[3]); tx, ty = (p[4] - p[2]) / L, (p[5] - p[3]) / L; nx, ny = -ty, tx
                wx, wy = p[2] - x, p[3] - y; d = nx * wx + ny * wy; d = 1e-15 if abs(d) < 1e-15 else d
                t1 = tx * wx + ty * wy; t2 = t1 + L; r1, r2 = np.hypot(d, t1), np.hypot(d, t2)
                I3 = (t2 * t2 - t1 * t1) / (r1 * r2 * (t2 * r1 + t1 * r2)) if t1 * t2 > 0 else (t2 / r2 - t1 / r1) / (d * d)
                I5 = I7 = 0.
                for q in range(3): l = _GL[q]; e = (1 - l) / r1**2 + l / r2**2 + l * (1 - l) * (d * I3)**2; I5 += _GW[q] * e; I7 += _GW[q] * e * e
                I5 *= I3; I7 *= I3; J5 = -(r2**-3 - r1**-3) / 3; J7 = -(r2**-5 - r1**-5) / 5
                gt, gn = 3 * J5, 3 * d * I5; htt, htn, hnn = 12 * I5 - 15 * d * d * I7, 15 * d * J7, 15 * d * d * I7 - 3 * I5
                f = I3; ex, ey, qx, qy = tx, ty, nx, ny
            else:
                r = p[4]; dx, dy = x - p[2], y - p[3]; D = np.hypot(dx, dy)
                if D < 1e-12 * r: dx = 1e-12 * r; D = np.hypot(dx, dy)
                d = D - r; d = 1e-15 if abs(d) < 1e-15 else d
                am = .5 * (p[5] + p[6]); a = np.arctan2(dy, dx); a = am + (a - am + np.pi) % (2 * np.pi) - np.pi
                b = max(abs(np.log(D / r)), 1e-14); mode, k, u0, u1 = _rule(a, b, p[5], p[6])
                c, h = .5 * (u0 + u1), .5 * (u1 - u0); gt = gn = htt = htn = hnn = 0.
                for q in range(_NA[k]):
                    u = c + h * _X[k, q]; w = h * _W[k, q] * r
                    if mode: ph = b * np.sinh(u); w *= b * np.cosh(u)
                    else: ph = u - a
                    s2 = np.sin(.5 * ph)**2; R2 = d * d + 4 * D * r * s2; i3 = w / (R2 * np.sqrt(R2)); i5 = 3 * i3 / R2; i7 = 5 * i5 / R2; yr, yt = -(d + 2 * r * s2), r * np.sin(ph)
                    f += i3; gt += yr * i5; gn += yt * i5; htt += yr * yr * i7 - i5; htn += yr * yt * i7; hnn += yt * yt * i7 - i5
                ex, ey = dx / D, dy / D; qx, qy = -ey, ex
            A[i, o, 0] += .5 * f; A[i, o, 1] += .5 * (gt * ex + gn * qx); A[i, o, 2] += .5 * (gt * ey + gn * qy)
            A[i, o, 3] += .5 * (htt * ex * ex + 2 * htn * ex * qx + hnn * qx * qx); A[i, o, 4] += .5 * (htt * ex * ey + htn * (ex * qy + ey * qx) + hnn * qx * qy); A[i, o, 5] += .5 * (htt * ey * ey + 2 * htn * ey * qy + hnn * qy * qy)
    return A
if __name__ == '__main__':
    r = np.random.default_rng(0); P = np.array([[0, 0, 0., 0, 1., .3, 0, 0], [1, 0, .2, .1, .4, .3, 2.5, 1], [1, 1, 3., 1., .5, .2, .5, -1]]); X = r.uniform(-2, 2, (400, 2)); X[:50, 1] = .3 * X[:50, 0] + 1e-4; A = pot3(P, 2, X); S = np.zeros((400, 2)); t, w = np.polynomial.legendre.leggauss(400); t, w = .5 * t + .5, .5 * w
    for p in P:
        if p[0] == 0: Y = p[2:4] + t[:, None] * (p[4:6] - p[2:4]); W = w * np.hypot(*(p[4:6] - p[2:4]))
        else: a = p[5] + t * (p[6] - p[5]); Y = p[2:4] + p[4] * np.stack([np.cos(a), np.sin(a)], 1); W = w * p[4] * (p[6] - p[5])
        S[:, int(p[1])] += .5 * (((X[:, None] - Y)**2).sum(2)**-1.5 @ W)
    q = abs(A[:, :, 0] / S - 1); print('value against 400 points', np.median(q), np.quantile(q, .8)); e = 1e-5; D = lambda v: (pot3(P, 2, X + v) - pot3(P, 2, X - v)) / (2 * e)
    dx, dy = D(np.array([e, 0])), D(np.array([0, e])); sc = abs(A[:, :, 0]) + abs(A[:, :, 1:]).sum(2); print('derivatives', [float(np.quantile(abs(a - b) / sc, .9)) for a, b in ((A[:, :, 1], dx[:, :, 0]), (A[:, :, 2], dy[:, :, 0]), (A[:, :, 3], dx[:, :, 1]), (A[:, :, 4], dx[:, :, 2]), (A[:, :, 4], dy[:, :, 1]), (A[:, :, 5], dy[:, :, 2]))])
