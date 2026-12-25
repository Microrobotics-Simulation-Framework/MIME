"""the inverse-distance potential of every piece with first and second derivatives: p_b(x) = 1/2 int over solid b of |y - x|^-3, as boundary integrals"""
import numpy as np
from geo import jit, _rule, _NA, _X, _W

@jit
def pot2(P, nown, X):
    """out[i, b] = p, p_x, p_y, p_xx, p_xy, p_yy; P[:, 1] is the owner; the solid lies to the left of a straight piece"""
    A = np.zeros((len(X), nown, 6))
    for i in range(len(X)):
        x, y = X[i, 0], X[i, 1]
        for j in range(len(P)):
            p = P[j]; o = int(p[1])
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
