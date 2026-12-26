"""green.py: velocity of a point force inside a fixed ball of radius a (centre 0), wall-corrected part in closed form.
free part d_ij / r + d_i d_j / r^3; full = free + img (viscosity 1, factor 1 / 8 pi left out)"""
import math, numpy as np, numba as nb
jit = nb.njit(cache=False, error_model='numpy')
@jit
def img(x, y, a, O):
    m0 = math.sqrt(y[0]**2 + y[1]**2 + y[2]**2); c = a / m0; c3 = c * c * c; z = c * c; m = a * c; m2 = m * m                # image point Y = z y, |Y| = m
    Y0, Y1, Y2 = z * y[0], z * y[1], z * y[2]; r0, r1, r2 = x[0] - Y0, x[1] - Y1, x[2] - Y2; q2 = r0 * r0 + r1 * r1 + r2 * r2; s = math.sqrt(q2); i1 = 1 / s; i3 = i1 / q2; i5 = i3 / q2
    k = 1 - 1 / z; xr = x[0] * r0 + x[1] * r1 + x[2] * r2; Yr = Y0 * r0 + Y1 * r1 + Y2 * r2; xY = x[0] * Y0 + x[1] * Y1 + x[2] * Y2; den = m2 - a * a; T = -(i1 + 2 * Yr * i3) / den; q = m2 - xY + m * s; w = a * a - (x[0]**2 + x[1]**2 + x[2]**2)
    rho = (r0, r1, r2); Y = (Y0, Y1, Y2)
    for j in range(3):
        Fr, FY, xF = rho[j], Y[j], x[j]; A = 2 * FY / m2 - 0.; B = 2 * FY - xF + FY * s / m - m * Fr * i1
        for i in range(3):
            d = 1. if i == j else 0.; e = k * Y[i]; eF = k * FY
            u = c * d * i1 + c3 * (rho[i] * Fr + e * Fr + rho[i] * eF) * i3 + c3 * e * eF * T
            gq = -Y[i] + m * rho[i] * i1; gN = d * i3 - 3 * Fr * rho[i] * i5; gL = -gq / (q * m)
            gM = FY / (m2 * m) * gq / q + (-(-d + FY * rho[i] * i1 / m - m * (d * i1 - Fr * rho[i] * i3)) / q + B * gq / (q * q)) / m
            gS = -rho[i] * i3; gD = -(rho[i] * i3 + x[i] * i3 - 3 * xr * rho[i] * i5)
            gp = -.5 * (-(c - c3) * gM + c3 * k * (gN + 2 * gM) + c3 * k * k * FY * (2 * gD + 5 * gS + 3 * gL) / den)
            O[i, j] = -u + w * gp
def free(x, y): d = x - y; r = np.linalg.norm(d); return np.eye(3) / r + np.outer(d, d) / r**3
if __name__ == '__main__':
    R = np.random.default_rng(1); a = 4.; O = np.empty((3, 3)); O2 = np.empty((3, 3)); w = v = dv = 0
    for _ in range(200):
        y = R.standard_normal(3); y *= a * R.uniform(.05, .999) / np.linalg.norm(y); x = R.standard_normal(3); x *= a / np.linalg.norm(x); img(x, y, a, O); w = max(w, abs(O + free(x, y)).max() / abs(free(x, y)).max())
        x = x * R.uniform(.05, .999); img(x, y, a, O); img(y, x, a, O2); v = max(v, abs(O - O2.T).max() / abs(O).max()); dd = np.zeros(3); h = 1e-5
        for i in range(3): e = np.eye(3)[i] * h; img(x + e, y, a, O); img(x - e, y, a, O2); dd += (O - O2)[i] / (2 * h)
        dv = max(dv, abs(dd).max() / abs(O).max())
    print('at the wall %.1e, symmetry %.1e, divergence %.1e' % (w, v, dv))
