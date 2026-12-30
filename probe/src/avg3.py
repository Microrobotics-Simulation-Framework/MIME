"""Averages over a body's true surface (box or bent sheet), weight 1/r^pw, by panels halved until small against their distance. Copied from seats/r7rc3/pub/form3.py; 4 Gauss points a side instead of 6, and only the first nf fields."""
import math, numpy as np, numba as nb
opt = dict(cache=True, fastmath=False, nogil=True)
GX, GW = np.polynomial.legendre.leggauss(4)
@nb.njit(parallel=True, **opt)
def averages(x, h, Rad, c, Qm, pat, pw, eta, nf=18):
    """x (n, 3); body box half sizes h, bend radius Rad (0: flat, axes Qm); pat (m, 6): axis of the face, its sign, ranges of the two others.
    -> W (n, 10) and sums N (n, 18, 10) of y - x, X, X + F (x - y), F with weight 1/r^pw and the weight's slopes; number of panels"""
    n = len(x); W = np.zeros((n, 10)); N = np.zeros((n, nf, 10)); cnt = np.zeros(n, np.int64); ng = len(GX)
    for i in nb.prange(n):
        st = np.empty((4000, 5)); m = 0; f = np.zeros(18); K = np.zeros(10); q = np.zeros(3); px, py, pz = x[i]
        for k in range(len(pat)): st[m, 0] = pat[k, 0] * pat[k, 1] + (.5 * pat[k, 1]); st[m, 1:] = pat[k, 2:]; m += 1
        while m:
            m -= 1; z = st[m, 0]; sg = 1. if z > 0 else -1.; a = int(abs(z)); u0, u1, v0, v1 = st[m, 1], st[m, 2], st[m, 3], st[m, 4]; b = (a + 1) % 3; e = (a + 2) % 3; q[a] = sg * h[a]; q[b] = .5 * (u0 + u1); q[e] = .5 * (v0 + v1)
            if Rad > 0: r = Rad - q[2]; t = q[0] / Rad; y0, y1, y2 = c[0] + r * math.sin(t), c[1] + q[1], c[2] + Rad - r * math.cos(t)
            else: y0 = c[0] + Qm[0, 0] * q[0] + Qm[0, 1] * q[1] + Qm[0, 2] * q[2]; y1 = c[1] + Qm[1, 0] * q[0] + Qm[1, 1] * q[1] + Qm[1, 2] * q[2]; y2 = c[2] + Qm[2, 0] * q[0] + Qm[2, 1] * q[1] + Qm[2, 2] * q[2]
            hu, hv = .5 * (u1 - u0), .5 * (v1 - v0); D = math.sqrt((px - y0)**2 + (py - y1)**2 + (pz - y2)**2); hm = max(hu, hv)
            if hm > eta * D and m < 3990 and hm > 1e-7:
                if hu > 2 * hv: w = q[b]; st[m] = np.array([z, u0, w, v0, v1]); st[m + 1] = np.array([z, w, u1, v0, v1]); m += 2
                elif hv > 2 * hu: w = q[e]; st[m] = np.array([z, u0, u1, v0, w]); st[m + 1] = np.array([z, u0, u1, w, v1]); m += 2
                else: w, s = q[b], q[e]; st[m] = np.array([z, u0, w, v0, s]); st[m + 1] = np.array([z, w, u1, v0, s]); st[m + 2] = np.array([z, u0, w, s, v1]); st[m + 3] = np.array([z, w, u1, s, v1]); m += 4
                continue
            cnt[i] += 1; ub, vb = q[b], q[e]
            for ia in range(ng):
                q[b] = ub + hu * GX[ia]
                for ib in range(ng):
                    q[e] = vb + hv * GX[ib]; w = GW[ia] * GW[ib] * hu * hv
                    if Rad > 0:
                        r = Rad - q[2]; t = q[0] / Rad; S, C = math.sin(t), math.cos(t); y0, y1, y2 = c[0] + r * S, c[1] + q[1], c[2] + Rad - r * C; g = Rad / r
                        if a != 0: w /= g
                        F = (g * C, 0., g * S, 0., 1., 0., -S, 0., C)
                    else:
                        y0 = c[0] + Qm[0, 0] * q[0] + Qm[0, 1] * q[1] + Qm[0, 2] * q[2]; y1 = c[1] + Qm[1, 0] * q[0] + Qm[1, 1] * q[1] + Qm[1, 2] * q[2]; y2 = c[2] + Qm[2, 0] * q[0] + Qm[2, 1] * q[1] + Qm[2, 2] * q[2]; F = (Qm[0, 0], Qm[1, 0], Qm[2, 0], Qm[0, 1], Qm[1, 1], Qm[2, 1], Qm[0, 2], Qm[1, 2], Qm[2, 2])
                    d0, d1, d2 = px - y0, py - y1, pz - y2; r2 = d0 * d0 + d1 * d1 + d2 * d2; k0 = w * r2**(-.5 * pw); k1 = -pw * k0 / r2; k2 = -(pw + 2) * k1 / r2
                    K[0] = k0; K[1] = k1 * d0; K[2] = k1 * d1; K[3] = k1 * d2; K[4] = k1 + k2 * d0 * d0; K[5] = k1 + k2 * d1 * d1; K[6] = k1 + k2 * d2 * d2; K[7] = k2 * d0 * d1; K[8] = k2 * d0 * d2; K[9] = k2 * d1 * d2
                    f[0], f[1], f[2] = -d0, -d1, -d2
                    if nf > 3:
                      for j in range(3): f[3 + j] = q[j]; f[6 + j] = q[j] + F[3 * j] * d0 + F[3 * j + 1] * d1 + F[3 * j + 2] * d2
                      for j in range(9): f[9 + j] = F[j]
                    for l in range(10): W[i, l] += K[l]
                    for j in range(nf):
                        fj = f[j]
                        for l in range(10): N[i, j, l] += fj * K[l]
    return W, N, cnt
@nb.njit(parallel=True, cache=True)
def seen(Y, N, h, Rad, c, Qm, pat, eta):
    """integral over a body's surface of max(0, n.r)/r^5, r from y: what the outward side of a face at y has before it"""
    o = np.zeros(len(Y)); g = 1/math.sqrt(3.)
    for i in nb.prange(len(Y)):
        st = np.empty((3000, 5)); m = 0; q = np.zeros(3)
        for k in range(len(pat)): st[m, 0] = pat[k, 0]*pat[k, 1]+.5*pat[k, 1]; st[m, 1:] = pat[k, 2:]; m += 1
        while m:
            m -= 1; z = st[m, 0]; sg = 1. if z > 0 else -1.; a = int(abs(z)); u0, u1, v0, v1 = st[m, 1], st[m, 2], st[m, 3], st[m, 4]; b = (a+1) % 3; e = (a+2) % 3; q[a] = sg*h[a]; hu, hv = .5*(u1-u0), .5*(v1-v0)
            for t in range(5):
                w = (0., 0., g, -g, g)[t] if t == 0 else (g if t % 2 else -g); y = 0. if t == 0 else (g if t < 3 else -g); q[b] = .5*(u0+u1)+(0. if t == 0 else w)*hu; q[e] = .5*(v0+v1)+y*hv
                if Rad > 0: r = Rad-q[2]; s = q[0]/Rad; d0, d1, d2 = c[0]+r*math.sin(s)-Y[i, 0], c[1]+q[1]-Y[i, 1], c[2]+Rad-r*math.cos(s)-Y[i, 2]
                else: d0 = c[0]+Qm[0, 0]*q[0]+Qm[0, 1]*q[1]+Qm[0, 2]*q[2]-Y[i, 0]; d1 = c[1]+Qm[1, 0]*q[0]+Qm[1, 1]*q[1]+Qm[1, 2]*q[2]-Y[i, 1]; d2 = c[2]+Qm[2, 0]*q[0]+Qm[2, 1]*q[1]+Qm[2, 2]*q[2]-Y[i, 2]
                r2 = d0*d0+d1*d1+d2*d2
                if t == 0:
                    if max(hu, hv) > eta*math.sqrt(r2) and m < 2990 and max(hu, hv) > 1e-4:
                        if hu > hv: s = q[b]; st[m] = np.array([z, u0, s, v0, v1]); st[m+1] = np.array([z, s, u1, v0, v1]); m += 2
                        else: s = q[e]; st[m] = np.array([z, u0, u1, v0, s]); st[m+1] = np.array([z, u0, u1, s, v1]); m += 2
                        break
                    continue
                p = N[i, 0]*d0+N[i, 1]*d1+N[i, 2]*d2
                if p > 0: o[i] += hu*hv*p*r2**-2.5
    return o
