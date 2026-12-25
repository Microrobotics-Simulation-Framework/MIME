"""graded.py: points that follow the layer beside a thin plate. Beside a plate of thickness t the weight and the lift turn over sqrt(h0 t) (the zeros of d^2 + t d + h0 t). Breaks at heights s, 4 s, 16 s, ... over the body's sheets, s = sqrt(h0 t) / 2, as long as they lie under the height of the piece itself; Gauss points between them. No other change."""
import numpy as np
from numba import njit
from cut3 import clip, area, M_

@njit(cache=False)
def breaks(a, b, l, u, bl, bu, s, o):
    """heights between a and b (l, u: the sheets below and above; bl, bu: they belong to the body), sorted into o"""
    n = 1; o[0] = a; H = b - a
    for k in range(2):
        if (bl if k == 0 else bu) == 0: continue
        d = s; m = (a - l) if k == 0 else (u - b)
        while d < m + H:
            if d > m and d > .25 * m:
                z = l + d if k == 0 else u - d
                if z > a and z < b and n < 60: o[n] = z; n += 1
            d *= 4
    o[n] = b; n += 1; q = np.sort(o[:n]); m = 1
    for i in range(1, n):
        if q[i] - q[m - 1] > 1e-3 * min(H, s): q[m] = q[i]; m += 1
    q[m - 1] = b; o[:m] = q[:m]
    return m

@njit(cache=False)
def quiet(T, lo, up, tl, tu, P, N, z0, z1, xy):
    """True if no sheet of the body is nearer to the piece than the piece's height"""
    H = z1 - z0
    for i in range(len(T)):
        t = T[i, 0]; k = T[i, 1]
        for j in range(N[i]):
            x = P[i, j, 0]; y = P[i, j, 1]
            if tl[t, k] and z0 - (lo[t, k, 0] + lo[t, k, 1] * x + lo[t, k, 2] * y) < H: return False
            if tu[t, k] and (up[t, k, 0] + up[t, k, 1] * x + up[t, k, 2] * y) - z1 < H: return False
    return True

@njit(cache=False)
def volume(P, N, A, B, T, lo, up, tl, tu, s, g, w):
    n = len(g); o = np.empty(64); cnt = 0
    for go in range(2):
        if go == 1: X = np.empty((cnt, 3)); W = np.empty(cnt); m = 0
        for i in range(len(P)):
            p = P[i]; t = T[i, 0]; k = T[i, 1]; l = lo[t, k]; u = up[t, k]
            for q in range(1, N[i] - 1):
                ux = p[q, 0] - p[0, 0]; uy = p[q, 1] - p[0, 1]; vx = p[q + 1, 0] - p[0, 0]; vy = p[q + 1, 1] - p[0, 1]; J = ux * vy - uy * vx
                for a in range(n):
                    for b in range(n):
                        x = p[0, 0] + g[a] * ((1 - g[b]) * ux + g[b] * vx); y = p[0, 1] + g[a] * ((1 - g[b]) * uy + g[b] * vy); z0 = A[i, 0] + A[i, 1] * x + A[i, 2] * y; z1 = B[i, 0] + B[i, 1] * x + B[i, 2] * y; r = breaks(z0, z1, l[0] + l[1] * x + l[2] * y, u[0] + u[1] * x + u[2] * y, tl[t, k], tu[t, k], s, o)
                        if go == 0: cnt += (r - 1) * n; continue
                        for e in range(r - 1):
                            for c in range(n): X[m, 0] = x; X[m, 1] = y; X[m, 2] = o[e] + (o[e + 1] - o[e]) * g[c]; W[m] = w[a] * g[a] * w[b] * J * (o[e + 1] - o[e]) * w[c]; m += 1
    return X, W

@njit(cache=False)
def upright(P, N, T, lo, up, tl, tu, d, c, s, g, w):
    """pieces of an upright face (coordinate d = c), polygons in (other, z)"""
    n = len(g); o = np.empty(64); cnt = 0; X = np.empty((0, 2)); W = np.empty(0); m = 0
    for go in range(2):
        if go == 1: X = np.empty((cnt, 2)); W = np.empty(cnt); m = 0
        for i in range(len(P)):
            p = P[i]; t = T[i, 0]; k = T[i, 1]; l = lo[t, k]; u = up[t, k]; v = np.sort(p[:N[i], 0].copy()); H = v[-1] - v[0]
            for q in range(N[i] - 1):
                if v[q + 1] - v[q] <= 1e-12 * H: continue
                for a in range(n):
                    x = v[q] + (v[q + 1] - v[q]) * g[a]; z0 = 1e300; z1 = -1e300
                    for e in range(N[i]):
                        f = (e + 1) % N[i]; x0 = p[e, 0] - x; x1 = p[f, 0] - x
                        if (x0 > 0) != (x1 > 0): z = p[e, 1] + x0 / (x0 - x1) * (p[f, 1] - p[e, 1]); z0 = min(z0, z); z1 = max(z1, z)
                    if z1 <= z0: continue
                    X0 = c if d == 0 else x; Y0 = x if d == 0 else c; r = breaks(z0, z1, l[0] + l[1] * X0 + l[2] * Y0, u[0] + u[1] * X0 + u[2] * Y0, tl[t, k], tu[t, k], s, o)
                    if go == 0: cnt += (r - 1) * n; continue
                    for e in range(r - 1):
                        for b in range(n): X[m, 0] = x; X[m, 1] = o[e] + (o[e + 1] - o[e]) * g[b]; W[m] = (v[q + 1] - v[q]) * w[a] * (o[e + 1] - o[e]) * w[b]; m += 1
    return X, W

@njit(cache=False)
def strips(P, N, T, lo, up, tl, tu, c, s, h):
    """pieces of the face z = c cut along the lines at heights s, 4 s, ... over the body's sheets; h: the cell"""
    A = [P[i, :N[i]].copy() for i in range(len(P))]; own = [i for i in range(len(P))]; b = np.empty((M_ * 2, 2))
    for sd in range(2):
        A2 = [P[0, :1].copy()]; o2 = [0]
        for j in range(len(A)):
            i = own[j]; t = T[i, 0]; k = T[i, 1]; p = A[j]; f = -lo[t, k] if sd == 0 else up[t, k].copy(); f[0] += c if sd == 0 else -c; tag = tl[t, k] if sd == 0 else tu[t, k]; v = f[0] + p[:, 0] * f[1] + p[:, 1] * f[2]; d = s
            if tag:
                while d < v.max():
                    if d > v.min() and d < h:
                        r = clip(p, len(p), d - f[0], -f[1], -f[2], b)
                        if r: A2.append(b[:r].copy()); o2.append(i)
                        r = clip(p, len(p), f[0] - d, f[1], f[2], b)
                        if r == 0: break
                        p = b[:r].copy()
                    d *= 4
            A2.append(p); o2.append(i)
        A = A2[1:]; own = o2[1:]
    Q = np.empty((len(A), M_ * 2, 2)); M = np.empty(len(A), np.int64)
    for j in range(len(A)): M[j] = len(A[j]); Q[j, :M[j]] = A[j]
    return Q, M
