"""the two kernels that evaluate the cell functions, with one cell size a cell"""
import numpy as np
from numba import njit
from zpot_kern import mul


@njit(cache=True, fastmath=True)
def columns(H, B, bod, cen, num, nd, N, P, cells, h, tf, ta, tb, vel, r):
    """rows of strain (and velocity) of all functions: order cells x terms, then nd numbers and motions. cells (m, 2) centres; N (m, 6, n) weights."""
    m = len(cells); nt = len(tf); n = len(P); C = np.zeros(((4 if vel else 2) * n, m * nt + nd)); X = np.empty((6, n)); Y = np.empty((6, n)); mo = np.empty((3, 3, 6, n)); q = np.empty((6, n)); X[:] = 0; Y[:] = 0; psi = np.empty((6, n))
    def put(j):
        for p in range(n): C[p, j] = 2 * psi[4, p] * r[p]
        for p in range(n): C[n + p, j] = 2 * (psi[5, p] - psi[3, p]) * r[p]
        if vel:
            for p in range(n): C[2 * n + p, j] = psi[2, p] * r[p] * vel
            for p in range(n): C[3 * n + p, j] = -psi[1, p] * r[p] * vel
    for c in range(m):
        X[1] = 1 / h[c]; Y[2] = 1 / h[c]; X[0] = (P[:, 0] - cells[c, 0]) / h[c]; Y[0] = (P[:, 1] - cells[c, 1]) / h[c]; mo[0, 0] = N[c]
        for a in range(3):
            for b in range(3 - a):
                if a: mul(mo[a - 1, b], X, mo[a, b], 6)
                elif b: mul(mo[a, b - 1], Y, mo[a, b], 6)
        for t in range(nt): mul(B[tf[t]], mo[ta[t], tb[t]], psi, 6); put(c * nt + t)
    j0 = m * nt; R = np.zeros((3, 6, n))
    for k in range(len(H)):
        if num[k] >= 0:
            for a in range(6):
                for p in range(n): psi[a, p] = H[k, a, p]
            C2 = j0 + num[k]
            for p in range(n): C[p, C2] += 2 * psi[4, p] * r[p]; C[n + p, C2] += 2 * (psi[5, p] - psi[3, p]) * r[p]
            if vel:
                for p in range(n): C[2 * n + p, C2] += psi[2, p] * r[p] * vel; C[3 * n + p, C2] -= psi[1, p] * r[p] * vel
        b = bod[k]
        if b >= 0:
            for p in range(n):
                x = P[p, 0] - cen[b, 0]; y = P[p, 1] - cen[b, 1]; R[0, 0, p] = y; R[0, 2, p] = 1; R[1, 0, p] = -x; R[1, 1, p] = -1; R[2, 0, p] = -(x * x + y * y) / 2; R[2, 1, p] = -x; R[2, 2, p] = -y; R[2, 3, p] = -.5; R[2, 5, p] = -.5
            for a in range(3):
                mul(R[a], H[k], psi, 6); C2 = j0 + nd - 3 * len(cen) + 3 * b + a
                for p in range(n): C[p, C2] += 2 * psi[4, p] * r[p]; C[n + p, C2] += 2 * (psi[5, p] - psi[3, p]) * r[p]
                if vel:
                    for p in range(n): C[2 * n + p, C2] += psi[2, p] * r[p] * vel; C[3 * n + p, C2] -= psi[1, p] * r[p] * vel
    return C


@njit(cache=True, fastmath=True)
def field(H, B, bod, cen, num, N, P, cells, h, tf, ta, tb, X, Z, U):
    """velocity and strain (u, v, 2 e_xy.., ) of given coefficients: X (m, nt, nr), Z (nz, nr), U (3 nb, nr) -> (nr, 4, n)"""
    m = len(cells); nt = len(tf); n = len(P); nr = X.shape[2]; O = np.zeros((nr, 4, n)); psi = np.zeros((6, n)); x = np.zeros((6, n)); y = np.zeros((6, n)); mo = np.empty((3, 3, 6, n)); q = np.empty((6, n)); t2 = np.empty((6, n)); R = np.zeros((3, 6, n))
    for r in range(nr):
        psi[:] = 0
        for c in range(m):
            if r == 0 or m > 1:
                x[1] = 1 / h[c]; y[2] = 1 / h[c]; x[0] = (P[:, 0] - cells[c, 0]) / h[c]; y[0] = (P[:, 1] - cells[c, 1]) / h[c]; mo[0, 0] = N[c]
                for a in range(3):
                    for b in range(3 - a):
                        if a: mul(mo[a - 1, b], x, mo[a, b], 6)
                        elif b: mul(mo[a, b - 1], y, mo[a, b], 6)
            for f in range(len(B)):
                q[:] = 0; any_ = False
                for t in range(nt):
                    if tf[t] == f and X[c, t, r] != 0: q += X[c, t, r] * mo[ta[t], tb[t]]; any_ = True
                if any_: mul(B[f], q, t2, 6); psi += t2
        for k in range(len(H)):
            if num[k] >= 0: psi += Z[num[k], r] * H[k]
            b = bod[k]
            if b >= 0:
                q[:] = 0
                for p in range(n):
                    a0 = P[p, 0] - cen[b, 0]; a1 = P[p, 1] - cen[b, 1]; q[0, p] = U[3 * b, r] * a1 - U[3 * b + 1, r] * a0 - U[3 * b + 2, r] * (a0 * a0 + a1 * a1) / 2
                    q[1, p] = -U[3 * b + 1, r] - U[3 * b + 2, r] * a0; q[2, p] = U[3 * b, r] - U[3 * b + 2, r] * a1; q[3, p] = -U[3 * b + 2, r] / 2; q[5, p] = -U[3 * b + 2, r] / 2
                mul(q, H[k], t2, 6); psi += t2
        for p in range(n): O[r, 0, p] = psi[2, p]; O[r, 1, p] = -psi[1, p]; O[r, 2, p] = 2 * psi[4, p]; O[r, 3, p] = 2 * (psi[5, p] - psi[3, p])
    return O


