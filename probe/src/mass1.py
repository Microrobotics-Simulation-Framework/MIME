"""The mass of the first code's leaves, by its own points and functions: roots of the integral of u . u, u = w (functions) + q V."""
import numpy as np
from numba import njit
from core import cell_quad
from fd import phis
from bx import scal
from mot import vel


@njit(cache=False)
def points(x0, h, C, R, lk, gx, gw, fx, fw, ownp, e, a, l, z, deg, N, phi, V, P, W):
    m = cell_quad(x0, h, C, R, gx, gw, fx, fw, P, W)
    X = np.empty((m, 27)); Y = np.empty((m, V.shape[0], 3)); S = np.empty(27); G = np.empty((27, 3)); e1 = np.empty(3); e2 = np.empty(3); vq = np.empty((V.shape[0], 3))
    for i in range(m):
        p1, d1, p2, d2 = phis(P[i], C, R, phi, e1, e2); ph = p1 + p2; s = np.sqrt(W[i]); wh = 1 / (1 + lk * ph); g = p1 / ph if ph > 0 else 0.
        scal(P[i], x0, h, ownp, e, a, l, z, deg, N, S, G); vel(P[i], C[0], V, vq)
        for j in range(27): X[i, j] = s * wh * S[j]
        for t in range(V.shape[0]):
            for d in range(3): Y[i, t, d] = s * g * vq[t, d]
    return X, Y


def mass(Lf, cols):
    X, hk, org, C, R, lk, gx, gw, hx, hw, qx, qw, ownp, ee, a, l, z, deg, N, refd, rows, phi = Lf.arg
    V = np.eye(6); V[3:] /= R[0]
    P, W = np.empty((60000, 3)), np.empty(60000)
    G = Lf.Gact.tocsr()
    Dm, Lm = [], []
    for i in range(len(hk)):
        A, Y = points(org + hk[i] * X[i], hk[i], C, R, lk, gx, gw, hx, hw, ownp[i], ee[i], a[i], l[i], z[i], deg[i], N[i], phi, V, P, W)
        r = np.linalg.qr(np.concatenate([A, Y[:, :, 0], Y[:, :, 1], Y[:, :, 2]], 1), mode='r')
        k = len(r)
        g = G[81 * i:81 * i + 81][:, cols[i]].toarray()
        D, L = np.zeros((3 * k, len(cols[i]))), np.zeros((3 * k, 6))
        for d in range(3):
            D[d * k:(d + 1) * k] = r[:, :27] @ g[d::3]
            L[d * k:(d + 1) * k] = r[:, 27 + 6 * d:33 + 6 * d]
        Dm.append(D)
        Lm.append(L)
    return Dm, Lm
