"""raw3.py: the first code's functions at its own volume points: d_d (weight x function) for the 27 local functions, and the points' weights."""
import numpy as np
from numba import njit
from core import cell_quad
from fd import phis
from bx import scal


@njit(cache=False)
def points(leaf, h, org, C, R, lk, gx, gw, fx, fw, ownp, e, a, l, z, deg, N, phi):
    P, W = np.empty((60000, 3)), np.empty(60000)
    x0, S, G = np.empty(3), np.empty(27), np.empty((27, 3))
    e1, e2, gP = np.empty(3), np.empty(3), np.empty(3)
    for i in range(3):
        x0[i] = org[i] + h * leaf[i]
    m = cell_quad(x0, h, C, R, gx, gw, fx, fw, P, W)
    A = np.empty((m, 27, 3))
    for i in range(m):
        p1, d1, p2, d2 = phis(P[i], C, R, phi, e1, e2)
        ph = p1 + p2
        wh = 1 / (1 + lk * ph)
        dw = -lk * wh * wh
        for d in range(3):
            gP[d] = d1 * e1[d] + d2 * e2[d]
        scal(P[i], x0, h, ownp, e, a, l, z, deg, N, S, G)
        for j in range(27):
            for d in range(3):
                A[i, j, d] = S[j] * dw * gP[d] + wh * G[j, d]
    return A, W[:m].copy()
