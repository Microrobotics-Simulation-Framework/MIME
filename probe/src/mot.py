import numpy as np
from numba import njit, prange, get_num_threads, get_thread_id
from core import cell_quad, touches, bodytouch
from fd import phis
from bx import scal, face_quad

@njit(cache=False)
def vel(x, c, V, out):
    a = x[0] - c[0]
    b = x[1] - c[1]
    g = x[2] - c[2]
    for t in range(V.shape[0]):
        out[t, 0] = V[t, 0] + V[t, 4] * g - V[t, 5] * b
        out[t, 1] = V[t, 1] + V[t, 5] * a - V[t, 3] * g
        out[t, 2] = V[t, 2] + V[t, 3] * b - V[t, 4] * a

@njit(parallel=True, cache=False)
def asm6(leaf, hk, org, C, R, lk, gx, gw, fx, fw, qx, qw, ownp, e, a, l, z, deg, N, refd, rows, phi, V, fe, ge, e0):
    nt = get_num_threads()
    BP = np.empty((nt, 60000, 3))
    BW = np.empty((nt, 60000))
    FP = np.empty((nt, 20000, 3))
    FW = np.empty((nt, 20000))
    nv = V.shape[0]
    for c in prange(len(leaf)):
        th = get_thread_id()
        P = BP[th]
        W = BW[th]
        Q = FP[th]
        Y = FW[th]
        h = hk[c]
        x0 = np.empty(3)
        S = np.empty(27)
        G = np.empty((27, 3))
        e1 = np.empty(3)
        e2 = np.empty(3)
        gP = np.empty(3)
        gs = np.empty(3)
        q_ = np.empty(4)
        vq = np.empty((nv, 3))
        LL = np.empty((nv, 9))
        for i in range(3):
            x0[i] = org[i] + h * leaf[c, i]
        m = cell_quad(x0, h, C, R, gx, gw, fx, fw, P, W)
        mt = np.zeros(3)
        v = 0.0
        gV = np.zeros((4, nv))
        gI = np.zeros((2, 4, nv))
        fe[c] = 0
        e0[c] = 0
        Ab = np.zeros(nv)
        for i in range(m):
            v += W[i]
            for d in range(3):
                mt[d] += W[i] * (P[i, d] - a[c, d]) / l[c, d]
        for d in range(3):
            mt[d] /= v
        for i in range(m):
            p1, d1, p2, d2 = phis(P[i], C, R, phi, e1, e2)
            ph = p1 + p2
            wh = 1 / (1 + lk * ph)
            dw = -lk * wh * wh
            g_ = p1 / ph if ph > 0 else 0.0
            gc = p2 / ph if ph > 0 else 1.0
            for d in range(3):
                gP[d] = d1 * e1[d] + d2 * e2[d]
            for d in range(3):
                gs[d] = (d1 * e1[d] * ph - p1 * gP[d]) / ph ** 2 if ph > 0 else 0.0
            scal(P[i], x0, h, ownp[c], e[c], a[c], l[c], z[c], deg[c], N[c], S, G)
            q_[0] = 1.0
            vel(P[i], C[0], V, vq)
            for d in range(3):
                q_[1 + d] = (P[i, d] - a[c, d]) / l[c, d] - mt[d]
            for t in range(nv):
                dv = 0.0
                for p in range(3):
                    dv += vq[t, p] * gs[p]
                    gI[0, 1 + p, t] -= W[i] * vq[t, p] * g_ / l[c, p]
                    gI[1, 1 + p, t] += W[i] * vq[t, p] * gc / l[c, p]
                    for q in range(3):
                        LL[t, 3 * p + q] = vq[t, p] * gs[q] + vq[t, q] * gs[p]
                for k in range(4):
                    gV[k, t] += W[i] * q_[k] * dv
                for u in range(t + 1):
                    x = 0.0
                    for p in range(9):
                        x += LL[t, p] * LL[u, p]
                    e0[c, t, u] += 0.5 * W[i] * x
            for j in range(27):
                for d in range(3):
                    x = W[i] * (S[j] * dw * gP[d] + wh * G[j, d])
                    for p in range(3):
                        for t in range(nv):
                            fe[c, 3 * j + p, t] -= x * LL[t, 3 * d + p]
        if rows > 0:
            nr = 0.0
            fr = 0.0
            for d in range(3):
                t_ = max(x0[d] - C[0, d], C[0, d] - x0[d] - h, 0.0)
                nr += t_ * t_
                t_ = max(abs(x0[d] - C[1, d]), abs(x0[d] + h - C[1, d]))
                fr += t_ * t_
            body = bodytouch(x0, h, C, R)
            cav = touches(x0, h, C, R)
            for d in range(3):
                for sd in range(2):
                    sg = 2.0 * sd - 1
                    ns = 2 if refd[c, 2 * d + sd] else 1
                    hh = h / ns
                    for su in range(ns):
                        for sv in range(ns):
                            u0 = x0[(d + 1) % 3] + hh * su
                            v0 = x0[(d + 2) % 3] + hh * sv
                            pl = x0[d] + h * sd
                            if body and cav:
                                n = face_quad(d, pl, u0, v0, hh, C, R, 1, qx, qw, Q, Y)
                                for i in range(n):
                                    vel(Q[i], C[0], V, vq)
                                    for t in range(nv):
                                        Ab[t] += sg * vq[t, d] * Y[i]
                            n = face_quad(d, pl, u0, v0, hh, C, R, 0, qx, qw, Q, Y)
                            for i in range(n):
                                p1, d1, p2, d2 = phis(Q[i], C, R, phi, e1, e2)
                                ph = p1 + p2
                                g_ = p1 / ph if ph > 0 else 0.0
                                gc = p2 / ph if ph > 0 else 1.0
                                q_[0] = 1.0
                                vel(Q[i], C[0], V, vq)
                                for p in range(3):
                                    q_[1 + p] = (Q[i, p] - a[c, p]) / l[c, p] - mt[p]
                                for k in range(4):
                                    for t in range(nv):
                                        gI[0, k, t] += sg * vq[t, d] * Y[i] * q_[k] * g_
                                        gI[1, k, t] -= sg * vq[t, d] * Y[i] * q_[k] * gc
            k1 = 4 if rows == 2 else 1
            for t in range(nv):
                if body and cav:
                    gV[0, t] = gI[0, 0, t] + Ab[t]
                elif body:
                    gV[:k1, t] = gI[1, :k1, t]
                else:
                    gV[:k1, t] = gI[0, :k1, t]
        ge[c] = -gV

def six(S, Lf):
    V = np.eye(6)
    V[3:] /= S.R[0]
    nl = len(Lf.lv)
    fe = np.empty((nl, 81, 6))
    ge = np.empty((nl, 4, 6))
    e0 = np.empty((nl, 6, 6))
    asm6(*Lf.arg, V, fe, ge, e0)
    if getattr(S, "mass", 0):
        fe += Lf.fm
        e0 += Lf.em
    D = e0.sum(0)
    D = np.tril(D) + np.tril(D, -1).T
    net = ge[:, 0].sum(0) / np.abs(ge[:, 0]).sum(0)
    G = np.einsum('cij,cjt->cit', Lf.Mm, ge).reshape(-1, 6)
    return (Lf.Gact.T @ fe.reshape(-1, 6), np.column_stack([S.proj(c) for c in G.T]), D, net)
