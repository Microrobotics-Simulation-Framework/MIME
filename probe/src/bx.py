import numpy as np, scipy.sparse as sp, scipy.linalg as sla, time
from numba import njit, prange, get_num_threads, get_thread_id
from core import cell_quad, _q2, gauss, touches, bodytouch
import fd, lf, dev, dev2
from fd import phis, O3
NB = np.array([[i, j, k] for i in (-1, 0, 1) for j in (-1, 0, 1) for k in (-1, 0, 1) if (i, j, k) != (0, 0, 0)])
VI = {2: np.array([[1, 0, 0], [-0.5, 2, -0.5], [0, 0, 1.0]]), 1: np.eye(2), 0: np.eye(1)}
TS = {2: np.array([0, 0.5, 1]), 1: np.array([0.0, 1]), 0: np.array([0.5])}

def bern(t, n):
    t = np.asarray(t, float)
    return np.stack({2: [(1 - t) ** 2, 2 * t * (1 - t), t * t], 1: [1 - t, t], 0: [np.ones_like(t)]}[n], -1)

class Cell:

    def __init__(s, x0, h, a, l, sh):
        s.x0, s.h, s.a, s.l = (x0, h, a, l)
        M = sh.reshape(3, 3, 3)
        s.e = np.array([[np.take(M, 0, d).all(), np.take(M, 2, d).all()] for d in range(3)]).astype(np.int64)
        s.own = np.flatnonzero(~sh)
        s.z = np.stack([a + l - x0, x0 + h - a], 1)
        s.deg = 2 - s.e.sum(1)
        s.keep = [np.arange(3)[s.e[d, 0]:3 - s.e[d, 1]] for d in range(3)]
        s.nf = int(np.prod(s.deg + 1))
        s.N = np.eye(s.nf)
        if s.nf > len(s.own):
            C = []
            done = np.zeros((3,) * 3, bool)
            on = np.zeros((3,) * 3, bool)
            for d in range(3):
                if s.e[d, 0]:
                    on[tuple([slice(None)] * d + [0])] = True
                if s.e[d, 1]:
                    on[tuple([slice(None)] * d + [2])] = True
            f1 = [s.val(d, x0[d] + h * np.arange(3) / 2) for d in range(3)]
            for d in range(3):
                u, v = [q for q in range(3) if q != d]
                for su in (0, 2):
                    for sv in (0, 2):
                        ix = [slice(None)] * 3
                        ix[u] = su
                        ix[v] = sv
                        ix = tuple(ix)
                        if M[ix].all() and (not on[ix].all()):
                            for i in range(s.deg[d] + 1):
                                g = [None] * 3
                                g[d] = np.eye(s.deg[d] + 1)[i]
                                g[u] = f1[u][su]
                                g[v] = f1[v][sv]
                                C.append(np.kron(np.kron(*g[:2]), g[2]))
                            done[ix] = True
            for i, j, k in np.argwhere(M & ~done & ~on):
                C.append(np.kron(np.kron(f1[0][i], f1[1][j]), f1[2][k]))
            C = np.array(C)
            C = C / np.linalg.norm(C, axis=1)[:, None]
            s.N = np.linalg.svd(C)[2][s.nf - len(s.own):].T

    def zf(s, d, x):
        return ((x - s.x0[d]) / s.z[d, 0] if s.e[d, 0] else 1.0) * ((s.x0[d] + s.h - x) / s.z[d, 1] if s.e[d, 1] else 1.0)

    def val(s, d, x):
        return bern((x - s.a[d]) / s.l[d], s.deg[d]) * np.asarray(s.zf(d, x) * np.ones_like(x))[..., None]

    def pts(s, d):
        return s.a[d] + s.l[d] * TS[s.deg[d]]

    def nodal(s):
        f = [s.val(d, s.x0[d] + s.h * np.arange(3) / 2) for d in range(3)]
        return np.kron(np.kron(f[0], f[1]), f[2])[s.own] @ s.N

    def conv(s):
        W = []
        for d in range(3):
            x = s.pts(d)
            xi = (x - s.x0[d]) / s.h
            et = (s.x0[d] + s.h - x) / s.h
            zl, zh = s.z[d] / s.h
            e = tuple(s.e[d])
            V = {(0, 0): [et * (1 - 2 * xi), 4 * xi * et, xi * (2 * xi - 1)], (1, 0): [4 * et * zl, (2 * xi - 1) * zl], (0, 1): [(1 - 2 * xi) * zh, 4 * xi * zh], (1, 1): [4 * zl * zh * np.ones_like(xi)]}[e]
            W.append(VI[s.deg[d]] @ np.stack(V, 1))
        ix = [9 * i + 3 * j + k for i in s.keep[0] for j in s.keep[1] for k in s.keep[2]]
        pos = {a: i for i, a in enumerate(ix)}
        return s.N.T @ np.kron(np.kron(W[0], W[1]), W[2])[:, [pos[a] for a in s.own]]

    def into(s, P):
        E = []
        for d in range(3):
            x = P.pts(d)
            v = bern((x - s.a[d]) / s.l[d], s.deg[d])
            f = np.ones_like(x)
            for q in (0, 1):
                same = s.x0[d] == P.x0[d] if q == 0 else s.x0[d] + s.h == P.x0[d] + P.h
                zx = x - s.x0[d] if q == 0 else s.x0[d] + s.h - x
                if P.e[d, q] and (not (same and s.e[d, q])):
                    return None
                if P.e[d, q]:
                    f = f * P.z[d, q] / s.z[d, q]
                elif s.e[d, q]:
                    f = f * zx / s.z[d, q]
            E.append(VI[P.deg[d]] @ (v * f[:, None]))
        return P.N.T @ np.kron(np.kron(E[0], E[1]), E[2]) @ s.N

@njit(parallel=True, cache=False)
def extents(leaf, hk, org, C, R, gx, gw, fx, fw, lo, hi):
    BP = np.empty((get_num_threads(), 60000, 3))
    BW = np.empty((get_num_threads(), 60000))
    for c in prange(len(leaf)):
        t = get_thread_id()
        x0 = np.empty(3)
        for i in range(3):
            x0[i] = org[i] + hk[c] * leaf[c, i]
        m = cell_quad(x0, hk[c], C, R, gx, gw, fx, fw, BP[t], BW[t])
        for i in range(3):
            a = BP[t, :m, i].min()
            b = BP[t, :m, i].max()
            e = (b - a) * gx[0] / (1 - 2 * gx[0])
            lo[c, i] = max(x0[i], a - e)
            hi[c, i] = min(x0[i] + hk[c], b + e)

@njit(cache=False)
def face_box(d, pl, u0, v0, hh, R, inside, gx, gw, P, W):
    if pl < R[2 + d] or pl > R[5 + d]:
        return 0
    ax = np.array([(d + 1) % 3, (d + 2) % 3])
    st = np.array([u0, v0])
    nq = (R.size - 8) // 6
    B = np.empty((2, 2 + 2 * nq))
    n = np.zeros(2, np.int64)
    for t in range(2):
        i = ax[t]
        a = max(st[t], R[2 + i])
        b = min(st[t] + hh, R[5 + i])
        if b - a <= 1e-13:
            return 0
        B[t, 0] = a
        n[t] = 1
        for q in np.sort(np.concatenate((R[8 + i::6], R[11 + i::6]))):
            if q - B[t, n[t] - 1] > 1e-13 and b - q > 1e-13:
                B[t, n[t]] = q
                n[t] += 1
        B[t, n[t]] = b
        n[t] += 1
    m = 0
    for i in range(n[0] - 1):
        for j in range(n[1] - 1):
            c0 = (B[0, i] + B[0, i + 1]) / 2
            c1 = (B[1, j] + B[1, j + 1]) / 2
            ins = False
            for q in range(nq):
                k = 8 + 6 * q
                ins = ins or (R[k + d] < pl < R[k + 3 + d] and R[k + ax[0]] < c0 < R[k + 3 + ax[0]] and R[k + ax[1]] < c1 < R[k + 3 + ax[1]])
            if ins != (inside == 1):
                continue
            l0 = B[0, i + 1] - B[0, i]
            l1 = B[1, j + 1] - B[1, j]
            for p in range(gx.size):
                for q in range(gx.size):
                    P[m, d] = pl
                    P[m, ax[0]] = B[0, i] + l0 * gx[p]
                    P[m, ax[1]] = B[1, j] + l1 * gx[q]
                    W[m] = l0 * l1 * gw[p] * gw[q]
                    m += 1
    return m

@njit(cache=False)
def face_quad_s(d, pl, u0, v0, hh, C, R, inside, gx, gw, P, W):
    u = (d + 1) % 3
    v = (d + 2) % 3
    q0 = R[0] ** 2 - (pl - C[0, d]) ** 2
    q1 = R[1] ** 2 - (pl - C[1, d]) ** 2
    n = 0
    if inside and q0 <= 0:
        return 0
    if q1 <= 0:
        return 0
    s = 0
    mu = u0 + hh / 2
    mv = v0 + hh / 2
    d0 = abs(np.sqrt((mu - C[0, u]) ** 2 + (mv - C[0, v]) ** 2 + (pl - C[0, d]) ** 2) - R[0])
    d1 = abs(np.sqrt((mu - C[1, u]) ** 2 + (mv - C[1, v]) ** 2 + (pl - C[1, d]) ** 2) - R[1])
    if d1 < d0:
        s = 1
    if abs(mu - C[s, u]) >= abs(mv - C[s, v]):
        a_ = u
        b_ = v
        a0 = u0
        b0 = v0
    else:
        a_ = v
        b_ = u
        a0 = v0
        b0 = u0
    a1 = a0 + hh
    b1 = b0 + hh
    B = np.empty(20)
    nb = 0
    B[0] = b0
    B[1] = b1
    nb = 2
    for s in range(2):
        q = q0 if s == 0 else q1
        if q <= 0:
            continue
        for af in (a0, a1):
            z = q - (af - C[s, a_]) ** 2
            if z > 0:
                for g in (-1, 1):
                    y = C[s, b_] + g * np.sqrt(z)
                    if b0 < y < b1:
                        B[nb] = y
                        nb += 1
        if a0 < C[s, a_] < a1:
            for g in (-1, 1):
                y = C[s, b_] + g * np.sqrt(q)
                if b0 < y < b1:
                    B[nb] = y
                    nb += 1
    B = np.sort(B[:nb])
    A = np.empty(8)
    for ib in range(nb - 1):
        L = B[ib + 1] - B[ib]
        if L <= 0:
            continue
        for i in range(gx.size):
            y = B[ib] + L * gx[i] ** 2 * (3 - 2 * gx[i])
            wy = L * gw[i] * 6 * gx[i] * (1 - gx[i])
            A[0] = a0
            A[1] = a1
            na = 2
            for s in range(2):
                z = (q0 if s == 0 else q1) - (y - C[s, b_]) ** 2
                if z > 0:
                    for g in (-1, 1):
                        x = C[s, a_] + g * np.sqrt(z)
                        if a0 < x < a1:
                            A[na] = x
                            na += 1
            S = np.sort(A[:na])
            for ia in range(na - 1):
                la = S[ia + 1] - S[ia]
                xm = (S[ia] + S[ia + 1]) / 2
                if la <= 0:
                    continue
                in0 = (xm - C[0, a_]) ** 2 + (y - C[0, b_]) ** 2 < q0
                in1 = (xm - C[1, a_]) ** 2 + (y - C[1, b_]) ** 2 < q1
                if inside and (not in0) or (not inside and (in0 or not in1)):
                    continue
                for j in range(gx.size):
                    P[n, d] = pl
                    P[n, a_] = S[ia] + la * gx[j]
                    P[n, b_] = y
                    W[n] = wy * la * gw[j]
                    n += 1
    return n

@njit(cache=False)
def face_quad_w(d, pl, u0, v0, hh, C, R, inside, gx, gw, P, W, cl, ch, m00):
    u = (d + 1) % 3
    v = (d + 2) % 3
    tube = R[1] > 0
    lo = np.empty(3)
    hi = np.empty(3)
    lo[d] = pl
    hi[d] = pl
    lo[u] = u0
    hi[u] = u0 + hh
    lo[v] = v0
    hi[v] = v0 + hh
    for i in range(3):
        if i == 0 or not tube:
            if i == d:
                if pl < R[2 + i] or pl > R[5 + i]:
                    return 0
            else:
                lo[i] = max(lo[i], R[2 + i])
                hi[i] = min(hi[i], R[5 + i])
                if i == 0:
                    lo[0] = max(lo[0], cl)
                    hi[0] = min(hi[0], ch)
                if hi[i] - lo[i] <= 1e-13:
                    return 0
    M = np.ones((2, 3))
    M[1, 0] = 0.0
    M[0, 0] = m00
    q0 = R[0] ** 2 - M[0, d] * (pl - C[0, d]) ** 2
    q1 = R[1] ** 2 - M[1, d] * (pl - C[1, d]) ** 2 if tube else 1e9
    n = 0
    if inside and q0 <= 0:
        return 0
    if q1 <= 0:
        return 0
    ns = 2 if tube else 1
    s = 0
    mu = (lo[u] + hi[u]) / 2
    mv = (lo[v] + hi[v]) / 2
    if tube:
        d0 = abs(np.sqrt(M[0, u] * (mu - C[0, u]) ** 2 + M[0, v] * (mv - C[0, v]) ** 2 + M[0, d] * (pl - C[0, d]) ** 2) - R[0])
        d1 = abs(np.sqrt(M[1, u] * (mu - C[1, u]) ** 2 + M[1, v] * (mv - C[1, v]) ** 2 + M[1, d] * (pl - C[1, d]) ** 2) - R[1])
        if d1 < d0:
            s = 1
    if M[s, u] * abs(mu - C[s, u]) >= M[s, v] * abs(mv - C[s, v]):
        a_ = u
        b_ = v
    else:
        a_ = v
        b_ = u
    a0 = lo[a_]
    a1 = hi[a_]
    b0 = lo[b_]
    b1 = hi[b_]
    B = np.empty(24)
    B[0] = b0
    B[1] = b1
    nb = 2
    for s in range(ns):
        q = q0 if s == 0 else q1
        if q <= 0 or M[s, b_] == 0:
            continue
        for ac in range(3):
            af = (a0, a1, C[s, a_])[ac]
            if ac == 2 and not (a0 < af < a1):
                continue
            z = q - M[s, a_] * (af - C[s, a_]) ** 2
            if z > 0:
                for g in (-1, 1):
                    y = C[s, b_] + g * np.sqrt(z)
                    if b0 < y < b1:
                        B[nb] = y
                        nb += 1
    B = np.sort(B[:nb])
    A = np.empty(8)
    for ib in range(nb - 1):
        L = B[ib + 1] - B[ib]
        if L <= 0:
            continue
        for i in range(gx.size):
            y = B[ib] + L * gx[i] ** 2 * (3 - 2 * gx[i])
            wy = L * gw[i] * 6 * gx[i] * (1 - gx[i])
            A[0] = a0
            A[1] = a1
            na = 2
            for s in range(ns):
                if M[s, a_] == 0:
                    continue
                z = (q0 if s == 0 else q1) - M[s, b_] * (y - C[s, b_]) ** 2
                if z > 0:
                    for g in (-1, 1):
                        x = C[s, a_] + g * np.sqrt(z)
                        if a0 < x < a1:
                            A[na] = x
                            na += 1
            S = np.sort(A[:na])
            for ia in range(na - 1):
                la = S[ia + 1] - S[ia]
                xm = (S[ia] + S[ia + 1]) / 2
                if la <= 0:
                    continue
                in0 = M[0, a_] * (xm - C[0, a_]) ** 2 + M[0, b_] * (y - C[0, b_]) ** 2 < q0
                in1 = (not tube) or M[1, a_] * (xm - C[1, a_]) ** 2 + M[1, b_] * (y - C[1, b_]) ** 2 < q1
                if inside and (not in0) or (not inside and (in0 or not in1)):
                    continue
                for j in range(gx.size):
                    P[n, d] = pl
                    P[n, a_] = S[ia] + la * gx[j]
                    P[n, b_] = y
                    W[n] = wy * la * gw[j]
                    n += 1
    return n

@njit(cache=False)
def face_quad(d, pl, u0, v0, hh, C, R, inside, gx, gw, P, W):
    if R.size == 2:
        return face_quad_s(d, pl, u0, v0, hh, C, R, inside, gx, gw, P, W)
    if R.size > 10:
        return face_box(d, pl, u0, v0, hh, R, inside, gx, gw, P, W)
    if R.size == 8:
        return face_quad_w(d, pl, u0, v0, hh, C, R, inside, gx, gw, P, W, -1e30, 1e30, 1.0)
    D = C.copy()
    n = 0
    a, b = C[0, 0] - R[8], C[0, 0] + R[8]
    for q in range(3):
        D[0, 0] = (a, C[0, 0], b)[q]
        lo, hi = ((-1e30, a), (a, b), (b, 1e30))[q]
        if d == 0 and not (lo < pl <= hi):
            continue
        m = face_quad_w(d, pl, u0, v0, hh, D, R, inside, gx, gw, P[n:], W[n:], lo, hi, (1.0, 0.0, 1.0)[q])
        if m < 0:
            return -1
        n += m
    return n

@njit(cache=False)
def scal(x, x0, h, ownp, e, a, l, z, deg, N, S, G):
    n = np.empty((3, 3))
    D = np.empty((3, 3))
    b = np.empty((3, 3))
    db = np.empty((3, 3))
    for d in range(3):
        _q2((x[d] - x0[d]) / h, h, n[d], D[d])
        t = (x[d] - a[d]) / l[d]
        f = 1.0
        df = 0.0
        if deg[d] == 2:
            b[d, 0] = (1 - t) ** 2
            b[d, 1] = 2 * t * (1 - t)
            b[d, 2] = t * t
            db[d, 0] = -2 * (1 - t) / l[d]
            db[d, 1] = (2 - 4 * t) / l[d]
            db[d, 2] = 2 * t / l[d]
        elif deg[d] == 1:
            b[d, 0] = 1 - t
            b[d, 1] = t
            db[d, 0] = -1 / l[d]
            db[d, 1] = 1 / l[d]
        else:
            b[d, 0] = 1.0
            db[d, 0] = 0.0
        if e[d, 0]:
            g = (x[d] - x0[d]) / z[d, 0]
            df = df * g + f / z[d, 0]
            f *= g
        if e[d, 1]:
            g = (x0[d] + h - x[d]) / z[d, 1]
            df = df * g - f / z[d, 1]
            f *= g
        for i in range(deg[d] + 1):
            db[d, i] = db[d, i] * f + b[d, i] * df
            b[d, i] *= f
    for i in range(27):
        p = i // 9
        q = i // 3 % 3
        r = i % 3
        if ownp[i] < 0:
            S[i] = n[0, p] * n[1, q] * n[2, r]
            G[i, 0] = D[0, p] * n[1, q] * n[2, r]
            G[i, 1] = n[0, p] * D[1, q] * n[2, r]
            G[i, 2] = n[0, p] * n[1, q] * D[2, r]
        else:
            S[i] = 0
            G[i, 0] = 0
            G[i, 1] = 0
            G[i, 2] = 0
            m = 0
            for i0 in range(deg[0] + 1):
                for i1 in range(deg[1] + 1):
                    for i2 in range(deg[2] + 1):
                        c = N[m, ownp[i]]
                        m += 1
                        S[i] += c * b[0, i0] * b[1, i1] * b[2, i2]
                        G[i, 0] += c * db[0, i0] * b[1, i1] * b[2, i2]
                        G[i, 1] += c * b[0, i0] * db[1, i1] * b[2, i2]
                        G[i, 2] += c * b[0, i0] * b[1, i1] * db[2, i2]

@njit(parallel=True, cache=False)
def asm2(leaf, hk, org, C, R, V, lk, gx, gw, fx, fw, qx, qw, ownp, e, a, l, z, deg, N, refd, rows, phi, Re, Be, fe, ge, Mm, e0, vol, flux):
    nt = get_num_threads()
    BP = np.empty((nt, 60000, 3))
    BW = np.empty((nt, 60000))
    FP = np.empty((nt, 20000, 3))
    FW = np.empty((nt, 20000))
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
        for i in range(3):
            x0[i] = org[i] + h * leaf[c, i]
        m = cell_quad(x0, h, C, R, gx, gw, fx, fw, P, W)
        X = np.zeros((max(m, 81), 81))
        LL = np.empty((m, 9))
        mt = np.zeros(3)
        v = 0.0
        BV = np.zeros((4, 81))
        BI = np.zeros((4, 81))
        gV = np.zeros(4)
        gI = np.zeros((2, 4))
        PR = np.empty((m, 4))
        fe[c] = 0
        e0[c] = 0
        for i in range(m):
            v += W[i]
            for d in range(3):
                mt[d] += W[i] * (P[i, d] - a[c, d]) / l[c, d]
        for d in range(3):
            mt[d] /= v
        vol[c] = v
        for i in range(m):
            sw = np.sqrt(W[i])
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
            for d in range(3):
                q_[1 + d] = (P[i, d] - a[c, d]) / l[c, d] - mt[d]
            for k in range(4):
                PR[i, k] = sw * q_[k]
            for j in range(27):
                for d in range(3):
                    x = S[j] * dw * gP[d] + wh * G[j, d]
                    X[i, 3 * j + d] = sw * x
                    for k in range(4):
                        BV[k, 3 * j + d] += W[i] * q_[k] * x
                    BI[1 + d, 3 * j + d] -= W[i] * S[j] * wh / l[c, d]
            dv = 0.0
            for p in range(3):
                dv += V[p] * gs[p]
                gI[0, 1 + p] -= W[i] * V[p] * g_ / l[c, p]
                gI[1, 1 + p] += W[i] * V[p] * gc / l[c, p]
                for q in range(3):
                    LL[i, 3 * p + q] = sw * (V[p] * gs[q] + V[q] * gs[p])
            for k in range(4):
                gV[k] += W[i] * q_[k] * dv
            for p in range(9):
                e0[c] += 0.5 * LL[i, p] ** 2
        for i in range(m):
            for j in range(27):
                for p in range(3):
                    fe[c, 3 * j + p] -= X[i, 3 * j] * LL[i, 3 * p] + X[i, 3 * j + 1] * LL[i, 3 * p + 1] + X[i, 3 * j + 2] * LL[i, 3 * p + 2]
        if rows > 0:
            nr = 0.0
            fr = 0.0
            Ab = 0.0
            flux[c] = 0
            for d in range(3):
                t = max(x0[d] - C[0, d], C[0, d] - x0[d] - h, 0.0)
                nr += t * t
                t = max(abs(x0[d] - C[1, d]), abs(x0[d] + h - C[1, d]))
                fr += t * t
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
                                    Ab += sg * V[d] * Y[i]
                            n = face_quad(d, pl, u0, v0, hh, C, R, 0, qx, qw, Q, Y)
                            for i in range(n):
                                p1, d1, p2, d2 = phis(Q[i], C, R, phi, e1, e2)
                                ph = p1 + p2
                                wh = 1 / (1 + lk * ph)
                                g_ = p1 / ph if ph > 0 else 0.0
                                gc = p2 / ph if ph > 0 else 1.0
                                scal(Q[i], x0, h, ownp[c], e[c], a[c], l[c], z[c], deg[c], N[c], S, G)
                                q_[0] = 1.0
                                for p in range(3):
                                    q_[1 + p] = (Q[i, p] - a[c, p]) / l[c, p] - mt[p]
                                for k in range(4):
                                    for j in range(27):
                                        if ownp[c, j] < 0:
                                            BI[k, 3 * j + d] += sg * Y[i] * q_[k] * wh * S[j]
                                    gI[0, k] += sg * V[d] * Y[i] * q_[k] * g_
                                    gI[1, k] -= sg * V[d] * Y[i] * q_[k] * gc
                                flux[c] += abs(V[d]) * Y[i] * g_
            k1 = 4 if rows == 2 else 1
            BV[:k1] = BI[:k1]
            if body and cav:
                gV[0] = gI[0, 0] + Ab
            elif body:
                gV[:k1] = gI[1, :k1]
            else:
                gV[:k1] = gI[0, :k1]
        Rq = np.linalg.qr(PR)[1]
        Mm[c] = np.linalg.inv(Rq).T
        Be[c] = BV
        ge[c] = -gV
        Re[c] = np.linalg.qr(X)[1]

class BLeaf(lf.Leaf):

    def __init__(s, S, d, base, box='box', rows='parts', scale='block', phi=0, nq=8, ng=4):
        t0 = time.time()
        s.__dict__.update({k: v for k, v in base.__dict__.items() if k not in ('D', 'Dt', 'B', 'Bt', 'f', 'gather', 'bload')})
        s.S = S
        s.box = box
        L = S.L
        lv = s.lv
        X = np.array([x for K, x in S.leaf], np.int64)
        hk = S.h0 / 2.0 ** lv
        nl = len(lv)
        gx, gw = gauss(ng)
        hx, hw = gauss(max(4, ng))
        qx, qw = gauss(nq)
        lo = np.empty((nl, 3))
        hi = np.empty((nl, 3))
        extents(X, hk, S.org, S.C, S.R, gx, gw, hx, hw, lo, hi)
        n0 = S.n[0]
        s.lat = {}
        kmin = 0
        while np.max(n0) / 2 ** (-kmin) > 2:
            kmin -= 1

        def nodes_surf(k, x):
            return lf.surf(S, k, 2 * x[None] + O3) if k > 0 else np.zeros(27, bool)
        for k in range(kmin, L + 1):
            q = np.flatnonzero(lv >= k)
            key = X[q] >> (lv[q] - k)[:, None] if len(q) else X[q]
            m = {}
            for e, x in zip(q, map(tuple, key.tolist())):
                m.setdefault(x, []).append(e)
            hh = S.h0 / 2.0 ** k
            cl = {}
            for x, es in m.items():
                xa = np.array(x)
                sh = nodes_surf(k, xa)
                for nb in NB:
                    if tuple((xa + nb).tolist()) in m:
                        sh = sh | ((O3 == nb + 1) | (nb == 0)).all(1)
                x0 = S.org + hh * xa
                a = lo[es].min(0)
                l = hi[es].max(0) - a
                if box != 'box':
                    a = x0.copy()
                    l = np.full(3, hh)
                cl[x] = Cell(x0, hh, a, l, sh)
                cl[x].es = es
            s.lat[k] = cl
        ownp = np.full((nl, 27), -1, np.int64)
        ee = np.empty((nl, 3, 2), np.int64)
        a = np.empty((nl, 3))
        l = np.empty((nl, 3))
        z = np.empty((nl, 3, 2))
        deg = np.empty((nl, 3), np.int64)
        N = np.zeros((nl, 27, 27))
        refd = np.zeros((nl, 6), np.int64)
        s.cell = []
        for i in range(nl):
            K = lv[i]
            c = s.lat[K][tuple(X[i].tolist())]
            s.cell.append(c)
            ownp[i, c.own] = np.arange(len(c.own)) if box != 'lag' else -1
            ee[i] = c.e
            a[i] = c.a
            l[i] = c.l
            z[i] = c.z
            deg[i] = c.deg
            N[i, :c.nf, :c.N.shape[1]] = c.N
            if K < L:
                for q in range(6):
                    y = X[i].copy()
                    y[q // 2] += 2 * (q % 2) - 1
                    p = 2 * y - S.o[K + 1]
                    refd[i, q] = ((p >= 0) & (p < S.n[K + 1])).all()
        Re = np.empty((nl, 81, 81))
        Be = np.empty((nl, 4, 81))
        fe = np.empty((nl, 81))
        ge = np.empty((nl, 4))
        Mm = np.empty((nl, 4, 4))
        e0 = np.empty(nl)
        vol = np.empty(nl)
        fl = np.zeros(nl)
        asm2(X, hk, S.org, S.C, S.R, np.asarray(d, float).copy(), float(S.lk[0]), gx, gw, hx, hw, qx, qw, ownp, ee, a, l, z, deg, N, refd, dict(vol=0, parts1=1, parts=2)[rows], phi, Re, Be, fe, ge, Mm, e0, vol, fl)
        assert (vol > 0).all()
        s.arg = (X, hk, S.org, S.C, S.R, float(S.lk[0]), gx, gw, hx, hw, qx, qw, ownp, ee, a, l, z, deg, N, refd, dict(vol=0, parts1=1, parts=2)[rows], phi)
        s.rawB = Be.copy()
        s.rawg = ge.copy()
        s.fluxscale = float(fl.sum())
        Re = fd.strain_root(Re)
        Gm = s.gather()
        act = s.act
        bs = lambda M, r_: sp.bsr_matrix((M, np.arange(nl), np.arange(nl + 1)), shape=(r_ * nl, 81 * nl)) @ Gm
        K_ = bs(Re, 81).tocsc()[:, act]
        Br = bs(Be, 4).tocsr()[:, act]
        kd = np.asarray(K_.multiply(K_).sum(0)).ravel()
        s.Braw = Br
        pos = np.full(3 * s.npt, -1, np.int64)
        pos[act] = np.arange(s.n)
        s.ownu = []
        Gp = Gm.tocsr()
        for i in range(nl):
            r_ = 81 * i + 3 * np.repeat(s.cell[i].own, 3) + np.tile(np.arange(3), len(s.cell[i].own))
            s.ownu.append(pos[Gp.indices[Gp.indptr[r_]]] if len(r_) else r_)
        M0 = Mm.copy()
        s.shape_num = np.full((nl, 2), np.nan)
        Kr = K_.tocsr()
        for i in range(nl):
            u = s.ownu[i]
            r_ = 3 * np.repeat(s.cell[i].own, 3) + np.tile(np.arange(3), len(s.cell[i].own))
            Bi = Br[4 * i:4 * i + 4]
            J = np.unique(Bi.indices)
            B4 = Bi[:, J].toarray()
            Wt = B4.T / np.sqrt(kd[J])[:, None]
            if len(u):
                Ro = Re[i][:, r_]
                sc = np.linalg.norm(Ro, axis=0)
                U, sv, Vt = np.linalg.svd(Ro / sc, full_matrices=False)
                s.shape_num[i, 0] = sv[-1] ** 2
                if scale == 'block':
                    o = np.isin(J, u)
                    Wo = Vt @ (Be[i][:, r_] / sc).T / sv[:, None]
                    Wt = np.vstack([Wo, Wt[~o]])
            if scale == 'block':
                cs = np.linalg.norm(Wt, axis=0)
                Rq = np.linalg.qr(Wt / cs, mode='r')
                Mm[i] = sla.solve_triangular(Rq, np.diag(1 / cs), trans='T')
        s.Mm = Mm
        S.Mp = np.linalg.solve(Mm.transpose(0, 2, 1), M0.transpose(0, 2, 1))
        Bs = np.einsum('cij,cjk->cik', Mm, Be)
        one = np.linalg.solve(Mm.transpose(0, 2, 1), np.tile(np.eye(4)[:, :1], (nl, 1, 1)))[:, :, 0].ravel()
        s.oneraw = 1 / np.linalg.norm(one)
        S.one = one / np.linalg.norm(one)
        S.ge = S.proj(np.einsum('cij,cj->ci', Mm, ge).ravel())
        S.e0 = float(e0.sum())
        s.B = bs(Bs, 4).tocsr()[:, act]
        s.B.eliminate_zeros()
        s.Bt = s.B.T.tocsr()
        s.Gact = Gm[:, act]
        s.f = (Gm.T @ fe.ravel())[act]
        s.D = sp.vstack([K_, np.sqrt(s.r) * s.B]).tocsc()
        s.D.sort_indices()
        s.Dt = s.D.T
        s.diag = np.asarray(s.D.multiply(s.D).sum(0)).ravel()
        s.kdiag = kd
        s.vol = vol
        s.t_box = time.time() - t0
        s.info = dict(edgehang=0, smallest=float((vol / hk ** 3).min()))
        q = [i for i in range(nl) if lv[i] > 0 and lf.surf(S, lv[i], 2 * X[i] + O3).any()]
        s.info.update(leaves_at_surface=len(q), smallest_at_surface=float((vol[q] / hk[q] ** 3).min()) if q else None)

    def gather(s):
        S = s.S
        rows, cols, vals = ([], [], [])
        X = np.array([x for K, x in S.leaf], np.int64)
        for i, K in enumerate(s.lv):
            A = 2 * X[i] + O3
            hang = lf.hanging(S, K, A)
            ids = lf.canon(S, K, A[~hang])[0]
            rows.append(27 * i + np.flatnonzero(~hang))
            cols.append(ids)
            vals.append(np.ones(len(ids)))
            for j in np.flatnonzero(hang):
                opt = [[(c // 2, 1.0)] if c % 2 == 0 else [(2 * (c // 4) + q, lf.W1[c - 4 * (c // 4)][q]) for q in range(3)] for c in A[j]]
                P = np.array([[x[0], y[0], w[0]] for x in opt[0] for y in opt[1] for w in opt[2]], np.int64)
                w = np.array([x[1] * y[1] * w_[1] for x in opt[0] for y in opt[1] for w_ in opt[2]])
                for kk, P, w in lf.chain(S, K - 1, P, w):
                    ids = lf.canon(S, kk, P)[0]
                    rows.append(np.full(len(ids), 27 * i + j))
                    cols.append(ids)
                    vals.append(w)
        rows, cols, vals = map(np.concatenate, (rows, cols, vals))
        return sp.kron(sp.csr_matrix((vals, (rows, np.searchsorted(s.pts, cols))), (27 * len(s.lv), s.npt)), sp.identity(3)).tocsr()

    def to_box(s):
        if s.box == 'lag':
            return sp.identity(s.n, format='csr')
        o = np.zeros(s.n, bool)
        R, C, V = ([], [], [])
        for u, c in zip(s.ownu, s.cell):
            if len(u):
                M = np.kron(c.conv(), np.eye(3))
                R.append(np.repeat(u, len(u)))
                C.append(np.tile(u, len(u)))
                V.append(M.ravel())
                o[u] = True
        q = np.flatnonzero(~o)
        return sp.csr_matrix((np.concatenate(V + [np.ones(len(q))]), (np.concatenate(R + [q]), np.concatenate(C + [q]))), (s.n, s.n))

    def colsets(s, k, inv, lat=None):
        S = s.S
        out = []
        for x, c in s.lat[k].items():
            if len(c.own) == 0:
                continue
            nn = 2 * np.array(x) - (2 * S.o[k] if k >= 0 else 0) + O3[c.own]
            n = S.n[k] if k >= 0 else S.n[0] // 2 ** (-k)
            f = np.ravel_multi_index(tuple((nn[:, q] + 1 for q in range(3))), (2 * n + 3,) * 3)
            j = inv[(S.sz[k] if k >= 0 else 0) + 3 * f[:, None] + np.arange(3)].ravel()
            assert (j >= 0).all()
            out.append((x, c, j))
        return out

    def recol(s, P, sets, target):
        s.nprod = getattr(s, 'nprod', [])
        s.nbad = getattr(s, 'nbad', 0)
        if s.box == 'lag':
            return P.tocsr()
        o = np.zeros(P.shape[1], bool)
        R, C, V = ([], [], [])
        dr = np.zeros(P.shape[1], bool)
        R2, C2, V2 = ([], [], [])
        s.nprod = getattr(s, 'nprod', [])
        s.nbad = getattr(s, 'nbad', 0)
        for x, c, j in sets:
            o[j] = True
            tg = target(c)
            E = c.into(tg[0]) if tg else None
            if tg and E is None:
                s.nbad += 1
            if E is None:
                s.nprod.append(float(np.prod(c.l / c.h)))
                M = np.kron(c.nodal(), np.eye(3))
                R.append(np.repeat(j, len(j)))
                C.append(np.tile(j, len(j)))
                V.append(M.ravel())
            else:
                M = np.kron(np.eye(len(c.own)) if tg[0] is c else E, np.eye(3))
                R2.append(np.repeat(tg[1], len(j)))
                C2.append(np.tile(j, len(tg[1])))
                V2.append(M.ravel())
        q = np.flatnonzero(~o)
        Q = sp.csr_matrix((np.concatenate(V + [np.ones(len(q))]), (np.concatenate(R + [q]), np.concatenate(C + [q]))), (P.shape[1],) * 2)
        out = (P @ Q).tocsr()
        if V2:
            out = out + sp.csr_matrix((np.concatenate(V2), (np.concatenate(R2), np.concatenate(C2))), P.shape)
        out.eliminate_zeros()
        return out.tocsr()

    def T(s, inv, ngen):
        T0 = (s.to_box() @ lf.Leaf.T(s, inv, ngen)).tocsr()
        s.sets = [(k, w) for k in range(s.S.L + 1) for w in s.colsets(k, inv)]
        return s.recol(T0, [w for k, w in s.sets], lambda c: (s.cell[c.es[0]], s.ownu[c.es[0]]) if len(c.es) == 1 else None)

def close(pl, sets, n):
    g = np.full(n, -1, np.int64)
    L = []
    for i, w in enumerate(sets):
        g[w[2]] = i
        L.append(w[2])
    out = []
    for p in pl:
        q = np.unique(g[p])
        q = q[q >= 0]
        out.append(np.unique(np.concatenate([p] + [L[i] for i in q])) if len(q) else p)
    return out

class BDev(lf.Dev):

    def __init__(s, S, Lf, inv, ngen):
        t = time.time()
        s.S, s.Lf = (S, Lf)
        s.T = Lf.T(inv, ngen)
        s.Tt = s.T.T.tocsr()
        Dg = (Lf.D @ s.T).tocsc()
        Dg.eliminate_zeros()
        Dg.sort_indices()
        s.Dg = Dg
        s.inv = inv
        s.ngen = ngen
        kind = ('cell', 'star')
        sets = [w for k, w in Lf.sets]
        ex = dev.face_patches(S, inv)
        for o in (dev2.outside_patches(S, inv), dev2.block_patches(S, inv, 1)):
            for k in o:
                ex[k] = ex.get(k, []) + o[k]
        pl = []
        for k in range(S.L, -1, -1):
            for kd in kind:
                pl += fd.lat_patches(kd, S.n[k], S.sz[k], inv)[0]
            pl += ex.get(k, [])
        al = np.arange(ngen)
        for k, (x, c, j) in Lf.sets:
            if k == S.L:
                continue
            y = 2 * np.array(x) - S.o[k + 1]
            if ((y >= 0) & (y < S.n[k + 1])).all():
                continue
            nn = 2 * (2 * np.array(x) + O3[c.own]) - 2 * S.o[k + 1]
            ok = ((nn >= 0) & (nn <= 2 * S.n[k + 1])).all(1)
            if ok.any():
                psi = inv[(S.sz[k + 1] + 3 * np.ravel_multi_index(tuple((nn[ok][:, q] + 1 for q in range(3))), S.sh[k + 1]))[:, None] + np.arange(3)]
                cj = j.reshape(-1, 3)[ok]
                g = psi >= 0
                al[psi[g]] = cj[g]
        pl = [np.unique(al[p]) for p in pl]
        s.nalias = int((al != np.arange(ngen)).sum())
        s.SS = [fd.SLevel(Dg, close(pl, sets, ngen), np.float64, Dg.T)]
        s.PP = []
        n = S.n[0]
        glob = S.act[:S.n0act]
        nf = ngen
        Dh = Dg
        k = 0
        pf = np.full(3 * (2 * n + 3) ** 3, -1, np.int64)
        m = inv[:S.sz[1]] >= 0
        pf[:S.sz[1]][m] = inv[:S.sz[1]][m]
        while n > 2:
            nc = n // 2
            P1 = fd.P1d(n, nc)
            P3 = sp.kron(sp.kron(sp.kron(P1, P1), P1), sp.identity(3)).tocsr()
            sl = np.flatnonzero(pf >= 0)
            P3 = (sp.csr_matrix((np.ones(len(sl)), (pf[sl], sl)), (nf, P3.shape[0])) @ P3).tocsc()
            own = {}
            for x, c, j in Lf.colsets(k, pf):
                own[x] = (c, j)
            A = sp.identity(nf, format='lil') if False else None
            o = np.zeros(nf, bool)
            R, C, V = ([], [], [])
            for c, j in own.values() if Lf.box != 'lag' else ():
                M = np.kron(c.conv(), np.eye(3))
                R.append(np.repeat(j, len(j)))
                C.append(np.tile(j, len(j)))
                V.append(M.ravel())
                o[j] = True
            q = np.flatnonzero(~o)
            Cf = sp.csr_matrix((np.concatenate(V + [np.ones(len(q))]), (np.concatenate(R + [q]), np.concatenate(C + [q]))), (nf, nf))
            wet = np.zeros(P3.shape[1], bool)
            k -= 1
            for x in Lf.lat[k]:
                wet[(3 * np.ravel_multi_index(tuple(((2 * np.array(x) + O3)[:, q] + 1 for q in range(3))), (2 * nc + 3,) * 3)[:, None] + np.arange(3)).ravel()] = True
            cnz = np.flatnonzero(wet)
            pc = np.full(P3.shape[1], -1, np.int64)
            pc[cnz] = np.arange(len(cnz))
            sc = Lf.colsets(k, pc)
            fine = Lf.lat[k + 1]

            def target(c, fine=fine, own=own, k=k):
                ch = {tuple((np.array(S.leaf[e][1]) >> S.leaf[e][0] - k - 1).tolist()) for e in c.es}
                if len(ch) > 1:
                    return None
                x = ch.pop()
                return own.get(x)
            P3 = Lf.recol((Cf @ P3[:, cnz]).tocsr(), sc, target)
            s.PP.append((P3, P3.T.tocsr()))
            Dc = (Dh @ P3).tocsc()
            Dc.sort_indices()
            p = [np.arange(len(cnz))] if nc <= 2 else sum([fd.lat_patches(kd, nc, 0, pc)[0] for kd in kind], [])
            s.SS.append(fd.SLevel(Dc, close(p, sc, len(cnz)), np.float64))
            Dh = Dc
            nf = len(cnz)
            n = nc
            pf = pc
        s.npatch = [q.np for q in s.SS]
        s.pmin = [q.pmin for q in s.SS]
        s.t = time.time() - t
