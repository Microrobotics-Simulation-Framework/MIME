import numpy as np
from numba import njit, prange, get_num_threads, get_thread_id
FM = dict(cache=False, fastmath=True)

def gauss(n):
    x, w = np.polynomial.legendre.leggauss(n)
    return ((x + 1) / 2, w / 2)

@njit(cache=False)
def _uniq(b, m, lo, hi, tol):
    b[m] = lo
    b[m + 1] = hi
    m += 2
    s = np.sort(b[:m])
    k = 0
    for i in range(m):
        if k == 0 or s[i] - b[k - 1] > tol:
            b[k] = s[i]
            k += 1
    return k

@njit(cache=False)
def touches(x0, h, C, R):
    if R.size == 2:
        f = 0.0
        for i in range(3):
            t = max(abs(x0[i] - C[1, i]), abs(x0[i] + h - C[1, i]))
            f += t * t
        return f > R[1] ** 2
    n = 1 if R[1] > 0 else 3
    for i in range(n):
        if x0[i] < R[2 + i] or x0[i] + h > R[5 + i]:
            return True
    if R[1] > 0:
        f = 0.0
        for i in (1, 2):
            t = max(abs(x0[i] - C[1, i]), abs(x0[i] + h - C[1, i]))
            f += t * t
        return f > R[1] ** 2
    return False

@njit(cache=False)
def bodytouch(x0, h, C, R):
    if R.size > 10:
        for q in range((R.size - 8) // 6):
            t = True
            for i in range(3):
                t = t and x0[i] < R[11 + 6 * q + i] and x0[i] + h > R[8 + 6 * q + i]
            if t:
                return True
        return False
    nr = 0.0
    if R.size == 10:
        nr = max(x0[0] - C[0, 0] - R[8], C[0, 0] - R[8] - x0[0] - h, 0.0) ** 2
        for i in (1, 2):
            nr += max(x0[i] - C[0, i], C[0, i] - x0[i] - h, 0.0) ** 2
        return nr < R[0] ** 2
    for i in range(3):
        t = max(x0[i] - C[0, i], C[0, i] - x0[i] - h, 0.0)
        nr += t * t
    return nr < R[0] ** 2

@njit(cache=False)
def cell_box(x0, h, R, fx, fw, P, W):
    nq = (R.size - 8) // 6
    B = np.empty((3, 2 + 2 * nq))
    n = np.zeros(3, np.int64)
    for i in range(3):
        a = max(x0[i], R[2 + i])
        b = min(x0[i] + h, R[5 + i])
        if b - a <= 1e-13:
            return 0
        B[i, 0] = a
        n[i] = 1
        for q in np.sort(np.concatenate((R[8 + i::6], R[11 + i::6]))):
            if q - B[i, n[i] - 1] > 1e-13 and b - q > 1e-13:
                B[i, n[i]] = q
                n[i] += 1
        B[i, n[i]] = b
        n[i] += 1
    m = 0
    a = np.empty(3)
    b = np.empty(3)
    for i in range(n[0] - 1):
        for j in range(n[1] - 1):
            for k in range(n[2] - 1):
                a[0], a[1], a[2] = B[0, i], B[1, j], B[2, k]
                b[0], b[1], b[2] = B[0, i + 1], B[1, j + 1], B[2, k + 1]
                ins = False
                for q in range(nq):
                    t = True
                    for d in range(3):
                        c = (a[d] + b[d]) / 2
                        t = t and R[8 + 6 * q + d] < c < R[11 + 6 * q + d]
                    ins = ins or t
                if ins:
                    continue
                v = (b[0] - a[0]) * (b[1] - a[1]) * (b[2] - a[2])
                for p in range(fx.size):
                    for q in range(fx.size):
                        for r in range(fx.size):
                            P[m, 0] = a[0] + (b[0] - a[0]) * fx[p]
                            P[m, 1] = a[1] + (b[1] - a[1]) * fx[q]
                            P[m, 2] = a[2] + (b[2] - a[2]) * fx[r]
                            W[m] = v * fw[p] * fw[q] * fw[r]
                            m += 1
    return m

@njit(cache=False)
def cell_quad_s(x0, h, C, R, gx, gw, fx, fw, P, W):
    d0 = 0.0
    d1 = 0.0
    n0 = np.empty(3)
    n1 = np.empty(3)
    for i in range(3):
        n0[i] = x0[i] + h / 2 - C[0, i]
        n1[i] = x0[i] + h / 2 - C[1, i]
        d0 += n0[i] ** 2
        d1 += n1[i] ** 2
    d0 = np.sqrt(d0) - R[0]
    d1 = R[1] - np.sqrt(d1)
    hd = h * 0.8660254037844387
    if d0 < -hd or d1 < -hd:
        return 0
    m = 0
    if d0 > hd and d1 > hd:
        for i in range(fx.size):
            for j in range(fx.size):
                for k in range(fx.size):
                    P[m, 0] = x0[0] + h * fx[i]
                    P[m, 1] = x0[1] + h * fx[j]
                    P[m, 2] = x0[2] + h * fx[k]
                    W[m] = h ** 3 * fw[i] * fw[j] * fw[k]
                    m += 1
        return m
    nn = n0 if abs(d0) < abs(d1) else n1
    k = int(np.argmax(np.abs(nn)))
    a = (k + 1) % 3
    b = (k + 2) % 3
    k0 = x0[k]
    k1 = k0 + h
    a0 = x0[a]
    a1 = a0 + h
    b0 = x0[b]
    b1 = b0 + h
    tol = 1e-12
    B = np.empty(60)
    A = np.empty(30)
    Z = np.empty(10)
    nb = 0
    for s in range(2):
        ck, ca, cb, r2 = (C[s, k], C[s, a], C[s, b], R[s] ** 2)
        for kf in (k0, k1):
            q = r2 - (kf - ck) ** 2
            if q > 0 and a0 < ca < a1:
                for g in (-1, 1):
                    B[nb] = cb + g * np.sqrt(q)
                    nb += 1
            for af in (a0, a1):
                q2 = q - (af - ca) ** 2
                if q2 > 0:
                    for g in (-1, 1):
                        B[nb] = cb + g * np.sqrt(q2)
                        nb += 1
        if k0 < ck < k1:
            for af in (a0, a1):
                q = r2 - (af - ca) ** 2
                if q > 0:
                    for g in (-1, 1):
                        B[nb] = cb + g * np.sqrt(q)
                        nb += 1
            if a0 < ca < a1:
                for g in (-1, 1):
                    B[nb] = cb + g * R[s]
                    nb += 1
    j = 0
    for i in range(nb):
        if b0 < B[i] < b1:
            B[j] = B[i]
            j += 1
    nb = _uniq(B, j, b0, b1, tol)
    for ib in range(nb - 1):
        for qb in range(gx.size):
            lb = B[ib + 1] - B[ib]
            bb = B[ib] + lb * gx[qb]
            wb = lb * gw[qb]
            na = 0
            for s in range(2):
                q0 = R[s] ** 2 - (bb - C[s, b]) ** 2
                for kf in (k0, k1):
                    q = q0 - (kf - C[s, k]) ** 2
                    if q > 0:
                        for g in (-1, 1):
                            A[na] = C[s, a] + g * np.sqrt(q)
                            na += 1
                if k0 < C[s, k] < k1 and q0 > 0:
                    for g in (-1, 1):
                        A[na] = C[s, a] + g * np.sqrt(q0)
                        na += 1
            j = 0
            for i in range(na):
                if a0 < A[i] < a1:
                    A[j] = A[i]
                    j += 1
            na = _uniq(A, j, a0, a1, tol)
            for ia in range(na - 1):
                for qa in range(gx.size):
                    la = A[ia + 1] - A[ia]
                    aa = A[ia] + la * gx[qa]
                    wa = la * gw[qa]
                    nz = 0
                    for s in range(2):
                        q = R[s] ** 2 - (bb - C[s, b]) ** 2 - (aa - C[s, a]) ** 2
                        if q > 0:
                            for g in (-1, 1):
                                z = C[s, k] + g * np.sqrt(q)
                                if k0 < z < k1:
                                    Z[nz] = z
                                    nz += 1
                    nz = _uniq(Z, nz, k0, k1, 1e-14)
                    for iz in range(nz - 1):
                        zm = (Z[iz] + Z[iz + 1]) / 2
                        lz = Z[iz + 1] - Z[iz]
                        e0 = (bb - C[0, b]) ** 2 + (aa - C[0, a]) ** 2 + (zm - C[0, k]) ** 2
                        e1 = (bb - C[1, b]) ** 2 + (aa - C[1, a]) ** 2 + (zm - C[1, k]) ** 2
                        if e0 < R[0] ** 2 or e1 > R[1] ** 2:
                            continue
                        if m + gx.size > W.size:
                            return -1
                        for qz in range(gx.size):
                            P[m, k] = Z[iz] + lz * gx[qz]
                            P[m, a] = aa
                            P[m, b] = bb
                            W[m] = wb * wa * lz * gw[qz]
                            m += 1
    return m

@njit(cache=False)
def cell_quad_w(x0, h, C, R, gx, gw, fx, fw, P, W, cl, ch, m00):
    lo = np.empty(3)
    hi = np.empty(3)
    tube = R[1] > 0
    for i in range(3):
        lo[i] = x0[i]
        hi[i] = x0[i] + h
        if i == 0 or not tube:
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
    d0 = 0.0
    d1 = 0.0
    hd = 0.0
    n0 = np.empty(3)
    n1 = np.empty(3)
    for i in range(3):
        n0[i] = M[0, i] * ((lo[i] + hi[i]) / 2 - C[0, i])
        n1[i] = M[1, i] * ((lo[i] + hi[i]) / 2 - C[1, i])
        d0 += n0[i] ** 2
        d1 += n1[i] ** 2
        hd += (hi[i] - lo[i]) ** 2 / 4
    hd = np.sqrt(hd)
    d0 = np.sqrt(d0) - R[0]
    d1 = R[1] - np.sqrt(d1) if tube else 1e9
    ns = 2 if tube else 1
    if d0 < -hd or d1 < -hd:
        return 0
    m = 0
    if d0 > hd and d1 > hd:
        for i in range(fx.size):
            for j in range(fx.size):
                for k in range(fx.size):
                    P[m, 0] = lo[0] + (hi[0] - lo[0]) * fx[i]
                    P[m, 1] = lo[1] + (hi[1] - lo[1]) * fx[j]
                    P[m, 2] = lo[2] + (hi[2] - lo[2]) * fx[k]
                    W[m] = (hi[0] - lo[0]) * (hi[1] - lo[1]) * (hi[2] - lo[2]) * fw[i] * fw[j] * fw[k]
                    m += 1
        return m
    nn = n0 if abs(d0) < abs(d1) else n1
    k = int(np.argmax(np.abs(nn)))
    a = (k + 1) % 3
    b = (k + 2) % 3
    k0 = lo[k]
    k1 = hi[k]
    a0 = lo[a]
    a1 = hi[a]
    b0 = lo[b]
    b1 = hi[b]
    tol = 1e-13
    B = np.empty(60)
    A = np.empty(30)
    Z = np.empty(10)
    nb = 0
    for s in range(ns):
        ck, ca, cb, r2 = (C[s, k], C[s, a], C[s, b], R[s] ** 2)
        mk, ma, mb = (M[s, k], M[s, a], M[s, b])
        if mb == 0:
            continue
        for kc in range(3):
            kf = (k0, k1, ck)[kc]
            if kc == 2 and not (k0 < ck < k1):
                continue
            for ac in range(3):
                af = (a0, a1, ca)[ac]
                if ac == 2 and not (a0 < ca < a1):
                    continue
                q = r2 - mk * (kf - ck) ** 2 - ma * (af - ca) ** 2
                if q > 0:
                    for g in (-1, 1):
                        B[nb] = cb + g * np.sqrt(q)
                        nb += 1
    j = 0
    for i in range(nb):
        if b0 < B[i] < b1:
            B[j] = B[i]
            j += 1
    nb = _uniq(B, j, b0, b1, tol)
    for ib in range(nb - 1):
        for qb in range(gx.size):
            lb = B[ib + 1] - B[ib]
            bb = B[ib] + lb * gx[qb]
            wb = lb * gw[qb]
            na = 0
            for s in range(ns):
                if M[s, a] == 0:
                    continue
                q0 = R[s] ** 2 - M[s, b] * (bb - C[s, b]) ** 2
                for kc in range(3):
                    kf = (k0, k1, C[s, k])[kc]
                    if kc == 2 and not (k0 < C[s, k] < k1):
                        continue
                    q = q0 - M[s, k] * (kf - C[s, k]) ** 2
                    if q > 0:
                        for g in (-1, 1):
                            A[na] = C[s, a] + g * np.sqrt(q)
                            na += 1
            j = 0
            for i in range(na):
                if a0 < A[i] < a1:
                    A[j] = A[i]
                    j += 1
            na = _uniq(A, j, a0, a1, tol)
            for ia in range(na - 1):
                for qa in range(gx.size):
                    la = A[ia + 1] - A[ia]
                    aa = A[ia] + la * gx[qa]
                    wa = la * gw[qa]
                    nz = 0
                    for s in range(ns):
                        if M[s, k] == 0:
                            continue
                        q = R[s] ** 2 - M[s, b] * (bb - C[s, b]) ** 2 - M[s, a] * (aa - C[s, a]) ** 2
                        if q > 0:
                            for g in (-1, 1):
                                z = C[s, k] + g * np.sqrt(q)
                                if k0 < z < k1:
                                    Z[nz] = z
                                    nz += 1
                    nz = _uniq(Z, nz, k0, k1, 1e-14)
                    for iz in range(nz - 1):
                        zm = (Z[iz] + Z[iz + 1]) / 2
                        lz = Z[iz + 1] - Z[iz]
                        e0 = M[0, b] * (bb - C[0, b]) ** 2 + M[0, a] * (aa - C[0, a]) ** 2 + M[0, k] * (zm - C[0, k]) ** 2
                        e1 = M[1, b] * (bb - C[1, b]) ** 2 + M[1, a] * (aa - C[1, a]) ** 2 + M[1, k] * (zm - C[1, k]) ** 2
                        if e0 < R[0] ** 2 or (tube and e1 > R[1] ** 2):
                            continue
                        if m + gx.size > W.size:
                            return -1
                        for qz in range(gx.size):
                            P[m, k] = Z[iz] + lz * gx[qz]
                            P[m, a] = aa
                            P[m, b] = bb
                            W[m] = wb * wa * lz * gw[qz]
                            m += 1
    return m

@njit(cache=False)
def cell_quad(x0, h, C, R, gx, gw, fx, fw, P, W):
    if R.size == 2:
        return cell_quad_s(x0, h, C, R, gx, gw, fx, fw, P, W)
    if R.size > 10:
        return cell_box(x0, h, R, fx, fw, P, W)
    if R.size == 8:
        return cell_quad_w(x0, h, C, R, gx, gw, fx, fw, P, W, -1e30, 1e30, 1.0)
    D = C.copy()
    n = 0
    a, b = C[0, 0] - R[8], C[0, 0] + R[8]
    for q in range(3):
        D[0, 0] = (a, C[0, 0], b)[q]
        lo, hi = ((-1e30, a), (a, b), (b, 1e30))[q]
        m = cell_quad_w(x0, h, D, R, gx, gw, fx, fw, P[n:], W[n:], lo, hi, (1.0, 0.0, 1.0)[q])
        if m < 0:
            return -1
        n += m
    return n

@njit(cache=False)
def _q2(t, h, N, D):
    N[0] = (1 - t) * (1 - 2 * t)
    N[1] = 4 * t * (1 - t)
    N[2] = t * (2 * t - 1)
    D[0] = (4 * t - 3) / h
    D[1] = (4 - 8 * t) / h
    D[2] = (4 * t - 1) / h

@njit(parallel=True, cache=False)
def assemble(cells, org, h, C, R, ell, V, r, eps, gx, gw, fx, fw, Ae, Be, fe, ge, ce, e0, npt, film=0):
    nc = cells.shape[0]
    nt = get_num_threads()
    cap = 60000
    BP = np.empty((nt, cap, 3))
    BW = np.empty((nt, cap))
    for c in prange(nc):
        t = get_thread_id()
        P = BP[t]
        W = BW[t]
        x0 = np.empty(3)
        for i in range(3):
            x0[i] = org[i] + h * cells[c, i]
        m = cell_quad(x0, h, C, R, gx, gw, fx, fw, P, W)
        npt[c] = m
        Ae[c] = 0
        Be[c] = 0
        fe[c] = 0
        ge[c] = 0
        ce[c] = 0
        e0[c] = 0
        if m <= 0:
            continue
        X = np.empty((m, 81))
        PR = np.empty((m, 4))
        DV = np.empty(m)
        PC = np.empty(m)
        LL = np.empty((m, 9))
        N = np.empty((3, 3))
        D = np.empty((3, 3))
        gw_ = np.empty(3)
        g1 = np.empty(3)
        g2 = np.empty(3)
        gs = np.empty(3)
        ga = np.empty(3)
        for q in range(m):
            sw = np.sqrt(W[q])
            r1 = 0.0
            r2 = 0.0
            for i in range(3):
                g1[i] = P[q, i] - C[0, i]
                g2[i] = P[q, i] - C[1, i]
                r1 += g1[i] ** 2
                r2 += g2[i] ** 2
            r1 = np.sqrt(r1)
            r2 = np.sqrt(r2)
            a = max(r1 - R[0], 1e-15)
            b = max(R[1] - r2, 1e-15)
            w = a * b / (a + b)
            G_ = 1 / (a + b)
            fn = 1 + film * 6 * ell ** 2 * G_ ** 2
            wh = fn * w / (ell + w)
            dwh = fn * ell / (ell + w) ** 2
            for i in range(3):
                g1[i] /= r1
                g2[i] /= -r2
                gw_[i] = dwh * w * w * (g1[i] / a ** 2 + g2[i] / b ** 2) - film * 12 * ell ** 2 * G_ ** 3 * (g1[i] + g2[i]) * w / (ell + w)
                gs[i] = (a * g2[i] - b * g1[i]) / (a + b) ** 2
                _q2((P[q, i] - x0[i]) / h, h, N[i], D[i])
            for i in range(3):
                for j in range(3):
                    for k in range(3):
                        s = N[0, i] * N[1, j] * N[2, k]
                        e = 3 * (9 * i + 3 * j + k)
                        X[q, e] = sw * (s * gw_[0] + wh * D[0, i] * N[1, j] * N[2, k])
                        X[q, e + 1] = sw * (s * gw_[1] + wh * N[0, i] * D[1, j] * N[2, k])
                        X[q, e + 2] = sw * (s * gw_[2] + wh * N[0, i] * N[1, j] * D[2, k])
            PR[q, 0] = sw * fn
            PC[q] = sw
            for i in range(3):
                PR[q, 1 + i] = sw * fn * (2 * (P[q, i] - x0[i]) / h - 1)
            dv = 0.0
            for i in range(3):
                dv += V[i] * gs[i]
                for j in range(3):
                    LL[q, 3 * i + j] = sw * (V[i] * gs[j] + V[j] * gs[i])
            DV[q] = sw * dv
            for i in range(9):
                e0[c] += 0.5 * LL[q, i] ** 2
        M = X.T @ X
        for a_ in range(27):
            for b_ in range(27):
                tr = M[3 * a_, 3 * b_] + M[3 * a_ + 1, 3 * b_ + 1] + M[3 * a_ + 2, 3 * b_ + 2]
                for i in range(3):
                    Ae[c, 3 * a_ + i, 3 * b_ + i] += tr
                    for j in range(3):
                        Ae[c, 3 * a_ + i, 3 * b_ + j] += M[3 * a_ + j, 3 * b_ + i]
        XL = X.reshape(m, 27, 3)
        for q in range(m):
            for a_ in range(27):
                for i in range(3):
                    fe[c, 3 * a_ + i] -= X[q, 3 * a_] * LL[q, 3 * i] + X[q, 3 * a_ + 1] * LL[q, 3 * i + 1] + X[q, 3 * a_ + 2] * LL[q, 3 * i + 2]
        G = PR.T @ PR
        s = 1 / np.sqrt(np.diag(G))
        S = G * np.outer(s, s)
        lam, U = np.linalg.eigh(S)
        T = np.zeros((4, 4))
        for i in range(4):
            if lam[i] > 1e-11 * lam[3]:
                T[i] = U[:, i] * s / np.sqrt(lam[i])
        B0 = PR.T @ X
        Be[c] = T @ B0
        ge[c] = -(T @ (PR.T @ DV))
        ce[c] = T @ (PR.T @ PC)
        for i in range(81):
            Ae[c, i, i] *= 1 + eps
        Ae[c] += r * (Be[c].T @ Be[c])
        for i in range(81):
            for j in range(i):
                v = 0.5 * (Ae[c, i, j] + Ae[c, j, i])
                Ae[c, i, j] = v
                Ae[c, j, i] = v

@njit(parallel=True, **FM)
def apply(colour_ptr, colour_idx, cells, Ae, x, y):
    y[:] = 0
    for col in range(8):
        for ii in prange(colour_ptr[col], colour_ptr[col + 1]):
            c = colour_idx[ii]
            u = np.empty(81, Ae.dtype)
            I, J, K = (2 * cells[c, 0] + 1, 2 * cells[c, 1] + 1, 2 * cells[c, 2] + 1)
            e = 0
            for i in range(3):
                for j in range(3):
                    for k in range(3):
                        for d in range(3):
                            u[e] = x[I + i, J + j, K + k, d]
                            e += 1
            e = 0
            A = Ae[c]
            for i in range(3):
                for j in range(3):
                    for k in range(3):
                        for d in range(3):
                            s = 0.0
                            for f in range(81):
                                s += A[e, f] * u[f]
                            y[I + i, J + j, K + k, d] += s
                            e += 1

@njit(parallel=True, **FM)
def applyB(cells, Be, x, p):
    for c in prange(cells.shape[0]):
        I, J, K = (2 * cells[c, 0] + 1, 2 * cells[c, 1] + 1, 2 * cells[c, 2] + 1)
        for m in range(4):
            s = 0.0
            e = 0
            for i in range(3):
                for j in range(3):
                    for k in range(3):
                        for d in range(3):
                            s += Be[c, m, e] * x[I + i, J + j, K + k, d]
                            e += 1
            p[c, m] = s

@njit(parallel=True, **FM)
def addBT(colour_ptr, colour_idx, cells, Be, p, y):
    for col in range(8):
        for ii in prange(colour_ptr[col], colour_ptr[col + 1]):
            c = colour_idx[ii]
            I, J, K = (2 * cells[c, 0] + 1, 2 * cells[c, 1] + 1, 2 * cells[c, 2] + 1)
            e = 0
            for i in range(3):
                for j in range(3):
                    for k in range(3):
                        for d in range(3):
                            s = 0.0
                            for m in range(4):
                                s += Be[c, m, e] * p[c, m]
                            y[I + i, J + j, K + k, d] += s
                            e += 1

def scatter(cells, fe, shape):
    y = np.zeros(shape)
    idx = np.indices((3, 3, 3)).reshape(3, -1).T
    for a in range(27):
        np.add.at(y, tuple((2 * cells[:, i] + 1 + idx[a, i] for i in range(3))), fe.reshape(-1, 27, 3)[:, a])
    return y

@njit(parallel=True, cache=False)
def patches(verts, cid, Ae, Pinv):
    for v in prange(verts.shape[0]):
        A = np.zeros((81, 81))
        for ci in range(2):
            for cj in range(2):
                for ck in range(2):
                    c = cid[verts[v, 0] + ci, verts[v, 1] + cj, verts[v, 2] + ck]
                    if c < 0:
                        continue
                    for i in range(27):
                        s0, s1, s2 = (i // 9 - 1 + 2 * ci, i // 3 % 3 - 1 + 2 * cj, i % 3 - 1 + 2 * ck)
                        if min(s0, s1, s2) < 0 or max(s0, s1, s2) > 2:
                            continue
                        p = 9 * s0 + 3 * s1 + s2
                        for j in range(27):
                            t0, t1, t2 = (j // 9 - 1 + 2 * ci, j // 3 % 3 - 1 + 2 * cj, j % 3 - 1 + 2 * ck)
                            if min(t0, t1, t2) < 0 or max(t0, t1, t2) > 2:
                                continue
                            q = 9 * t0 + 3 * t1 + t2
                            for d in range(3):
                                for e in range(3):
                                    A[3 * p + d, 3 * q + e] += Ae[c, 3 * i + d, 3 * j + e]
        s = np.zeros(81)
        for i in range(81):
            if A[i, i] > 0:
                s[i] = 1 / np.sqrt(A[i, i])
        for i in range(81):
            for j in range(81):
                A[i, j] *= s[i] * s[j]
            if s[i] == 0:
                A[i, i] = 1.0
        Z = np.linalg.inv(A)
        for i in range(81):
            for j in range(i + 1):
                Pinv[v, i * (i + 1) // 2 + j] = 0.5 * (Z[i, j] + Z[j, i]) * s[i] * s[j]

@njit(parallel=True, **FM)
def smooth(vptr, vidx, verts, cid, Ae, Pinv, b, x, rev):
    for cc in range(8):
        col = 7 - cc if rev else cc
        for ii in prange(vptr[col], vptr[col + 1]):
            v = vidx[ii]
            r = np.empty(81, Ae.dtype)
            u = np.empty(81, Ae.dtype)
            I, J, K = (2 * verts[v, 0], 2 * verts[v, 1], 2 * verts[v, 2])
            e = 0
            for i in range(3):
                for j in range(3):
                    for k in range(3):
                        for d in range(3):
                            r[e] = b[I + i, J + j, K + k, d]
                            e += 1
            for ci in range(2):
                for cj in range(2):
                    for ck in range(2):
                        c = cid[verts[v, 0] + ci, verts[v, 1] + cj, verts[v, 2] + ck]
                        if c < 0:
                            continue
                        I2, J2, K2 = (I - 1 + 2 * ci, J - 1 + 2 * cj, K - 1 + 2 * ck)
                        e = 0
                        for i in range(3):
                            for j in range(3):
                                for k in range(3):
                                    for d in range(3):
                                        u[e] = x[I2 + i, J2 + j, K2 + k, d]
                                        e += 1
                        A = Ae[c]
                        for i in range(1 - ci, 3 - ci):
                            for j in range(1 - cj, 3 - cj):
                                for k in range(1 - ck, 3 - ck):
                                    p = 3 * (9 * (i - 1 + 2 * ci) + 3 * (j - 1 + 2 * cj) + k - 1 + 2 * ck)
                                    q = 3 * (9 * i + 3 * j + k)
                                    for d in range(3):
                                        s = 0.0
                                        for f in range(81):
                                            s += A[q + d, f] * u[f]
                                        r[p + d] -= s
            Q = Pinv[v]
            u[:] = 0
            o = 0
            for e in range(81):
                s = 0.0
                re = r[e]
                for f in range(e):
                    s += Q[o + f] * r[f]
                    u[f] += Q[o + f] * re
                u[e] += s + Q[o + e] * re
                o += e + 1
            e = 0
            for i in range(3):
                for j in range(3):
                    for k in range(3):
                        for d in range(3):
                            x[I + i, J + j, K + k, d] += u[e]
                            e += 1

@njit(parallel=True, cache=False)
def coarsen(ccells, cid, Ae, T, Ac):
    for c in prange(ccells.shape[0]):
        out = np.zeros((81, 81))
        W = np.empty((81, 81))
        for ch in range(8):
            ci, cj, ck = (ch // 4, ch // 2 % 2, ch % 2)
            f = cid[2 * ccells[c, 0] + ci + 1, 2 * ccells[c, 1] + cj + 1, 2 * ccells[c, 2] + ck + 1]
            if f < 0:
                continue
            Tm = T[ch]
            A = Ae[f]
            W[:] = 0
            for i in range(27):
                for j in range(27):
                    t = Tm[i, j]
                    if t == 0:
                        continue
                    for d in range(3):
                        for q in range(81):
                            W[3 * j + d, q] += t * A[3 * i + d, q]
            for i in range(27):
                for j in range(27):
                    t = Tm[i, j]
                    if t == 0:
                        continue
                    for d in range(3):
                        for q in range(81):
                            out[q, 3 * j + d] += t * W[q, 3 * i + d]
        for i in range(81):
            for j in range(81):
                Ac[c, i, j] = 0.5 * (out[i, j] + out[j, i])

def colours(ix):
    k = ix[:, 0] % 2 * 4 + ix[:, 1] % 2 * 2 + ix[:, 2] % 2
    o = np.argsort(k, kind='stable').astype(np.int64)
    return (np.concatenate([[0], np.cumsum(np.bincount(k, minlength=8))]).astype(np.int64), o)
W0 = np.array([[1, 0, 0], [3 / 8, 3 / 4, -1 / 8], [0, 1, 0]])
W1 = np.array([[0, 1, 0], [-1 / 8, 3 / 4, 3 / 8], [0, 0, 1]])
TC = np.array([np.kron(np.kron([W0, W1][c // 4], [W0, W1][c // 2 % 2]), [W0, W1][c % 2]) for c in range(8)])

class Level:

    def __init__(s, n, cells, Ae, pdtype):
        s.n, s.cells, s.Ae = (n, cells, Ae)
        s.cid = np.full((n + 2,) * 3, -1, np.int64)
        s.cid[tuple(cells.T + 1)] = np.arange(len(cells))
        s.cp, s.ci = colours(cells)
        s.shape = (2 * n + 3,) * 3 + (3,)
        s.dt = Ae.dtype
        s.pdtype = pdtype
        d = np.einsum('cii->ci', Ae).astype(float)
        s.diag = scatter(cells, d, s.shape)
        s.ndof = int((s.diag > 0).sum())

    def setup_patches(s):
        t = np.zeros((s.n + 1,) * 3, bool)
        for a in range(8):
            t[s.cells[:, 0] + a // 4, s.cells[:, 1] + a // 2 % 2, s.cells[:, 2] + a % 2] = True
        s.verts = np.argwhere(t).astype(np.int64)
        s.vp, s.vi = colours(s.verts)
        s.Pinv = np.empty((len(s.verts), 3321), s.pdtype)
        patches(s.verts, s.cid, s.Ae, s.Pinv)

    def A(s, x):
        y = np.empty_like(x)
        apply(s.cp, s.ci, s.cells, s.Ae, x, y)
        return y

@njit(parallel=True, cache=False)
def row_metric(cells, cid, Ae, Be, r, Rb, sch):
    for c in prange(cells.shape[0]):
        A = np.zeros((81, 81))
        for d0 in range(-1, 2):
            for d1 in range(-1, 2):
                for d2 in range(-1, 2):
                    f = cid[cells[c, 0] + 1 + d0, cells[c, 1] + 1 + d1, cells[c, 2] + 1 + d2]
                    if f < 0:
                        continue
                    for i in range(27):
                        s0, s1, s2 = (i // 9 + 2 * d0, i // 3 % 3 + 2 * d1, i % 3 + 2 * d2)
                        if min(s0, s1, s2) < 0 or max(s0, s1, s2) > 2:
                            continue
                        p = 9 * s0 + 3 * s1 + s2
                        for j in range(27):
                            t0, t1, t2 = (j // 9 + 2 * d0, j // 3 % 3 + 2 * d1, j % 3 + 2 * d2)
                            if min(t0, t1, t2) < 0 or max(t0, t1, t2) > 2:
                                continue
                            q = 9 * t0 + 3 * t1 + t2
                            for a in range(3):
                                for b in range(3):
                                    A[3 * p + a, 3 * q + b] += Ae[f, 3 * i + a, 3 * j + b]
        s = np.zeros(81)
        for i in range(81):
            if A[i, i] > 0:
                s[i] = 1 / np.sqrt(A[i, i])
        for i in range(81):
            for j in range(81):
                A[i, j] *= s[i] * s[j]
            if s[i] == 0:
                A[i, i] = 1.0
        X = np.empty((81, 4))
        for i in range(81):
            for m in range(4):
                X[i, m] = Be[c, m, i] * s[i]
        S = X.T @ np.linalg.solve(A, X)
        S = 0.5 * (S + S.T)
        lam, U = np.linalg.eigh(S)
        sch[c] = lam
        Rb[c] = 0
        for m in range(4):
            if lam[m] > 1e-14 * lam[3]:
                for i in range(4):
                    for j in range(4):
                        Rb[c, i, j] += U[i, m] * U[j, m] / lam[m]

@njit(parallel=True, cache=False)
def row_S(cells, cid, Ae, Be, Sout):
    for c in prange(cells.shape[0]):
        A = np.zeros((81, 81))
        for d0 in range(-1, 2):
            for d1 in range(-1, 2):
                for d2 in range(-1, 2):
                    f = cid[cells[c, 0] + 1 + d0, cells[c, 1] + 1 + d1, cells[c, 2] + 1 + d2]
                    if f < 0:
                        continue
                    for i in range(27):
                        s0, s1, s2 = (i // 9 + 2 * d0, i // 3 % 3 + 2 * d1, i % 3 + 2 * d2)
                        if min(s0, s1, s2) < 0 or max(s0, s1, s2) > 2:
                            continue
                        p = 9 * s0 + 3 * s1 + s2
                        for j in range(27):
                            t0, t1, t2 = (j // 9 + 2 * d0, j // 3 % 3 + 2 * d1, j % 3 + 2 * d2)
                            if min(t0, t1, t2) < 0 or max(t0, t1, t2) > 2:
                                continue
                            q = 9 * t0 + 3 * t1 + t2
                            for a in range(3):
                                for b in range(3):
                                    A[3 * p + a, 3 * q + b] += Ae[f, 3 * i + a, 3 * j + b]
        s = np.zeros(81)
        for i in range(81):
            if A[i, i] > 0:
                s[i] = 1 / np.sqrt(A[i, i])
        for i in range(81):
            for j in range(81):
                A[i, j] *= s[i] * s[j]
            if s[i] == 0:
                A[i, i] = 1.0
        X = np.empty((81, 4))
        for i in range(81):
            for m in range(4):
                X[i, m] = Be[c, m, i] * s[i]
        S = X.T @ np.linalg.solve(A, X)
        Sout[c] += 0.5 * (S + S.T)
