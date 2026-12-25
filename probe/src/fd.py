import numpy as np, scipy.sparse as sp, scipy.linalg as sla, time, json, argparse, resource, sys
from numba import njit, prange, get_num_threads, get_thread_id
from core import cell_quad, _q2, gauss, W0, W1
from solve import cg, minres, dot
import refs, poses as poses_

def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20

@njit(cache=False)
def jacobi3(Y, V, s):
    m = Y.shape[0]
    for i in range(3):
        for j in range(3):
            V[i, j] = 1.0 if i == j else 0.0
    for sweep in range(100):
        rot = 0
        for p in range(2):
            for q in range(p + 1, 3):
                al = 0.0
                be = 0.0
                ga = 0.0
                for i in range(m):
                    al += Y[i, p] ** 2
                    be += Y[i, q] ** 2
                    ga += Y[i, p] * Y[i, q]
                if abs(ga) <= 4e-16 * np.sqrt(al * be):
                    continue
                rot += 1
                z = (be - al) / (2 * ga)
                t = (1.0 if z >= 0 else -1.0) / (abs(z) + np.sqrt(1 + z * z))
                c = 1 / np.sqrt(1 + t * t)
                sn = c * t
                for i in range(m):
                    yp = Y[i, p]
                    yq = Y[i, q]
                    Y[i, p] = c * yp - sn * yq
                    Y[i, q] = sn * yp + c * yq
                for i in range(3):
                    yp = V[i, p]
                    yq = V[i, q]
                    V[i, p] = c * yp - sn * yq
                    V[i, q] = sn * yp + c * yq
        if rot == 0:
            break
    for j in range(3):
        a = 0.0
        for i in range(m):
            a += Y[i, j] ** 2
        s[j] = np.sqrt(a)

@njit(cache=False)
def phis_s(P, C, R, mode, e1, e2):
    r1 = 0.0
    r2 = 0.0
    for i in range(3):
        e1[i] = P[i] - C[0, i]
        e2[i] = P[i] - C[1, i]
        r1 += e1[i] ** 2
        r2 += e2[i] ** 2
    r1 = np.sqrt(r1)
    r2 = np.sqrt(r2)
    for i in range(3):
        e1[i] /= r1
        e2[i] /= max(r2, 1e-300)
    a = max(r1 - R[0], 1e-15)
    b = max(R[1] - r2, 1e-15)
    if mode == 0:
        return (1 / a, -1 / a ** 2, 1 / b, 1 / b ** 2)
    if mode == 2:
        return (0.0, 0.0, 0.0, 0.0)
    if mode == 3:
        return (1 / a, -1 / a ** 2, 0.0, 0.0)
    D = r1
    q = a * (D + R[0])
    L = np.log((D + R[0]) / a)
    p1 = 2 * R[0] / q - L / D
    d1 = -4 * R[0] * D / q ** 2 + L / D ** 2 + 2 * R[0] / (D * q)
    D = r2
    q = b * (R[1] + D)
    t = D / R[1]
    if t < 0.05:
        t2 = t * t
        p2 = 2 * R[1] / q + 2 / R[1] * (1 + t2 / 3 + t2 * t2 / 5 + t2 ** 3 / 7)
        d2 = 4 * R[1] * D / q ** 2 + 2 * t / R[1] ** 2 * (2.0 / 3 + 4 * t2 / 5 + 6 * t2 * t2 / 7)
    else:
        L = np.log((R[1] + D) / b)
        p2 = 2 * R[1] / q + L / D
        d2 = 4 * R[1] * D / q ** 2 - L / D ** 2 + 2 * R[1] / (D * q)
    return (p1, d1, p2, d2)

@njit(cache=False)
def phis_w(P, C, R, mode, e1, e2):
    r1 = 0.0
    for i in range(3):
        e1[i] = P[i] - C[0, i]
        if i == 0 and R.size == 10:
            e1[0] -= min(max(e1[0], -R[8]), R[8])
        r1 += e1[i] ** 2
        e2[i] = 0.0
    r1 = np.sqrt(r1)
    for i in range(3):
        e1[i] /= r1
    a = max(r1 - R[0], 1e-15)
    p2 = 0.0
    n = 1 if R[1] > 0 else 3
    for i in range(n):
        t = max(P[i] - R[2 + i], 1e-15)
        p2 += 1 / t
        e2[i] -= 1 / t ** 2
        t = max(R[5 + i] - P[i], 1e-15)
        p2 += 1 / t
        e2[i] += 1 / t ** 2
    if R[1] > 0:
        r2 = np.sqrt((P[1] - C[1, 1]) ** 2 + (P[2] - C[1, 2]) ** 2)
        t = max(R[1] - r2, 1e-15)
        p2 += 1 / t
        for i in (1, 2):
            e2[i] += (P[i] - C[1, i]) / max(r2, 1e-300) / t ** 2
    if R.size > 10:
        p1 = 0.0
        for i in range(3):
            e1[i] = 0.0
        for q in range((R.size - 8) // 6):
            k = 8 + 6 * q
            t = 0.0
            for i in range(3):
                t += (P[i] - min(max(P[i], R[k + i]), R[k + 3 + i])) ** 2
            t = max(np.sqrt(t), 1e-15)
            p1 += 1 / t
            for i in range(3):
                e1[i] -= (P[i] - min(max(P[i], R[k + i]), R[k + 3 + i])) / t ** 3
        return (p1, 1.0, p2, 1.0)
    return (1 / a, -1 / a ** 2, p2, 1.0)

@njit(cache=False)
def phis(P, C, R, mode, e1, e2):
    if R.size == 2:
        return phis_s(P, C, R, mode, e1, e2)
    return phis_w(P, C, R, mode, e1, e2)

@njit(parallel=True, cache=False)
def asm(leaf, K, h0, org, C, R, V, lk, gx, gw, fx, fw, keep, mode, Re, Be, fe, ge, ce, e0, npt, piv):
    nc = leaf.shape[0]
    nt = get_num_threads()
    cap = 60000
    nk = K + 1
    nd = 81 * nk
    s2 = np.sqrt(2.0)
    BP = np.empty((nt, cap, 3))
    BW = np.empty((nt, cap))
    for c in prange(nc):
        t = get_thread_id()
        P = BP[t]
        W = BW[t]
        h = h0 / 2 ** K
        x0 = np.empty(3)
        for i in range(3):
            x0[i] = org[i] + h * leaf[c, i]
        m = cell_quad(x0, h, C, R, gx, gw, fx, fw, P, W)
        npt[c] = m
        Re[c] = 0
        Be[c] = 0
        fe[c] = 0
        ge[c] = 0
        ce[c] = 0
        e0[c] = 0
        piv[c] = 0
        if m <= 0:
            continue
        X = np.zeros((max(m, nd), nd))
        PR = np.empty((m, 4))
        DV = np.empty(m)
        LL = np.empty((m, 9))
        Y = np.empty((m, 3))
        N = np.empty((3, 3))
        D = np.empty((3, 3))
        gP = np.empty(3)
        e1 = np.empty(3)
        e2 = np.empty(3)
        gs = np.empty(3)
        cen = np.zeros(3)
        vol = 0.0
        for q in range(m):
            vol += W[q]
            for i in range(3):
                cen[i] += W[q] * P[q, i]
        for i in range(3):
            cen[i] /= vol
        for rep in range(2):
            d = np.zeros(3)
            for q in range(m):
                for i in range(3):
                    if rep == 0:
                        Y[q, i] = P[q, i] - cen[i]
                    d[i] += W[q] * Y[q, i]
            for q in range(m):
                for i in range(3):
                    Y[q, i] -= d[i] / vol
        for q in range(m):
            sw = np.sqrt(W[q])
            for i in range(3):
                Y[q, i] *= sw
        Vr = np.empty((3, 3))
        sg = np.empty(3)
        jacobi3(Y, Vr, sg)
        piv[c, 0] = vol
        piv[c, 1] = min(sg[0], sg[1], sg[2])
        piv[c, 2] = max(sg[0], sg[1], sg[2])
        for q in range(m):
            sw = np.sqrt(W[q])
            p1, d1, p2, d2 = phis(P[q], C, R, mode, e1, e2)
            ph = p1 + p2
            for i in range(3):
                gP[i] = d1 * e1[i] + d2 * e2[i]
            for i in range(3):
                gs[i] = (d1 * e1[i] * ph - p1 * gP[i]) / ph ** 2 if ph > 0 else 0.0
            for k in range(nk):
                hk = h0 / 2 ** k
                wh = 1 / (1 + lk[k] * ph)
                dwh = -lk[k] * wh * wh
                for i in range(3):
                    ck = leaf[c, i] >> K - k
                    _q2((P[q, i] - org[i]) / hk - ck, hk, N[i], D[i])
                for i in range(3):
                    for j in range(3):
                        for l in range(3):
                            o = 9 * i + 3 * j + l
                            e = 81 * k + 3 * o
                            s = N[0, i] * N[1, j] * N[2, l] * dwh
                            kp = sw * keep[c, k, o]
                            X[q, e] = kp * (s * gP[0] + wh * D[0, i] * N[1, j] * N[2, l])
                            X[q, e + 1] = kp * (s * gP[1] + wh * N[0, i] * D[1, j] * N[2, l])
                            X[q, e + 2] = kp * (s * gP[2] + wh * N[0, i] * N[1, j] * D[2, l])
            PR[q, 0] = sw / np.sqrt(vol)
            for i in range(3):
                PR[q, 1 + i] = Y[q, i] / sg[i] if sg[i] > 0 else 0.0
            dv = 0.0
            for i in range(3):
                dv += V[i] * gs[i]
                for j in range(3):
                    LL[q, 3 * i + j] = sw * (V[i] * gs[j] + V[j] * gs[i])
            DV[q] = sw * dv
            for i in range(9):
                e0[c] += 0.5 * LL[q, i] ** 2
        for q in range(m):
            for a_ in range(27 * nk):
                for i in range(3):
                    fe[c, 3 * a_ + i] -= X[q, 3 * a_] * LL[q, 3 * i] + X[q, 3 * a_ + 1] * LL[q, 3 * i + 1] + X[q, 3 * a_ + 2] * LL[q, 3 * i + 2]
        Xm = np.ascontiguousarray(X[:m])
        Be[c] = PR.T @ Xm
        ge[c] = -(PR.T @ DV)
        ce[c, 0] = np.sqrt(vol)
        _, Rx = np.linalg.qr(X)
        Re[c] = Rx

def strain_root(Rx):
    nc, nd, _ = Rx.shape
    out = np.empty_like(Rx)
    s2 = np.sqrt(2.0)
    for q in np.array_split(np.arange(nc), max(1, nc * nd * nd * 6 // 40000000)):
        S = np.zeros((len(q), 6 * nd, nd))
        X = Rx[q]
        for i in range(3):
            S[:, i * nd:(i + 1) * nd, i::3] = s2 * X[:, :, i::3]
        for b, (i, j) in enumerate(((0, 1), (0, 2), (1, 2))):
            S[:, (3 + b) * nd:(4 + b) * nd, j::3] = X[:, :, i::3]
            S[:, (3 + b) * nd:(4 + b) * nd, i::3] = X[:, :, j::3]
        out[q] = np.linalg.qr(S, mode='r')
    return out

@njit(cache=False, fastmath=True)
def gs(indptr, indices, data, pptr, pidx, tptr, T, b, x, y, rev, nmax, rep):
    npatch = pptr.size - 1
    r = np.empty(nmax)
    t = np.empty(nmax)
    for pp in range(npatch):
        p = npatch - 1 - pp if rev else pp
        o = pptr[p]
        n = pptr[p + 1] - o
        to = tptr[p]
        for rp in range(rep):
            for i in range(n):
                j = pidx[o + i]
                s = 0.0
                for q in range(indptr[j], indptr[j + 1]):
                    s += data[q] * y[indices[q]]
                r[i] = b[j] - s
            for i in range(n):
                s = 0.0
                for j in range(i + 1):
                    s += T[to + j * n + i] * r[j]
                t[i] = s
            for j in range(n):
                s = 0.0
                for i in range(j, n):
                    s += T[to + j * n + i] * t[i]
                jj = pidx[o + j]
                x[jj] += s
                for q in range(indptr[jj], indptr[jj + 1]):
                    y[indices[q]] += data[q] * s
O3 = np.array([[i, j, k] for i in range(3) for j in range(3) for k in range(3)])
O5 = np.array([[i, j, k] for i in range(5) for j in range(5) for k in range(5)])

def lat_patches(kind, n, base, inv):
    g = lambda m: np.argwhere(np.ones((m,) * 3, bool))
    if kind == 'star':
        an = g(n + 1)
        nodes = 2 * an[:, None] + O3[None]
    elif kind == 'cell':
        an = g(n)
        nodes = 2 * an[:, None] + 1 + O3[None]
    else:
        an = g(n + 1)
        nodes = 2 * an[:, None] - 1 + O5[None]
    ok = ((nodes >= 0) & (nodes <= 2 * n + 2)).all(2)
    f = np.ravel_multi_index(tuple((np.clip(nodes[..., d], 0, 2 * n + 2) for d in range(3))), (2 * n + 3,) * 3)
    dof = inv[base + 3 * f[..., None] + np.arange(3)]
    dof[~ok] = -1
    out = []
    keys = []
    for i in range(len(an)):
        q = dof[i].ravel()
        q = q[q >= 0]
        if len(q):
            out.append(q.astype(np.int64))
            keys.append(tuple(an[i]))
    return (out, keys)

def patch_T(Dc, dofs, dt=np.float64):
    n = len(dofs)
    lo = Dc.indptr[dofs]
    hi = Dc.indptr[dofs + 1]
    cnt = hi - lo
    ii = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)])
    ri = Dc.indices[ii]
    rows, rl = np.unique(ri, return_inverse=True)
    A = np.zeros((max(len(rows), n), n))
    A[rl, np.repeat(np.arange(n), cnt)] = Dc.data[ii]
    R = np.linalg.qr(A, mode='r')
    T = sla.solve_triangular(R, np.eye(n), lower=False, check_finite=False)
    return (np.ascontiguousarray(np.triu(T).astype(dt)), float(np.abs(np.diag(R)).min() / np.abs(np.diag(R)).max()))

class SLevel:

    def __init__(s, Dh, plist, dt=np.float64, Dt=None):
        s.D = Dh
        s.Dt = Dh.T if Dt is None else Dt
        s.n = Dh.shape[1]
        s.np = len(plist)
        s.nmax = max((len(p) for p in plist))
        s.pmin = 1.0
        s.pptr = np.concatenate([[0], np.cumsum([len(p) for p in plist])]).astype(np.int64)
        s.pidx = np.concatenate(plist).astype(np.int64)
        s.tptr = np.concatenate([[0], np.cumsum([len(p) ** 2 for p in plist])]).astype(np.int64)
        s.T = np.empty(s.tptr[-1], dt)
        for i, p in enumerate(plist):
            T, mn = patch_T(Dh, p, dt)
            s.T[s.tptr[i]:s.tptr[i + 1]] = T.ravel()
            s.pmin = min(s.pmin, mn)
    rep = 1

    def sweep(s, b, x, y, rev):
        gs(s.D.indptr, s.D.indices, s.D.data, s.pptr, s.pidx, s.tptr, s.T, b, x, y, rev, s.nmax, SLevel.rep)

    def patchT(s, i):
        n = s.pptr[i + 1] - s.pptr[i]
        return s.T[s.tptr[i]:s.tptr[i + 1]].reshape(n, n)

def P1d(nf, nc):
    P = np.zeros((2 * nf + 3, 2 * nc + 3))
    for q in range(nc):
        P[4 * q + 1:4 * q + 4, 2 * q + 1:2 * q + 4] = W0
        P[4 * q + 3:4 * q + 6, 2 * q + 1:2 * q + 4] = W1
    return sp.csr_matrix(P)

class Rig:

    def __init__(s, a, b, ecc, off, d, h0, regions, lk, r, gen=0, phi=0, box=16, ng=4, log=print, dbox=0, bnd=0):
        t0 = time.time()
        s.r = r
        s.gen = gen
        n0 = round(box / h0)
        org = -np.ones(3) * box / 2
        d = np.asarray(d, float)
        C = np.array([off + ecc * d, off])
        R = np.array([a, b], float)
        L = len(regions)
        s.L = L
        lk = np.asarray(lk, float)
        s.o = [np.zeros(3, np.int64)]
        s.n = [n0]
        for k, (c, hw) in enumerate(regions, 1):
            hp = h0 / 2 ** (k - 1)
            lo = np.floor((np.array(c) - hw - org) / hp).astype(int)
            hi = np.ceil((np.array(c) + hw - org) / hp).astype(int)
            m = int((hi - lo).max())
            m = min(m, s.n[-1])
            lo = np.clip(lo, s.o[-1], s.o[-1] + s.n[-1] - m)
            s.o.append(2 * lo)
            s.n.append(2 * m)

        def fluid(I, h):
            lo = org + h * I
            far = np.maximum(abs(lo - C[0]), abs(lo + h - C[0]))
            near = np.maximum(0, np.maximum(lo - C[1], C[1] - lo - h))
            return I[(np.linalg.norm(far, axis=1) > a) & (np.linalg.norm(near, axis=1) < b)]
        cells = [fluid(np.argwhere(np.ones((s.n[k],) * 3, bool)) + s.o[k], h0 / 2 ** k) for k in range(L + 1)]
        gx, gw = gauss(ng)
        fx, fw = gauss(4)
        sh = [(2 * n + 3,) * 3 for n in s.n]
        s.sh = sh
        s.sz = np.cumsum([0] + [3 * int(np.prod(x)) for x in sh])
        N = int(s.sz[-1])
        G = []
        cn = np.zeros(N)
        s.e0 = 0.0
        vol = 0.0
        s.nleaf = []
        pv = []
        for K in range(L + 1):
            I = cells[K]
            if K < L:
                p = I * 2
                I = I[~((p >= s.o[K + 1]) & (p < s.o[K + 1] + s.n[K + 1])).all(1)]
            nc = len(I)
            s.nleaf.append(nc)
            if nc == 0:
                continue
            keep = np.ones((nc, K + 1, 27))
            nd = 81 * (K + 1)
            idx = np.empty((nc, nd), np.int64)
            for k in range(K + 1):
                ck = I >> K - k
                nn = 2 * (ck - s.o[k])[:, None, :] + O3[None]
                if k == 0 and dbox:
                    keep[:, 0] = ((nn > 0) & (nn < 2 * n0)).all(2)
                if k:
                    keep[:, k] = (gen or ~(nn % 2 == 0).all(2)) & (bool(bnd) | ((nn > 0) | (s.o[k] == 0)).all(2) & ((nn < 2 * s.n[k]) | (s.o[k] + s.n[k] == n0 * 2 ** k)).all(2))
                f = np.ravel_multi_index(tuple((nn[..., q] + 1 for q in range(3))), sh[k])
                idx[:, 81 * k:81 * k + 81] = (3 * f[..., None] + np.arange(3)).reshape(nc, 81) + s.sz[k]
            o = [np.empty((nc, nd, nd)), np.empty((nc, 4, nd)), np.empty((nc, nd)), np.empty((nc, 4)), np.empty((nc, 4)), np.empty(nc), np.empty(nc, np.int64), np.empty((nc, 3))]
            asm(I.astype(np.int64), K, h0, org, C, R, d.copy(), lk, gx, gw, fx, fw, keep, phi, *o)
            assert o[6].min() >= 0, 'quadrature buffer'
            live = o[6] > 0
            idx, I = (idx[live], I[live])
            o = [q[live] for q in o]
            o[0] = strain_root(o[0])
            np.add.at(cn, idx, (o[0] ** 2).sum(1))
            G.append((K, I, idx, o))
            s.e0 += o[5].sum()
            vol += o[7][:, 0].sum()
            pv.append(o[7])
        s.org, s.h0, s.C, s.R = (org, h0, C, R)
        s.lk = lk
        s.box = box
        s.volerr = vol / (4 / 3 * np.pi * (b ** 3 - a ** 3)) - 1
        pv = np.concatenate(pv)
        s.piv = pv
        act = np.flatnonzero(cn > 0)
        inv = np.full(N, -1, np.int64)
        inv[act] = np.arange(len(act))
        s.act, s.inv, s.nu = (act, inv, len(act))
        s.n0act = int(np.searchsorted(act, s.sz[1]))
        s.ndof = [int(((act >= s.sz[k]) & (act < s.sz[k + 1])).sum()) for k in range(L + 1)]
        s.fK = {}
        rr, cc, vv, br, bc, bv = ([], [], [], [], [], [])
        f = np.zeros(s.nu)
        ge = []
        ce = []
        ro = 0
        bo = 0
        s.leaf = []
        s.chain = []
        s.rowof = []
        for K, I, idx, o in G:
            nc, nd = idx.shape
            ia = inv[idx]
            for q in np.array_split(np.arange(nc), max(1, nc * nd * nd // 4000000)):
                c_, i_, j_ = np.nonzero(o[0][q])
                rr.append((ro + q[c_] * nd + i_).astype(np.int32))
                cc.append(ia[q[c_], j_].astype(np.int32))
                vv.append(o[0][q][c_, i_, j_])
            c_, i_, j_ = np.nonzero(o[1] * (ia >= 0)[:, None, :])
            br.append((bo + c_ * 4 + i_).astype(np.int32))
            bc.append(ia[c_, j_].astype(np.int32))
            bv.append(o[1][c_, i_, j_])
            m = ia >= 0
            np.add.at(f, ia[m], o[2][m])
            fk_ = np.zeros(s.nu)
            np.add.at(fk_, ia[m], o[2][m])
            s.fK[K] = fk_
            ge.append(o[3].ravel())
            ce.append(o[4].ravel())
            ro += nc * nd
            bo += 4 * nc
            s.leaf += [(K, tuple(x)) for x in I]
            s.rowof += [(ro - nc * nd + c * nd, ro - nc * nd + (c + 1) * nd) for c in range(nc)]
            if K:
                s.chain += [q[q >= 0] for q in ia]
            o[0] = None
        cat = np.concatenate
        rr, cc, vv, br, bc, bv = map(cat, (rr, cc, vv, br, bc, bv))
        s.nrow = bo
        s.B = sp.csr_matrix((bv, (br, bc)), (bo, s.nu))
        s.Bt = s.B.T.tocsr()
        s.Dh = sp.csc_matrix((cat([vv, np.sqrt(r) * bv]), (cat([rr, ro + br]), cat([cc, bc]))), (ro + bo, s.nu))
        s.Dh.sort_indices()
        del rr, cc, vv
        s.Dht = s.Dh.T
        s.one = cat(ce)
        s.one /= np.linalg.norm(s.one)
        s.ge = s.proj(cat(ge))
        s.f = f
        s.diag = np.asarray(s.Dh.multiply(s.Dh).sum(0)).ravel()
        s.t_asm = time.time() - t0
        s.G = None
        s.cells = cells

    def proj(s, p):
        return p - s.one * (s.one @ p)

    def H(s, x):
        return s.Dht @ (s.Dh @ x)

    def iface_patches(s, k, every=False, deep=False):
        o = s.o[k] // 2 - s.o[k - 1]
        m = s.n[k] // 2
        v = np.argwhere(np.ones((m + 1,) * 3, bool))
        v = v if every else v[((v == 0) | (v == m)).any(1)]
        out = []
        for c in v:
            A_ = np.ravel_multi_index(tuple((2 * (c + o)[d] + O3[:, d] for d in range(3))), s.sh[k - 1])
            q = [(3 * A_[:, None] + np.arange(3)).ravel() + s.sz[k - 1]]
            for j in range(k, (s.L if deep else k) + 1):
                half = 2 ** (j - k + 2) - 1
                cen = 2 ** (j - k + 2) * (c + s.o[k] // 2) - 2 * s.o[j]
                f = cen[None] + np.argwhere(np.ones((2 * half + 1,) * 3, bool)) - half
                f = f[((f >= 0) & (f <= 2 * s.n[j])).all(1)]
                f = f[(f % 2).any(1)]
                if len(f):
                    F_ = np.ravel_multi_index(tuple((f[:, d] + 1 for d in range(3))), s.sh[j])
                    q.append((3 * F_[:, None] + np.arange(3)).ravel() + s.sz[j])
            q = s.inv[np.concatenate(q)]
            q = q[q >= 0]
            if len(q):
                out.append(q.astype(np.int64))
        return out

    def setup(s, kind, coarse_kind=None, dt=np.float64, nmin=2, iface=0, chain=0, extra=None):
        t0 = time.time()
        pl = []
        s.cellp = {}
        s.niface = 0
        s.iface_max = 0
        if chain:
            pl += s.chain
        for k in range(s.L, -1, -1):
            for kd in kind.split('+'):
                pl += lat_patches(kd, s.n[k], s.sz[k], s.inv)[0]
            if extra and k in extra:
                pl += extra[k]
            if iface and k:
                q = s.iface_patches(k, iface >= 2, iface == 3)
                pl += q
                s.niface += len(q)
                s.iface_max = max([s.iface_max] + [len(v) for v in q])
        s.S = [SLevel(s.Dh, pl, dt, s.Dht)]
        s.P = []
        n = s.n[0]
        glob = s.act[:s.n0act]
        nfine = s.nu
        Dh = s.Dh
        while n > nmin:
            nc = n // 2
            P1 = P1d(n, nc)
            P3 = sp.kron(sp.kron(sp.kron(P1, P1), P1), sp.identity(3)).tocsr()[glob]
            if nfine > len(glob):
                P3 = sp.vstack([P3, sp.csr_matrix((nfine - len(glob), P3.shape[1]))]).tocsr()
            Dc = (Dh @ P3).tocsc()
            cnz = np.flatnonzero(np.diff(Dc.indptr) > 0)
            Dc = Dc[:, cnz]
            Dc.sort_indices()
            P3 = P3[:, cnz].tocsr()
            s.P.append((P3, P3.T.tocsr()))
            inv = np.full(3 * (2 * nc + 3) ** 3, -1, np.int64)
            inv[cnz] = np.arange(len(cnz))
            p = [np.arange(len(cnz))] if nc <= nmin else sum([lat_patches(kd, nc, 0, inv)[0] for kd in (coarse_kind or kind).split('+')], [])
            s.S.append(SLevel(Dc, p, dt))
            Dh = Dc
            glob = cnz
            nfine = len(cnz)
            n = nc
        s.t_setup = time.time() - t0
        s.pmin = [l.pmin for l in s.S]
        s.npatch = [l.np for l in s.S]
        s.tgib = sum((l.T.nbytes for l in s.S)) / 2 ** 30

    def cycle(s, b, i=0):
        l = s.S[i]
        x = np.zeros(l.n, l.T.dtype)
        y = np.zeros(l.D.shape[0], l.T.dtype)
        b = b.astype(l.T.dtype, copy=False)
        if i == len(s.S) - 1:
            l.sweep(b, x, y, False)
            return x.astype(float)
        l.sweep(b, x, y, False)
        P, Pt = s.P[i]
        e = (P @ s.cycle(Pt @ (b - l.Dt @ y).astype(float), i + 1)).astype(l.T.dtype)
        x += e
        y += l.D @ e
        l.sweep(b, x, y, True)
        return x.astype(float)

    def metric(s, chain=0):
        Dc = s.Dh
        Bc = s.B.tocsr()
        s.Rb = np.zeros((s.nrow // 4, 4, 4))
        cp = {}
        low = []
        for k in range(s.L + 1):
            p, keys = lat_patches('cell', s.n[k], s.sz[k], s.inv)
            for q, key in zip(p, keys):
                cp[k, key] = q
        cache = {}
        ch = 0
        for e, (K, x) in enumerate(s.leaf):
            Wl = []
            B4 = Bc[4 * e:4 * e + 4]
            if K and chain:
                q = s.chain[ch]
                ch += 1
                Wl.append(patch_T(Dc, q)[0].T @ B4[:, q].toarray().T)
            for k in range(K + 1) if not Wl else []:
                key = (k, tuple((np.array(x) >> K - k) - s.o[k]))
                if key not in cp:
                    continue
                if key not in cache:
                    cache[key] = patch_T(Dc, cp[key])[0]
                Wl.append(cache[key].T @ B4[:, cp[key]].toarray().T)
            W = np.vstack(Wl)
            nz = np.flatnonzero((W ** 2).sum(0) > 0)
            Rw = np.linalg.qr(W[:, nz], mode='r')
            Ti = sla.solve_triangular(Rw, np.eye(len(nz)), check_finite=False)
            s.Rb[e][np.ix_(nz, nz)] = Ti @ Ti.T
            low.append((np.diag(Rw) ** 2).min())
            if K < s.L or e % 50 == 0:
                for kk in [q for q in cache if q[0] == K and K > 0 and (len(cache) > 4000)]:
                    del cache[kk]
        s.sch_low = float(min(low))

    def rowP(s, p):
        return s.proj(np.einsum('cij,cj->ci', s.Rb, s.proj(p).reshape(-1, 4)).ravel())

    def pardiso(s, eps):
        from pypardiso import PyPardisoSolver
        H = (s.Dht @ s.Dh).tocsr()
        s.nnzH = int(H.nnz)
        d = 1 / np.sqrt(H.diagonal())
        H = sp.triu(sp.diags(d) @ H @ sp.diags(d) + eps * sp.identity(s.nu)).tocsr()
        H.sort_indices()
        ps = PyPardisoSolver(mtype=2)
        ps.factorize(H)
        ps.set_phase(33)
        s.nnzL = int(ps.get_iparm(18))
        return lambda q: d * ps._call_pardiso(H, (d * q)[:, None]).ravel()

    def saddle(s, Hinv, rhs, maxit=500, tol=1e-08):
        A = lambda x: [s.H(x[0]) + s.Bt @ s.proj(x[1]), s.proj(s.B @ x[0])]
        x, it, hist = minres(A, lambda x: [Hinv(x[0]), s.rowP(x[1])], rhs, tol=tol, maxit=maxit)
        q = A(x)
        tr = np.sqrt(sum((dot(u - v, u - v) for u, v in zip(rhs, q))) / sum((dot(u, u) for u in rhs)))
        return (x, it, hist, float(tr))

    def drag(s, x):
        Bx = s.B @ x
        return float(s.e0 - 2 * s.f @ x + x @ s.H(x) - s.r * Bx @ Bx)

    def rhs(s):
        return [s.f + s.r * (s.Bt @ s.ge), s.ge]

    def rnd(s, rng):
        return [rng.standard_normal(s.nu) * np.sqrt(s.diag), s.proj(rng.standard_normal(s.nrow))]

def main():
    ap = argparse.ArgumentParser()
    A = ap.add_argument
    A('--a', type=float, default=3)
    A('--b', type=float, default=7)
    A('--ecc', type=float, default=0)
    A('--off', default='')
    A('--dir', default='1,0,0')
    A('--pose', type=int, default=-1)
    A('--h', type=float, default=1)
    A('--r', type=float, default=100)
    A('--lev', type=int, default=0)
    A('--m', type=float, default=6)
    A('--lk', default='form')
    A('--gen', type=int, default=0)
    A('--phi', type=int, default=0)
    A('--patch', default='cell')
    A('--coarse', default='')
    A('--do', default='cg,sad')
    A('--maxit', type=int, default=300)
    A('--f32', type=int, default=0)
    A('--iface', type=int, default=0)
    A('--eps', type=float, default=1e-09)
    A('--cgmax', type=int, default=60)
    A('--loads', default='load,rnd')
    A('--chainmetric', type=int, default=0)
    A('--out', default='out/x.json')
    a = ap.parse_args()
    res = dict(vars(a))
    t0 = time.time()
    if a.pose >= 0:
        O, Dd = poses_.poses()
        off, d = (O[a.pose], Dd[a.pose])
    else:
        off = np.array([float(v) for v in a.off.split(',')])
        d = np.array([float(v) for v in a.dir.split(',')])
        d /= np.linalg.norm(d)
    gap = a.b - a.a - a.ecc
    mid = off + (a.ecc + a.a + gap / 2) * d
    reg = [(mid, a.m * a.h / 2 ** k) for k in range(1, a.lev + 1)]
    lk = [a.h / 2 ** k for k in range(a.lev + 1)] if a.lk == 'form' else [a.h] * (a.lev + 1)
    S = Rig(a.a, a.b, a.ecc, off, d, a.h, reg, lk, a.r, a.gen, a.phi)
    pv = S.piv
    i = int(np.argmin(pv[:, 1] / pv[:, 2]))
    j = int(np.argmin(pv[:, 0]))
    l = a.a / a.b
    F0 = refs.drag(a.a, a.b, a.ecc) if a.ecc else 6 * np.pi * a.a * (1 - l ** 5) / (1 - 9 * l / 4 + 5 * l ** 3 / 2 - 9 * l ** 5 / 4 + l ** 6)
    res.update(off=[float(v) for v in off], dir=[float(v) for v in d], gap=gap, Fex=F0, ndof=S.ndof, nu=S.nu, nrow=S.nrow, nleaf=S.nleaf, n=S.n, volerr=S.volerr, t_asm=S.t_asm, nnzD=int(S.Dh.nnz), piece_min_vol=float(pv[j, 0]), piece_min_vol_axes=[float(pv[j, 1]), float(pv[j, 2])], thin_ratio_min=float(pv[i, 1] / pv[i, 2]), thin_piece=[float(v) for v in pv[i]], zero_axes=int((pv[:, 1] == 0).sum()))

    def save():
        res['wall'] = time.time() - t0
        res['peak_gib'] = peak()
        json.dump(res, open(a.out, 'w'), indent=0)
    print({k: v for k, v in res.items()}, flush=True)
    save()
    do = a.do.split(',')
    rng = poses_.load_rng(max(a.pose, 0))
    rhs = S.rhs()
    dt = np.float32 if a.f32 else np.float64
    nk = S.Dh.shape[0] - S.nrow
    xi = np.zeros(S.Dh.shape[0])
    xi[:nk] = rng.standard_normal(nk)
    br = S.Dht @ xi
    rnd = [br, np.zeros(S.nrow)]
    t = time.time()
    S.metric(a.chainmetric)
    res.update(t_metric=time.time() - t, sch_low=S.sch_low)
    print('metric', res['t_metric'], S.sch_low, flush=True)
    save()

    def sad(Hinv, nm, q0):
        for tag, b in [q for q in (('load', rhs), ('rnd', rnd)) if q[0] in a.loads.split(',')]:
            t = time.time()
            x, it, hist, tr = S.saddle(Hinv, b, a.maxit)
            q = dict(it=it, last=float(hist[-1]), trueres=tr, t=time.time() - t, hist=[float(v) for v in hist[::10]])
            if tag == 'load':
                F = S.drag(x[0])
                q.update(F=F, err_pct=100 * (F / F0 - 1), rowres=float(np.abs(S.proj(S.B @ x[0]) - S.ge).max() / np.abs(S.ge).max()))
            q0['sad_' + tag] = q
            print(nm, 'sad', tag, {k: v for k, v in q.items() if k != 'hist'}, flush=True)
            save()
    for kind in a.patch.split(',') if 'cg' in do or 'sad' in do else []:
        q0 = res[kind] = {}
        S.setup(kind, a.coarse or None, dt, 2, a.iface)
        q0.update(t_setup=S.t_setup, patch_pivot_min=S.pmin, npatch=S.npatch, patch_gib=S.tgib, niface=S.niface, iface_max=S.iface_max)
        print(kind, 'setup', S.t_setup, S.pmin, S.npatch, S.tgib, flush=True)
        save()
        if 'cg' in do:
            for nm, b in (('cg_load', rhs[0]), ('cg_rnd', br)):
                t = time.time()
                x, it, kap, hist = cg(S.H, S.cycle, b, maxit=a.cgmax)
                q0[nm] = dict(it=it, kappa=float(kap), last=float(hist[-1]), t=time.time() - t)
                print(kind, nm, q0[nm], flush=True)
                save()
        if 'sad' in do:
            sad(S.cycle, kind, q0)
    if 'sadX' in do:
        q0 = res['exact'] = {}
        t = time.time()
        ex = S.pardiso(a.eps)
        q0.update(t_factor=time.time() - t, nnzL=S.nnzL, nnzH=S.nnzH)
        print('factor', q0, flush=True)
        sad(ex, 'exact', q0)
    save()
    print('done', res['wall'], res['peak_gib'])
if __name__ == '__main__':
    main()
