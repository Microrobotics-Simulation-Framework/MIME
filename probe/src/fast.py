"""The sums of m3.py in compiled loops (numba): same numbers, several times faster. A jet = value, 4 slopes (x, y, z, rate), 3 x 4 second slopes."""
import numpy as np, numba as nb
from wf import EXPO, COEF
EX = np.array(EXPO); FM = {'contract', 'reassoc', 'nsz'}; inl = dict(fastmath=FM, error_model='numpy', cache=False)
@nb.njit(inline='always', **inl)
def jmul(a, b, o):
    for i in range(3):
        for l in range(4): o[5 + 4 * i + l] = a[0] * b[5 + 4 * i + l] + b[0] * a[5 + 4 * i + l] + a[1 + i] * b[1 + l] + b[1 + i] * a[1 + l]
    for l in range(4): o[1 + l] = a[0] * b[1 + l] + b[0] * a[1 + l]
    o[0] = a[0] * b[0]
@nb.njit(inline='always', **inl)
def jfun(a, v, d, e, o):
    for i in range(3):
        for l in range(4): o[5 + 4 * i + l] = d * a[5 + 4 * i + l] + e * a[1 + i] * a[1 + l]
    for l in range(4): o[1 + l] = d * a[1 + l]
    o[0] = v
@nb.njit(**inl)
def weights(x, c, v, b0, b1, floor, n, w, g, w0, D, f, T):
    """fades w, film factors g of each ball, the room's share w0"""
    for i in range(n):
        r0, r1, r2 = x[0] - c[i, 0], x[1] - c[i, 1], x[2] - c[i, 2]; R = np.sqrt(r0 * r0 + r1 * r1 + r2 * r2); m = (r0 / R, r1 / R, r2 / R); d = D[i]; d[0] = R - 1; d[4] = 0
        for a in range(3): d[1 + a] = m[a]; d[4] -= m[a] * v[i, a]
        for a in range(3):
            d[5 + 4 * a + 3] = 0
            for l in range(3): q = ((1. if a == l else 0.) - m[a] * m[l]) / R; d[5 + 4 * a + l] = q; d[5 + 4 * a + 3] -= q * v[i, l]
        h = 1 / (b1 - b0); t = (d[0] - b0) * h
        if t <= 0 or t >= 1: f[i, :] = 0; f[i, 0] = 1. if t <= 0 else 0.
        else: jfun(d, 1 - t ** 3 * (10 - 15 * t + 6 * t * t), -30 * t * t * (1 - t) ** 2 * h, -60 * t * (1 - t) * (1 - 2 * t) * h * h, f[i])
    w0[:] = 0; w0[0] = 1
    for i in range(n):
        wi, q, S, H, t, u, e = w[i], T[0], T[1], T[2], T[3], T[4], T[5]; wi[:] = f[i]; q[:] = 0; q[0] = 1; S[:] = 0
        for j in range(n + floor):
            if j == i: continue
            e[:] = D[i]
            if j < n: e += D[j]
            else: e[0] += x[2]; e[3] += 1
            z = e[0]; jfun(e, 1 / z, -1 / z ** 2, 2 / z ** 3, H); S += H; jmul(D[i], H, t); z = t[0]; jfun(t, 3 * z * z - 2 * z ** 3, 6 * z - 6 * z * z, 6 - 12 * z, u)
            if j < n: jmul(u, f[j], e); u[:] = e
            u *= -1; u[0] += 1; jmul(wi, u, e); wi[:] = e; u[:] = 2 * t; u[0] += 1; jmul(q, u, e); q[:] = e
        jmul(D[i], D[i], e); jmul(e, S, u); jmul(u, wi, e); z = q[0]; jfun(q, 1 / z, -1 / z ** 2, 2 / z ** 3, u); jmul(e, u, g[i]); w0 -= wi
@nb.njit(inline='always', **inl)
def put(al, N, G, H, k, o, U, D):
    """(jet al) x (function with value N, slopes G[4], second slopes H[3,4]) standing in place k: flow and its slopes into column o, added"""
    i, j = (k + 1) % 3, (k + 2) % 3
    U[i, o] += al[0] * G[j] + al[1 + j] * N; U[j, o] -= al[0] * G[i] + al[1 + i] * N
    for l in range(4):
        D[i, l, o] += al[0] * H[j, l] + al[1 + j] * G[l] + G[j] * al[1 + l] + al[5 + 4 * j + l] * N
        D[j, l, o] -= al[0] * H[i, l] + al[1 + i] * G[l] + G[i] * al[1 + l] + al[5 + 4 * i + l] * N
@nb.njit(**inl)
def wfeval(Ai, M, x, N, G, H, B):
    """28 functions of a split tetrahedron: value, slopes, second slopes"""
    lam = np.zeros(4); pw = np.zeros((4, 4)); d1 = np.zeros((4, 4)); d2 = np.zeros((4, 4)); B[:] = 0
    for a in range(4): z = Ai[a, 0] * x[0] + Ai[a, 1] * x[1] + Ai[a, 2] * x[2] + Ai[a, 3]; pw[a] = (1., z, z * z, z ** 3); d1[a] = (0., 1., 2 * z, 3 * z * z); d2[a] = (0., 0., 2., 6 * z)
    for q in range(20):
        e0, e1, e2, e3 = EX[q]; e = (e0, e1, e2, e3); c = COEF[q]; B[q, 0] = c * pw[0, e0] * pw[1, e1] * pw[2, e2] * pw[3, e3]
        for a in range(4):
            p = c * d1[a, e[a]]; s = c * d2[a, e[a]]
            for b in range(4):
                if b != a: p *= pw[b, e[b]]; s *= pw[b, e[b]]
            for l in range(3):
                B[q, 1 + l] += p * Ai[a, l]
                for m in range(3): B[q, 4 + 3 * l + m] += s * Ai[a, l] * Ai[a, m]
            for b in range(a):
                p = c * d1[a, e[a]] * d1[b, e[b]]
                for k in range(4):
                    if k != a and k != b: p *= pw[k, e[k]]
                if p != 0:
                    for l in range(3):
                        for m in range(3): B[q, 4 + 3 * l + m] += p * (Ai[a, l] * Ai[b, m] + Ai[b, l] * Ai[a, m])
    R = np.dot(M.T, B)
    for f in range(28):
        N[f] = R[f, 0]
        for l in range(3):
            G[f, l] = R[f, 1 + l]
            for m in range(3): H[f, l, m] = R[f, 4 + 3 * l + m]
@nb.njit(**inl)
def point(x, tt, c, v, b0, b1, floor, n, Kn, Pc, E, Ais, Ms, room, U, D, S):
    """all functions at one place. U [3,m], D [3,4,m]"""
    w, g, w0, Dj, f, T, N, G, H, B, N1 = S; U[:] = 0; D[:] = 0; weights(x, c, v, b0, b1, floor, n, w, g, w0, Dj, f, T); Ge = np.zeros(4); He = np.zeros((3, 4)); sm = 192
    if room:
        for a in range(3):
            y = x[a] - Kn[a, E[a]]
            for q in range(4): C = Pc[a, E[a], q]; N1[a, 0, q] = ((C[0] * y + C[1]) * y + C[2]) * y + C[3]; N1[a, 1, q] = (3 * C[0] * y + 2 * C[1]) * y + C[2]; N1[a, 2, q] = 6 * C[0] * y + 2 * C[1]
        o = 0
        for p in range(4):
            for q in range(4):
                for r in range(4):
                    X0, X1, X2, Y0, Y1, Y2, Z0, Z1, Z2 = N1[0, 0, p], N1[0, 1, p], N1[0, 2, p], N1[1, 0, q], N1[1, 1, q], N1[1, 2, q], N1[2, 0, r], N1[2, 1, r], N1[2, 2, r]
                    Ge[0] = X1 * Y0 * Z0; Ge[1] = X0 * Y1 * Z0; Ge[2] = X0 * Y0 * Z1; He[0, 0] = X2 * Y0 * Z0; He[1, 1] = X0 * Y2 * Z0; He[2, 2] = X0 * Y0 * Z2; He[0, 1] = He[1, 0] = X1 * Y1 * Z0; He[0, 2] = He[2, 0] = X1 * Y0 * Z1; He[1, 2] = He[2, 1] = X0 * Y1 * Z1; nn = X0 * Y0 * Z0
                    for k in range(3): put(w0, nn, Ge, He, k, o + 64 * k, U, D)
                    o += 1
    xl = np.zeros(3)
    for i in range(n):
        if tt[i] >= 0:
            for a in range(3): xl[a] = x[a] - c[i, a]
            wfeval(Ais[i, tt[i] // 12, tt[i] % 12], Ms[i, tt[i] // 12, tt[i] % 12], xl, N, G, H, B); wi = w[i]
            for q in range(28):
                G[q, 3] = -(G[q, 0] * v[i, 0] + G[q, 1] * v[i, 1] + G[q, 2] * v[i, 2])
                for l in range(3): H[q, l, 3] = -(H[q, l, 0] * v[i, 0] + H[q, l, 1] * v[i, 1] + H[q, l, 2] * v[i, 2])
                for k in range(3): put(g[i], N[q], G[q], H[q], k, sm + 28 * k + q, U, D)
                o = sm + 84 + q
                for p in range(3):
                    j, k = (p + 1) % 3, (p + 2) % 3; U[p, o] = wi[1 + j] * G[q, k] - wi[1 + k] * G[q, j]
                    for l in range(4): D[p, l, o] = wi[5 + 4 * j + l] * G[q, k] - wi[5 + 4 * k + l] * G[q, j] + wi[1 + j] * H[q, k, l] - wi[1 + k] * H[q, j, l]
            for h in range(3):
                q, r = (h + 1) % 3, (h + 2) % 3; He[:] = 0
                Ge[:] = 0; Ge[r] = -.5; Ge[3] = .5 * v[i, r]; put(wi, -xl[r] / 2, Ge, He, q, sm + 112 + h, U, D)
                Ge[:] = 0; Ge[q] = .5; Ge[3] = -.5 * v[i, q]; put(wi, xl[q] / 2, Ge, He, r, sm + 112 + h, U, D)
                Ge[3] = 0
                for a in range(3): Ge[a] = -xl[a]; Ge[3] += xl[a] * v[i, a]; He[a, a] = -1; He[a, 3] = v[i, a]
                put(wi, -.5 * (xl[0] ** 2 + xl[1] ** 2 + xl[2] ** 2), Ge, He, h, sm + 115 + h, U, D)
        sm += 118
@nb.njit(parallel=True, **inl)
def batch(ga, gz, cut, X, Wt, TT, E, room, ids, new, c, v, b0, b1, floor, Kn, Pc, Ais, Ms, amt, mode, rho, BL, DG, J, nj):
    """blocks of groups ga..gz. mode: 1 M, 2 K, 4 skew part of N, 8 even part of N. Above the diagonal M, below K or N"""
    n = len(c); m = 192 + 118 * n; r2 = 2 ** .5
    for gi in nb.prange(gz - ga):
        gr = ga + gi; p, q = cut[gr], cut[gr + 1]; np_ = q - p; id = ids[gr]; pos = -np.ones(m, np.int64); jj = np.empty(m, np.int64); k = 0
        for a in range(m):
            if id[a] >= 0 and new[id[a]] >= 0: jj[k] = new[id[a]]; pos[k] = a; k += 1
        nj[gi] = k
        if k == 0: continue
        o = np.argsort(jj[:k]); J[gi, :k] = jj[o]; col = pos[o]; U = np.empty((3, m)); D = np.empty((3, 4, m)); UU = np.empty((3 * np_, k)); EE = np.empty((6 * np_ if mode & 2 else 0, k)); NN = np.empty((3 * np_ if mode & 12 else 0, k)); cv = np.zeros(3); S = (np.empty((n, 17)), np.empty((n, 17)), np.empty(17), np.empty((n, 17)), np.empty((n, 17)), np.empty((6, 17)), np.empty(28), np.empty((28, 4)), np.empty((28, 3, 4)), np.empty((20, 13)), np.empty((3, 3, 4)))
        for z in range(np_):
            s = p + z; point(X[s], TT[s], c, v, b0, b1, floor, n, Kn, Pc, E[s], Ais, Ms, room[gr], U, D, S); r = np.sqrt(Wt[s])
            for i in range(3):
                for a in range(k): UU[3 * z + i, a] = r * U[i, col[a]]
            if mode & 2:
                for a in range(k): f = col[a]; EE[6 * z, a] = r * r2 * D[0, 0, f]; EE[6 * z + 1, a] = r * r2 * D[1, 1, f]; EE[6 * z + 2, a] = r * r2 * D[2, 2, f]; EE[6 * z + 3, a] = r * (D[1, 2, f] + D[2, 1, f]); EE[6 * z + 4, a] = r * (D[0, 2, f] + D[2, 0, f]); EE[6 * z + 5, a] = r * (D[0, 1, f] + D[1, 0, f])
            if mode & 12:
                for i in range(3):
                    cv[i] = 0
                    for a in range(k): cv[i] += U[i, col[a]] * amt[J[gi, a]]
                for i in range(3):
                    for a in range(k): f = col[a]; NN[3 * z + i, a] = r * (D[i, 0, f] * cv[0] + D[i, 1, f] * cv[1] + D[i, 2, f] * cv[2] + D[i, 3, f])
        B = BL[gi]
        if mode & 1:
            q_ = np.dot(UU.T, UU)
            for a in range(k):
                DG[gi, 0, a] = rho * q_[a, a]
                for b in range(a + 1, k): B[a, b] = rho * q_[a, b]
        if mode & 2:
            q_ = np.dot(EE.T, EE)
            for a in range(k):
                DG[gi, 1, a] = q_[a, a]
                for b in range(a): B[a, b] = q_[a, b]
        if mode & 12:
            q_ = np.dot(UU.T, NN)
            for a in range(k):
                if mode & 8: DG[gi, 1, a] = rho * q_[a, a]
                for b in range(a): B[a, b] = .5 * rho * (q_[b, a] - q_[a, b]) if mode & 4 else .5 * rho * (q_[b, a] + q_[a, b])
@nb.njit(parallel=True, cache=False)
def scatter(A, dg, BL, DG, J, nj, ng, mode, nt):
    for t in nb.prange(nt):
        for gi in range(ng):
            k = nj[gi]
            for a in range(k):
                r = J[gi, a]
                if (r // 16) % nt != t: continue
                lo = 0 if mode & 14 else a + 1; hi = k if mode & 1 else a; dg[0, r] += DG[gi, 0, a]; dg[1, r] += DG[gi, 1, a]
                for b in range(lo, hi): A[r, J[gi, b]] += BL[gi, a, b]
def fill(s, X, Wt, TT, cut, kk, c, v, want, amounts, A, dg, NT):
    n = s.nb; m = 192 + 118 * n; nb.set_num_threads(NT)
    if not hasattr(s, 'fx'):
        k = max(len(q) for q in s.R.K); Kn = np.zeros((3, k)); Pc = np.zeros((3, k, 4, 4))
        for a in range(3): Kn[a, :len(s.R.K[a])] = s.R.K[a]; Pc[a, :len(s.R.pc[a])] = s.R.pc[a]
        s.fx = (Kn, Pc, np.stack([b.w.Ai for b in s.B]), np.stack([np.ascontiguousarray(b.w.M) for b in s.B]))
    Kn, Pc, Ais, Ms = s.fx; cc = [0]
    for a, b in zip(cut[:-1], cut[1:]): k = max(1, int(np.ceil((b - a) / 250))); cc += list(np.linspace(a, b, k + 1).astype(int)[1:])      # long groups in parts
    cc = np.array(cc); f = cc[:-1]; own = np.searchsorted(cut, f, 'right') - 1; G = len(f); E = s.R.cell(X); e = E[f]; ids = -np.ones((G, m), int); room = kk[0][f] >= 0; q = np.arange(4); rid = (((e[:, 0, None, None, None] + q[:, None, None]) * s.R.n[1] + e[:, 1, None, None, None] + q[:, None]) * s.R.n[2] + e[:, 2, None, None, None] + q).reshape(G, 64)
    for k in range(3): ids[:, 64 * k:64 * k + 64] = np.where(room[:, None], s.or_ + k * s.R.ndof + rid, -1)
    for i, b in enumerate(s.B):
        on = kk[1 + i][f] >= 0; d = b.w.dof[np.maximum(kk[1 + i][f], 0)]; o = 192 + 118 * i; ids[:, o:o + 118] = np.where(on[:, None], np.concatenate([s.off[i] + k * b.nT + d for k in range(4)] + [np.tile(s.N + 6 * i + np.arange(6), (G, 1))], 1), -1)
    mode = (1 if 'M' in want else 0) | (2 if 'K' in want else 0) | (4 if 'N' in want else 0) | (8 if 'T' in want else 0); g = 48; BL = np.empty((g, m, m)); DG = np.zeros((g, 2, m)); J = np.zeros((g, m), int); nj = np.zeros(g, int); amt = np.zeros(s.n) if amounts is None else np.ascontiguousarray(amounts); v = np.array(v, float)
    for a in range(0, G, g): z = min(G, a + g); batch(a, z, cc, X, Wt, TT, E, room, ids, s.new, np.array(c), v, s.b[0], s.b[1], int(s.floor), Kn, Pc, Ais, Ms, amt, mode, float(s.rho), BL, DG, J, nj); scatter(A, dg, BL, DG, J, nj, z - a, mode, NT)
