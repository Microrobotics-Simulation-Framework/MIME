"""Blended vector potentials in 3-D: best approximation in the flow's own energy.
Speed u = curl A, A = sum over families of (factor x tensor splines in a turned frame) or (factor x slope of a scalar spline), plus known parts.
Minimise the integral of n 2 D(u-u*):D(u-u*) + al |u-u*|^2 (natural sides): one slow step with known answer u*."""
import sys, json, time, numpy as np, numba as nb, scipy.linalg as la
HI = np.array([[4, 7, 8], [7, 5, 9], [8, 9, 6]]); EPS = np.zeros((3, 3, 3)); EPS[0, 1, 2] = EPS[1, 2, 0] = EPS[2, 0, 1] = 1; EPS[0, 2, 1] = EPS[2, 1, 0] = EPS[1, 0, 2] = -1
def gauss(n): a, w = np.polynomial.legendre.leggauss(n); return (a + 1) / 2, w / 2
# ---- jets: 10 numbers (value, slope 3, second slopes xx yy zz xy xz yz), shape (10, n)
def mul(a, b):
    o = np.empty_like(a); o[0] = a[0] * b[0]; o[1:4] = a[1:4] * b[0] + a[0] * b[1:4]
    for i in range(3):
        for j in range(i, 3): n = HI[i, j]; o[n] = a[n] * b[0] + a[1 + i] * b[1 + j] + a[1 + j] * b[1 + i] + a[0] * b[n]
    return o
def comp(a, f, g, h):
    o = np.empty_like(a); o[0] = f; o[1:4] = g * a[1:4]
    for i in range(3):
        for j in range(i, 3): n = HI[i, j]; o[n] = h * a[1 + i] * a[1 + j] + g * a[n]
    return o
def lin(v, c, x): o = np.zeros((10, len(x))); o[0] = x @ np.asarray(v, float) - c; o[1:4] = np.asarray(v, float)[:, None]; return o
def one(n, c=1.): o = np.zeros((10, n)); o[0] = c; return o
def radius(x, c):
    y = x - c; r = np.sqrt((y**2).sum(1)); o = np.zeros((10, len(x))); o[0] = r; e = (y / r[:, None]).T; o[1:4] = e
    for i in range(3):
        for j in range(i, 3): o[HI[i, j]] = ((i == j) - e[i] * e[j]) / r
    return o
def hcut(s): t = s[0]; v = (t < 1) & (t > 0); return comp(s, np.where(t <= 0, 1, v * (1 - t)**2 * (1 + 2 * t)), -6 * v * t * (1 - t), v * (12 * t - 6))   # 1 - 3s^2 + 2s^3
def inv(a): return comp(a, 1 / a[0], -a[0]**-2., 2 * a[0]**-3.)
def rotj(j, Q):                                  # room jets -> jets in the frame's own axes (columns of Q)
    o = np.empty_like(j); o[0] = j[0]; o[1:4] = Q.T @ j[1:4]; H = np.stack([[j[HI[a, b]] for b in range(3)] for a in range(3)]); H = np.einsum('abn,ai,bj->ijn', H, Q, Q, optimize=True)
    for a in range(3):
        for b in range(a, 3): o[HI[a, b]] = H[a, b]
    return o
def turn(axis, a): v = np.array(axis, float); v /= np.linalg.norm(v); K = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]]); return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
def curlpot(P):                                  # P: list of three jets (or None): potential in room axes -> u (n,3), G[n,i,j] = d_j u_i
    n = next(p for p in P if p is not None).shape[1]; u = np.zeros((n, 3)); G = np.zeros((n, 3, 3))
    for m, p in enumerate(P):
        if p is None: continue
        H = np.stack([[p[HI[i, j]] for j in range(3)] for i in range(3)]); u += np.einsum('ia,an->ni', EPS[:, :, m], p[1:4]); G += np.einsum('ia,ajn->nij', EPS[:, :, m], H)
    return u, G


@nb.njit(cache=True)
def spl(t, m, p, x, o):                          # o[3, p+1]: value, two slopes; first live index. knots t[:m]
    n = m - p - 1; i = p
    while i < n - 1 and x >= t[i + 1]: i += 1
    N = np.zeros((p + 1, p + 2))
    N[0, 1] = 1.
    for q in range(1, p + 1):
        for r in range(q + 1):
            a = i - q + r; v = 0.; d = t[a + q] - t[a]
            if r > 0 and d > 0: v += (x - t[a]) / d * N[q - 1, r]
            d = t[a + q + 1] - t[a + 1]
            if r < q and d > 0: v += (t[a + q + 1] - x) / d * N[q - 1, r + 1]
            N[q, 1 + r] = v
    for r in range(p + 1):
        o[0, r] = N[p, 1 + r]; a = i - p + r; d1 = t[a + p] - t[a]; d2 = t[a + p + 1] - t[a + 1]
        c1 = p / d1 if r > 0 and d1 > 0 else 0.; c2 = p / d2 if r < p and d2 > 0 else 0.
        o[1, r] = (c1 * N[p - 1, r] if r > 0 else 0.) - (c2 * N[p - 1, r + 1] if r < p else 0.); s = 0.
        for w in range(2):
            b = a + w; c = c1 if w == 0 else -c2
            if c == 0.: continue
            rr = r - 1 + w; e1 = t[b + p - 1] - t[b]; e2 = t[b + p] - t[b + 1]
            if rr > 0 and e1 > 0: s += c * (p - 1) / e1 * N[p - 2, rr]
            if rr < p - 1 and e2 > 0: s -= c * (p - 1) / e2 * N[p - 2, rr + 1]
        o[2, r] = s
    return i - p


@nb.njit(cache=True, fastmath=True)
def rows(X, phi, fr, kind, deg, kn, nk, off, shp, L, Q, sv, su, nmax):
    """X[frame, q, 3], phi[f, q, 10] in the frame's axes, sv, su: roots of the weights. Returns B[9q + r, column] and column numbers"""
    nf, nq = phi.shape[:2]; I = np.empty(nmax, np.int64); B = np.zeros((9 * nq, nmax)); c0 = 0; v = np.zeros((nq, 3, 2, 3, 5)); st = np.zeros((nq, 3, 2), np.int64); live = np.zeros(nq, np.bool_); HH = np.array([[4, 7, 8], [7, 5, 9], [8, 9, 6]]); jt = np.zeros(10); s2 = np.sqrt(2.); u = np.zeros(3); G = np.zeros((3, 3)); T = np.zeros((3, 3)); gw = np.zeros(3); gp = np.zeros(3)
    for f in range(nf):
        p = deg[f]; any_ = False
        for q in range(nq):
            live[q] = np.any(phi[f, q] != 0.)
            if not live[q]: continue
            any_ = True
            for d in range(3):
                st[q, d, 0] = spl(kn[f, d], nk[f, d], p, X[fr[f], q, d], v[q, d, 0]); st[q, d, 1] = spl(kn[f, d, 1:], nk[f, d] - 2, p - 1, X[fr[f], q, d], v[q, d, 1])
        if not any_: continue
        for m in range(3 if kind[f] == 0 else 1):
            lo = np.full(3, 10**9); hi = np.full(3, -1)
            for q in range(nq):
                if live[q]:
                    for d in range(3): g = 1 if (d == m and kind[f] == 0) else 0; lo[d] = min(lo[d], st[q, d, g]); hi[d] = max(hi[d], st[q, d, g] + p + 1 - g)
            n = hi - lo; c = c0
            if c0 + n[0] * n[1] * n[2] > nmax: return B[:, :0], I[:0]
            for i in range(n[0]):
                for j in range(n[1]):
                    for k in range(n[2]): I[c] = off[f, m] + ((lo[0] + i) * shp[f, m, 1] + lo[1] + j) * shp[f, m, 2] + lo[2] + k; c += 1
            for q in range(nq):
                if not live[q]: continue
                h = phi[f, q]; g0 = 1 if (0 == m and kind[f] == 0) else 0; g1 = 1 if (1 == m and kind[f] == 0) else 0; g2 = 1 if (2 == m and kind[f] == 0) else 0
                x, y, z = v[q, 0, g0], v[q, 1, g1], v[q, 2, g2]; LL = L[fr[f], m]; QQ = Q[fr[f]]
                for i in range(p + 1 - g0):
                    for j in range(p + 1 - g1):
                        b0 = c0 + ((st[q, 0, g0] + i - lo[0]) * n[1] + st[q, 1, g1] + j - lo[1]) * n[2] + st[q, 2, g2] - lo[2]
                        for k in range(p + 1 - g2):
                            N0 = x[0, i] * y[0, j] * z[0, k]; a0 = x[1, i] * y[0, j] * z[0, k]; a1 = x[0, i] * y[1, j] * z[0, k]; a2 = x[0, i] * y[0, j] * z[1, k]
                            h0 = x[2, i] * y[0, j] * z[0, k]; h1 = x[0, i] * y[2, j] * z[0, k]; h2 = x[0, i] * y[0, j] * z[2, k]; h3 = x[1, i] * y[1, j] * z[0, k]; h4 = x[1, i] * y[0, j] * z[1, k]; h5 = x[0, i] * y[1, j] * z[1, k]
                            if kind[f] == 0:
                                jt[1] = h[1] * N0 + h[0] * a0; jt[2] = h[2] * N0 + h[0] * a1; jt[3] = h[3] * N0 + h[0] * a2
                                jt[4] = h[4] * N0 + 2 * h[1] * a0 + h[0] * h0; jt[5] = h[5] * N0 + 2 * h[2] * a1 + h[0] * h1; jt[6] = h[6] * N0 + 2 * h[3] * a2 + h[0] * h2
                                jt[7] = h[7] * N0 + h[1] * a1 + h[2] * a0 + h[0] * h3; jt[8] = h[8] * N0 + h[1] * a2 + h[3] * a0 + h[0] * h4; jt[9] = h[9] * N0 + h[2] * a2 + h[3] * a1 + h[0] * h5
                                for r in range(9):
                                    s = 0.
                                    for e in range(1, 10): s += LL[r, e] * jt[e]
                                    B[9 * q + r, b0 + k] = s * (sv[q] if r < 6 else su[q])
                            else:                # factor's slope x scalar's slope
                                gw[0], gw[1], gw[2] = h[1], h[2], h[3]; gp[0], gp[1], gp[2] = a0, a1, a2; hp = (0., 0., 0., 0., h0, h1, h2, h3, h4, h5)
                                for a in range(3):
                                    b, c_ = (a + 1) % 3, (a + 2) % 3; u[a] = gw[b] * gp[c_] - gw[c_] * gp[b]
                                    for e in range(3): T[a, e] = h[HH[b, e]] * gp[c_] - h[HH[c_, e]] * gp[b] + gw[b] * hp[HH[c_, e]] - gw[c_] * hp[HH[b, e]]
                                for a in range(3):
                                    B[9 * q + 6 + a, b0 + k] = su[q] * (QQ[a, 0] * u[0] + QQ[a, 1] * u[1] + QQ[a, 2] * u[2])
                                    for e in range(3):
                                        s = 0.
                                        for b in range(3):
                                            for c_ in range(3): s += QQ[a, b] * T[b, c_] * QQ[e, c_]
                                        G[a, e] = s
                                for a in range(3): B[9 * q + a, b0 + k] = sv[q] * s2 * G[a, a]
                                B[9 * q + 3, b0 + k] = sv[q] * (G[0, 1] + G[1, 0]); B[9 * q + 4, b0 + k] = sv[q] * (G[0, 2] + G[2, 0]); B[9 * q + 5, b0 + k] = sv[q] * (G[1, 2] + G[2, 1])
            c0 = c
    return B[:, :c0].copy(), I[:c0].copy()


@nb.njit(cache=True)
def scat(K, I, Ke):
    for a in range(len(I)):
        for b in range(len(I)): K[I[a], I[b]] += Ke[a, b]


class Space:
    """fams: list of dict(frame=, kind=0 vector | 1 slope of a scalar, knots=[3 arrays], p=, dead=function(m, shape) -> mask or None); frames: list of (Q, c)"""
    def __init__(s, frames, fams):
        s.fr = frames; s.fams = fams; nf = len(fams); K = max(len(k) for f in fams for k in f['knots']); s.kn = np.zeros((nf, 3, K)); s.nk = np.zeros((nf, 3), np.int64); s.off = np.zeros((nf, 3), np.int64); s.shp = np.ones((nf, 3, 3), np.int64); n = 0; dead = []; s.span = []
        for i, f in enumerate(fams):
            a0 = n
            for d in range(3): s.kn[i, d, :len(f['knots'][d])] = f['knots'][d]; s.kn[i, d, len(f['knots'][d]):] = f['knots'][d][-1]; s.nk[i, d] = len(f['knots'][d])
            for m in range(3 if f['kind'] == 0 else 1):
                s.off[i, m] = n; s.shp[i, m] = [s.nk[i, d] - f['p'] - 1 - (d == m and f['kind'] == 0) for d in range(3)]; z = f['dead'](m, s.shp[i, m]) if f.get('dead') else np.zeros(s.shp[i, m], bool); dead.append(z.ravel()); n += z.size
            s.span.append((a0, n))
        s.N = n; s.dead = np.concatenate(dead); s.Q = np.array([f[0] for f in frames]); s.L = np.zeros((len(frames), 3, 9, 10)); s2 = np.sqrt(2); s.f_fr = np.array([f['frame'] for f in fams]); s.kind = np.array([f['kind'] for f in fams]); s.deg = np.array([f['p'] for f in fams])
        for b, (Q, c) in enumerate(frames):
            for m in range(3):
                C = np.einsum('iab,ac,b->ic', EPS, Q, Q[:, m]); G = np.einsum('ic,jd->ijcd', C, Q)   # u_i = C g ; d_j u_i = C_ic H_cd Q_jd
                for a in range(3):
                    s.L[b, m, 6 + a, 1:4] = C[a]
                pr = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
                for r, (a, e) in enumerate(pr):
                    M = s2 * G[a, a] if r < 3 else G[a, e] + G[e, a]
                    for c_ in range(3):
                        for d in range(3): s.L[b, m, r, HI[c_, d]] += M[c_, d]
    def B(s, x, phi, sv, su):
        X = np.array([(x - c) @ Q for Q, c in s.fr]); ph = np.array([rotj(phi[i], s.Q[s.f_fr[i]]).T for i in range(len(phi))])
        nm = 1500
        while True:
            B, I = rows(X, ph, s.f_fr, s.kind, s.deg, s.kn, s.nk, s.off, s.shp, s.L, s.Q, sv, su, nm)
            if B.shape[1] or nm > 40000: return B, I
            nm *= 4


def target(u, G, sv, su):                        # rows of a known field, same order as B
    s2 = np.sqrt(2); r = np.stack([s2 * G[:, 0, 0], s2 * G[:, 1, 1], s2 * G[:, 2, 2], G[:, 0, 1] + G[:, 1, 0], G[:, 0, 2] + G[:, 2, 0], G[:, 1, 2] + G[:, 2, 1]], 1) * sv[:, None]; return np.concatenate([r, u * su[:, None]], 1).ravel()


def assemble(S, pieces, phi, flows, known, al, keep=None):
    """pieces: iterable (x, w, n, zone); phi(x, zone) -> [family][10, n]; flows: list of f(x) -> (u, G); known: list (per flow) of f(x, zone) -> (u, G) or None"""
    K = np.zeros((S.N, S.N)); b = np.zeros((S.N, len(flows))); c = np.zeros(len(flows)); npt = 0
    for x, w, n, z in pieces:
        sv, su = np.sqrt(w * n), np.sqrt(w * al); B, I = S.B(x, phi(x, z), sv, su); r = []
        for f, k in zip(flows, known):
            u, G = f(x)
            if k is not None: v, H = k(x, z); u, G = u - v, G - H
            r.append(target(u, G, sv, su))
        r = np.array(r).T; Ke = la.blas.dgemm(1., B, B, trans_a=1); scat(K, I, Ke); np.add.at(b, I, B.T @ r); c += (r * r).sum(0); npt += len(x)
    return K, b, c, npt


def solve(S, K, b, lam=(1e-10,), refine=0, drop=1e-60):
    """diagonally scaled, plus lam; returns list of answers"""
    d = np.diag(K).copy(); on = ~S.dead & (d > drop * d.max()); S.on = on; i = np.flatnonzero(on); q = 1 / np.sqrt(d[i]); A = K[np.ix_(i, i)] * q[:, None] * q; bb = b[i] * q[:, None]; out = []
    for l in lam:
        M = A.copy(); M[np.diag_indices(len(i))] += l; c = la.cho_factor(M, lower=True, overwrite_a=True, check_finite=False); y = la.cho_solve(c, bb)
        for _ in range(refine): y += la.cho_solve(c, bb - A @ y)
        x = np.zeros_like(b); x[i] = y * q[:, None]; out.append(x)
    S.A, S.bb, S.idx = A, bb, i; S.nnz = int((np.count_nonzero(A) + len(i)) // 2); return out


def errors(S, pieces, phi, flows, known, al, xs):
    """per answer and flow: error energy by zone, exact energy by zone, squared speed error, squared speed, largest speed error, largest speed"""
    zs = {}; nx = len(xs)
    for x, w, n, z in pieces:
        sv, su = np.sqrt(w * n), np.sqrt(w * al); B, I = S.B(x, phi(x, z), sv, su); q = zs.setdefault(z, np.zeros((nx, len(flows), 7)))
        for j, (f, k) in enumerate(zip(flows, known)):
            u, G = f(x); t = target(u, G, sv, su); r0 = t.copy()
            if k is not None: v, H = k(x, z); r0 -= target(v, H, sv, su)
            for a, X in enumerate(xs):
                e = (r0 - B @ X[I, j]).reshape(-1, 9); T = t.reshape(-1, 9); ue = np.sqrt((e[:, 6:]**2).sum(1)) / su; o = q[a, j]; o[0] += (e[:, :6]**2).sum(); o[1] += (T[:, :6]**2).sum(); o[2] += (w * ue**2).sum(); o[3] += (w * (u**2).sum(1)).sum(); o[4] = max(o[4], ue.max()); o[5] = max(o[5], np.sqrt((u**2).sum(1)).max()); o[6] += w.sum()
    return zs


def pcg(S, groups, lam=1e-10, tols=(1e-2, 1e-3, 1e-4, 1e-6), most=1500):
    """steps of conjugate gradients with one exact block per group of families (None: diagonal only), until the energy left is under tol^2 of the whole (against the direct answer); 0 = not reached"""
    A = S.A.copy(); n = len(A); A[np.diag_indices(n)] += lam; ch = []
    if groups:
        for fs in groups:
            t = np.zeros(S.N, bool)
            for f in fs: t[S.span[f][0]:S.span[f][1]] = True
            i = np.flatnonzero(t[S.idx]); ch.append((i, la.cho_factor(A[np.ix_(i, i)], lower=True, check_finite=False)))
    def M(r):
        if not ch: return r.copy()
        z = np.zeros_like(r)
        for i, c in ch: z[i] += la.cho_solve(c, r[i])
        return z
    b = S.bb; ex = la.cho_solve(la.cho_factor(A, lower=True), b); m = b.shape[1]; x = np.zeros_like(b); r = b.copy(); z = M(r); p = z.copy(); rz = (r * z).sum(0); E = (ex * b).sum(0); its = np.zeros((m, len(tols)), int); on = np.ones(m, bool)
    for it in range(1, most + 1):
        Ap = A @ p; a = np.where(on, rz / np.where(on, (p * Ap).sum(0), 1), 0); x += a * p; r -= a * Ap; e = ex - x; q = np.sqrt(np.abs((e * (A @ e)).sum(0)) / E)
        for k, t in enumerate(tols): its[(its[:, k] == 0) & (q < t), k] = it
        on = its[:, -1] == 0
        if not on.any(): break
        z = M(r); t = (r * z).sum(0); p = z + np.where(on, t / rz, 0) * p; rz = np.where(on, t, 1)
    return its.tolist()
