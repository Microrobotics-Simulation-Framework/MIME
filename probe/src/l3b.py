"""3-D: w^2 x quadratic lattice splines on nested cells, finer cells only near the edges of box plates. Steps of the conjugate-gradient solve.
Every level times a smooth window fixed to the edges, LESS the next finer window: no function repeats another. Helpers: patches of these, and of the plain splines of every level written in them."""
import numpy as np, scipy.sparse as sp, numba as nb, sys, json, time, resource, itertools, os
import geo
from qs import ref1, vref, spinv, cg
nj = nb.njit(cache=True) if False else nb.njit
from geo import mul, fun, factors, turnj, bsp, rowsof, lift, film, phis, PA, PB, points

@nj
def window(x, pl, R):
    """1 - product over all edges of (1 - b(square of the distance / R^2)); b = 1 up to R / 2, 0 from R on"""
    r = np.zeros(10); r[0] = 1.; hit = False
    for p in range(len(pl)):
        for k in range(3):
            a, c = (k + 1) % 3, (k + 2) % 3
            for s in range(4):
                g = np.zeros(3); H = np.zeros(3); g[a] = x[a] - pl[p, s // 2, a]; g[c] = x[c] - pl[p, s % 2, c]; H[a] = H[c] = 2.
                if x[k] < pl[p, 0, k]: g[k] = x[k] - pl[p, 0, k]; H[k] = 2.
                elif x[k] > pl[p, 1, k]: g[k] = x[k] - pl[p, 1, k]; H[k] = 2.
                t = np.zeros(10); t[0] = (g[0]**2 + g[1]**2 + g[2]**2) / R**2
                if t[0] >= 1: continue
                hit = True
                for i in range(3): t[1 + i] = 2 * g[i] / R**2; t[4 + i] = H[i] / R**2
                q = 1 / .75; u = (1 - t[0]) * q
                if u >= 1: r[:] = 0; return r * 0 + np.array([1., 0, 0, 0, 0, 0, 0, 0, 0, 0])
                b = fun(t, 1 - u**3 * (10 - 15 * u + 6 * u * u), q * 30 * u**2 * (1 - u)**2, -q * q * 60 * u * (1 - u) * (1 - 2 * u)); r = mul(r, b)
    r = -r; r[0] += 1
    if not hit: r[:] = 0
    return r

@nj(parallel=True)
def blocks(cells, lv, nl_, A, B, Q, off, n, pl, wall, D, win, rad, mode, nphi, nl, frc, G, wg, T, wt, mass):
    """dense blocks of leaf cells of size 2^-lv: functions of levels 0..lv (27 nodes x 3 each), then the body's own columns"""
    nc = len(cells); nbd = len(pl); ne = nbd * (nphi + 6); nd = 81 * (lv + 1); KB = np.zeros((nc, nd, nd)); CB = np.zeros((nc, nd, ne)); EB = np.zeros((nc, ne, ne)); FB = np.zeros((nc, nd, nl)); FE = np.zeros((nc, ne, nl)); vol = np.zeros(nc); s = 2.**lv
    for ic in nb.prange(nc):
        cz = cells[ic].astype(np.float64); X = [np.zeros((0, 3))]; w0 = [np.zeros(0)]; M = 0
        for ip in range(len(B)):
            xx, ww = points(cz, A[ip], B[ip] * s, G, wg, T, wt)
            if len(ww): X.append(xx); w0.append(ww); M += len(ww)
        if M == 0: continue
        nr = 6 if mass > 0 else 3; Z = np.zeros((nd + ne, nr * M)); U = np.zeros((nd + ne, 3 * M)); FR = np.zeros((nl, 3 * M)); m = 0; r = np.empty(3); u = np.empty(3)
        for ib in range(1, len(w0)):
            for jj in range(len(w0[ib])):
                y = X[ib][jj] / s; wq = w0[ib][jj] / s**3; sw = np.sqrt(wq); x = Q.T @ (y - off); vol[ic] += wq; w, H = factors(x, n, pl, wall, D); W2 = mul(w, w)
                for l in range(lv + 1):
                    h = W2
                    if l:
                        v = window(x, pl, rad * 2.**-l)
                        if v[0] == 0: continue
                        h = mul(W2, v)
                    if l < nl_:
                        v = -window(x, pl, rad * 2.**-(l + 1)); v[0] += 1
                        if v[0] == 0: continue
                        h = mul(h, v)
                    h = turnj(h, Q); e = 2.**l; S = np.empty((3, 3, 6)); c = np.empty(3)
                    for k in range(3): c[k] = np.floor(cz[k] / 2.**(lv - l)); S[k] = bsp(y[k] * e - c[k], 2); S[k, 1] *= e; S[k, 2] *= e * e
                    for a in range(27):
                        i, j, k = a // 9, (a // 3) % 3, a % 3; f = np.empty(10); p = S[0, :, i]; q = S[1, :, j]; z = S[2, :, k]
                        f[0] = p[0] * q[0] * z[0]; f[1] = p[1] * q[0] * z[0]; f[2] = p[0] * q[1] * z[0]; f[3] = p[0] * q[0] * z[1]; f[4] = p[2] * q[0] * z[0]; f[5] = p[0] * q[2] * z[0]; f[6] = p[0] * q[0] * z[2]; f[7] = p[1] * q[1] * z[0]; f[8] = p[1] * q[0] * z[1]; f[9] = p[0] * q[1] * z[1]; g = mul(h, f)
                        for k in range(3):
                            rowsof(g, k, r, u); o = 81 * l + 3 * a + k
                            for i in range(3): Z[o, 3 * m + i] = r[i] * sw; U[o, 3 * m + i] = u[i] * sw
                for b in range(nbd):
                    e_ = nd + b * (nphi + 6); mid = (pl[b, 0] + pl[b, 1]) / 2
                    if nphi:
                        ph = phis(x, pl[b], mode, Q, off, 0)
                        for j in range(nphi):
                            uu, rr = film(H[b, 0], ph[j]); uu = Q @ uu; rr = Q @ rr
                            for i in range(3): Z[e_ + j, 3 * m + i] = rr[i] * sw; U[e_ + j, 3 * m + i] = uu[i] * sw
                    for j in range(6):
                        uu, rr = lift(H[b, 0], x - mid, j); uu = Q @ uu; rr = Q @ rr
                        for i in range(3): Z[e_ + nphi + j, 3 * m + i] = rr[i] * sw; U[e_ + nphi + j, 3 * m + i] = uu[i] * sw
                for l in range(nl):
                    for i in range(3): FR[l, 3 * m + i] = np.sin(frc[l, i, 3] + frc[l, i, 0] * x[0] + frc[l, i, 1] * x[1] + frc[l, i, 2] * x[2]) * sw
                m += 1
        if mass > 0: Z[:, 3 * M:] = U * np.sqrt(mass)
        K = Z @ Z.T; F = U @ FR.T; KB[ic] = K[:nd, :nd]; CB[ic] = K[:nd, nd:]; EB[ic] = K[nd:, nd:]; FB[ic] = F[:nd]; FE[ic] = F[nd:]
    return KB, CB, EB, FB, FE, vol

@nj(parallel=True)
def copies(cells, lv, A, B, Q, off, n, pl, wall, D, ds, G, wg, T, wt, own, nl_, rad):
    """cell by cell best fit, in the 27 splines of the cell, of 3 q grad w + w grad q (q: splines of degree ds) and of the slope of a body's own share / w^2"""
    nc = len(cells); q1 = ds + 1; Nq = q1**3; nbd = len(pl); R = np.zeros((nc, 27, 3, Nq + nbd)); WW = np.zeros((nc, 27)); s = 2.**lv
    for ic in nb.prange(nc):
        cz = cells[ic].astype(np.float64); X = [np.zeros((0, 3))]; w0 = [np.zeros(0)]; M = 0
        for ip in range(len(B)):
            xx, ww = points(cz, A[ip], B[ip] * s, G, wg, T, wt)
            if len(ww): X.append(xx); w0.append(ww); M += len(ww)
        if M == 0: continue
        P = np.zeros((27, M)); Y = np.zeros((3, M, Nq + nbd)); m = 0
        for ib in range(1, len(w0)):
            for jj in range(len(w0[ib])):
                y = X[ib][jj]; sw = np.sqrt(w0[ib][jj]); x = Q.T @ (y / s - off); w, H = factors(x, n, pl, wall, D); W = turnj(w, Q); S = np.empty((3, 3, 6)); V = np.empty((3, 3, 6))
                for k in range(3): S[k] = bsp(y[k] - cz[k], 2); V[k] = bsp(y[k] - cz[k], ds)
                W0 = W[0]; W1 = 3 * W[1:4].copy()
                if own:
                    f_ = 1.; g_ = np.zeros(3); dead = False
                    for k in range(2):
                        if (k == 0 and lv == 0) or (k == 1 and lv == nl_): continue
                        v = window(x, pl, rad * 2.**-(lv + k)); r_ = v[0] if k == 0 else 1 - v[0]; dv = v[1:4] if k == 0 else -v[1:4]
                        if r_ < 1e-12: dead = True; break
                        g_ += 4 * dv / (3 * r_); f_ *= r_**(1 / 3.)
                    if dead: continue
                    W1 = f_ * (W1 + W0 * (Q @ g_)); W0 = f_ * W0; sw = sw * f_**3
                for a in range(27): P[a, m] = S[0, 0, a // 9] * S[1, 0, (a // 3) % 3] * S[2, 0, a % 3] * sw
                t = 0
                for i in range(q1):
                    for j in range(q1):
                        for l in range(q1):
                            v = V[0, 0, i] * V[1, 0, j] * V[2, 0, l]
                            Y[0, m, t] = (v * W1[0] + W0 * s * V[0, 1, i] * V[1, 0, j] * V[2, 0, l]) * sw
                            Y[1, m, t] = (v * W1[1] + W0 * s * V[0, 0, i] * V[1, 1, j] * V[2, 0, l]) * sw
                            Y[2, m, t] = (v * W1[2] + W0 * s * V[0, 0, i] * V[1, 0, j] * V[2, 1, l]) * sw; t += 1
                for b in range(nbd):
                    g = Q @ (H[b, 1, 1:4] / W[0]**2)
                    for k in range(3): Y[k, m, Nq + b] = g[k] * sw
                m += 1
        GM = P @ P.T; dg = 1 / np.sqrt(np.diag(GM) + 1e-300); e, V2 = np.linalg.eigh(GM * np.outer(dg, dg)); ok = e > 1e-10 * e[-1]; V2 = V2[:, ok]; Pi = (dg.reshape(-1, 1) * (V2 / e[ok])) @ (V2.T * dg)
        for k in range(3): R[ic, :, k] = Pi @ (P @ np.ascontiguousarray(Y[k]))
        WW[ic] = np.diag(GM)
    return R, WW

@nj(parallel=True)
def patch(Ap, Aj, Ax, U, dg, ids, cut):
    """scaled pseudo-inverses of the blocks ids (n = nothing) of A - U U'"""
    N, m = ids.shape; n = len(dg); inv = np.zeros((N, m, m)); keep = np.zeros(N, np.int64); out = np.full((N, m), n)
    for p in nb.prange(N):
        L = np.sort(ids[p]); k = 0
        while k < m and L[k] < n: k += 1
        if k == 0: continue
        L = L[:k]; B = np.zeros((k, k)); r = np.empty(k)
        for i in range(k):
            r[i] = 1 / np.sqrt(dg[L[i]]); j = 0
            for a in range(Ap[L[i]], Ap[L[i] + 1]):
                while j < k and L[j] < Aj[a]: j += 1
                if j == k: break
                if L[j] == Aj[a]: B[i, j] = Ax[a]
        if U.shape[1]:
            V = np.empty((k, U.shape[1]))
            for i in range(k): V[i] = U[L[i]]
            B -= V @ V.T
        for i in range(k):
            for j in range(k): B[i, j] *= r[i] * r[j]
        e, V = np.linalg.eigh((B + B.T) / 2); q = 0
        while q < k and e[q] <= cut * e[-1]: q += 1
        if q == k: continue
        Y = V[:, q:].copy() / np.sqrt(e[q:])
        for i in range(k): Y[i] *= r[i]
        inv[p, :k, :k] = Y @ Y.T; keep[p] = k; out[p, :k] = L
    return inv, keep, out

class Lev:
    """sum over blocks of w^3 nodes; pos: lattice place of every unknown of this level; G: from this level to all unknowns"""
    def __init__(s, A, G, U, pos, w=2, whole=False, cut=1e-12):
        A = A.tocsr(); A.sort_indices(); s.n = A.shape[0]; dg = A.diagonal(); ok = dg > 0
        if whole: ids = np.nonzero(ok)[0][None]
        else:
            p = pos[ok]; lo = p.min(0) - w; p = p - lo; sh = p.max(0) + w + 1; key = lambda q: (q[:, 0] * sh[1] + q[:, 1]) * sh[2] + q[:, 2]; kk = key(p); un, inv = np.unique(kk, return_inverse=True); o = np.argsort(inv, kind='stable'); cnt = np.bincount(inv); nc = cnt.max(); tab = np.full((len(un), nc), s.n); slot = np.arange(len(o)) - np.repeat(np.cumsum(cnt) - cnt, cnt); tab[inv[o], slot] = np.nonzero(ok)[0][o]; tab = np.vstack([tab, np.full(nc, s.n)])
            of = np.array(list(itertools.product(range(w), repeat=3))); st = np.unique(np.concatenate([key(p - q) for q in of])); q = np.stack([st // sh[2] // sh[1], (st // sh[2]) % sh[1], st % sh[2]], 1); L = []
            for d in of: z = key(q + d); j = np.minimum(np.searchsorted(un, z), len(un) - 1); L.append(tab[np.where(un[j] == z, j, len(un))])
            ids = np.concatenate(L, 1)
        Ug = U if G is None else G.T @ U
        s.inv, kp, s.idx = patch(A.indptr.astype(np.int64), A.indices.astype(np.int64), A.data, np.ascontiguousarray(Ug), dg, ids.astype(np.int64), cut); ok = kp > 0; s.idx = s.idx[ok]; s.inv = s.inv[ok]; s.work = int((kp**2).sum()); f = s.idx.ravel(); s.G = G; s.GT = None if G is None else G.T.tocsr(); s.sum = sp.csr_matrix((np.ones(len(f)), (f, np.arange(len(f)))), shape=(s.n + 1, len(f)))
    def __call__(s, r):
        g = r if s.G is None else s.GT @ r; g = np.vstack([g, np.zeros((1, g.shape[1]))]); z = (s.sum @ (s.inv @ g[s.idx]).reshape(-1, r.shape[1]))[:-1]
        return z if s.G is None else s.G @ z

def edgedist(x, pl):
    r = np.full(len(x), 1e9)
    for p in pl:
        for k in range(3):
            a, c = (k + 1) % 3, (k + 2) % 3; ex = np.maximum(np.maximum(p[0, k] - x[:, k], x[:, k] - p[1, k]), 0)
            for s in range(4): r = np.minimum(r, np.sqrt((x[:, a] - p[s // 2, a])**2 + (x[:, c] - p[s % 2, c])**2 + ex**2))
    return r

def run(n=8, side=4., gap=.1, box=(1, 1, .5), nb_=1, ang=0., axis=(0, 0, 1), o=.137, L=1, rad=4., own=0, wall='harm', D=2., ds=3, w=3, ws=2, tr=1, drop=1e-12, film_=0, mass=0., m=4, mt=3, arms='c,s,n', mx=400, tag='', look=None):
    t0 = time.time(); Q = geo.rot(axis, ang) if ang else np.eye(3); off = np.full(3, n / 2) + o - Q @ np.full(3, n / 2); h = side / n; c0 = (side - box[0]) / 2; c1 = (side - box[1]) / 2
    pl = np.array([[[c0, c1, gap + b * (gap + box[2])], [c0 + box[0], c1 + box[1], gap + box[2] + b * (gap + box[2])]] for b in range(nb_)]).reshape(-1, 2, 3) / h; nphi = 14 * film_; cutw = wall == 'cut'
    br = [np.unique(np.r_[0, n, pl[:, :, k].ravel()]) for k in range(3)]; A, B = [], []
    for I in itertools.product(*[range(len(b) - 1) for b in br]):
        lo = np.array([br[k][I[k]] for k in range(3)]); hi = np.array([br[k][I[k] + 1] for k in range(3)]); c = (lo + hi) / 2
        if any(np.all((c > p[0]) & (c < p[1])) for p in pl): continue
        a = np.concatenate([Q.T, -Q.T]); A.append(a); B.append(np.r_[hi, -lo] + a @ off)
    A = np.array(A); B = np.array(B); cor = np.array([Q @ np.array(c, float) + off for c in itertools.product((0, n), repeat=3)]); a, b = np.floor(cor.min(0) - 1e-9).astype(int), np.ceil(cor.max(0) + 1e-9).astype(int)
    cel = np.array(list(itertools.product(*[range(a[k], b[k]) for k in range(3)]))); leaf = []; reg = []
    for l in range(L + 1):                               # cells of level l; those that meet the window of level l + 1 are split
        if l == L or not len(pl): leaf.append(cel); break
        x = ((cel + .5) / 2.**l - off) @ Q; sp_ = edgedist(x, pl) < rad * 2.**-(l + 1) + 3**.5 / 2 / 2.**l; leaf.append(cel[~sp_]); par = cel[sp_]; cel = (2 * par[:, None] + np.array(list(itertools.product((0, 1), repeat=3)))[None]).reshape(-1, 3); reg.append(cel)
    nlv = len(leaf); lo = [a * 2**l - 2 for l in range(nlv)]; sh = [(b - a) * 2**l + 2 for l in range(nlv)]; N0 = np.r_[0, np.cumsum([int(np.prod(s)) for s in sh])]; N = N0[-1]
    rng = np.random.default_rng(7); frc = np.zeros((2, 3, 4))
    for l in range(2): frc[l, :, :3] = rng.normal(size=(3, 3)) * [2, 3][l] / n * 1.5; frc[l, :, 3] = rng.uniform(0, 6, 3)
    G, wg, T, wt = geo.rules(m, mt); ne = len(pl) * (nphi + 6); K = sp.csr_matrix((3 * N, 3 * N)); C = np.zeros((3 * N, ne)); F = np.zeros((3 * N, 2)); E = np.zeros((ne, ne)); Fe = np.zeros((ne, 2)); vol = 0.; a27 = np.array(list(itertools.product(range(3), repeat=3))) - 2
    for lv, cc in enumerate(leaf):
        bs = 1200 // (lv + 1)**2; cc = cc[np.lexsort((cc // 8).T)] if len(cc) else cc
        for u in range(0, len(cc), bs):
            z = cc[u:u + bs]; KB, CB, EB, FB, FE, vv = blocks(z, lv, nlv - 1, A, B, Q, off, float(n), pl, cutw, D, 1, rad, 0, nphi, 2, frc, G, wg, T, wt, float(mass)); vol += vv.sum(); E += EB.sum(0); Fe += FE.sum(0); id_ = []
            for l in range(lv + 1): q = (z >> (lv - l))[:, None] + a27[None] - lo[l]; id_.append(N0[l] + (q[..., 0] * sh[l][1] + q[..., 1]) * sh[l][2] + q[..., 2])
            id_ = np.concatenate(id_, 1); id_ = (3 * id_[..., None] + np.arange(3)).reshape(len(z), -1); nd = id_.shape[1]; ok = KB != 0; I = np.broadcast_to(id_[:, :, None], KB.shape)[ok]; J = np.broadcast_to(id_[:, None], KB.shape)[ok]; K = K + sp.csr_matrix((KB[ok], (I, J)), shape=K.shape); np.add.at(C, id_.ravel(), CB.reshape(-1, ne)); np.add.at(F, id_.ravel(), FB.reshape(-1, 2))
    KB = CB = FB = I = J = None; dg = K.diagonal(); act = dg > 0; pos = []; lev = []
    for l in range(nlv): q = np.stack(np.unravel_index(np.arange(int(np.prod(sh[l]))), sh[l]), 1) + lo[l]; pos.append(np.repeat(q, 3, 0)); lev.append(np.full(3 * len(q), l))
    pos = np.concatenate(pos); lev = np.concatenate(lev); act &= dg > 1e-18 * dg.max()
    G_ = [None] * nlv; c1 = np.array([1, 3, 3, 1]) / 4.   # plain (windowed) splines of level l = own part + their finer parts
    for l in range(nlv - 1, -1, -1):
        i = np.arange(3 * N0[l], 3 * N0[l + 1]); I_ = sp.csr_matrix((np.ones(len(i)), (i, i - i[0])), shape=(3 * N, len(i)))
        if l < nlv - 1:
            I, J, V = [], [], []
            for a_ in itertools.product(range(4), repeat=3):
                q = 2 * pos[i] + np.array(a_); ok = np.all((q >= lo[l + 1]) & (q < lo[l + 1] + sh[l + 1]), 1); q = q[ok] - lo[l + 1]; I.append(3 * ((q[:, 0] * sh[l + 1][1] + q[:, 1]) * sh[l + 1][2] + q[:, 2]) + i[ok] % 3); J.append(np.nonzero(ok)[0]); V.append(np.full(ok.sum(), c1[a_[0]] * c1[a_[1]] * c1[a_[2]]))
            I_ = I_ + G_[l + 1] @ sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(3 * int(np.prod(sh[l + 1])), len(i)))
        G_[l] = I_.tocsr()
    da = np.zeros(3 * N)
    for l in range(nlv): da[3 * N0[l]:3 * N0[l + 1]] = np.asarray(G_[l].multiply(K @ G_[l]).sum(0)).ravel()   # their own cost: a part under drop x this is left out (rounding)
    act = (dg > 0) & (dg > drop * da)
    ac = np.nonzero(act)[0]; G_ = [q[ac].tocsr() for q in G_]; pos0 = pos; K = K[ac][:, ac].tocsr(); K.sort_indices(); C = C[ac]; F = F[ac]; pos = pos[ac]; lev = lev[ac]; full = np.full(3 * N, -1); full[ac] = np.arange(len(ac)); n3 = len(ac); ta = time.time() - t0
    per = nphi + 6; ph = [q * per + j for q in range(len(pl)) for j in range(nphi)]; li = [q * per + nphi + j for q in range(len(pl)) for j in range(6)]; f = np.c_[-C[:, li], F]; fE = np.c_[-E[np.ix_(ph, li)], Fe[ph]]; e0 = 0.; U = np.zeros((n3, 0))
    if ph: R = spinv(E[np.ix_(ph, ph)]); U = C[:, ph] @ R; f = f - U @ (R.T @ fE); e0 = ((R.T @ fE)**2).sum(0)
    H = [1]
    while n / H[-1] > 2.01: H.append(2 * H[-1])
    fine = []; rest = []; nTn = 0; st = K.nnz // 2
    for l in range(nlv):
        i = np.nonzero(lev == l)[0]; fine.append(Lev(K[i][:, i], sp.csr_matrix((np.ones(len(i)), (i, np.arange(len(i)))), shape=(n3, len(i))), U, pos[i], w))
        if l < nlv - 1:
            Z = G_[l].tocsc(); j = np.nonzero(np.diff(Z.indptr))[0]; Z = Z[:, j].tocsr(); (fine if tr else rest).append(Lev(Z.T @ K @ Z, Z, U, pos0[3 * N0[l] + j], w))
    for q in H[1:]:
        Gv, sc = vref(2, lo[0], sh[0], q); Gv = (G_[0] @ Gv).tocsr(); p = np.repeat(np.stack(np.unravel_index(np.arange(int(np.prod(sc))), sc), 1), 3, 0); rest.append(Lev(Gv.T @ K @ Gv, Gv, U, p, 2, q == H[-1]))
    dd = ds; mt_ = m
    for l, ow in [(l, 0) for l in range(nlv)] + ([(l, 1) for l in range(nlv)] if own and nlv > 1 else []):
        cc = np.concatenate(leaf + reg[1:]) if False else (np.array(list(itertools.product(*[range(a[k], b[k]) for k in range(3)]))) if l == 0 else reg[l - 1]); los = lo[l] + 2 - dd; shs = sh[l] - 2 + dd; Ns = int(np.prod(shs)); T_ = sp.csr_matrix((3 * N, Ns)); ww = np.zeros(N); TB = np.zeros((3 * N, len(pl)))
        for u in range(0, len(cc), 1500):
            z = cc[u:u + 1500]; R, WW = copies(z, l, A, B, Q, off, float(n), pl, cutw, D, ds, G, wg, T, wt, ow, nlv - 1, rad); q = z[:, None] + a27[None] - lo[l]; id_ = N0[l] + (q[..., 0] * sh[l][1] + q[..., 1]) * sh[l][2] + q[..., 2]; np.add.at(ww, id_.ravel(), WW.ravel()); R *= WW[:, :, None, None]; of = np.array(list(itertools.product(range(ds + 1), repeat=3))); q = z[:, None] + of[None] - ds - los; js = (q[..., 0] * shs[1] + q[..., 1]) * shs[2] + q[..., 2]
            I = np.broadcast_to((3 * id_[:, :, None] + np.arange(3))[..., None], R[..., :-len(pl) or None].shape); J = np.broadcast_to(js[:, None, None], I.shape); V = R[..., :-len(pl) or None]; T_ = T_ + sp.csr_matrix((V.ravel(), (I.ravel(), J.ravel())), shape=T_.shape)
            if l == 0 and not ow and len(pl): np.add.at(TB, (3 * id_[:, :, None] + np.arange(3)).ravel(), R[..., -len(pl):].reshape(-1, len(pl)))
        iw = np.repeat(np.where(ww > 0, 1 / np.where(ww > 0, ww, 1), 0), 3); T_ = ((sp.diags(iw) @ T_).tocsr()[ac] if ow else G_[l] @ (sp.diags(iw) @ T_).tocsr()[3 * N0[l]:3 * N0[l + 1]]).tocsr(); ps = np.stack(np.unravel_index(np.arange(Ns), shs), 1)
        for q in (H if l == 0 and not ow else [1]):
            if q == 1: Tl = T_; p = ps
            else:
                P = None; sc = []
                for k in range(3): a_, M_ = ref1(ds, los[k], shs[k], q); sc.append(M_.shape[1]); P = M_ if P is None else sp.kron(P, M_, 'csr')
                Tl = (T_ @ P).tocsr(); p = np.stack(np.unravel_index(np.arange(Tl.shape[1]), sc), 1)
            Tl.eliminate_zeros(); rest.append(Lev(Tl.T @ (K @ Tl), Tl, U, p, ws, q == H[-1])); nTn += Tl.nnz
        if l == 0 and not ow and len(pl): TB = G_[0] @ (iw[:, None] * TB)[:3 * N0[1]]; X = TB.T @ (K @ TB) - (U.T @ TB).T @ (U.T @ TB); R1 = spinv(X, 1e-10); Z1 = TB @ R1; rest.append(lambda r: Z1 @ (Z1.T @ r))
    ts = time.time() - t0; nm = lambda L_: sum(q.work for q in L_ if isinstance(q, Lev)); Aop = lambda x: K @ x - (U @ (U.T @ x) if U.shape[1] else 0); add = lambda LL: (lambda r: sum(q(r) for q in LL)); out = []
    v = np.random.default_rng(3).normal(size=(n3, 1))
    for _ in range(25): v = add(fine)(Aop(v)); lam = np.linalg.norm(v); v /= lam
    om = 1.3 / lam; S = add(fine); Rr = add(rest)
    def cyc(r): z = om * S(r); z = z + Rr(r - Aop(z)); return z + om * S(r - Aop(z))
    if look: return look(dict(locals()))
    for arm in arms.split(','):
        M = {'n': lambda r: S(r) + sum(q(r) for q in rest[:len(H) - 1]), 's': lambda r: S(r) + Rr(r), 'c': cyc}[arm]; x, sts, l0, h0, its, en = cg(Aop, f, M, mx); en = en + e0; pts = n3 / 3
        wk = {'n': K.nnz + nm(fine) + nm(rest[:len(H) - 1]), 's': K.nnz + nm(fine) + nm(rest) + 2 * nTn, 'c': 3 * K.nnz + 2 * nm(fine) + nm(rest) + 2 * nTn}[arm]
        r = dict(tag=tag, n=n, side=side, gap=gap, nb=nb_, ang=ang, axis=list(axis), o=o, L=L, win=2, rad=rad, wall=wall, w=w, ws=ws, ds=ds, tr=tr, own=own, m=m, film=film_, mass=mass, arm=arm, steps=max(s[0] for s in sts), root=max(s[1] for s in sts), each=[s[0] for s in sts], lo=float('%.3g' % l0), hi=round(float(h0), 2), its=its, un=[int((lev == l).sum()) for l in range(nlv)], step_k=round(wk / pts / 1e3, 2), K_k=round(K.nnz / pts / 1e3, 2), work=float('%.3g' % (wk * max(s[0] for s in sts))), vol=round(vol, 5), En=[float('%.8g' % (E[i, i] - e)) for i, e in zip(li, en)], ta=round(ta), ts=round(ts), t=round(time.time() - t0), gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2))
        out.append(r); print(json.dumps(r), flush=True); open('out/l3.jsonl', 'a').write(json.dumps(r) + '\n')
    return out

if __name__ == '__main__':
    os.makedirs('out', exist_ok=True); kw = {}
    for s in sys.argv[1:]:
        k, v = s.split('=', 1)
        try: kw[k] = json.loads(v)
        except Exception: kw[k] = v
    for q in str(kw.pop('n', '8')).split(','): run(n=int(q), **kw)
