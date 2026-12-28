"""Own solver parts: overlapping blocks (every kind of function at a place), one coarse block (half lattice + all wall numbers), conjugate directions for six loads side by side.
No list of flowless combinations is used anywhere: only a relative ridge inside the factors."""
import numpy as np, numba as nb, scipy.sparse as sp, scipy.linalg as sl
from scipy.linalg import lapack as la


@nb.njit(parallel=True, cache=True)
def resid(ptr, idx, dat, d, B, X, R):
    """R = (B - K X) on the rows d."""
    for i in nb.prange(len(d)):
        r = d[i]; v = np.zeros(X.shape[1])
        for q in range(ptr[r], ptr[r + 1]):
            c = idx[q]; w = dat[q]
            for k in range(X.shape[1]): v[k] += w * X[c, k]
        for k in range(X.shape[1]): R[i, k] = B[r, k] - v[k]


@nb.njit(parallel=True, cache=True)
def block(ptr, idx, dat, d, pos, s, A):
    for i in nb.prange(len(d)):
        r = d[i]
        for j in range(len(d)): A[i, j] = 0.
        for q in range(ptr[r], ptr[r + 1]):
            j = pos[idx[q]]
            if j >= 0: A[i, j] = dat[q] * s[r] * s[idx[q]]


def dfac(A, ridge, Y=None):
    """Dense factor of a sparse matrix scaled to unit diagonal, plus ridge."""
    s = 1 / np.sqrt(A.diagonal()); B = (sp.diags(s) @ A @ sp.diags(s)).toarray(order="F"); B[np.diag_indices(len(B))] += ridge
    if Y is not None: B += (Y @ Y.T).toarray()
    L = sl.cholesky(B, lower=True, overwrite_a=True, check_finite=False); return lambda b: s[:, None] * sl.cho_solve((L, True), s[:, None] * b, check_finite=False)


def listed(K, Z, tol=1e-10):
    """D z of the listed flowless combinations z (z' D z = 1) that the matrix K really sends to nought, as columns."""
    Z = Z.tocsc(); Z.eliminate_zeros(); Z = Z[:, np.diff(Z.indptr) > 0]; d = K.diagonal(); n = np.sqrt(np.asarray(Z.multiply(Z.multiply(d[:, None])).sum(0)).ravel()); Z = (Z @ sp.diags(1 / n)).tocsc()
    e = np.abs(np.asarray(Z.multiply(K @ Z).sum(0)).ravel()); return (sp.diags(np.sqrt(d)) @ Z[:, e < tol]).tocsr(), (len(e), int((e < tol).sum()))


class Pre:
    def __init__(s, S, wide=3, stride=2, ridge=1e-9, by="place", nul=False):
        K = s.K = S.K; s.nl = None
        if nul: Z, s.nl = listed(K, S.null()[S.act]); full = np.diff(Z.tocsc().indptr)
        n = S.nd; M = S.M; nf, nl = S.nf, S.nl; s.sc = 1 / np.sqrt(K.diagonal()); act = S.act
        lat = act < nf * nl; F = np.where(lat, act // nl, 0); q = act % nl; comp = q // M ** 3; q = q % M ** 3; I = np.stack([q // M // M, q // M % M, q % M], 1)
        an = act - nf * nl; F[~lat] = an[~lat] // S.na; cel = np.floor(S.ya / S.h + 1e-13).astype(int)[np.where(lat, 0, an % S.na)]
        # an edge function I of direction c joins the scalars I - e_c and I; a wall number meets the scalars cel .. cel + 2
        lo = np.where(lat[:, None], I - (np.arange(3)[None] == comp[:, None]), cel); hi = np.where(lat[:, None], I, cel + 2)
        seen = set(); s.p = []
        for a in np.ndindex(*[len(range(1 - wide, M, stride))] * 3):
            w = 1 - wide + stride * np.array(a); m = np.all((hi >= w) & (lo <= w + wide - 1), 1)
            for f in ([None] if by == "place" else range(nf)):
                d = np.nonzero(m if f is None else m & (F == f))[0]
                if len(d) and d.tobytes() not in seen: seen.add(d.tobytes()); s.p.append(d)
        free = np.ones(n, bool)
        for d in s.p: free[d] = False
        assert not free.any(), free.sum()
        pos = np.full(n, -1); s.fac = []
        for d in s.p:
            A = np.empty((len(d), len(d))); pos[d] = np.arange(len(d)); block(K.indptr, K.indices, K.data, d, pos, s.sc, A); pos[d] = -1; A[np.diag_indices(len(d))] += ridge
            if nul: Y = Z[d].tocsc(); c = np.nonzero((np.diff(Y.indptr) == full))[0]; Y = Y[:, c].toarray(); A += Y @ Y.T        # those wholly inside the block made stiff, in the factor only
            f, i = la.dtrttf(np.asfortranarray(A), transr="N", uplo="L"); f, i = la.dpftrf(len(d), f, transr="N", uplo="L"); assert i == 0, i; s.fac.append(f)
        def stencil(v, o):
            W = sp.lil_matrix((M, M))
            for c in range(M):
                for k, x in enumerate(v):
                    if 0 <= 2 * c + o + k < M: W[2 * c + o + k, c] = x
            return W.tocsr()
        Wb, Wm = stencil((.25, .75, .75, .25), -2), stencil((.5, 1., .5), -2)
        one = sp.block_diag([sp.kron(sp.kron(Wm if c == 0 else Wb, Wm if c == 1 else Wb), Wm if c == 2 else Wb) for c in range(3)]); P = sp.block_diag([one] * nf + [sp.identity(nf * S.na)]).tocsr()[act].tocsc()
        kp = np.diff(P.indptr) > 0; P = P[:, kp].tocsr(); s.P = P; Kc = (P.T @ K @ P).tocsr(); s.nc = Kc.shape[0]; s.C = dfac(Kc, ridge, listed(Kc, S.null(2 * S.h)[kp])[0] if nul else None); s.big = max(map(len, s.p))

    def sweep(s, B, X, back):
        K = s.K
        for i in (range(len(s.p) - 1, -1, -1) if back else range(len(s.p))):
            d = s.p[i]; R = np.empty((len(d), B.shape[1])); resid(K.indptr, K.indices, K.data, d, B, X, R); t = s.sc[d][:, None]
            y, e = la.dpftrs(len(d), s.fac[i], np.asfortranarray(t * R), transr="N", uplo="L"); X[d] += t * y

    def __call__(s, B):
        X = np.zeros_like(B); s.sweep(B, X, False); X += s.P @ s.C(s.P.T @ (B - mul(s.K, X))); s.sweep(B, X, True); return X


def mul(K, X):
    R = np.empty_like(X); resid(K.indptr, K.indices, K.data, np.arange(len(X)), np.zeros_like(X), np.ascontiguousarray(X), R); return -R


def direct(S, more=5):
    f = dfac(S.K, 1e-11); X = f(S.b)
    for _ in range(more): X = X + f(S.b - mul(S.K, X))
    return X, (np.linalg.norm(S.b - mul(S.K, X), axis=0) / np.linalg.norm(S.b, axis=0)).tolist()


def solve(V, S, Xs, en, most=60):
    """Six loads side by side. Rows kept, a load and step: energy of the error / force energy; largest force error (six by six, over sqrt(d_m d_n)); residual (plain; scaled by the diagonal; in the preconditioner's own measure, squared)."""
    B = S.b; K = V.K; X = np.zeros_like(B); R = B.copy(); P = None; H = []; al, be = [], []; sc = V.sc[:, None]; n0 = np.linalg.norm(B, axis=0); n1 = np.linalg.norm(sc * B, axis=0)
    for it in range(most + 1):
        Z = V(R); rz = (R * Z).sum(0); e = Xs - X; ge = np.abs(B.T @ e) / np.sqrt(np.outer(en, en))
        H.append([np.abs((e * R).sum(0)) / en, ge.max(0), np.linalg.norm(R, axis=0) / n0, np.linalg.norm(sc * R, axis=0) / n1, np.abs(rz) / en])
        if it == most or H[-1][0].max() < 1e-12: break
        if P is None: P = Z.copy()
        else: be.append(rz / ro); P = Z + rz / ro * P
        P = np.ascontiguousarray(P); Q = mul(K, P); a = rz / (P * Q).sum(0); X += a * P; R -= a * Q; ro = rz; al.append(a)
    H = np.array(H); sp_ = []
    for m in range(B.shape[1]):
        good = int(np.argmax(H[:, 0, m] < 1e-12)) if (H[:, 0, m] < 1e-12).any() else len(al); k = max(1, min(good, len(al))); A = np.array([x[m] for x in al[:k]]); b = np.array([x[m] for x in be[:k - 1]])
        w = np.linalg.eigvalsh(np.diag(1 / A + np.r_[0, b / A[:-1]]) + np.diag(np.sqrt(np.abs(b)) / A[:-1], 1) + np.diag(np.sqrt(np.abs(b)) / A[:-1], -1)); sp_.append([float(w[0]), float(w[-1])])
    st = lambda c, t: [int(np.argmax(H[:, c, m] < t)) if (H[:, c, m] < t).any() else -1 for m in range(B.shape[1])]
    # a force counts as reached when it stays under the line
    stay = [next((i for i in range(len(H)) if (H[i:, 1, m] < 1e-3).all()), -1) for m in range(B.shape[1])]
    return X, dict(e6=st(0, 1e-6), e12=st(0, 1e-12), f3=stay, r6=st(2, 1e-6), s6=st(3, 1e-6), z6=st(4, 1e-6), spread=sp_, hist=[[[float("%.2e" % v) for v in c] for c in h] for h in H])
