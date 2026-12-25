"""sparsechol.py: a Cholesky factor of a dense-stored matrix whose blocks are mostly zero: blocks eliminated in an order of least fill, only blocks that exist are touched; least pivot kept, arithmetic counted."""
import numpy as np, scipy.linalg as sl


class Blocks:
    def __init__(s, E, lab):
        """E symmetric (unit diagonal); lab: block of every row. Raises LinAlgError where a pivot is not positive"""
        m = len(E); u, lab = np.unique(lab, return_inverse=True); nb = len(u); idx = [np.flatnonzero(lab == b) for b in range(nb)]; sz = np.array([len(i) for i in idx]); s.m = m
        r, c = np.nonzero(E); P = np.zeros((nb, nb), bool); P[lab[r], lab[c]] = True; P |= P.T; np.fill_diagonal(P, False); left = np.ones(nb, bool); s.ops = 0.; s.piv = np.inf; s.f = []; s.nnz = 0
        E = E.copy()
        for _ in range(nb):
            d = np.where(left, P @ sz, np.iinfo(np.int64).max); k = int(np.argmin(d)); ng = np.flatnonzero(P[k]); i = idx[k]; j = np.concatenate([idx[b] for b in ng]) if len(ng) else np.zeros(0, int); n, q = len(i), len(j)
            L = np.linalg.cholesky(E[np.ix_(i, i)]); s.piv = min(s.piv, float(np.diag(L).min()**2)); W = sl.solve_triangular(L, E[np.ix_(i, j)], lower=True) if q else np.zeros((n, 0))
            if q: E[np.ix_(j, j)] -= W.T @ W
            s.ops += n**3 / 3 + n * n * q + n * q * q; s.nnz += n * (n + 1) // 2 + n * q; s.f.append((i, j, L, W)); left[k] = False; P[np.ix_(ng, ng)] = True; P[k] = P[:, k] = False; P[ng, ng] = False

    def __call__(s, b):
        x = b.copy()
        for i, j, L, W in s.f:
            x[i] = sl.solve_triangular(L, x[i], lower=True)
            if len(j): x[j] -= W.T @ x[i]
        for i, j, L, W in s.f[::-1]:
            y = x[i] - W @ x[j] if len(j) else x[i]; x[i] = sl.solve_triangular(L, y, lower=True, trans='T')
        return x


def top(B, C, mk, seed, count, b=8, tol=.1, more=0):
    """the vectors of B x = w C x with w over mk, by blocks of Lanczos steps kept orthogonal in full; what is found is judged afterwards by the caller's one factor, so tol only decides the work. A vector counts as found when what is left of it
    is under tol times sqrt(1 - w), its size in the other matrix. Where the steps would fill the space, by reduction to three diagonals instead. -> w (rising), X with X'CX = 1, steps"""
    n = len(B)
    def whole():
        w, X = sl.eigh(B, C, subset_by_value=(mk, np.inf), driver='gvx'); m = len(w); count('choose', 8 / 3 * n**3 + 3 * n * n * m + 2 * n * m * m); return w, X, n
    if n < 12 * b: return whole()
    L = np.linalg.cholesky(C); count('choose', n**3 / 3); r = np.random.default_rng(seed); Q = np.linalg.qr(r.standard_normal((n, b)))[0]; T = np.zeros((0, 0)); seen = -1; k0 = 0; extra = more; look = 4 * b
    while True:
        U = Q[:, k0:]; W = sl.solve_triangular(L, B @ sl.solve_triangular(L, U, lower=True, trans='T'), lower=True); count('choose', 4 * n * n * U.shape[1]); k = Q.shape[1]; H = Q.T @ W; T = np.block([[T, H[:k0]], [H[:k0].T, (H[k0:] + H[k0:].T) / 2]]) if k0 else (H + H.T) / 2
        W = W - Q @ H; W = W - Q @ (Q.T @ W); count('choose', 8 * n * k * U.shape[1]); V, R = np.linalg.qr(W); d = abs(np.diag(R))
        if d.min() < 1e-13 or k > .6 * n: return whole()
        if k >= look:
            look = max(k + b, int(1.2 * k)); w, S = sl.eigh(T, subset_by_value=(mk, np.inf)); m = len(w); count('choose', 4 / 3 * k**3 + 6 * k * k * m); e = np.linalg.norm(R @ S[k - b:], axis=0) / np.sqrt(np.maximum(1 - w, n * 2e-16)) if m else np.zeros(0); good = bool((e < tol).all())
            if good and m == seen:
                if extra <= 0: X = sl.solve_triangular(L, Q @ S, lower=True, trans='T'); count('choose', (2 * n * k + n * n) * m); return w, X, k
                extra -= 1
            seen = m if good else -1
        k0 = k; Q = np.hstack([Q, V])
