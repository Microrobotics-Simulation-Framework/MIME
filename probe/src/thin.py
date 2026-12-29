"""The solve once more with every other line of a lattice struck out (quadratic splines on an even lattice: one coarse = 1/4, 3/4, 3/4, 1/4 of four fine): force on the fluid at the told speeds, same old flow"""
import numpy as np, scipy.linalg as sl, scipy.sparse as sp
def one(n, lo):                                    # fine number i stands on cells i+lo-2 .. i+lo; coarse ones start on even lines
    j = np.arange(-3, n); j = j[(j + lo) % 2 == 0]; P = sp.lil_matrix((n, len(j)))
    for c, k in enumerate(j):
        for d, w in enumerate((.25, .75, .75, .25)):
            if 0 <= k + d < n: P[k + d, c] = w
    return P.tocsr()
def space(S, own, room, layers=0):
    B = [sp.identity(4 * S.nb, format='csr')]; Q = {}; nw = S.nk * (S.nb + 1); nl = len(S.Ls)
    for m, d in enumerate(S.cen):
        k = own if d else room; n = S.lat[d][4]; lo = S.lat[d][3]
        if (d, k) not in Q:
            a = []
            for x in (0, 1):
                P, z = sp.identity(int(n[x]), format='csr'), int(lo[x])
                if k: P = one(int(n[x]), z)
                a.append(P)
            Q[d, k] = sp.kron(a[0], a[1], format='csr')
        B.append(Q[d, k] if not (layers and m >= nw and (m - nw) % nl < layers) else sp.csr_matrix((Q[d, k].shape[0], 0)))
    return sp.block_diag(B, format='csr')[S.i]
def forces(S, U):
    o = {}; n = 3 * S.nb; U = U.ravel(); D = 1 / S.q; r = S.r[S.i]; A = (S.A * D) * D[:, None]
    for k, (a, b) in dict(own=(1, 0), room=(0, 1), all=(1, 1), none=(0, 0)).items():
        P = space(S, a, b); K = P.T @ (P.T @ A).T; f = P.T @ r; d = K.diagonal(); i = np.flatnonzero(d > 1e-22 * d.max()); assert (i[:n] == np.arange(n)).all(); q = 1 / np.sqrt(d[i]); M = K[np.ix_(i, i)] * q * q[:, None]; b_ = f[i] * q; z = U / q[:n]
        y = sl.cho_solve(sl.cho_factor(M[n:, n:] + 1e-12 * np.eye(len(i) - n), check_finite=False), b_[n:] - M[n:, :n] @ z); o[k] = ((M[:n, :n] @ z + M[:n, n:] @ y - b_[:n]) / q[:n]).tolist()
    return o
def mean(s1, s2, g1, g2, dt):
    """as the form's own mean force of a step, sign as the file's (on the body)"""
    if 'st' not in s2: return None
    return {k: (-(np.array(s2['st'][k]) if s1 is None else (2 * g1 * np.array(s1['st'][k]) + g2 * np.array(s2['st'][k])) / dt)).tolist() for k in s2['st']}
