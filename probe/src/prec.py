"""Steps of conjugate gradients kept in the rows (dense global map in the preconditioner's metric), two levels:
smoother, exact coarse part (same weight x Q2 on cells of twice the size), smoother.
smoothers: star (exact solves on the open stars of the vertices), diag, polyK (Chebyshev polynomial of degree K of the level's own matrix)."""
import numpy as np
import scipy.linalg as sl
from form import q2


def coarse(m, c):
    """nodal values of the coarse Q2 functions at the fine nodes; zero rows for face functions"""
    nx, ny = m.shape
    def one(n):
        N = (n + 1) // 2
        P = np.zeros((2 * n + 1, 2 * N + 1))
        for k in range(2 * n + 1):
            i = min(k // 4, N - 1)
            P[k, 2 * i:2 * i + 3] = q2(np.array([(k - 4 * i) / 4.0]))[0][0]
        return P
    P = np.einsum('ab,cd->acbd', one(nx), one(ny)).reshape(m.nn, -1)
    P = np.vstack([P, np.zeros((m.nf[c], P.shape[1]))])
    return P[m.act[c]]


def stars(m, c):
    nx, ny = m.shape
    pos = -np.ones(m.nn + m.nf[c], int)
    pos[m.act[c]] = np.arange(len(m.act[c]))
    F = {}
    for q in m.C:                                      # faces of this component by their end vertices
        i, j = q['ij']
        for f in q['loc'][c][0][9:]:
            F.setdefault(int(f), set()).add((i, j))
    ends, bub = {}, {}
    for f, cl in F.items():
        if f in m.bubcell[c]:
            bub.setdefault(m.bubcell[c][f], []).append(f)
            continue
        i, j = max(cl)                                 # the cell on the upper side of the face
        for e in (((i, j), (i, j + 1)) if c == 0 else ((i, j), (i + 1, j))):
            ends.setdefault(e, []).append(f)
    out = []
    for i in range(nx + 1):
        for j in range(ny + 1):
            ix = [a * (2 * ny + 1) + b for a in range(max(0, 2 * i - 1), min(2 * nx, 2 * i + 1) + 1)
                  for b in range(max(0, 2 * j - 1), min(2 * ny, 2 * j + 1) + 1)] + ends.get((i, j), []) + [z for q in ((i - 1, j - 1), (i - 1, j), (i, j - 1), (i, j)) for z in bub.get(q, [])]
            ix = pos[np.array(ix)]
            ix = ix[ix >= 0]
            if len(ix):
                out.append(ix)
    return out


def smoother(m, c, R, kind):
    n = R.shape[1]
    A = R.T @ R
    st = 1.0
    if kind == 'star':
        S = np.zeros((n, n))
        cnt = 0
        for ix in stars(m, c):
            Q = R[:, ix]
            t = np.linalg.qr(Q[np.abs(Q).sum(1) > 0], mode='r')
            if t.shape[0] < len(ix):
                t = np.vstack([t, np.zeros((len(ix) - t.shape[0], len(ix)))])
            u, s, v = np.linalg.svd(t)
            k = s > 1e-15 * s[0]
            S[np.ix_(ix, ix)] += (v[k].T / s[k] ** 2) @ v[k]
            cnt += len(ix) * (len(ix) + 1) // 2
        st = cnt / n
    else:
        S = np.eye(n)
    x = np.random.default_rng(0).standard_normal((n, 4))
    for _ in range(60):
        x = np.linalg.qr(S @ (A @ x))[0]
    lam = 1.02 * float(np.abs(np.linalg.eigvals(x.T @ (S @ (A @ x)))).max())
    if not kind.startswith('poly'):
        return A, S / lam, st
    k = int(kind[4:])                                  # residual polynomial T_k((b + a - 2 t) / (b - a)) / T_k(...), a = b / 8
    b, a = lam, lam / 8
    th, de = (b + a) / 2, (b - a) / 2
    s1 = th / de
    rho = 1 / s1
    X = np.eye(n) / th
    D = X.copy()
    for _ in range(k - 1):
        r1 = 1 / (2 * s1 - rho)
        D = r1 * rho * D + 2 * r1 / de * (np.eye(n) - A @ X)
        X = X + D
        rho = r1
    return A, 0.5 * (X + X.T), st


def steps(m, sol, kind, load=0, tols=(1e-6, 1e-9), kmax=400):
    M, st, As, Rs = [], [], [], []
    for c in (0, 1):
        R = sol['Rs'][c].toarray()
        A, S, q = smoother(m, c, R, kind)
        P = coarse(m, c) * sol['d'][c][:, None]        # unknowns are scaled: value = scaled / d
        RP = R @ P
        k = (RP * RP).sum(0) > 0
        RP, P = RP[:, k], P[:, k]
        e = np.sqrt((RP * RP).sum(0))
        u, s, v = np.linalg.svd(np.linalg.qr(RP / e, mode='r'))
        k = s > 1e-13 * s[0]
        W = (P / e) @ (v[k].T / s[k])
        E = np.eye(len(A)) - S @ A
        EW = E @ W
        M.append(2 * S - S @ A @ S + EW @ EW.T)
        st.append(q)
        As.append(A)
        Rs.append(R)
    n0 = len(As[0])
    B = [sol['Bs'][c].toarray() for c in (0, 1)]
    BM = [B[c] @ M[c] for c in (0, 1)]
    Q = BM[0] @ B[0].T + BM[1] @ B[1].T
    sc = np.sqrt(np.diag(Q))
    Q = Q / sc / sc[:, None]
    nul = np.zeros(m.nrow)
    nul[::m.rows] = 1
    nul = nul * sc / np.linalg.norm(nul * sc)
    z = Q @ nul
    Q = Q - np.outer(nul, z) - np.outer(z, nul) + (nul @ z + 1) * np.outer(nul, nul)
    w, V = np.linalg.eigh(0.5 * (Q + Q.T))
    k = w > 1e-13 * w[-1]
    V = V[:, k] / np.sqrt(w[k]) / sc[:, None] if False else (V[:, k] / np.sqrt(w[k])) / sc[:, None]

    def proj(r):                                       # M r minus its part against the rows
        z = [M[c] @ r[c] for c in (0, 1)]
        l = V @ (V.T @ (B[0] @ z[0] + B[1] @ z[1]))
        return [z[c] - BM[c].T @ l for c in (0, 1)]
    U = [sol['U'][c][:, load] for c in (0, 1)]
    l = V @ (V.T @ (B[0] @ U[0] + B[1] @ U[1]))
    x = [BM[c].T @ l for c in (0, 1)]                  # meets the rows
    en = lambda v: np.sqrt(sum(float(np.sum((Rs[c] @ v[c]) ** 2)) for c in (0, 1)))
    e0 = np.sqrt(sol['A'][load, load])
    # residual = -(energy gradient) = A (U - x) up to rows
    r = [Rs[c].T @ (Rs[c] @ (U[c] - x[c])) for c in (0, 1)]
    z = proj(r)
    p = z
    rz = sum(r[c] @ z[c] for c in (0, 1))
    out = {}
    for it in range(kmax + 1):
        e = en([U[c] - x[c] for c in (0, 1)]) / e0
        for t in tols:
            if e < t and t not in out:
                out[t] = it
        if len(out) == len(tols) or it == kmax:
            break
        Ap = [Rs[c].T @ (Rs[c] @ p[c]) for c in (0, 1)]
        al = rz / sum(p[c] @ Ap[c] for c in (0, 1))
        x = [x[c] + al * p[c] for c in (0, 1)]
        r = [r[c] - al * Ap[c] for c in (0, 1)]
        z = proj(r)
        r2 = sum(r[c] @ z[c] for c in (0, 1))
        p = [z[c] + r2 / rz * p[c] for c in (0, 1)]
        rz = r2
    return dict(steps=[out.get(t, -1) for t in tols], left=float(e), stored=float(np.mean(st)), cut=int((~k).sum()))
