import numpy as np, scipy.sparse as sp
from scipy.linalg import lapack, solve_triangular
from geo import jit

@jit
def _cellrows(gp, dp, bp, V, Gx, Gy, T, dT, cm, L, U, rp):
    out = np.empty(rp[-1])
    for g in range(len(gp) - 1):
        m = dp[g + 1] - dp[g]
        N = gp[g + 1] - gp[g]
        n = 2 * m + U
        q = 6 * N
        A = np.zeros((max(q, n), n))
        for i in range(N):
            k = gp[g] + i
            b = bp[g] + i * m
            c = np.sqrt(cm[k])
            l = L[k]
            for j in range(m):
                x, y = (Gx[b + j], Gy[b + j])
                for r in range(4):
                    A[6 * i + r, j] = l[r, 0] * x + l[r, 1] * y
                    A[6 * i + r, j + m] = l[r, 2] * x + l[r, 3] * y
                A[6 * i + 4, j] = c * V[b + j]
                A[6 * i + 5, j + m] = c * V[b + j]
            for j in range(U):
                for r in range(4):
                    A[6 * i + r, 2 * m + j] = l[r, 0] * dT[k, 0, 0, j] + l[r, 1] * dT[k, 0, 1, j] + l[r, 2] * dT[k, 1, 0, j] + l[r, 3] * dT[k, 1, 1, j]
                A[6 * i + 4, 2 * m + j] = c * T[k, 0, j]
                A[6 * i + 5, 2 * m + j] = c * T[k, 1, j]
        R = np.linalg.qr(A)[1]
        out[rp[g]:rp[g + 1]] = np.ascontiguousarray(R).ravel()
    return out

def root(C):
    e, V = np.linalg.eigh(C)
    return np.sqrt(np.maximum(e, 0))[:, :, None] * V.transpose(0, 2, 1)

def cell_elements(o, cm, C):
    m = np.diff(o.dp)
    n = 2 * m + o.nU
    rp = np.r_[0, np.cumsum(n * n)]
    R = _cellrows(o.gp, o.dp, o.bp, o.V, o.Gx, o.Gy, o.T, o.dT, cm * o.W, root(C) * np.sqrt(o.W)[:, None, None], o.nU, rp)
    U = 2 * o.n + np.arange(o.nU)
    return ([(np.r_[o.D[o.dp[g]:o.dp[g + 1]], o.D[o.dp[g]:o.dp[g + 1]] + o.n, U], R[rp[g]:rp[g + 1]].reshape(n[g], n[g])) for g in range(len(m))], cell_centres(o.t, o.gl))

def cell_centres(t, c):
    return (t.ij[c] + 0.5) * (t.h / 2.0 ** t.lev[c])[:, None]

class Front:

    def __init__(s, elements, x, i, sc, size=24):
        n = len(i)
        num = np.full(int(i.max()) + 1, -1)
        num[i] = np.arange(n)
        E = elements
        K = [np.where(d < len(num), num[np.minimum(d, len(num) - 1)], -1) for d, _ in E]
        s.n = n
        s.nrow = np.array([len(R) for _, R in E])
        s.st = np.r_[0, np.cumsum(s.nrow)]
        cnt = np.zeros(n, int)
        for k in K:
            cnt[k[k >= 0]] += 1

        def take(j):
            k = K[j]
            m = k >= 0
            R = E[j][1][:, m] * sc[k[m]]
            E[j] = K[j] = None
            return (k[m], R, np.ones(int(m.sum()), int), -1 - j)
        s.F = []
        s.mind = np.inf

        def go(e):
            if len(e) <= size:
                parts = [take(j) for j in e]
            else:
                w = x[e].max(0) - x[e].min(0)
                k = int(np.argmax(w))
                o = e[np.argsort(x[e, k], kind='stable')]
                h = len(o) // 2
                parts = [go(o[:h]), go(o[h:])]
            c = np.concatenate([p[0] for p in parts])
            u, inv = np.unique(c, return_inverse=True)
            seen = np.bincount(inv, np.concatenate([p[2] for p in parts])).astype(int)
            done = seen == cnt[u]
            pos = np.empty(len(u), int)
            od = np.r_[np.flatnonzero(done), np.flatnonzero(~done)]
            pos[od] = np.arange(len(u))
            nr = sum((len(p[1]) for p in parts))
            A = np.zeros((max(nr, len(u)), len(u)), order='F')
            r = q = 0
            src = []
            for p in parts:
                src.append((p[3], r, len(p[1])))
                A[r:r + len(p[1]), pos[inv[q:q + len(p[0])]]] = p[1]
                r += len(p[1])
                q += len(p[0])
            nd = int(done.sum())
            A, tau, _, _ = lapack.dgeqrf(A, lwork=64 * len(u) + 64, overwrite_a=1)
            u = u[od]
            R = np.triu(A[:len(u)])
            if nd:
                s.mind = min(s.mind, float(np.abs(np.diag(R[:nd, :nd])).min()))
            R = R[nd:, nd:].copy()
            s.F.append((u[:nd], u[nd:], A, tau, src))
            return (u[nd:], R, seen[od][nd:], len(s.F) - 1)
        go(np.arange(len(E)))

    def down(s, b):
        up, keep = ([None] * len(s.F), [])
        z = np.zeros((s.n, b.shape[1]), order='F')
        for f, (a, _, A, tau, src) in enumerate(s.F):
            C = np.zeros((len(A), b.shape[1]), order='F')
            for q, r, l in src:
                C[r:r + l] = b[s.st[-1 - q]:s.st[-q]] if q < 0 else up[q]
            C = lapack.dormqr('L', 'T', A, tau, C, 64 * C.shape[1] + 64, overwrite_c=1)[0]
            nd = len(a)
            z[a] = C[:nd]
            up[f] = C[nd:A.shape[1]]
            keep.append(C[A.shape[1]:])
        return (z, up[-1], keep)

    def residual(s, b, z0=None):
        z, top, keep = s.down(b)
        r = np.empty_like(b)
        up = [None] * len(s.F)
        up[-1] = top
        for f in range(len(s.F) - 1, -1, -1):
            a, _, A, tau, src = s.F[f]
            C = np.zeros((len(A), b.shape[1]), order='F')
            nd = len(a)
            C[nd:A.shape[1]] = up[f]
            C[A.shape[1]:] = keep[f]
            if z0 is not None:
                C[:nd] = -z0[a]
            C = lapack.dormqr('L', 'N', A, tau, C, 64 * C.shape[1] + 64, overwrite_c=1)[0]
            for q, i, l in src:
                if q < 0:
                    r[s.st[-1 - q]:s.st[-q]] = C[i:i + l]
                else:
                    up[q] = C[i:i + l]
        return (z if z0 is None else z + z0, r)

    def lower(s, q):
        y = np.array(q, order='F')
        for a, b, A, _, _ in s.F:
            n = len(a)
            if n:
                y[a] = lapack.dtrtrs(A[:n, :n], y[a], trans=1)[0]
                y[b] -= A[:n, n:].T @ y[a]
        return y

    def upper(s, z):
        y = np.array(z, order='F')
        for a, b, A, _, _ in s.F[::-1]:
            n = len(a)
            if n:
                y[a] = lapack.dtrtrs(A[:n, :n], y[a] - A[:n, n:] @ y[b])[0]
        return y
