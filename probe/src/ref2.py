"""reference for axis-aligned scenes: Q2 velocity, linear discontinuous pressure on a tensor grid graded to every corner line"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl


def axis(c, eps, r, hm):
    """grid lines between the corner lines c; the first step at a corner line is eps x the narrower interval beside it"""
    L = np.diff(c); L_ = np.minimum(L, .3); st = eps * np.minimum(np.r_[9, L_], np.r_[L_, 9]); o = [c[0]]
    for a, b, s0, s1 in zip(c[:-1], c[1:], st[:-1], st[1:]):
        u, v = [a], [b]; m0, m1 = min(hm, (b - a) / 3), min(hm, (b - a) / 3)
        while v[-1] - u[-1] > 1e-9 * (b - a):
            g = v[-1] - u[-1]; p, q = min(s0, m0), min(s1, m1)
            if g <= 1.3 * (p if p < q else q) : break
            if p <= q:
                if g < 2.0 * p: break
                u.append(u[-1] + p); s0 = p * r
            else:
                if g < 2.0 * q: break
                v.append(v[-1] - q); s1 = q * r
        o += u[1:] + v[::-1]
    o = np.array(o); return np.sort(np.concatenate([o, (o[1:] + o[:-1]) / 2]))


def inside(P, cx, cy):
    q = np.zeros(cx.shape, bool)
    for (xa, ya), (xb, yb) in zip(P, np.roll(P, -1, 0)):
        with np.errstate(all='ignore'): q ^= ((ya > cy) != (yb > cy)) & (cx < xa + (cy - ya) * (xb - xa) / (yb - ya))
    return q


class Ref:
    def __init__(s, C, S, mv, eps=.12, r=1.7, hm=.25):
        vs = np.concatenate([C] + S); s.x = x = axis(np.unique(np.round(vs[:, 0], 12)), eps, r, hm); s.y = y = axis(np.unique(np.round(vs[:, 1], 12)), eps, r, hm); nx, ny = len(x), len(y); N = nx * ny
        ex, ey = nx // 2, ny // 2; mx, my = np.meshgrid(x[1::2], y[1::2], indexing='ij'); own = np.where(inside(C, mx, my), -1, 99)
        for k, P in enumerate(S): own[inside(P, mx, my)] = k
        el = np.argwhere(own < 0); I, J = 2 * el[:, 0], 2 * el[:, 1]; n = len(el); hx, hy = (x[I + 2] - x[I]), (y[J + 2] - y[J])
        nod = np.stack([(I + a) * ny + J + b for a in range(3) for b in range(3)], 1); q, w = np.polynomial.legendre.leggauss(3); q = (q + 1) / 2; w = w / 2
        L = np.array([(1 - q) * (1 - 2 * q), 4 * q * (1 - q), q * (2 * q - 1)]); D = np.array([4 * q - 3, 4 - 8 * q, 4 * q - 1]); M1 = (L * w) @ L.T; K1 = (D * w) @ D.T; G1 = (D * w) @ L.T
        kr = lambda a, b: np.kron(a, b); xx, yy, xy = kr(K1, M1), kr(M1, K1), kr(G1, G1.T); ry, rx = (hy / hx)[:, None, None], (hx / hy)[:, None, None]
        Ke = np.zeros((n, 18, 18)); Ke[:, :9, :9] = 2 * ry * xx + rx * yy; Ke[:, 9:, 9:] = 2 * rx * yy + ry * xx; t = kr(G1.T, G1); Ke[:, :9, 9:] = t; Ke[:, 9:, :9] = t.T       # int (d_y N_a)(d_x N_b)
        p0 = np.ones(3); p1 = q - .5; b0, b1 = (D * w) @ p0, (D * w) @ p1; m0, m1 = (L * w) @ p0, (L * w) @ p1; Be = np.zeros((n, 3, 18))
        for k, (bx, mxx, by, myy) in enumerate(((b0, m0, b0, m0), (b1, m1, b0, m0), (b0, m0, b1, m1))): Be[:, k, :9] = hy[:, None] * np.outer(bx, myy).ravel(); Be[:, k, 9:] = hx[:, None] * np.outer(mxx, by).ravel()
        dof = np.concatenate([nod, nod + N], 1); A = sp.csr_matrix((Ke.ravel(), (np.repeat(dof, 18, 1).ravel(), np.tile(dof, (1, 18)).ravel())), (2 * N,) * 2); B = sp.csr_matrix((Be.ravel(), (np.repeat(np.arange(3 * n).reshape(n, 3), 18, 1).ravel(), np.tile(dof, (1, 3)).ravel())), (3 * n, 2 * N))
        pad = np.full((ex + 2, ey + 2), 99); pad[1:-1, 1:-1] = own; f = lambda m: [(np.arange(m) + 1) // 2, np.arange(m) // 2 + 1]; ia, ib = f(nx), f(ny); sol = np.max([pad[np.ix_(a, b)] for a in ia for b in ib], 0).ravel(); wet = np.zeros(N, bool); wet[nod.ravel()] = True; free = wet & (sol < 0)
        X, Y = [a.ravel() for a in np.meshgrid(x, y, indexing='ij')]; U = np.zeros((2 * N, 3 * len(mv)))
        for k, b in enumerate(mv):
            c = S[b].mean(0); m = np.flatnonzero(sol == b); U[m, 3 * k] = 1; U[m + N, 3 * k + 1] = 1; U[m, 3 * k + 2] = -(Y[m] - c[1]); U[m + N, 3 * k + 2] = X[m] - c[0]
        F = np.flatnonzero(np.r_[free, free]); d = 1 / np.sqrt(A.diagonal()[F]); Sc = sp.diags(d); Aff = Sc @ A[F][:, F] @ Sc; Bf = B[:, F] @ Sc; t = sp.diags(1 / np.sqrt(np.maximum(np.asarray(Bf.multiply(Bf).sum(1)).ravel(), 1e-300))); Bf = t @ Bf
        rhs = np.vstack([-(Sc @ (A[F] @ U)), -(t @ (B @ U))]); K = sp.bmat([[Aff, Bf.T], [Bf, -1e-11 * sp.eye(3 * n)]]).tocsc(); K0 = sp.bmat([[Aff, Bf.T], [Bf, None]]).tocsr(); lu = spl.splu(K); z = lu.solve(rhs)
        for _ in range(8): z += lu.solve(rhs - K0 @ z)
        V = U.copy(); V[F] = Sc @ z[:len(F)]; s.V = V.reshape(2, nx, ny, -1); s.R = V.T @ (A @ V); s.n = len(F); s.res = float(abs(K0 @ z - rhs).max())

    def at(s, px, py):
        def b(g, p):
            e = np.clip(np.searchsorted(g[::2], p) - 1, 0, len(g) // 2 - 1); t = (p - g[2 * e]) / (g[2 * e + 2] - g[2 * e]); return 2 * e, np.array([(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)])
        i, f = b(s.x, px); j, g = b(s.y, py); return sum((f[a] * g[c])[None, :, None] * s.V[:, i + a, j + c] for a in range(3) for c in range(3))
