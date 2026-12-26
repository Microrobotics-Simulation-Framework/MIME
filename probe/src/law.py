"""The solid's shape energy in its own frame: places X + s y, s = root(softness). Convex in the stretch A and in the volume number J, each with a change over the step that is linear in the step's displacement with the mean gradient as coefficient.
two = 1: slopes are means over the step, closed form (energy kept); two = 0: slopes at the end (energy falls).
Exactly rigid parts carry no energy; their motion is reduced to shift and turn with mean arms (basis)."""
import numpy as np, scipy.sparse as sp
def g1(z):                                                # ln(1 + z) / z
    with np.errstate(all='ignore'): return np.where(z == 0, 1., np.log1p(z) / np.where(z == 0, 1., z))
def g2(z):                                                # (z - ln(1 + z)) / z^2 = integral of t / (1 + t z)
    ser = .5 - z / 3 + z * z / 4 - z ** 3 / 5 + z ** 4 / 6 - z ** 5 / 7 + z ** 6 / 8
    with np.errstate(all='ignore'): return np.where(abs(z) < 3e-3, ser, (z - np.log1p(z)) / np.where(z == 0, 1., z) ** 2)
GT, GW = np.polynomial.legendre.leggauss(8); GT, GW = (GT + 1) / 2, GW / 2
J90 = np.array([[0., -1.], [1., 0.]])
def rot(r): return np.stack([-r[:, 1], r[:, 0]], 1)
class Solid:
    def __init__(s, X, T, bnd, rho, G, lam, soft, fac=None, mat=None, rigid=(), vol='bar', el=.1):
        """fac: stiffness factor a triangle; mat: material number a triangle (volume numbers are averaged inside one material only); rigid: material numbers that are exactly rigid; rho: number or a triangle;
        vol: 'bar' lam (J - 1 - ln J), 'log' lam (ln J)^2 / 2; el: share of G put on the same barrier of each triangle's own J, taken off lam (small-strain moduli unchanged)"""
        N = s.N = len(X); nt = len(T); s.rho = np.broadcast_to(np.asarray(rho, float), (nt,)); s.T, s.bnd, s.s, s.vol = T, np.asarray(bnd), np.sqrt(soft), vol; mat = np.zeros(nt, int) if mat is None else np.asarray(mat); fac = np.ones(nt) if fac is None else np.asarray(fac, float); p = X[T]; d1, d2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]; A = s.A = .5 * (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]); assert A.min() > 0
        g = s.g = np.stack([np.stack([p[:, b, 1] - p[:, c, 1], p[:, c, 0] - p[:, b, 0]], 1) for b, c in ((1, 2), (2, 0), (0, 1))], 1) / (2 * A)[:, None, None]; m = (A * rho)[:, None, None] / 12 * (np.ones((3, 3)) + np.eye(3)); s.M1 = sp.csr_matrix((m.ravel(), (np.repeat(T, 3, 1).ravel(), np.tile(T, 3).ravel())), (N, N)); w = s.w = np.asarray(s.M1.sum(1)).ravel(); s.mass = w.sum(); s.c0 = w @ X / s.mass; s.X = X - s.c0; s.M = sp.kron(s.M1, np.eye(2)).tocsr()
        s.parts = [np.unique(T[mat == k]) for k in rigid]; s.pw = []
        for k in rigid: e = mat == k; s.pw.append(np.bincount(T[e].ravel(), np.repeat((A * rho)[e] / 3, 3), N))
        s.mat = mat; e = ~np.isin(mat, rigid); s.ta = np.flatnonzero(e); s.Ta, s.Aa, s.ga = T[e], A[e], g[e]; ne = len(s.Ta); key = s.Ta.ravel() * (mat.max() + 1) + np.repeat(mat[e], 3); u, i = np.unique(key, return_inverse=True); i = i.ravel(); ar = np.repeat(s.Aa / 3, 3); s.An = np.bincount(i, ar, len(u)); s.Pn = sp.csr_matrix((ar / s.An[i], (i, np.repeat(np.arange(ne), 3))), (len(u), ne))
        s.G = G * fac[e]; s.K1 = el * s.G; s.lam = s.Pn @ (lam * fac[e] - s.K1); s.dof = np.stack([2 * s.Ta, 2 * s.Ta + 1], 2).reshape(ne, 6); s.I, s.J = np.repeat(s.dof, 6, 1).ravel(), np.tile(s.dof, 6).ravel(); s.fd = np.stack([2 * s.bnd, 2 * s.bnd + 1], 1).ravel()
    def r(s, y): return s.X + s.s * y.reshape(-1, 2)
    def H(s, y): return np.einsum('tai,taj->tij', y.reshape(-1, 2)[s.Ta], s.ga)
    def jj(s, H): return H[:, 0, 0] + H[:, 1, 1] + s.s * (H[:, 0, 0] * H[:, 1, 1] - H[:, 0, 1] * H[:, 1, 0])      # (J - 1) / s
    def st(s, H): return H + H.transpose(0, 2, 1) + s.s * np.einsum('tki,tkj->tij', H, H)
    def cof(s, H): c = -s.s * H.transpose(0, 2, 1); t = 1 + s.s * (H[:, 0, 0] + H[:, 1, 1]); c[:, 0, 0] += t; c[:, 1, 1] += t; return c
    def jmin(s, y):
        if not len(s.Ta): return 1.
        j = s.jj(s.H(y)); return float(1 + s.s * min(j.min(), (s.Pn @ j).min()))
    def area(s, y): p = s.r(y)[s.bnd]; q = np.roll(p, -1, 0); return .5 * float((p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]).sum())
    def energy(s, y):
        if not len(s.Ta): return 0.
        H = s.H(y); A = s.st(H); j = s.jj(H); e = s.s; jb = s.Pn @ j
        if min((1 + e * j).min(), (1 + e * jb).min()) <= 0: return np.inf
        t = A[:, 0, 0] + A[:, 1, 1]; d = np.hypot(A[:, 0, 0] - A[:, 1, 1], 2 * A[:, 0, 1]); l = np.stack([t + d, t - d], 1) / 2; W = s.G * (l * l * g2(e * l)).sum(1) / 2 + s.K1 * j * j * g2(e * j)
        return float(s.Aa @ W + s.An @ (s.lam * (jb * jb * g2(e * jb) if s.vol == 'bar' else (g1(e * jb) * jb) ** 2 / 2)))
    def bar(s, j0, j1, two):
        "slope and curvature of J - 1 - ln J"
        e = s.s
        if not two: return j1 / (1 + e * j1), 1 / (1 + e * j1) ** 2
        x = e * (j1 - j0) / (1 + e * j0); return (j0 * g1(x) + (j1 - j0) * g2(x)) / (1 + e * j0), .5 / ((1 + e * j0) * (1 + e * j1))
    def log(s, j0, j1, two):
        "slope and curvature of (ln J)^2 / 2"
        e = s.s; l0, l1 = g1(e * j0) * j0, g1(e * j1) * j1
        if not two: return l1 / (1 + e * j1), np.maximum(1 - e * l1, .1) / (1 + e * j1) ** 2
        x = e * (j1 - j0) / (1 + e * j0); return .5 * (l0 + l1) * g1(x) / (1 + e * j0), .5 * np.maximum(1 - e * l1, .1) / ((1 + e * j0) * (1 + e * j1))
    def share(s, dt):
        "share of the end slope in each triangle: step over step plus the time a shear wave needs across the body. Resolved waves keep their energy, unresolved ones settle; the loss falls with the square of the step"
        d = 2 * np.sqrt((s.X[s.bnd] ** 2).sum(1).max()); return dt / (dt + d * s.s * np.sqrt(s.rho[s.ta] / s.G))
    def force(s, y0, y1, two, mat=True, w=None):
        """nodal force f with f.(y1 - y0) = (two) or >= energy(y1) - energy(y0); matrix: symmetric, not negative. w: share of the end slope a triangle"""
        if two and w is not None and len(s.Ta) and np.any(w > 0): a, b = s.slope(y0, y1, 1, mat, 1 - w), s.slope(y0, y1, 0, mat, w); return a[0] + b[0], a[1] + b[1] if mat else None
        w = np.ones(len(s.Ta)) if w is None else w; return s.slope(y0, y1, two, mat, w)
    def slope(s, y0, y1, two, mat, wt):
        "the slopes times the weight wt a triangle"
        n2 = 2 * s.N
        if not len(s.Ta): return np.zeros(n2), sp.csr_matrix((n2, n2))
        H0, H1 = s.H(y0), s.H(y1); e = s.s; I = np.eye(2); A0, A1 = s.st(H0), s.st(H1); j0, j1 = s.jj(H0), s.jj(H1); Hm = (H0 + H1) / 2; Gm = I + e * Hm; c = s.cof(Hm); nt = len(s.Ta)
        if two:
            C0 = I + e * A0; a = np.sqrt(C0[:, 0, 0]); b = C0[:, 1, 0] / a; d = np.sqrt(np.maximum(C0[:, 1, 1] - b * b, 1e-300)); U = np.zeros_like(C0); U[:, 0, 0] = 1 / a; U[:, 1, 0] = -b / a / d; U[:, 1, 1] = 1 / d          # inverse Cholesky factor
            D = e * (A1 - A0); X = U @ D @ U.transpose(0, 2, 1); x, V = np.linalg.eigh(.5 * (X + X.transpose(0, 2, 1))); x = np.maximum(x, -1 + 1e-14); P = U.transpose(0, 2, 1) @ V; PT = P.transpose(0, 2, 1); S = (P * g1(x)[:, None, :]) @ PT @ A0 + (P * g2(x)[:, None, :]) @ PT @ (A1 - A0)
            q = 1 / (1 + GT * x[..., None]); w = np.einsum('t,nit,njt->nij', GT * GW, q, q); D4 = np.einsum('n,nia,nka,njb,nlb,nab->nijkl', s.Aa * wt * s.G / 2, P, P, P, P, w, optimize=True)
        else: Ci = np.linalg.inv(I + e * A1); S = Ci @ A1; D4 = np.einsum('t,tik,tjl->tijkl', s.Aa * wt * s.G / 2, Ci, Ci)
        S = (S + S.transpose(0, 2, 1)) * (wt * s.G / 4)[:, None, None]; vol = s.bar if s.vol == 'bar' else s.log; q1, h1 = s.bar(j0, j1, two); qn, hn = vol(s.Pn @ j0, s.Pn @ j1, two); wn = s.Pn @ wt; q1 = wt * s.K1 * q1 + s.Pn.T @ (s.An * wn * s.lam * qn) / s.Aa
        P = 2 * Gm @ S + q1[:, None, None] * c; f = np.bincount(s.dof.ravel(), np.einsum('t,tij,taj->tai', s.Aa, P, s.ga).ravel(), n2)
        if not mat: return f, None
        B = np.einsum('tki,taj->tijak', Gm, s.ga); B = (B + B.transpose(0, 2, 1, 3, 4)).reshape(nt, 4, 6); D4 = D4.reshape(nt, 4, 4); K = np.einsum('tam,tab,tbn->tmn', B, .5 * (D4 + D4.transpose(0, 2, 1)), B, optimize=True); cg = np.einsum('tij,taj->tai', c, s.ga).reshape(-1, 6); K = K + (s.Aa * wt * s.K1 * h1)[:, None, None] * cg[:, :, None] * cg[:, None, :]
        L = s.Pn @ sp.csr_matrix((cg.ravel(), (np.repeat(np.arange(nt), 6), s.dof.ravel())), (nt, n2)); return f, sp.csr_matrix((K.ravel(), (s.I, s.J)), (n2, n2)) + L.T @ sp.diags(s.An * wn * s.lam * hn) @ L
    def basis(s, r):
        "columns: free nodes' rates, then shift and turn of each exactly rigid part about its own middle, arms r"
        if not s.parts: return sp.identity(2 * s.N, format='csr')
        hit = np.zeros(s.N, bool); I, J, V = [], [], []
        for p in s.parts: assert not hit[p].any(), 'rigid parts share nodes'; hit[p] = True
        fr = np.flatnonzero(~hit); k = 2 * len(fr); I += [2 * fr, 2 * fr + 1]; J += [np.arange(0, k, 2), np.arange(1, k, 2)]; V += [np.ones(len(fr))] * 2
        for p, w in zip(s.parts, s.pw): a = rot(r[p] - w @ r / w.sum()); a = a / np.sqrt((a ** 2).mean()); o = np.ones(len(p)); z = np.zeros(len(p), int); I += [2 * p, 2 * p + 1, 2 * p, 2 * p + 1]; J += [z + k, z + k + 1, z + k + 2, z + k + 2]; V += [o, o, a[:, 0], a[:, 1]]; k += 3
        return sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (2 * s.N, k))
