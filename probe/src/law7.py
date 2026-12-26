"""Plane solid of curved six-node triangles with an inner node, three volume numbers a triangle, law read at corners, middles and centre. Places X + s y, s = root(softness). Same interface as law.Solid.
Time rule: mean slope over the step + D x rest stiffness x (this change - last change), D = 1/16; the last change is a memory P (strain at the points, area ratio at the points, volume numbers). Only the REST stiffness enters, one constant for all time, so energy + store cannot rise."""
import numpy as np, scipy.sparse as sp
from law import g1, g2, GT, GW, rot
D16 = 1 / 16
R7 = np.array([[0, 0], [1, 0], [0, 1], [.5, 0], [.5, .5], [0, .5], [1 / 3, 1 / 3]]), np.array([1 / 20] * 3 + [2 / 15] * 3 + [9 / 20])
def r16(): z, w = np.polynomial.legendre.leggauss(4); z, w = (z + 1) / 2, w / 2; a, b = np.repeat(z, 4), np.tile(z, 4); return np.stack([a, b * (1 - a)], 1), 2 * np.repeat(w, 4) * np.tile(w, 4) * (1 - a)
R45 = np.array([[i / 8, j / 8] for i in range(9) for j in range(9 - i)])
def shape(p):
    x, y = p.T; z = 0 * x; l = 1 - x - y; N = np.stack([l * (2 * l - 1), x * (2 * x - 1), y * (2 * y - 1), 4 * l * x, 4 * x * y, 4 * y * l], 1)          # middles: 01, 12, 20
    D = np.stack([np.stack([1 - 4 * l, 1 - 4 * l], 1), np.stack([4 * x - 1, z], 1), np.stack([z, 4 * y - 1], 1), np.stack([4 * (l - x), -4 * x], 1), np.stack([4 * y, 4 * x], 1), np.stack([-4 * y, 4 * (l - y)], 1)], 1)
    b = 27 * l * x * y; db = 27 * np.stack([y * (l - x), x * (l - y)], 1); m = np.array([-1, -1, -1, 4, 4, 4]) / 9; return np.c_[N - b[:, None] * m, b], np.concatenate([D - db[:, None] * m[None, :, None], db[:, None]], 1)
def seven(X, T, loop, curve=None):
    "three-node mesh and its outline (node numbers, counter-clockwise) -> seven-node mesh, outline with middles. curve(places, first ends, second ends) moves edge middles"
    E = np.sort(T[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), 1); u, i = np.unique(E, axis=0, return_inverse=True); i = i.ravel(); n = len(X); m = X[u].mean(1); m = curve(m, u) if curve else m
    key = {(a, b): n + k for k, (a, b) in enumerate(u.tolist())}; nx = np.roll(loop, -1); mid = [key[(min(a, b), max(a, b))] for a, b in zip(loop.tolist(), nx.tolist())]; X = np.concatenate([X, m]); T = np.c_[T, n + i.reshape(-1, 3)]; w = np.array([-1, -1, -1, 4, 4, 4]) / 9
    T = np.c_[T, len(X) + np.arange(len(T))]; X = np.concatenate([X, np.einsum('a,cak->ck', w, X[T[:, :6]])]); return X, T, np.stack([loop, mid], 1).ravel()
class Solid:
    def __init__(s, X, T, bnd, rho, G, lam, soft, fac=None, mat=None, rigid=(), vol='log', el=.1):
        N = s.N = len(X); nt = len(T); s.T, s.bnd, s.s, s.vol = T, np.asarray(bnd), np.sqrt(soft), vol; mat = np.zeros(nt, int) if mat is None else np.asarray(mat); fac = np.ones(nt) if fac is None else np.asarray(fac, float); s.rho = np.broadcast_to(np.asarray(rho, float), (nt,)); s.mat = mat
        def points(p, w): Sh, D = shape(p); F = np.einsum('cai,qaj->cqij', X[T], D); a = np.linalg.det(F); assert a.min() > 0, 'solid mesh'; return Sh, .5 * a * w, np.einsum('qaj,cqji->cqai', D, np.linalg.inv(F))
        Sh, W, _ = points(*r16()); s.me = np.einsum('c,cq,qa,qb->cab', s.rho, W, Sh, Sh); s.A = W.sum(1); full = lambda m, t: sp.csr_matrix((m.ravel(), (np.repeat(t, 7, 1).ravel(), np.tile(t, 7).ravel())), (N, N)); s.M1 = full(s.me, T); s.partmass = lambda k: full(s.me[mat == k], T[mat == k]) if np.ndim(k) == 0 else full(s.me[k], T[k])
        w = s.w = np.asarray(s.M1.sum(1)).ravel(); s.mass = w.sum(); s.c0 = w @ X / s.mass; s.X = X - s.c0; s.M = sp.kron(s.M1, np.eye(2)).tocsr(); s.parts = [np.unique(T[mat == k]) for k in rigid]; s.pw = [np.asarray(s.partmass(k).sum(1)).ravel() for k in rigid]
        e = ~np.isin(mat, rigid); ne = s.ne = int(e.sum()); s.fd = np.stack([2 * s.bnd, 2 * s.bnd + 1], 1).ravel()
        if not ne: return
        s.Te = T[e]; s.mee = s.me[e]; p, w = R7; _, W, g = points(p, w); W, s.ga = W[e], g[e].reshape(-1, 7, 2); s.Aa = W.ravel(); s.Ta = np.repeat(s.Te, 7, 0); At = W.sum(1); w0 = W / At[:, None]; c = p - (w0 @ p)[:, None]; V = np.linalg.cholesky(np.einsum('cq,cqa,cqb->cab', w0, c, c)); ph = np.einsum('cqa,cba->cqb', c, np.linalg.inv(V)); th = 2 * np.pi * np.arange(3) / 3
        s.fit = w0[:, None] * (1 + np.sqrt(2) * (np.cos(th)[None, :, None] * ph[:, None, :, 0] + np.sin(th)[None, :, None] * ph[:, None, :, 1])); s.An = np.repeat(At / 3, 3); q = lambda z: np.repeat(z, 7); s.G = q(G * fac[e]); s.K1 = el * s.G; s.lam = np.repeat(fac[e] * (lam - el * G), 3); s.rhoq = q(s.rho[e])
        s.dof = np.stack([2 * s.Te, 2 * s.Te + 1], 2).reshape(ne, 14); s.I, s.J = np.repeat(s.dof, 14, 1).ravel(), np.tile(s.dof, 14).ravel(); D = shape(R45)[1]; F = np.einsum('cai,qaj->cqij', X[s.Te], D); s.gc = np.einsum('qaj,cqji->cqai', D, np.linalg.inv(F)); s.fdof = np.stack([2 * s.Ta, 2 * s.Ta + 1], 2).ravel()
    def pn(s, j): return np.einsum('caq,cq->ca', s.fit, j.reshape(-1, 7)).ravel()
    def pt(s, v): return np.einsum('caq,ca->cq', s.fit, v.reshape(-1, 3)).ravel()
    def r(s, y): return s.X + s.s * y.reshape(-1, 2)
    def H(s, y): return np.einsum('tai,taj->tij', y.reshape(-1, 2)[s.Ta], s.ga)
    def jj(s, H): return H[..., 0, 0] + H[..., 1, 1] + s.s * (H[..., 0, 0] * H[..., 1, 1] - H[..., 0, 1] * H[..., 1, 0])
    def st(s, H): return H + H.transpose(0, 2, 1) + s.s * np.einsum('tki,tkj->tij', H, H)
    def cof(s, H): c = -s.s * H.transpose(0, 2, 1); t = 1 + s.s * (H[:, 0, 0] + H[:, 1, 1]); c[:, 0, 0] += t; c[:, 1, 1] += t; return c
    def jmin(s, y):
        if not s.ne: return 1.
        j = s.jj(s.H(y)); return float(1 + s.s * min(j.min(), s.pn(j).min()))
    def jall(s, y): return float(1 + s.s * s.jj(np.einsum('cai,cqaj->cqij', y.reshape(-1, 2)[s.Te], s.gc)).min()) if s.ne else 1.          # at 45 places a triangle
    def area(s, y): p = s.r(y)[s.bnd]; q = np.roll(p, -1, 0); return .5 * float((p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]).sum())
    def energy(s, y):
        if not s.ne: return 0.
        H = s.H(y); A = s.st(H); j = s.jj(H); e = s.s; jb = s.pn(j)
        if min((1 + e * j).min(), (1 + e * jb).min()) <= 0: return np.inf
        t = A[:, 0, 0] + A[:, 1, 1]; d = np.hypot(A[:, 0, 0] - A[:, 1, 1], 2 * A[:, 0, 1]); l = np.stack([t + d, t - d], 1) / 2; W = s.G * (l * l * g2(e * l)).sum(1) / 2 + s.K1 * j * j * g2(e * j)
        return float(s.Aa @ W + s.An @ (s.lam * (jb * jb * g2(e * jb) if s.vol == 'bar' else (g1(e * jb) * jb) ** 2 / 2)))
    def bar(s, j0, j1, two):
        e = s.s
        if not two: return j1 / (1 + e * j1), 1 / (1 + e * j1) ** 2
        x = e * (j1 - j0) / (1 + e * j0); return (j0 * g1(x) + (j1 - j0) * g2(x)) / (1 + e * j0), .5 / ((1 + e * j0) * (1 + e * j1))
    def log(s, j0, j1, two):
        e = s.s; l0, l1 = g1(e * j0) * j0, g1(e * j1) * j1
        if not two: return l1 / (1 + e * j1), np.maximum(1 - e * l1, .1) / (1 + e * j1) ** 2
        x = e * (j1 - j0) / (1 + e * j0); return .5 * (l0 + l1) * g1(x) / (1 + e * j0), .5 * np.maximum(1 - e * l1, .1) / ((1 + e * j0) * (1 + e * j1))
    def share(s, dt): d = 2 * np.sqrt((s.X[s.bnd] ** 2).sum(1).max()); return dt / (dt + d * s.s * np.sqrt(s.rhoq / s.G)) if s.ne else None          # F2's rule, for comparison only
    def zero(s): return (np.zeros((7 * s.ne, 2, 2)), np.zeros(7 * s.ne), np.zeros(3 * s.ne)) if s.ne else None
    def change(s, y0, y1): H0, H1 = s.H(y0), s.H(y1); dj = s.jj(H1) - s.jj(H0); return s.st(H1) - s.st(H0), dj, s.pn(dj)
    def store(s, P): return .5 * D16 * float(s.Aa @ (.5 * s.G * (P[0] ** 2).sum((1, 2)) + s.K1 * P[1] ** 2) + s.An @ (s.lam * P[2] ** 2)) if s.ne else 0.
    def force(s, y0, y1, two, mat=True, w=None, P=None, el=False, half=.5):
        """nodal force; matrix symmetric, not negative. P: memory of the last change (rule 1/16); w: share of the end slope a point (F2's rule). el: also element matrices (kept, left out by the passes: half x stress x curvature of the strain)"""
        n2 = 2 * s.N
        if not s.ne: return np.zeros(n2), sp.csr_matrix((n2, n2))
        H0, H1 = s.H(y0), s.H(y1); e = s.s; I = np.eye(2); A0, A1 = s.st(H0), s.st(H1); j0, j1 = s.jj(H0), s.jj(H1); b0, b1 = s.pn(j0), s.pn(j1); Hm = (H0 + H1) / 2; Gm = I + e * Hm; c = s.cof(Hm); nq = len(s.Aa); vol = s.bar if s.vol == 'bar' else s.log; S = np.zeros((nq, 2, 2)); D4 = np.zeros((nq, 2, 2, 2, 2)); q = h = 0.; qn = hn = 0.
        for t2, wt in ((two, 1.),) if w is None else ((1, 1 - w), (0, w)):
            wt = np.broadcast_to(wt, (nq,)); wn = wt.reshape(-1, 7)[:, :3].ravel()
            if t2:
                C0 = I + e * A0; a = np.sqrt(C0[:, 0, 0]); b = C0[:, 1, 0] / a; d = np.sqrt(np.maximum(C0[:, 1, 1] - b * b, 1e-300)); U = np.zeros_like(C0); U[:, 0, 0] = 1 / a; U[:, 1, 0] = -b / a / d; U[:, 1, 1] = 1 / d
                X = U @ (e * (A1 - A0)) @ U.transpose(0, 2, 1); x, V = np.linalg.eigh(.5 * (X + X.transpose(0, 2, 1))); x = np.maximum(x, -1 + 1e-14); Q = U.transpose(0, 2, 1) @ V; QT = Q.transpose(0, 2, 1); S_ = (Q * g1(x)[:, None, :]) @ QT @ A0 + (Q * g2(x)[:, None, :]) @ QT @ (A1 - A0)
                if mat: z = 1 / (1 + GT * x[..., None]); om = np.einsum('t,nit,njt->nij', GT * GW, z, z); D4 += np.einsum('n,nia,nka,njb,nlb,nab->nijkl', wt * s.G / 2, Q, Q, Q, Q, om, optimize=True)
            else:
                Ci = np.linalg.inv(I + e * A1); S_ = Ci @ A1
                if mat: D4 += np.einsum('t,tik,tjl->tijkl', wt * s.G / 2, Ci, Ci)
            S += (wt * s.G / 4)[:, None, None] * (S_ + S_.transpose(0, 2, 1)); a, b = s.bar(j0, j1, t2); q = q + wt * s.K1 * a; h = h + wt * s.K1 * b; a, b = vol(b0, b1, t2); qn = qn + wn * s.lam * a; hn = hn + wn * s.lam * b
        if P is not None:
            S += (D16 * s.G / 2)[:, None, None] * (A1 - A0 - P[0]); q = q + D16 * s.K1 * (j1 - j0 - P[1]); h = h + D16 * s.K1; qn = qn + D16 * s.lam * (b1 - b0 - P[2]); hn = hn + D16 * s.lam
            if mat: D4 += np.einsum('t,ik,jl->tijkl', D16 * s.G / 2, I, I)
        q = q + s.pt(s.An * qn) / s.Aa; f = np.bincount(s.fdof, np.einsum('t,tij,taj->tai', s.Aa, 2 * Gm @ S + q[:, None, None] * c, s.ga).ravel(), n2)
        if not mat: return f, None
        B = np.einsum('tki,taj->tijak', Gm, s.ga); B = (B + B.transpose(0, 2, 1, 3, 4)).reshape(nq, 4, 14); D4 = D4.reshape(nq, 4, 4); D4 = .5 * (D4 + D4.transpose(0, 2, 1)) * s.Aa[:, None, None]; cg = np.einsum('tij,taj->tai', c, s.ga).reshape(-1, 7, 14); K = (B.transpose(0, 2, 1) @ (D4 @ B)).reshape(-1, 7, 14, 14).sum(1) + np.einsum('cq,cqm,cqn->cmn', (s.Aa * h).reshape(-1, 7), cg, cg, optimize=True); L = np.einsum('caq,cqm->cam', s.fit, cg); K = K + np.einsum('ca,cam,can->cmn', (s.An * hn).reshape(-1, 3), L, L, optimize=True)
        A = sp.csr_matrix((K.ravel(), (s.I, s.J)), (n2, n2))
        if not el: return f, A
        gg = np.einsum('t,tij,tai,tbj->tab', 2 * e * half * s.Aa, S, s.ga, s.ga, optimize=True).reshape(-1, 7, 7, 7).sum(1); x = ((half * e * s.Aa * q)[:, None, None] * (s.ga[:, :, None, 0] * s.ga[:, None, :, 1] - s.ga[:, :, None, 1] * s.ga[:, None, :, 0])).reshape(-1, 7, 7, 7).sum(1); R = np.zeros_like(K); R[:, 0::2, 0::2] = gg; R[:, 1::2, 1::2] = gg; R[:, 0::2, 1::2] += x; R[:, 1::2, 0::2] += x.transpose(0, 2, 1); return f, A, K, R
    def bound(s, y, k, dt, P=None):
        "before the passes: least and largest share that a pass leaves out against what it keeps (mass + material stiffness of the whole body), at the shape y: the passes' own rate for small changes a step, without the fluid, which only lowers it"
        if not s.ne or not s.s: return 0., 0.
        import scipy.sparse.linalg as spl
        _, K, _, R = s.force(y, y, 1, P=P, el=True); n2 = 2 * s.N; K = (k * s.s ** 2 * s.M + dt * dt * K).tocsc(); d = 1 / np.sqrt(np.where(K.diagonal() > 0, K.diagonal(), 1)); D = sp.diags(d); R = D @ sp.csr_matrix((dt * dt * R.ravel(), (s.I, s.J)), (n2, n2)) @ D; f = np.unique(s.dof); K = (D @ K @ D)[f][:, f].tocsc(); R = R[f][:, f]
        if not abs(R).max() > 0: return 0., 0.
        lu = spl.splu(K); w = spl.eigsh(R, 2, K, which='BE', Minv=spl.LinearOperator(K.shape, lu.solve), tol=1e-3, v0=np.random.default_rng(1).standard_normal(len(f)), return_eigenvectors=False); return float(w.min()), float(w.max())
    from law import Solid as _F
    basis = _F.basis
