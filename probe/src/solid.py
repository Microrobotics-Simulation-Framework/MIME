"""Solid in its own frame: x = c + Q(th) (X + s y), s = sqrt(softness). Elastic energy a rest area G/2 (|F|^2 - 2 - 2 ln J) + lam/2 (ln Jn)^2, moduli = (G, lam) / softness, Jn the node average of the area ratio.
The force of a step y -> yn does at least the work of the energy's change, exactly: mean gradient on |F|^2, slope at the new J times the cofactor at mid-step."""
import numpy as np, scipy.sparse as sp
from scipy.spatial import Delaunay
def disc(R, H):
    P = [np.zeros((1, 2))]; nr = max(1, int(round(R / H)))
    for k in range(1, nr + 1): r = R * k / nr; n = max(6, int(round(2 * np.pi * r / H))); th = 2 * np.pi * (np.arange(n) + .37 * k) / n; P.append(r * np.stack([np.cos(th), np.sin(th)], 1))
    X = np.concatenate(P); T = Delaunay(X).simplices; p = X[T]; a = (p[:, 1, 0] - p[:, 0, 0]) * (p[:, 2, 1] - p[:, 0, 1]) - (p[:, 1, 1] - p[:, 0, 1]) * (p[:, 2, 0] - p[:, 0, 0]); T[a < 0] = T[a < 0][:, ::-1]; return X, T, np.arange(len(X) - n, len(X))
def g1(z):                                                # ln(1 + z) / z
    with np.errstate(all='ignore'): return np.where(z == 0, 1., np.log1p(z) / z)
def g2(z):                                                # (z - ln(1 + z)) / z^2
    ser = .5 - z / 3 + z * z / 4 - z ** 3 / 5 + z ** 4 / 6 - z ** 5 / 7 + z ** 6 / 8
    with np.errstate(all='ignore'): return np.where(abs(z) < 3e-3, ser, (z - np.log1p(z)) / z ** 2)
class Solid:
    def __init__(s, X, T, bnd, rho, G, lam, soft, both_new=False, law='lin'):
        s.law = law
        N = s.N = len(X); s.T, s.bnd, s.rho, s.G, s.lam, s.s = T, np.asarray(bnd), rho, G, lam, np.sqrt(soft); s.both_new = both_new
        p = X[T]; d1, d2 = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]; A = s.A = .5 * (d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0]); nt = len(T)
        g = s.g = np.stack([np.stack([p[:, b, 1] - p[:, c, 1], p[:, c, 0] - p[:, b, 0]], 1) for b, c in ((1, 2), (2, 0), (0, 1))], 1) / (2 * A)[:, None, None]
        m = (A[:, None, None] * rho / 12 * (np.ones((3, 3)) + np.eye(3))); s.M1 = sp.csr_matrix((m.ravel(), (np.repeat(T, 3, 1).ravel(), np.tile(T, 3).ravel())), (N, N)); w = np.asarray(s.M1.sum(1)).ravel(); s.mass = w.sum(); s.c0 = w @ X / s.mass; s.X = X - s.c0; s.M = sp.kron(s.M1, np.eye(2)).tocsr()
        s.dof = np.stack([2 * T, 2 * T + 1], 2).reshape(nt, 6); s.Rr = s.rigid(s.X); s.gauge = s.M @ s.Rr
        s.An = np.bincount(T.ravel(), np.repeat(A / 3, 3), N); s.Pn = sp.csr_matrix((np.repeat(A / 3, 3) / s.An[T.ravel()], (T.ravel(), np.repeat(np.arange(nt), 3))), (N, nt)); s.fd = np.stack([2 * s.bnd, 2 * s.bnd + 1], 1).ravel()
        s.I, s.J = np.repeat(s.dof, 6, 1).ravel(), np.tile(s.dof, 6).ravel()
        if law == 'lin':                                   # small strains in the turning frame: one quadratic energy
            B = np.zeros((nt, 3, 6)); B[:, 0, 0::2] = B[:, 2, 1::2] = g[:, :, 0]; B[:, 1, 1::2] = B[:, 2, 0::2] = g[:, :, 1]; dv = g.reshape(nt, 6); L = s.Pn @ sp.csr_matrix((dv.ravel(), (np.repeat(np.arange(nt), 6), s.dof.ravel())), (nt, 2 * N))
            s.K0 = (sp.csr_matrix((np.einsum('t,tai,ab,tbj->tij', A * G, B, np.diag([2., 2., 1.]), B).ravel(), (s.I, s.J)), (2 * N, 2 * N)) + lam * L.T @ sp.diags(s.An) @ L).tocsr(); s.K0 = .5 * (s.K0 + s.K0.T)
    def rigid(s, r): R = np.zeros((2 * len(r), 3)); R[0::2, 0] = 1; R[1::2, 1] = 1; R[0::2, 2] = -r[:, 1]; R[1::2, 2] = r[:, 0]; return R
    def H(s, y): return np.einsum('tai,taj->tij', y.reshape(-1, 2)[s.T], s.g)
    def jj(s, H): return H[:, 0, 0] + H[:, 1, 1] + s.s * (H[:, 0, 0] * H[:, 1, 1] - H[:, 0, 1] * H[:, 1, 0])      # (J - 1) / s
    def area(s, y): return float(s.A @ (1 + s.s * s.jj(s.H(y))))
    def energy(s, y):
        if s.law == 'lin': return .5 * float(y @ (s.K0 @ y))
        H = s.H(y); j = s.jj(H); jn = s.Pn @ j; dt = H[:, 0, 0] * H[:, 1, 1] - H[:, 0, 1] * H[:, 1, 0]
        if s.s and min((1 + s.s * j).min(), (1 + s.s * jn).min()) <= 0: return np.inf
        return float(s.G * s.A @ (g2(s.s * j) * j * j + .5 * (H * H).sum((1, 2)) - dt) + s.lam / 2 * s.An @ (g1(s.s * jn) * jn) ** 2)
    def cof(s, H): c = -s.s * H.transpose(0, 2, 1); t = 1 + s.s * (H[:, 0, 0] + H[:, 1, 1]); c[:, 0, 0] += t; c[:, 1, 1] += t; return c
    def force(s, y, yn, mat=True):
        """nodal force f with f.(yn - y) >= energy(yn) - energy(y); matrix: positive, d f / d yn up to terms that vanish with the step"""
        if s.law == 'lin': return s.K0 @ yn, s.K0
        if s.law == 'maj': return s.convex(y, yn, mat)
        Ho, Hn = s.H(y), s.H(yn); Hm = .5 * (Ho + Hn); jn = s.jj(Hn); J = 1 + s.s * jn; jb = s.Pn @ jn; Jb = 1 + s.s * jb; c = s.cof(Hn if s.both_new else Hm); G, lam = s.G, s.lam; I = np.eye(2)
        q = lam * g1(s.s * jb) * jb / Jb; P = G * (Hm + Hm.transpose(0, 2, 1) - (Hm[:, 0, 0] + Hm[:, 1, 1])[:, None, None] * I) + (G * jn / J + s.Pn.T @ (s.An * q) / s.A)[:, None, None] * c
        f = np.bincount(s.dof.ravel(), np.einsum('t,tij,taj->tai', s.A, P, s.g).ravel(), 2 * s.N)
        if not mat: return f, None
        cg = np.einsum('tij,taj->tai', c, s.g).reshape(-1, 6); gg = np.einsum('tai,tbi->tab', s.g, s.g); K = np.zeros((len(s.T), 6, 6)); k = np.clip(G / J - s.s * (s.Pn.T @ (s.An * q) / s.A), -G, G)
        K[:, 0::2, 0::2] = K[:, 1::2, 1::2] = .5 * G * gg; dt = np.einsum('ta,tb->tab', s.g[:, :, 0], s.g[:, :, 1]); dt = dt - dt.transpose(0, 2, 1); K[:, 0::2, 1::2] -= .5 * k[:, None, None] * dt; K[:, 1::2, 0::2] += .5 * k[:, None, None] * dt
        K += (G / J ** 2)[:, None, None] * cg[:, :, None] * cg[:, None, :]; K *= s.A[:, None, None]
        L = s.Pn @ sp.csr_matrix((cg.ravel(), (np.repeat(np.arange(len(s.T)), 6), s.dof.ravel())), (len(s.T), 2 * s.N)); z = s.An * lam * np.maximum(1 - g1(s.s * jb) * jb * s.s, 0) / Jb ** 2
        return f, sp.csr_matrix((K.ravel(), (s.I, s.J)), (2 * s.N, 2 * s.N)) + L.T @ sp.diags(z) @ L
    def convex(s, y, yn, mat):
        """gradient of one convex function of yn that touches the true energy at y and lies above it elsewhere: det = p - q (conformal, other), the falling part of each volume energy sees p's tangent - q, the rising part p - q's tangent. Law 'nh' itself while the node average of J stays below e"""
        G, lam, e, A = s.G, s.lam, s.s, s.A; h0, h1 = s.H(y).reshape(-1, 4), s.H(yn).reshape(-1, 4); d = h1 - h0; j = s.jj(h1.reshape(-1, 2, 2)); q = lambda z: ((z[:, 0] - z[:, 3]) ** 2 + (z[:, 1] + z[:, 2]) ** 2) / 4; p = lambda z: ((z[:, 0] + z[:, 3]) ** 2 + (z[:, 1] - z[:, 2]) ** 2) / 4
        P = 2 * (G * h1.T).T @ HQ; o = np.array([1., 0, 0, 1]); Kt = 2 * np.einsum('t,ij->tij', G * np.ones(len(d)), HQ); Ln = None; Bm = np.stack([np.stack([s.g[:, :, k % 2] if c == k // 2 else 0 * s.g[:, :, 0] for c in (0, 1)], 2).reshape(-1, 6) for k in range(4)], 1)
        for sgn, jv, c, X in ((-1, j - e * p(d), o + e * (h0 @ HP - h1 @ HQ), -HQ), (1, j + e * q(d), o + e * (h1 @ HP - h0 @ HQ), HP)):
            on = jv * sgn > 0; J = 1 + e * jv; w = np.where(on, G * jv / J, 0.); w2 = np.where(on | (jv == 0) & (sgn > 0), G / J ** 2, 0.); jb = s.Pn @ jv; ob = (jb * sgn > 0) | (jb == 0) & (sgn > 0); Jb = 1 + e * jb; l = g1(e * jb) * jb; n1 = np.where(ob, lam * l / Jb, 0.); n2 = np.where(ob, lam * np.maximum(1 - e * l, 0) / Jb ** 2, 0.); w = w + s.Pn.T @ (s.An * n1) / A; P = P + w[:, None] * c
            if mat: Kt = Kt + (e * w)[:, None, None] * X + w2[:, None, None] * c[:, :, None] * c[:, None, :]; cg = np.einsum('tk,tkm->tm', c, Bm); L = s.Pn @ sp.csr_matrix((cg.ravel(), (np.repeat(np.arange(len(s.T)), 6), s.dof.ravel())), (len(s.T), 2 * s.N)); Ln = L.T @ sp.diags(s.An * n2) @ L + (0 if Ln is None else Ln)
        f = np.bincount(s.dof.ravel(), np.einsum('t,tk,tkm->tm', A, P, Bm).ravel(), 2 * s.N)
        if not mat: return f, None
        K = np.einsum('t,tkm,tkl,tln->tmn', A, Bm, Kt, Bm, optimize=True); return f, sp.csr_matrix((K.ravel(), (s.I, s.J)), (2 * s.N, 2 * s.N)) + Ln
HP = .5 * np.array([[1., 0, 0, 1], [0, 1, -1, 0], [0, -1, 1, 0], [1, 0, 0, 1]]); HQ = .5 * np.array([[1., 0, 0, -1], [0, 1, 1, 0], [0, 1, 1, 0], [-1, 0, 0, 1]])
