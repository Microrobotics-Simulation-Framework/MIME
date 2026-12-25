"""The solid of solid.py with stiffness that varies: G a triangle, lam a node (area mean). Same law and same formulas; only the products with G and lam are taken a triangle or a node at a time. A constant G gives the same numbers."""
import numpy as np, scipy.sparse as sp, solid
from solid import g1, g2, HP, HQ
class Solid(solid.Solid):
    def grade(s, G, lam): s.G = np.asarray(G, float); s.lam = s.Pn @ np.asarray(lam, float); return s
    def energy(s, y):
        H = s.H(y); j = s.jj(H); jn = s.Pn @ j; dt = H[:, 0, 0] * H[:, 1, 1] - H[:, 0, 1] * H[:, 1, 0]
        if s.s and min((1 + s.s * j).min(), (1 + s.s * jn).min()) <= 0: return np.inf
        return float((s.G * s.A) @ (g2(s.s * j) * j * j + .5 * (H * H).sum((1, 2)) - dt) + (s.lam * s.An / 2) @ (g1(s.s * jn) * jn) ** 2)
    def convex(s, y, yn, mat):
        G, lam, e, A = s.G, s.lam, s.s, s.A; h0, h1 = s.H(y).reshape(-1, 4), s.H(yn).reshape(-1, 4); d = h1 - h0; j = s.jj(h1.reshape(-1, 2, 2)); q = lambda z: ((z[:, 0] - z[:, 3]) ** 2 + (z[:, 1] + z[:, 2]) ** 2) / 4; p = lambda z: ((z[:, 0] + z[:, 3]) ** 2 + (z[:, 1] - z[:, 2]) ** 2) / 4
        P = 2 * G[:, None] * (h1 @ HQ); o = np.array([1., 0, 0, 1]); Kt = 2 * G[:, None, None] * HQ; Ln = None; Bm = np.stack([np.stack([s.g[:, :, k % 2] if c == k // 2 else 0 * s.g[:, :, 0] for c in (0, 1)], 2).reshape(-1, 6) for k in range(4)], 1)
        for sgn, jv, c, X in ((-1, j - e * p(d), o + e * (h0 @ HP - h1 @ HQ), -HQ), (1, j + e * q(d), o + e * (h1 @ HP - h0 @ HQ), HP)):
            on = jv * sgn > 0; J = 1 + e * jv; w = np.where(on, G * jv / J, 0.); w2 = np.where(on | (jv == 0) & (sgn > 0), G / J ** 2, 0.); jb = s.Pn @ jv; ob = (jb * sgn > 0) | (jb == 0) & (sgn > 0); Jb = 1 + e * jb; l = g1(e * jb) * jb; n1 = np.where(ob, lam * l / Jb, 0.); n2 = np.where(ob, lam * np.maximum(1 - e * l, 0) / Jb ** 2, 0.); w = w + s.Pn.T @ (s.An * n1) / A; P = P + w[:, None] * c
            if mat: Kt = Kt + (e * w)[:, None, None] * X + w2[:, None, None] * c[:, :, None] * c[:, None, :]; cg = np.einsum('tk,tkm->tm', c, Bm); L = s.Pn @ sp.csr_matrix((cg.ravel(), (np.repeat(np.arange(len(s.T)), 6), s.dof.ravel())), (len(s.T), 2 * s.N)); Ln = L.T @ sp.diags(s.An * n2) @ L + (0 if Ln is None else Ln)
        f = np.bincount(s.dof.ravel(), np.einsum('t,tk,tkm->tm', A, P, Bm).ravel(), 2 * s.N)
        if not mat: return f, None
        K = np.einsum('t,tkm,tkl,tln->tmn', A, Bm, Kt, Bm, optimize=True); return f, sp.csr_matrix((K.ravel(), (s.I, s.J)), (2 * s.N, 2 * s.N)) + Ln
