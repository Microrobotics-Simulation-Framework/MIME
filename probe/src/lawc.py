"""The solid law 'C' on the triangles of solid.py: stress from the end stretch, applied through the mean of the start and end gradients; volume by its own node-averaged number.
Convex in stretch and in volume, so at a settled solve the work is at least the energy's change. G a triangle and lam a node may vary."""
import numpy as np, scipy.sparse as sp
import solid as So
from solid import g1, g2
class SolidC(So.Solid):
    def setmat(s, fac, vb=1):
        "fac(X): stiffness factor by place; vb: 1 volume energy lam (J - 1 - ln J), 0 lam (J - 1)^2 / 2"
        s.vb = vb; f = np.array([fac(x) for x in s.X[s.T].mean(1)]); s.G = s.G * f; s.lam = s.lam * (s.Pn @ f); return s
    def parts(s, y):
        H = s.H(y); e = s.s; A = H + H.transpose(0, 2, 1) + e * np.einsum('tki,tkj->tij', H, H); return H, A, s.jj(H)
    def energy(s, y):
        H, A, j = s.parts(y); e = s.s; jb = s.Pn @ j
        if e and min((1 + e * j).min(), (1 + e * jb).min()) <= 0: return np.inf
        t = A[:, 0, 0] + A[:, 1, 1]; d = np.hypot(A[:, 0, 0] - A[:, 1, 1], 2 * A[:, 0, 1]); l = np.stack([t + d, t - d], 1) / 2
        W = s.G * (l * l * g2(e * l)).sum(1) / 2; V = s.lam * jb * jb * (g2(e * jb) if s.vb else .5); return float(s.A @ W + s.An @ V)
    def force(s, y, yn, mat=True):
        H0, H1 = s.H(y), s.H(yn); e = s.s; I = np.eye(2); _, A, j = s.parts(yn); Ci = np.linalg.inv(I + e * A); S = np.einsum('t,tij,tjk->tik', s.G / 2, Ci, A); S = (S + S.transpose(0, 2, 1)) / 2
        Hm = (H0 + H1) / 2; Gm = I + e * Hm; c = s.cof(Hm); jb = s.Pn @ j; Jb = 1 + e * jb; q = s.lam * (jb / Jb if s.vb else jb); z = s.lam * (1 / Jb ** 2 if s.vb else np.ones_like(jb))
        P = 2 * Gm @ S + (s.Pn.T @ (s.An * q) / s.A)[:, None, None] * c; N = s.N; nt = len(s.T); f = np.bincount(s.dof.ravel(), np.einsum('t,tij,taj->tai', s.A, P, s.g).ravel(), 2 * N)
        if not mat: return f, None
        B = np.einsum('tki,taj->tijak', Gm, s.g); B = (B + B.transpose(0, 2, 1, 3, 4)).reshape(nt, 4, 6); D = np.einsum('t,tik,tjl->tijkl', s.A * s.G / 2, Ci, Ci).reshape(nt, 4, 4); K = np.einsum('tam,tab,tbn->tmn', B, D, B, optimize=True)
        cg = np.einsum('tij,taj->tai', c, s.g).reshape(-1, 6); L = s.Pn @ sp.csr_matrix((cg.ravel(), (np.repeat(np.arange(nt), 6), s.dof.ravel())), (nt, 2 * N)); return f, sp.csr_matrix((K.ravel(), (s.I, s.J)), (2 * N, 2 * N)) + L.T @ sp.diags(s.An * z) @ L
class SolidM(So.Solid):
    "the earlier law 'maj', with stiffness by place (arrays put where the numbers were)"
    def setmat(s, fac, vb=1): f = np.array([fac(x) for x in s.X[s.T].mean(1)]); s.G = s.G * f; s.lam = s.lam * (s.Pn @ f); return s
