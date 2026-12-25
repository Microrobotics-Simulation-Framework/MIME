"""Second code: one elastic disc (radius 1, Young's modulus 1, plane strain) pressed on its mirror image through the closing-gap law
p = p0 / (exp(gap / s) - 1). Linear triangles from a Delaunay net of quadtree points, exact circular outline in the gap, dense contact points.
Optional series compliance C at the contact points (gap += C F)."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from scipy.spatial import Delaunay
NU = .3; S = 1.766e-4; P0 = 4.727 / 210; ES = 1 / (2 * (1 - NU ** 2)); F1 = 1.0644e-4; RHO = 3.74e-8
def law(z):
    P = 1 / np.expm1(np.minimum(z, 80.)); return P, P * (1 + P)
def stored(z): return -np.log(-np.expm1(-np.minimum(z, 700.)))
def wform(F, s=S): return np.sqrt(4 * F * .5 / (np.pi * ES) + 4 * .5 * s)
def size(d, hc, r0, hmax): return np.minimum(hmax, hc * np.maximum(1., d / r0))
def disc_mesh(hc, r0, hmax=.12, off=0.):
    hmax = max(hmax, hc); sz = lambda d: size(d, hc, r0, hmax); out = []
    for sg, st in ((1, off * hc), (-1, off * hc)):
        ph = [st] if sg > 0 else []; p = st
        while True:
            h = float(sz(2 * abs(np.sin(p / 2)))); p = p + sg * h
            if abs(p) > np.pi - .6 * h: break
            ph.append(p)
        out += ph
    ph = np.sort(np.array(out)); bd = np.c_[np.sin(ph), 1 - np.cos(ph)]
    K = int(np.ceil(np.log2(1 / hc))); Sb = hc * 2 ** max(K, 0); cells = np.array([[0., Sb, 2 * Sb]]); fin = []
    while len(cells):
        cx, cy, L = cells.T; d = np.hypot(np.maximum(abs(cx) - L / 2, 0), np.maximum(cy - L / 2, 0)); dc = np.hypot(np.maximum(abs(cx) - L / 2, 0), np.maximum(abs(cy - 1) - L / 2, 0)); ins = dc < 1; sp_ = (L > sz(d) * 1.0001) & ins
        fin.append(cells[ins & ~sp_]); c = cells[sp_]; q = c[:, 2] / 4
        cells = np.concatenate([np.c_[c[:, 0] + a * q, c[:, 1] + b * q, c[:, 2] / 2] for a in (-1, 1) for b in (-1, 1)]) if len(c) else c
    fin = np.concatenate(fin); pts = np.concatenate([np.c_[fin[:, 0] + a * fin[:, 2] / 2, fin[:, 1] + b * fin[:, 2] / 2, fin[:, 2]] for a in (-1, 1) for b in (-1, 1)])
    lm = fin[:, 2].min(); key = np.round(pts[:, :2] / lm).astype(np.int64); o = np.lexsort((pts[:, 2], key[:, 1], key[:, 0])); pts, key = pts[o], key[o]; first = np.r_[True, (np.diff(key, axis=0) != 0).any(1)]; pts = pts[first]
    rr = np.hypot(pts[:, 0], pts[:, 1] - 1); pts = pts[1 - rr > .45 * pts[:, 2]]
    X = np.r_[bd, pts[:, :2]]; T = Delaunay(X).simplices; a = X[T[:, 1]] - X[T[:, 0]]; b = X[T[:, 2]] - X[T[:, 0]]; ar = .5 * (a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]); T = T[abs(ar) > 1e-14]; ar = ar[abs(ar) > 1e-14]
    T[ar < 0] = T[ar < 0][:, [0, 2, 1]]; return X, T, ph
def stiff(X, T, nu=NU):
    la = nu / ((1 + nu) * (1 - 2 * nu)); mu = 1 / (2 * (1 + nu)); D = np.array([[la + 2 * mu, la, 0], [la, la + 2 * mu, 0], [0, 0, mu]])
    x, y = X[T, 0], X[T, 1]; b = np.stack([y[:, 1] - y[:, 2], y[:, 2] - y[:, 0], y[:, 0] - y[:, 1]], 1); c = np.stack([x[:, 2] - x[:, 1], x[:, 0] - x[:, 2], x[:, 1] - x[:, 0]], 1); A = .5 * (b[:, 0] * c[:, 1] - b[:, 1] * c[:, 0])
    B = np.zeros((len(T), 3, 6)); B[:, 0, 0::2] = b; B[:, 1, 1::2] = c; B[:, 2, 0::2] = c; B[:, 2, 1::2] = b; B /= (2 * A)[:, None, None]
    Ke = np.einsum('e,eki,kl,elj->eij', A, B, D, B); dof = np.stack([2 * T, 2 * T + 1], 2).reshape(len(T), 6); n = 2 * len(X)
    K = sp.csr_matrix((Ke.ravel(), (np.repeat(dof, 6, 1).ravel(), np.tile(dof, (1, 6)).ravel())), (n, n)); m = np.zeros(len(X)); np.add.at(m, T.ravel(), np.repeat(A / 3, 3)); return K, m, (B, D, A, dof)
class Disc:
    def __init__(s, F, n, off=0., s_=S, p0=P0, r0f=1.3, ppc=8, hc=None, pin2=False):
        s.F, s.s, s.p0 = F, s_, p0; W = wform(F, s_); s.W = W; hc = hc or 2 * W / n; s.hc = hc; s.X, s.T, ph = disc_mesh(hc, max(r0f * W, 2 * hc), off=off); s.nb = len(ph); s.K, s.m, s.el = stiff(s.X, s.T)
        xm = min(2.2 * W + np.sqrt(30 * s_), .7); dx = min(hc / ppc, W / 30); nc = int(np.ceil(2 * xm / dx)); dx = 2 * xm / nc; x = -xm + dx * (np.arange(nc) + .5); phi = np.arcsin(x); j = np.searchsorted(ph, phi) - 1
        t = (phi - ph[j]) / (ph[j + 1] - ph[j]); N = len(s.X); s.B = sp.csr_matrix((np.r_[1 - t, t], (np.r_[np.arange(nc), np.arange(nc)], np.r_[2 * j + 1, 2 * j + 3])), (nc, 2 * N)); s.x, s.w, s.h = x, np.full(nc, dx), 2 * (1 - np.cos(phi))
        s.f = np.zeros(2 * N); s.f[1::2] = -F * s.m / s.m.sum(); rr = np.hypot(s.X[:, 0], s.X[:, 1] - 1); a = np.argmin(rr); b = np.argmax(s.X[:, 1]); fix = [2 * a, 2 * b] if pin2 else [2 * a]; s.free = np.setdiff1d(np.arange(2 * N), fix); s.C = None
        i = np.argmin(abs(ph)); s.n_eff = 2 * W / (ph[i + 1] - ph[i])
    def comp(s, mode='term'):
        """series compliance of the pair: (2 / (pi E*)) Q K Q', K the half-plane logarithm, Q = 1 - projection on the face functions ('all': on constants only = a planted double count)"""
        x, w = s.x, s.w; r = abs(x[:, None] - x[None]); np.fill_diagonal(r, 1.); K = -np.log(r); np.fill_diagonal(K, 1 - np.log(w / 2))
        k = np.flatnonzero(np.asarray(abs(s.B).sum(0)).ravel()); A = s.B[:, k].toarray() if mode == 'term' else np.ones((len(x), 1))
        Q = np.eye(len(x)) - A @ np.linalg.solve(A.T @ (w[:, None] * A), A.T * w); C = 2 / (np.pi * ES) * (Q @ K @ Q.T); s.C = .5 * (C + C.T); return s.C
    def gap(s, u, Fc): return s.h + 2 * (s.B @ u) + (s.C @ Fc if s.C is not None else 0.)
    def newton(s, u, Fc, rhs, Kd=None, tol=1e-9, nmax=300, cap=None):
        """solve (Kd u) - rhs - B' F = 0 with F = w p(gap); Kd = K + mass / dt^2 for a step. returns u, F, count"""
        Kd = s.K if Kd is None else Kd; fr = s.free; Bf = s.B[:, fr]; e = np.eye(len(s.x)); ok = False
        for it in range(cap or nmax):
            g = s.gap(u, Fc); P, dP = law(g / s.s); q = s.w * s.p0 * P; kk = s.w * s.p0 * dP / s.s
            if s.C is None: Fc = q; D = sp.diags(kk); m1 = 0 * q
            else: M = np.linalg.solve(e + kk[:, None] * s.C, np.c_[q - Fc, np.diag(kk)]); D = M[:, 1:]; D = sp.csr_matrix(.5 * (D + D.T)); m1 = M[:, 0]
            r = rhs - Kd @ u + s.B.T @ Fc; H = (Kd[fr][:, fr] + 2 * (Bf.T @ D @ Bf)).tocsc(); du = np.zeros(len(u)); du[fr] = spl.spsolve(H, (r + s.B.T @ m1)[fr]); dF = m1 - D @ (2 * (s.B @ du)); dg = 2 * (s.B @ du) + (s.C @ dF if s.C is not None else 0.)
            al = 1.; neg = dg < 0
            if neg.any(): al = min(1., .9 * float((-g[neg] / dg[neg]).min()))
            u = u + al * du
            if s.C is not None: Fc = Fc + al * dF
            if al > .99 and np.abs(dg / g).max() < tol: ok = True; break
        if s.C is None: Fc = s.w * s.p0 * law(s.gap(u, Fc) / s.s)[0]
        return u, Fc, it + 1, ok
    def start(s, g0=4.):
        u = np.zeros(2 * len(s.X)); u[1::2] = g0 * s.s / 2; return u, np.zeros(len(s.x))
    def rest(s, g0=4.):
        u, Fc = s.start(g0); u, Fc, it, ok = s.newton(u, Fc, s.f); return u, Fc, it, ok
    def out(s, u, Fc):
        g = s.gap(u, Fc); p = s.p0 * law(g / s.s)[0]; L = s.w @ p; return dict(load=L, approach=-2 * (s.m @ u[1::2]) / s.m.sum(), width=2 * np.sqrt(s.w @ (p * s.x ** 2) / L), peak=p.max(), xc=(s.w @ (p * s.x)) / L, turn=float(np.polyfit(s.X[:, 0], u[1::2], 1)[0]), gmin=g.min() / s.s, nodes=len(s.X), n_eff=s.n_eff, ncp=len(s.x))
    def energy(s, u, v, Fc):
        g = s.gap(u, Fc); M2 = np.repeat(s.m, 2) * RHO; el = .5 * u @ (s.K @ u); lay = .5 * s.p0 * s.s * (s.w @ stored(g / s.s)); ser = .5 * Fc @ (s.C @ Fc) if s.C is not None else 0.
        return dict(kin=.5 * v @ (M2 * v), el=el, lay=lay, ser=ser, pot=-s.f @ u)
def halfplane(F, s=S, p0=P0, m=1500, xm=None):
    """own reference: two half-planes (logarithm kernel, joint stiffness E*), circular outline of two unit discs; width and peak only"""
    W = wform(F, s); xm = xm or min(2.2 * W + np.sqrt(30 * s), .7); dx = 2 * xm / m; x = -xm + dx * (np.arange(m) + .5); r = abs(x[:, None] - x[None]); np.fill_diagonal(r, 1.); K = -np.log(r); np.fill_diagonal(K, 1 - np.log(dx / 2)); G = 2 / (np.pi * ES) * K * dx
    h = 2 * (1 - np.sqrt(1 - x ** 2)); p = np.zeros(m); d = -6 * s
    for it in range(400):
        g = h - d + G @ p; P, dP = law(g / s); k = p0 * dP / s; r1 = p0 * P - p; Bm = np.zeros((m + 1, m + 1)); Bm[:m, :m] = np.eye(m) + k[:, None] * G; Bm[:m, m] = -k; Bm[m, :m] = dx; y = np.linalg.solve(Bm, np.r_[r1, F - dx * p.sum()]); dp, dd = y[:m], y[m]; dg = -dd + G @ dp
        al = 1.; neg = dg < 0
        if neg.any(): al = min(1., .9 * float((-g[neg] / dg[neg]).min()))
        p = p + al * dp; d += al * dd
        if al > .99 and np.abs(dg / g).max() < 1e-10: break
    return dict(load=dx * p.sum(), width=2 * np.sqrt((p * x ** 2).sum() / p.sum()), peak=p.max(), its=it + 1)
