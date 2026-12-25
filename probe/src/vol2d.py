"""2-D model: velocity = curl(psi) + sqrt(beta) * W * grad(phi) on a lattice of cubic splines.
Closed unit box (clamped splines), an immersed disc D with its own compressibility, density and viscosity.
Backward Euler, geometry frozen. Dense/sparse direct solves and a plain conjugate-gradient counter."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl
from scipy.interpolate import BSpline

def knots(n):
    return np.concatenate([[0.0] * 3, np.linspace(0, 1, n + 1), [1.0] * 3])

def _inv(d):
    out = np.zeros_like(d); m = d > 0; out[m] = 1.0 / d[m]; return out

def basis1d(n, x):
    """values, first and second derivatives of the n+3 clamped cubic B-splines at x (sparse, N x (n+3))."""
    t = knots(n); nb = n + 3
    B3 = BSpline.design_matrix(x, t, 3).tocsr()
    t1 = t[1:-1]; B2 = BSpline.design_matrix(x, t1, 2).tocsr()          # n+2 functions
    t2 = t[2:-2]; B1 = BSpline.design_matrix(x, t2, 1).tocsr()          # n+1 functions
    j = np.arange(nb)
    a = 3 * _inv(t[j + 3] - t[j]); b = 3 * _inv(t[j + 4] - t[j + 1])
    G = sp.lil_matrix((n + 2, nb))
    for k in range(nb):
        if k >= 1: G[k - 1, k] = a[k]
        if k <= n + 1: G[k, k] = -b[k]
    j = np.arange(n + 2)
    a = 2 * _inv(t1[j + 2] - t1[j]); b = 2 * _inv(t1[j + 3] - t1[j + 1])
    G2 = sp.lil_matrix((n + 1, n + 2))
    for k in range(n + 2):
        if k >= 1: G2[k - 1, k] = a[k]
        if k <= n: G2[k, k] = -b[k]
    G = G.tocsr(); G2 = G2.tocsr()
    return B3, (B2 @ G).tocsr(), (B1 @ G2 @ G).tocsr()

def _pad(B):
    B = B.tocsr(); N = B.shape[0]; cnt = np.diff(B.indptr); w = int(cnt.max())
    idx = np.zeros((N, w), dtype=np.int64); val = np.zeros((N, w))
    m = np.arange(w)[None, :] < cnt[:, None]
    idx[m] = B.indices; val[m] = B.data
    return idx, val

def op2(Bx, By, nb):
    ix, vx = _pad(Bx); iy, vy = _pad(By); N = ix.shape[0]
    cols = (ix[:, :, None] * nb + iy[:, None, :]).reshape(N, -1)
    vals = (vx[:, :, None] * vy[:, None, :]).reshape(N, -1)
    rows = np.repeat(np.arange(N), cols.shape[1])
    return sp.csr_matrix((vals.ravel(), (rows, cols.ravel())), shape=(N, nb * nb))

def derivs(n, x, y):
    nb = n + 3
    X0, X1, X2 = basis1d(n, x); Y0, Y1, Y2 = basis1d(n, y)
    return dict(P=op2(X0, Y0, nb), Px=op2(X1, Y0, nb), Py=op2(X0, Y1, nb),
                Pxx=op2(X2, Y0, nb), Pxy=op2(X1, Y1, nb), Pyy=op2(X0, Y2, nb))

def box_points(n, ng=4):
    g, w = np.polynomial.legendre.leggauss(ng)
    e = np.arange(n) / n; h = 1.0 / n
    x1 = (e[:, None] + (g[None, :] + 1) * h / 2).ravel(); w1 = np.tile(w * h / 2, n)
    X, Y = np.meshgrid(x1, x1, indexing='ij'); W = w1[:, None] * w1[None, :]
    return X.ravel(), Y.ravel(), W.ravel()

def disc_points(n, cx, cy, R, ngt=8, ngy=6):
    """quadrature inside the disc, split at every lattice line; x = cx + R sin t keeps the edge smooth."""
    gt, wt = np.polynomial.legendre.leggauss(ngt); gy, wy = np.polynomial.legendre.leggauss(ngy)
    lines = np.arange(n + 1) / n
    xs, ys, ws = [], [], []
    tb = [-np.pi / 2, np.pi / 2]
    for xl in lines:
        s = (xl - cx) / R
        if abs(s) < 1: tb.append(np.arcsin(s))
    for yl in lines:
        c = abs(yl - cy) / R
        if c < 1:
            a = np.arccos(c); tb += [a, -a]
    tb = np.unique(np.array(tb))
    for t0, t1 in zip(tb[:-1], tb[1:]):
        if t1 - t0 <= 0: continue
        t = (t0 + t1) / 2 + gt * (t1 - t0) / 2; wtt = wt * (t1 - t0) / 2
        tm = (t0 + t1) / 2; half = R * np.cos(tm)
        inside = lines[(lines > cy - half) & (lines < cy + half)]
        x = cx + R * np.sin(t); hw = R * np.cos(t)
        lo = [cy - hw] + [np.full(ngt, v) for v in inside]
        hi = [np.full(ngt, v) for v in inside] + [cy + hw]
        for a, b in zip(lo, hi):
            yy = (a[:, None] + b[:, None]) / 2 + gy[None, :] * (b - a)[:, None] / 2
            ww = (wtt * hw)[:, None] * wy[None, :] * (b - a)[:, None] / 2
            xs.append(np.repeat(x, ngy)); ys.append(yy.ravel()); ws.append(ww.ravel())
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(ws)

def psi_sel(n):
    nb = n + 3; k = np.arange(2, nb - 2)
    return (k[:, None] * nb + k[None, :]).ravel()

class Model:
    """mode: 'T' scalar phi (split), 'V' lattice vector, 'N' no volume part."""
    def __init__(self, n, cx, cy, R, mode='T'):
        self.n, self.cx, self.cy, self.R, self.mode = n, cx, cy, R, mode
        nb = n + 3; sel = psi_sel(n); self.npsi = len(sel)
        xb, yb, wb = box_points(n); d = derivs(n, xb, yb)
        Ub = sp.vstack([d['Py'][:, sel], -d['Px'][:, sel]]).tocsr()
        Eb = sp.vstack([d['Pxy'][:, sel], -d['Pxy'][:, sel], (d['Pyy'][:, sel] - d['Pxx'][:, sel]) / np.sqrt(2)]).tocsr()
        self.pb = (xb, yb, wb); self.Ub = Ub
        self.Mb = (Ub.T @ sp.diags(np.tile(wb, 2)) @ Ub).tocsr(); self.Eb = (Eb.T @ sp.diags(np.tile(wb, 3)) @ Eb).tocsr()
        x, y, w = disc_points(n, cx, cy, R); self.pd = (x, y, w); d = derivs(n, x, y)
        Up = sp.vstack([d['Py'][:, sel], -d['Px'][:, sel]])
        Ep = sp.vstack([d['Pxy'][:, sel], -d['Pxy'][:, sel], (d['Pyy'][:, sel] - d['Pxx'][:, sel]) / np.sqrt(2)])
        N = len(x); Z = sp.csr_matrix((N, 0))
        if mode != 'N':
            Wt = sp.diags((R * R - (x - cx) ** 2 - (y - cy) ** 2) / (2 * R))
            Wx = sp.diags(-(x - cx) / R); Wy = sp.diags(-(y - cy) / R)
            if mode == 'T':
                Vx = Wt @ d['Px']; Vy = Wt @ d['Py']
                Exx = Wx @ d['Px'] + Wt @ d['Pxx']; Eyy = Wy @ d['Py'] + Wt @ d['Pyy']
                Exy = (Wy @ d['Px'] + Wx @ d['Py']) / 2 + Wt @ d['Pxy']
                alive = np.unique(sp.vstack([Vx, Vy]).tocoo().col[np.abs(sp.vstack([Vx, Vy]).tocoo().data) > 0])
                dg = np.asarray((Vx.multiply(Vx) + Vy.multiply(Vy)).T @ w).ravel()[alive]
                pin = alive[np.argmax(dg)]; alive = alive[alive != pin]        # gauge: a constant phi gives no velocity
                cut = lambda A: A.tocsc()[:, alive]
                Vx, Vy, Exx, Eyy, Exy = map(cut, (Vx, Vy, Exx, Eyy, Exy))
            else:
                WP = Wt @ d['P']; alive = np.unique(WP.tocoo().col[np.abs(WP.tocoo().data) > 0])
                cut = lambda A: A.tocsc()[:, alive]
                WP = cut(WP); Ax = cut(Wx @ d['P'] + Wt @ d['Px']); Ay = cut(Wy @ d['P'] + Wt @ d['Py'])
                O = sp.csc_matrix(WP.shape)
                Vx = sp.hstack([WP, O]); Vy = sp.hstack([O, WP])
                Exx = sp.hstack([Ax, O]); Eyy = sp.hstack([O, Ay]); Exy = sp.hstack([Ay, Ax]) / 2
            Uz = sp.vstack([Vx, Vy]); Ez = sp.vstack([Exx, Eyy, np.sqrt(2) * Exy]); Dz = (Exx + Eyy)
        else:
            Uz = sp.csr_matrix((2 * N, 0)); Ez = sp.csr_matrix((3 * N, 0)); Dz = Z
        self.nz = Uz.shape[1]; self.N = self.npsi + self.nz
        U = sp.hstack([Up, Uz]).tocsr(); E = sp.hstack([Ep, Ez]).tocsr()
        Dv = sp.hstack([sp.csr_matrix((N, self.npsi)), Dz]).tocsr()
        self.Ud = U; self.wd = w
        self.Md = (U.T @ sp.diags(np.tile(w, 2)) @ U).tocsr(); self.Ed = (E.T @ sp.diags(np.tile(w, 3)) @ E).tocsr()
        self.K = (Dv.T @ sp.diags(w) @ Dv).tocsr()
        self.pp = sp.diags(np.concatenate([np.ones(self.npsi), np.zeros(self.nz)]))   # psi-psi projector

    def _padb(self, A):
        return sp.bmat([[A, None], [None, sp.csr_matrix((self.nz, self.nz))]]).tocsr() if self.nz else A

    def mats(self, rho_f=1.0, rho_d=1.0, mu_f=1.0, mu_d=1.0):
        Mdpp = self.pp @ self.Md @ self.pp; Edpp = self.pp @ self.Ed @ self.pp
        Mass = rho_f * self._padb(self.Mb) + rho_d * self.Md - rho_f * Mdpp
        Visc = mu_f * self._padb(self.Eb) + mu_d * self.Ed - mu_f * Edpp
        return Mass.tocsr(), Visc.tocsr()

    def scale(self, beta):
        return sp.diags(np.concatenate([np.ones(self.npsi), np.full(self.nz, np.sqrt(beta))]))

    def load_box(self, fx, fy):
        x, y, w = self.pb
        l = self.Ub.T @ np.concatenate([w * fx(x, y), w * fy(x, y)])
        return np.concatenate([l, np.zeros(self.nz)])

    def load_disc(self, fx, fy):
        x, y, w = self.pd
        return self.Ud.T @ np.concatenate([w * fx(x, y), w * fy(x, y)])

def pcg(H, b, prec=None, tol=1e-10, maxit=20000):
    x = np.zeros_like(b); r = b.copy(); z = prec(r) if prec else r; p = z.copy(); rz = r @ z; rz0 = rz
    if rz0 == 0: return x, 0
    for k in range(1, maxit + 1):
        Hp = H @ p; a = rz / (p @ Hp); x += a * p; r -= a * Hp
        z = prec(r) if prec else r; rz1 = r @ z
        if rz1 <= tol * tol * rz0: return x, k
        p = z + (rz1 / rz) * p; rz = rz1
    return x, maxit

def jac(H):
    d = 1.0 / np.sqrt(H.diagonal()); D = sp.diags(d)
    return (D @ H @ D).tocsr(), d
