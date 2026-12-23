"""BUILD-M: the merged form in 2-D for moving bodies and materials.  u = sum_b share_b E_b + w_hat s;  Q2 lattice s;  rows n(1,x,y) per cell and material.

Faces are given by closed-form distances d_k (>0 in the fluid) with unit gradients.  Phi_p = sum d_k^-p.
  w_hat = n / (1 + l Phi_1),  n = 1 + 6 l^2 G^2,  G = (Phi_1^2 - Phi_2)/(2 Phi_1),  share_k = d_k^-1 / Phi_1.
SPD solves only in the implicit step (proximal iteration on the volume rows); transport is a skew, non-symmetric solve outside it.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spl

GL = {n: np.polynomial.legendre.leggauss(n) for n in range(1, 41)}


# ---------------------------------------------------------------- faces
class Seg:
    """thickened segment (half length a, radius t) at centre c, angle th; a = 0 is a disc.  Rigid."""
    nb = 3
    def __init__(s, a, t, c, th=0.0): s.a, s.t, s.c, s.th = a, t, np.array(c, float), th
    def at(s, c, th): return Seg(s.a, s.t, c, th)
    def dist(s, x):
        e = np.array([np.cos(s.th), np.sin(s.th)]); r = x - s.c; p = np.clip(r @ e, -s.a, s.a); q = r - p[:, None] * e; m = np.hypot(q[:, 0], q[:, 1])
        return m - s.t, q / np.maximum(m, 1e-300)[:, None]
    def swapped(s): return Seg(s.a, s.t, s.c[::-1], np.pi / 2 - s.th)              # mirror image with x and y exchanged
    def area(s): return np.pi * s.t ** 2 + 4 * s.a * s.t
    def inertia(s):                                                        # polar second moment of area about c
        a, t = s.a, s.t; rect = 4 * a * t * (a * a + t * t) / 3; hc = np.pi * t * t / 2; xb = 4 * t / (3 * np.pi)
        return rect + 2 * (hc * t * t / 2 - hc * xb ** 2 + hc * (a + xb) ** 2)
    def basis(s, x):                                                       # rigid field, 3 columns: value (N,2,3), gradient (N,2,2,3)
        r = x - s.c; V = np.zeros((len(x), 2, 3)); V[:, 0, 0] = V[:, 1, 1] = 1; V[:, 0, 2] = -r[:, 1]; V[:, 1, 2] = r[:, 0]
        g = np.zeros((2, 2, 3)); g[0, 1, 2] = -1; g[1, 0, 2] = 1; return V, np.broadcast_to(g, (len(x), 2, 2, 3))
    def vcut(s, x):
        """y of the two crossings of the vertical line at x (arrays), nan if none.  The body is convex."""
        e = np.array([np.cos(s.th), np.sin(s.th)]); lo, hi = np.full(x.shape, np.inf), np.full(x.shape, -np.inf)
        for sg in (-1, 1):                                                 # end discs
            p = s.c + sg * s.a * e; q = s.t ** 2 - (x - p[0]) ** 2; m = q > 0; r = np.sqrt(np.where(m, q, 0)); lo = np.where(m, np.minimum(lo, p[1] - r), lo); hi = np.where(m, np.maximum(hi, p[1] + r), hi)
        if s.a > 0 and abs(e[0]) > 1e-14:                                    # flat sides
            for sg in (-1, 1):
                o = s.c + sg * s.t * np.array([-e[1], e[0]]); u = (x - o[0]) / e[0]; m = np.abs(u) <= s.a; y = o[1] + u * e[1]
                lo = np.where(m, np.minimum(lo, y), lo); hi = np.where(m, np.maximum(hi, y), hi)
        return np.where(np.isfinite(lo), lo, np.nan), np.where(np.isfinite(hi), hi, np.nan)
    def xbreaks(s, ys):
        """x where the curve meets the horizontal lines ys, its x extremes and its line/arc joints"""
        e = np.array([np.cos(s.th), np.sin(s.th)]); nn = np.array([-e[1], e[0]]); out = [s.c[0] - s.a * abs(e[0]) - s.t, s.c[0] + s.a * abs(e[0]) + s.t]
        for sg in (-1, 1):
            p = s.c + sg * s.a * e; q = s.t ** 2 - (ys - p[1]) ** 2; r = np.sqrt(q[q > 0]); out += [*(p[0] - r), *(p[0] + r)]
            if s.a > 0:
                o = s.c + sg * s.t * nn; out += [o[0] - s.a * e[0], o[0] + s.a * e[0]]
                if abs(e[1]) > 1e-14: u = (ys - o[1]) / e[1]; u = u[np.abs(u) <= s.a]; out += [*(o[0] + u * e[0])]
        return np.array(out)


class Ell:
    """ellipse, semi-axes a, b along x, y, prescribed straining: basis = the three rigid fields and the strain field (x, -y)"""
    nb = 4
    def __init__(s, c, a, b): s.c, s.a, s.b = np.array(c, float), a, b
    c0 = th = None
    def at(s, c, th): return s
    def dist(s, x):
        X = x - s.c; u, v = np.abs(X[:, 0]), np.abs(X[:, 1]); lo, hi = np.zeros(len(x)), np.full(len(x), np.pi / 2)
        for _ in range(54): t = .5 * (lo + hi); g = (s.b ** 2 - s.a ** 2) * np.sin(t) * np.cos(t) + s.a * u * np.sin(t) - s.b * v * np.cos(t) > 0; hi = np.where(g, t, hi); lo = np.where(g, lo, t)
        n = np.stack([np.cos(t) / s.a, np.sin(t) / s.b], 1); n /= np.hypot(*n.T)[:, None]; d = (u - s.a * np.cos(t)) * n[:, 0] + (v - s.b * np.sin(t)) * n[:, 1]; return d, n * np.where(X < 0, -1., 1.)
    def basis(s, x):
        r = x - s.c; V = np.zeros((len(x), 2, 4)); V[:, 0, 0] = V[:, 1, 1] = 1; V[:, 0, 2] = -r[:, 1]; V[:, 1, 2] = r[:, 0]; V[:, 0, 3] = r[:, 0]; V[:, 1, 3] = -r[:, 1]; g = np.zeros((2, 2, 4)); g[0, 1, 2] = -1; g[1, 0, 2] = 1; g[0, 0, 3] = 1; g[1, 1, 3] = -1; return V, np.broadcast_to(g, (len(x), 2, 2, 4))
    def swapped(s): return Ell(s.c[::-1], s.b, s.a)
    def vcut(s, x): q = 1 - ((x - s.c[0]) / s.a) ** 2; r = s.b * np.sqrt(np.where(q > 0, q, np.nan)); return s.c[1] - r, s.c[1] + r
    def xbreaks(s, ys): q = 1 - ((ys - s.c[1]) / s.b) ** 2; r = s.a * np.sqrt(q[q > 0]); return np.concatenate([s.c[0] - r, s.c[0] + r, [s.c[0] - s.a, s.c[0] + s.a]])


class Lattice:
    def __init__(s, x0, x1, y0, y1, h, ox, oy, pad=1):
        s.h = h; s.i0 = int(np.floor(x0 / h - ox)) - pad; s.j0 = int(np.floor(y0 / h - oy)) - pad
        s.nx = int(np.ceil(x1 / h - ox)) + pad - s.i0; s.ny = int(np.ceil(y1 / h - oy)) + pad - s.j0
        s.X0, s.Y0 = h * (s.i0 + ox), h * (s.j0 + oy); s.xl = s.X0 + h * np.arange(s.nx + 1); s.yl = s.Y0 + h * np.arange(s.ny + 1); s.nn = (2 * s.nx + 1) * (2 * s.ny + 1)
    def basis(s, x):
        a, b = (x[:, 0] - s.X0) / s.h, (x[:, 1] - s.Y0) / s.h; i = np.clip(np.floor(a).astype(int), 0, s.nx - 1); j = np.clip(np.floor(b).astype(int), 0, s.ny - 1); a, b = a - i, b - j
        f = lambda t: (np.stack([(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)], 1), np.stack([4 * t - 3, 4 - 8 * t, 4 * t - 1], 1) / s.h)
        (A, dA), (B, dB) = f(a), f(b); q = lambda P, Q: (P[:, :, None] * Q[:, None, :]).reshape(len(a), 9)
        idx = ((2 * i[:, None, None] + np.arange(3)[None, :, None]) * (2 * s.ny + 1) + 2 * j[:, None, None] + np.arange(3)[None, None, :]).reshape(len(a), 9)
        return idx, q(A, B), q(dA, B), q(A, dB), i * s.ny + j, np.stack([a - .5, b - .5], 1)


def quad(L, box, curves, nq=5, nc=7):
    """points and weights over the box, cells cut by lattice lines, the box's sides and every curve (columns; cosine-graded panels in x on cut columns)"""
    x0, x1, y0, y1 = box; g, w = GL[nq]; gc, wc = GL[nc]; pts, wts = [], []
    xe = np.unique(np.concatenate([[x0, x1], L.xl[(L.xl > x0 + 1e-13) & (L.xl < x1 - 1e-13)]])); ye = np.unique(np.concatenate([[y0, y1], L.yl[(L.yl > y0 + 1e-13) & (L.yl < y1 - 1e-13)]]))
    ya, yb = ye[:-1], ye[1:]; Y = (ya + yb)[:, None] / 2 + (yb - ya)[:, None] / 2 * g; WY = (yb - ya)[:, None] / 2 * w; br = [c.xbreaks(ye) for c in curves]
    for a, b in zip(xe[:-1], xe[1:]):
        full = np.ones(len(ya), bool); touched = [q for q, c in zip(br, curves) if q.min() < b and q.max() > a]
        if touched:
            z = np.concatenate(touched); z = np.unique(np.concatenate([[a, b], z[(z > a) & (z < b)]])); z = z[np.concatenate([[True], np.diff(z) > 1e-13])]
            za, zb = z[:-1, None], z[1:, None]; t = (gc + 1) / 2; xs = (za + (zb - za) * (1 - np.cos(np.pi * t)) / 2).ravel(); wx = ((zb - za) * np.pi / 4 * np.sin(np.pi * t) * wc).ravel()
            C = np.stack([q for c in curves for q in c.vcut(xs)], 1)           # crossings
            lo, hi = np.nanmin(np.where(np.isnan(C), np.inf, C)), np.nanmax(np.where(np.isnan(C), -np.inf, C)); ends = np.concatenate([np.ravel(c.vcut(np.array([v]))) for c in curves for v in (a, b)]); ends = ends[~np.isnan(ends)]
            if len(ends): lo, hi = min(lo, ends.min()), max(hi, ends.max())
            cut = np.zeros(len(ya), bool); J = np.searchsorted(ye, C[~np.isnan(C)]) - 1; cut[np.clip(J, 0, len(ya) - 1)] = True
            jj = np.flatnonzero(cut); full = ~cut
            for j in jj:                                                     # each cut cell of the column: intervals in y at each x
                E = np.sort(np.concatenate([np.full((len(xs), 1), ya[j]), np.clip(np.where(np.isnan(C), ya[j], C), ya[j], yb[j]), np.full((len(xs), 1), yb[j])], 1), 1)
                ea, eb = E[:, :-1], E[:, 1:]; m = eb - ea > 1e-14; I, K = np.nonzero(m); A, B = ea[I, K], eb[I, K]
                yy = (A + B)[:, None] / 2 + (B - A)[:, None] / 2 * gc; pts.append(np.stack([np.repeat(xs[I], nc), yy.ravel()], 1)); wts.append(((B - A)[:, None] / 2 * wc * wx[I][:, None]).ravel())
        xs = (a + b) / 2 + (b - a) / 2 * g; wx = (b - a) / 2 * w; YY, WW = Y[full], WY[full]
        pts.append(np.stack([np.tile(np.repeat(xs, nq), len(YY)), np.repeat(YY, nq, 0).ravel() if False else np.broadcast_to(YY[:, None, :], (len(YY), nq, nq)).ravel()], 1)); wts.append((WW[:, None, :] * wx[None, :, None]).ravel())
    return np.concatenate(pts), np.concatenate(wts)


class Space:
    """the velocity space at one instant: lattice, box walls (sides that prescribe velocity), bodies"""
    def __init__(s, L, box, sides, bodies, Vw=(0., 0.), ell=1.0, film=True):
        s.L, s.box, s.sides, s.bodies, s.Vw, s.ell, s.film = L, box, sides, bodies, np.array(Vw, float), ell, film; s.of = np.cumsum([0] + [b.nb for b in bodies]); s.nU = int(s.of[-1]); s.n = 2 * L.nn + s.nU; s.nn0, s.ridge = L.nn, None
    def fields(s, x):
        """per point: mat (-1 fluid, b inside body b, -2 outside the box), w_hat, its gradient, n, shares' part T (N,2,nU), dT (N,2,2,nU), wall value (N,2), its gradient"""
        N = len(x); x0, x1, y0, y1 = s.box; D = []; Gd = []; own = []
        for k, (d, g) in dict(left=(x[:, 0] - x0, (1, 0)), right=(x1 - x[:, 0], (-1, 0)), bottom=(x[:, 1] - y0, (0, 1)), top=(y1 - x[:, 1], (0, -1))).items():
            if k in s.sides: D.append(d); Gd.append(np.broadcast_to(np.array(g, float), (N, 2))); own.append(-1)
        mat = np.full(N, -1)
        for b, B in enumerate(s.bodies): d, g = B.dist(x); D.append(d); Gd.append(g); own.append(b); mat[d < 0] = b
        out = (x[:, 0] < x0) | (x[:, 0] > x1) | (x[:, 1] < y0) | (x[:, 1] > y1); out |= (np.array(D) == 0).sum(0) > 1; mat[out] = -2; f = mat == -1      # a point exactly where two faces meet is a face point: it takes the walls' velocity
        # The formulas multiplied through by the distance e = d_m of the nearest face (any m gives the same values): with S, S2 = sums of 1/d_j, 1/d_j^2 over the OTHER faces and
        # Q = 1 + e S:  w = e/Q,  G = (S + e (S^2 - S2)/2)/Q,  share_m = 1/Q,  share_j = (e/d_j)/Q.  At a face (e = 0) these ARE the limits: w_hat = 0, share_m = 1, grad w_hat = n g_m / l.
        D = np.where(f, np.array(D), 1.0); Gd = np.array(Gd); mm = D.argmin(0); q_ = np.arange(N); e, ge = D[mm, q_], Gd[mm, q_]; l = s.ell; iD = 1 / np.where(np.arange(len(D))[:, None] == mm, np.inf, D)
        S, S2 = iD.sum(0), (iD ** 2).sum(0); dS, dS2 = -np.einsum('kq,kqi->qi', iD ** 2, Gd), -2 * np.einsum('kq,kqi->qi', iD ** 3, Gd); Q = 1 + e * S; dQ = ge * S[:, None] + e[:, None] * dS; pr = (S * S - S2) / 2
        G = (S + e * pr) / Q; dG = (dS + ge * pr[:, None] + e[:, None] * (S[:, None] * dS - dS2 / 2) - G[:, None] * dQ) / Q[:, None]
        n = 1 + 6 * l * l * G * G * s.film; dn = 12 * l * l * G[:, None] * dG * s.film; R_ = e + l * Q; wh = n * e / R_; dwh = dn * (e / R_)[:, None] + (n / R_)[:, None] * (ge - (e / R_)[:, None] * (ge + l * dQ))
        T, dT = np.zeros((N, 2, s.nU)), np.zeros((N, 2, 2, s.nU)); wv, dwv = np.zeros((N, 2)), np.zeros((N, 2, 2))
        for k, b in enumerate(own):
            near = mm == k; r_ = np.where(near, 1, e * iD[k]); sh = r_ / Q; dr = np.where(near[:, None], 0, iD[k][:, None] * ge - (e * iD[k] ** 2)[:, None] * Gd[k]); dsh = (dr - sh[:, None] * dQ) / Q[:, None]
            if b < 0:
                if s.Vw.any(): wv += np.where(f, sh, 0)[:, None] * s.Vw; dwv += np.where(f[:, None], dsh, 0)[:, None, :] * s.Vw[None, :, None]
            else:
                sh = np.where(mat == b, 1., np.where(f, sh, 0)); dsh = np.where(f[:, None], dsh, 0); V, gV = s.bodies[b].basis(x)
                T[:, :, s.of[b]:s.of[b + 1]] += sh[:, None, None] * V; dT[:, :, :, s.of[b]:s.of[b + 1]] += sh[:, None, None, None] * gV + V[:, :, None, :] * dsh[:, None, :, None]
        wv[out] = s.Vw; wh = np.where(f, wh, 0); dwh = np.where(f[:, None], dwh, 0); return mat, wh, dwh, n, T, dT, wv, dwv
    def ops(s, x, wq=None):
        o = Ops(); o.S, o.x, o.w = s, x, wq; o.mat, wh, dwh, o.nf, o.T, o.dT, o.wv, o.dwv = s.fields(x); idx, p, px, py, o.cell, o.loc = s.L.basis(x)
        o.wh, o.dwh = wh, dwh
        f = np.flatnonzero(o.mat == -1); ptr = np.zeros(len(x) + 1, int); ptr[1:] = np.cumsum((o.mat == -1) * 9); J = idx[f].ravel()
        mk = lambda v: sp.csr_matrix((v[f].ravel(), J, ptr), (len(x), s.nn0)); o.X0, o.Xx, o.Xy = mk(wh[:, None] * p), mk(wh[:, None] * px + dwh[:, :1] * p), mk(wh[:, None] * py + dwh[:, 1:] * p)
        if s.ridge is not None: o.X0, o.Xx, o.Xy = [sp.hstack([M, z], format='csr') for M, z in zip((o.X0, o.Xx, o.Xy), s.ridge(x, wh, dwh))]
        return o


class Ops:
    def fluxform(o, curves, ng):
        """a copy whose gradients have, on every cell (lattice cell within the box), the mean given by the edge integral of the function; both neighbours use the same edge points"""
        S, L = o.S, o.S.L; x0, x1, y0, y1 = S.box; g, w = GL[ng]; nc = L.nx * L.ny; f = object.__new__(Ops); f.__dict__.update(o.__dict__); inv = np.zeros(nc); ar = np.bincount(o.cell, o.w, nc); inv[ar > 0] = 1 / ar[ar > 0]; Pc = sp.csr_matrix((np.ones(len(o.x)), o.cell, np.arange(len(o.x) + 1)), (len(o.x), nc)); out = []
        for ax in (0, 1):                                                     # lines normal to axis ax
            ln, tl = (L.xl, L.yl) if ax == 0 else (L.yl, L.xl); a0, a1, b0, b1 = (x0, x1, y0, y1) if ax == 0 else (y0, y1, x0, x1); n0 = L.nx if ax == 0 else L.ny
            i0, i1 = np.searchsorted(ln, a0, 'right') - 1, np.searchsorted(ln, a1, 'left') - 1; pos = np.concatenate([[a0], ln[i0 + 1:i1 + 1], [a1]])                       # cells i0..i1 between pos
            tt = np.concatenate([[b0], tl[(tl > b0 + 1e-13) & (tl < b1 - 1e-13)], [b1]]); cs = [c if ax == 0 else c.swapped() for c in curves]; C = np.concatenate([np.stack(c.vcut(pos), 1) for c in cs], 1) if cs else np.zeros((len(pos), 0))
            X, W, K = [], [], []
            for k, p in enumerate(pos):
                br = np.unique(np.concatenate([tt, C[k][~np.isnan(C[k])]])); br = br[(br >= b0) & (br <= b1)]; br = br[np.concatenate([[True], np.diff(br) > 1e-13])]; a, b = br[:-1, None], br[1:, None]; y = ((a + b) / 2 + (b - a) / 2 * g).ravel(); X.append(np.stack([np.full(len(y), p), y] if ax == 0 else [y, np.full(len(y), p)], 1)); W.append(((b - a) / 2 * w).ravel()); K.append(np.full(len(y), k))
            X, W, K = np.concatenate(X), np.concatenate(W), np.concatenate(K); oe = S.ops(X, W); tj = np.clip(np.searchsorted(tl, X[:, 1 - ax], 'right') - 1, 0, len(tl) - 2); cid = lambda i: i * L.ny + tj if ax == 0 else tj * L.ny + i
            lo, hi = K < len(pos) - 1, K > 0; q = np.arange(len(W)); E = sp.csr_matrix((np.r_[W[hi], -W[lo]], (np.r_[cid(i0 + K - 1)[hi], cid(i0 + K)[lo]], np.r_[q[hi], q[lo]])), (nc, len(W))); D = sp.diags(inv); w0 = Pc.T @ sp.diags(o.w); Xa = o.Xx if ax == 0 else o.Xy
            out.append((Xa + Pc @ (D @ (E @ oe.X0 - w0 @ Xa)), o.dT[:, :, ax] + (Pc @ (D @ (E @ oe.T.reshape(len(W), -1) - w0 @ o.dT[:, :, ax].reshape(len(o.x), -1)))).reshape(o.T.shape), o.dwv[:, :, ax] + Pc @ (D @ (E @ oe.wv - w0 @ o.dwv[:, :, ax]))))
        f.Xx, f.Xy = out[0][0].tocsr(), out[1][0].tocsr(); f.dT = np.stack([out[0][1], out[1][1]], 2); f.dwv = np.stack([out[0][2], out[1][2]], 2); return f
    def val(o, a):
        k = o.S.L.nn; return np.stack([o.X0 @ a[:k], o.X0 @ a[k:2 * k]], 1) + o.T @ a[2 * k:] + o.wv
    def grad(o, a):                                                           # (N, comp, dir)
        k = o.S.L.nn; g = np.stack([np.stack([o.Xx @ a[:k], o.Xy @ a[:k]], 1), np.stack([o.Xx @ a[k:2 * k], o.Xy @ a[k:2 * k]], 1)], 1); return g + o.dT @ a[2 * k:] + o.dwv
    def tval(o, f):                                                           # int f . test (f already without weights)
        F = o.w[:, None] * f; return np.concatenate([o.X0.T @ F[:, 0], o.X0.T @ F[:, 1], np.einsum('qik,qi->k', o.T, F)])
    def tgrad(o, f):                                                          # int f_ij d_j test_i
        F = o.w[:, None, None] * f; return np.concatenate([o.Xx.T @ F[:, 0, 0] + o.Xy.T @ F[:, 0, 1], o.Xx.T @ F[:, 1, 0] + o.Xy.T @ F[:, 1, 1], np.einsum('qijk,qij->k', o.dT, F)])
    def _w(o, A, c): B = A.copy(); B.data = B.data * np.repeat(c, np.diff(A.indptr)); return B
    def _full(o, xx, xy, yx, yy, sT, Ts, TT):
        k = o.S.L.nn; sT, Ts = sp.csr_matrix(sT), sp.csr_matrix(Ts); return sp.bmat([[xx, xy, sT[:k]], [yx, yy, sT[k:]], [Ts[:, :k], Ts[:, k:], sp.csr_matrix(TT)]], format='csr')
    def mass(o, rho):
        c = o.w * rho; m = o.X0.T @ o._w(o.X0, c); T = o.T * c[:, None, None]; sT = np.concatenate([o.X0.T @ T[:, 0], o.X0.T @ T[:, 1]]); return o._full(m, None, None, m, sT, sT.T, np.einsum('qik,qil->kl', o.T, T))
    def visc(o, mu):                                                          # 2 mu D : D
        c = o.w * mu; a, b = o._w(o.Xx, c), o._w(o.Xy, c); xx, yy, xy = o.Xx.T @ a, o.Xy.T @ b, o.Xy.T @ a
        S = (o.dT + o.dT.transpose(0, 2, 1, 3)) * c[:, None, None, None]; sT = np.concatenate([o.Xx.T @ S[:, 0, 0] + o.Xy.T @ S[:, 0, 1], o.Xx.T @ S[:, 1, 0] + o.Xy.T @ S[:, 1, 1]])
        return o._full(2 * xx + yy, xy, xy.T, 2 * yy + xx, sT, sT.T, np.einsum('qijk,qijl->kl', o.dT, S))
    def skew(o, rho, u):                                                      # N[test, trial] = rho/2 [ (u.grad trial, test) - (u.grad test, trial) ]
        c = o.w * rho / 2; A = o._w(o.Xx, c * u[:, 0]) + o._w(o.Xy, c * u[:, 1]); n = o.X0.T @ A; n = n - n.T; G = np.einsum('qijk,qj->qik', o.dT, u) * c[:, None, None]; T = o.T
        sT = np.concatenate([o.X0.T @ G[:, i] - A.T @ T[:, i] for i in (0, 1)]); TT = np.einsum('qik,qil->kl', T, G); return o._full(n, None, None, n, sT, -sT.T, TT - TT.T)
    def rows(o, lab=None, kind='m'):
        """volume rows  int q div u  for the pressure functions q.  'm': 1, x, y per cell and material, plus one continuous n psi_j a lattice vertex and material (psi_j the bilinear hat).  'n': the first design's n(1, x, y).  Returns B, row masses, wall part; o.P holds int q (.) for the callers"""
        f = o.mat == -1; I = np.flatnonzero(f); L = o.S.L; lab = np.zeros(len(o.x), int) if lab is None else lab; uq, inv = np.unique((o.cell * 2 + lab)[f], return_inverse=True); fac = o.nf[f] if kind == 'n' else np.ones(len(I))
        v = [fac, fac * o.loc[f, 0], fac * o.loc[f, 1]]; r = [3 * inv + k for k in range(3)]; nr = 3 * len(uq)
        if kind[0] == 'm':                                                # vertex rows split by material (F0, 02:25).  'mshared', 'mf' (none in the solid): diagnosis only
            ci, cj = np.divmod(o.cell[f], L.ny); hats = []
            for a in (0, 1):
                for b in (0, 1): hats.append((ci + a) * (L.ny + 1) + cj + b); v.append(o.nf[f] * (.5 + (2 * a - 1) * o.loc[f, 0]) * (.5 + (2 * b - 1) * o.loc[f, 1]))
            hats = [2 * z + (lab[f] if kind != 'mshared' else 0) for z in hats]; v[3:] = [z * (lab[f] == 0) if kind == 'mf' else z for z in v[3:]]; _, hv = np.unique(np.concatenate(hats), return_inverse=True); r.append(nr + hv); nr += hv.max() + 1
        Pv = sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.tile(I, len(v)))), (nr, len(o.x))); o.Pv, W = Pv, sp.diags(o.w); o.P = P = Pv @ W; m = np.asarray(Pv.power(2) @ o.w).ravel(); dv = np.einsum('qiik->qk', o.dT)
        return sp.hstack([P @ o.Xx, P @ o.Xy, sp.csr_matrix(P @ dv)], format='csr'), m, P @ (o.dwv[:, 0, 0] + o.dwv[:, 1, 1])
    def comp(o, c): return (o.Pv @ sp.diags(o.w * c) @ o.Pv.T).tocsr()          # compliance int c q_i q_j, c per point


class SPD:
    """minimise 1/2 a A a - f a  subject to  B a = b  (with a compliance matrix C >= 0:  B a - C p = b), by a proximal iteration; every matrix solved is SPD.
    Prox metric 1/r."""
    def __init__(s, A, B, m, comp=None, r=1e6, eps=1e-13, free=None):
        s.n = A.shape[0]; s.ok = np.zeros(s.n, bool); d = A.diagonal(); s.ok[d > 0] = True
        if free is not None: s.ok &= free
        s.A, s.i = A, np.flatnonzero(s.ok); k = m > 0; s.sr = np.where(k, 1 / np.sqrt(np.where(k, m, 1)), 0); s.B = (sp.diags(s.sr) @ B).tocsr(); s.Bi = s.B[:, s.i]; s.eps, s.r = eps, r
        s.T = sp.identity(len(m), format='csr') * r; s.C = None                  # T = (C + 1/r)^-1, exactly: a small dense inverse over the compliant rows (2-D only; metric D = 1/r)
        if comp is not None and comp.nnz:
            s.C = (sp.diags(s.sr) @ comp @ sp.diags(s.sr)).tocsr(); c = np.flatnonzero(s.C.diagonal() > 0); L_ = np.linalg.inv(np.linalg.cholesky(s.C[c][:, c].toarray() + np.eye(len(c)) / r)); d_ = np.full(len(m), r * 1.); d_[c] = 0; Z = sp.csr_matrix((np.ones(len(c)), (c, np.arange(len(c)))), (len(m), len(c))); s.T = (sp.diags(d_) + Z @ sp.csr_matrix(L_.T @ L_) @ Z.T).tocsr()
        H = A[s.i][:, s.i] + s.Bi.T @ (s.T @ s.Bi); s.D = 1 / np.sqrt(H.diagonal()); Hs = sp.diags(s.D) @ H @ sp.diags(s.D) + eps * sp.eye(len(s.i)); s.H = H
        s.lu = spl.splu(Hs.tocsc(), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.0, options=dict(SymmetricMode=True))
        s.minpiv = s.lu.U.diagonal().min(); s.spd = bool(s.minpiv > 0 and (s.lu.perm_r == s.lu.perm_c).all())
    def hsolve(s, g, tol=1e-13):
        z = s.D * s.lu.solve(s.D * g)                                          # eps I taken out by iteration
        for _ in range(3):
            e = g - s.H @ z
            if np.abs(s.D * e).max() < tol * np.abs(s.D * g).max(): break
            z += s.D * s.lu.solve(s.D * e)
        return z
    def solve(s, f, b, a0=None, p=None, tol=1e-7, maxit=200):
        a = np.zeros(s.n) if a0 is None else a0.copy(); fx = a.copy(); fx[s.i] = 0; g = f[s.i] - (s.A @ fx)[s.i]; b = s.sr * b - s.B @ fx; p = np.zeros(len(b)) if p is None else p.copy(); s.hist = []
        # prox map p -> q(p) is affine with a symmetric contraction J; conjugate gradients on (I - J) p = q(0): one solve of H a step, same fixed point
        r = s.r
        def Q(p, on): y = s.T @ (p / r - b * on); z = s.hsolve(g * on - s.Bi.T @ y); return y + s.T @ (s.Bi @ z), z
        e = Q(p, 1)[0] - p; d = e.copy(); ee = e @ e; k = 0; s.hist = [np.abs(e).max()]
        while s.hist[-1] > tol * max(np.abs(p).max(), s.hist[-1] * (k == 0)) and k < maxit:
            Kd = d - Q(d, 0)[0]; al = ee / (d @ Kd); p += al * d; e -= al * Kd; e2 = e @ e; d = e + e2 / ee * d; ee = e2; k += 1; s.hist.append(np.abs(e).max())
        q, z = Q(p, 1); s.sweeps = k + 1; a[s.i] = z; s.p = q; c = s.Bi @ z - b - (s.C @ q if s.C is not None else 0); s.res = [float(np.abs(c).max() / max((abs(s.Bi) @ np.abs(z)).max(), 1e-300))]; return a
