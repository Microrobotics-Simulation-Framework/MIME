"""A soft block in water, potential form on a fade of two grids. The body's grid: straight triangles, each split in three (hct.py), so the slope is continuous though the map is only continuous. In the block the grid's corners are the matter's own places (inner points: the middle of the three corners, everywhere);
in the coat a corner = best straight map of the block + (offset of the nearest skin corner) x (straight fall to 0). Room: cubic splines. Fade and its cut sums as in two.py's box.
Block: places quadratic on the split triangles, moved by the water's speed at its nodes; energy G/2 (|F|^2 - 2 det F) + aug G/2 (det F - 1)^2. Step: stage 1 moving and carrying (skew), stage 2 a middle part (1-e) dt and a part e dt with inertia backward and a loss on the stretching speed only.
python sps.py CASE OUT cell=.4 dt=.05 [h0=.03 g=.6 coat=.5 e=.25 Gx=1 aug=16 nq=3 gp=5 G= T=]"""
import sys, json, time, resource, numpy as np, scipy.sparse as sp
from two import Two, Spl, GX, factor, split, smooth, grade
from hct import bez, plain, slopes, table, basis, conical
I2 = np.eye(2); rot = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]); S_ = np.array([[1., .2], [0., 1.]]); EPS = 1e-30
CASE = dict(release=dict(G=1000., th=0., F0=S_, T=2.), dense=dict(G=1000., th=.3, F0=I2, T=1., f0=250.), stiff=dict(G=1e5, th=.3, F0=I2, T=1., f0=250.),
            hard=dict(G=1e4, th=.3, F0=I2, T=1., f0=2500., rho=1000.), softer=dict(G=100., th=.3, F0=I2, T=1., f0=250.))
C0, PA, PB = np.array([3.87, 3.06]), np.array([1., .3]), np.array([[0, .5], [.5, 0]]); gt = lambda t: np.sin(np.pi * t / .6)**2 if 0 < t < .6 else 0.
det = lambda F: F[:, 0, 0] * F[:, 1, 1] - F[:, 0, 1] * F[:, 1, 0]; vec = lambda v: v.T.ravel(); un = lambda y: y.reshape(2, -1).T
def visc(a, b, c, nu): return nu * sp.bmat([[2 * a + c, b.T], [b, a + 2 * c]], 'csr')
def fill(P, n, ids, g):                              # Gauss points on convex polygons, as four-sided parts from the first corner; whose polygon
    X, Wt, I = [], [], []; z, w = GX[g]; a, b = [q.ravel() for q in np.meshgrid((z + 1) / 2, (z + 1) / 2)]; wa = np.outer(w, w).ravel() / 4; f = lambda u: u[:, None, :]; va, vb = a[None, :, None], b[None, :, None]
    for k in range(1, P.shape[1] - 1, 2):
        h = n > k + 1; A, B, C, D = P[h, 0], P[h, k], P[h, k + 1], P[h, min(k + 2, P.shape[1] - 1)]; x = (1 - va) * (1 - vb) * f(A) + va * (1 - vb) * f(B) + va * vb * f(C) + (1 - va) * vb * f(D); e = (1 - vb) * f(B - A) + vb * f(C - D); q = (1 - va) * f(D - A) + va * f(C - B)
        X.append(x.reshape(-1, 2)); Wt.append(((e[..., 0] * q[..., 1] - e[..., 1] * q[..., 0]) * wa).ravel()); I.append(np.repeat(ids[h], len(wa)))
    return np.concatenate(X), np.concatenate(Wt), np.concatenate(I)
class Soft(Two):
    def __init__(s, cell=.4, h0=.03, g=.6, coat=.5, band=2., L=(8, 6), rho=100., nu=1., nq=3, gp=5, box=(2., 1.6), elem=bez):
        Two.__init__(s, L, cell, .1, 1., 'FADE', '', band, .25, .4, .5, 1., rho, nu, 5, 4, 0.); s.gp, s.elem = int(gp), elem; s.box = a = np.array(box) / 2; s.Bw = band * cell; s.b0 = a + coat; s.R1 = s.b0 + s.Bw; e = 1e-9
        def axis(h): i = h - grade(h, h0, g, cell, 1.); o = h + grade(coat, h0, g, cell, 1.); m = max(round(band), 1); u = np.r_[o, o[-1] + s.Bw * np.arange(1, m + 1) / m]; p = np.r_[i[::-1][1:-1], u]; return np.r_[-p[::-1], 0, p]
        s.lx, s.ly = axis(a[0]), axis(a[1]); nx, ny = len(s.lx), len(s.ly); X, Y = [q.ravel() for q in np.meshgrid(s.lx, s.ly, indexing='ij')]; s.X0 = np.c_[X, Y]; s.nv = nx * ny
        i, j = [q.ravel() for q in np.meshgrid(np.arange(nx - 1), np.arange(ny - 1), indexing='ij')]; c = [i * ny + j, (i + 1) * ny + j, (i + 1) * ny + j + 1, i * ny + j + 1]; up = ((s.lx[i] + s.lx[i + 1]) * (s.ly[j] + s.ly[j + 1]) > 0)[:, None]      # the cut runs outwards from the middle
        s.t = np.stack([np.where(up, np.stack([c[0], c[1], c[2]], 1), np.stack([c[0], c[1], c[3]], 1)), np.where(up, np.stack([c[0], c[2], c[3]], 1), np.stack([c[1], c[2], c[3]], 1))], 1).reshape(-1, 3); s.nt = len(s.t); m = s.X0[s.t].mean(1)
        s.isb = (abs(m) < a).all(1); s.isc = (abs(m) < s.b0).all(1) & ~s.isb; s.isf = ~s.isb & ~s.isc
        E = np.stack([s.t, np.roll(s.t, -1, 1)], 2).reshape(-1, 2); U, inv = np.unique(np.sort(E, 1), axis=0, return_inverse=True); inv = inv.ravel(); s.ne = len(U); s.o = np.where(E[:, 0] < E[:, 1], 1., -1.).reshape(-1, 3); s.ed = inv.reshape(-1, 3)
        s.nb = 3 * s.nv + s.ne; s.N = 4 + s.nb + s.nr; s.body = 4 + np.arange(s.nb); s.dof = 4 + np.concatenate([(3 * s.t[:, :, None] + np.arange(3)).reshape(-1, 9), 3 * s.nv + s.ed], 1)
        blk = (abs(s.X0) < a + e).all(1); near = lambda l, h: np.clip(np.arange(len(l)), *[np.flatnonzero(abs(l - q) < e)[0] for q in (-h, h)]); ci, cj = near(s.lx, a[0]), near(s.ly, a[1]); i, j = np.divmod(np.arange(s.nv), ny); s.skin = ci[i] * ny + cj[j]; s.eta = np.prod([1 - np.clip((abs(q) - h) / coat, 0, 1) for q, h in ((X, a[0]), (Y, a[1]))], 0)
        # block's nodes: corners, middles of edges, inner points, middles of spokes; each read in one triangle (t, k, barycentric)
        T = np.flatnonzero(s.isb); nb = len(T); v = np.unique(s.t[T]); ee = np.unique(s.ed[T]); iv = -np.ones(s.nv, int); iv[v] = np.arange(len(v)); ie = -np.ones(s.ne, int); ie[ee] = len(v) + np.arange(len(ee)); n0 = len(v) + len(ee); iz = n0 + np.arange(nb); im = n0 + nb + np.arange(3 * nb).reshape(-1, 3); s.nn = n0 + 4 * nb; s.bv, s.vn = v, iv
        s.host = [np.zeros(s.nn, int), np.zeros(s.nn, int), np.zeros((s.nn, 3))]; s.con = np.zeros((nb, 3, 6), int)
        def put(k, n, l): s.host[0][n], s.host[1][n], s.host[2][n] = T, k, l
        for k in range(3): h = (k + 1) % 3; put(k, iv[s.t[T, k]], (1, 0, 0)); put(k, ie[s.ed[T, k]], (.5, .5, 0)); put(k, iz, (0, 0, 1)); put(k, im[:, k], (.5, 0, .5)); s.con[:, k] = np.stack([iv[s.t[T, k]], iv[s.t[T, h]], iz, ie[s.ed[T, k]], im[:, h], im[:, k]], 1)
        P, z = s.X0[s.t], m; G, J = slopes(P, z); s.J0 = J; s.G0 = G; s.Xn = np.einsum('ni,nix->nx', s.host[2], np.stack([P[s.host[0], s.host[1]], P[s.host[0], (s.host[1] + 1) % 3], z[s.host[0]]], 1)); l, w = conical(int(nq)); q = len(w); s.bl, s.bw = l, w
        sel = np.flatnonzero(s.isb | s.isc); s.pt = [np.repeat(sel, 3 * q), np.tile(np.repeat(np.arange(3), q), len(sel)), np.tile(l, (3 * len(sel), 1))]; s.pB = basis(s.pt[2]); s.pw = np.tile(w, 3 * len(sel)) / 2; s.inn = s.isb[s.pt[0]]; t, k, L_ = [r[s.inn] for r in s.pt]; s.m_ = s.pw[s.inn] * J[t, k]
        tb = -np.ones(s.nt, int); tb[T] = np.arange(nb); con = s.con[tb[t], k]; a_, b_, c_ = L_.T; N = np.stack([a_ * (2 * a_ - 1), b_ * (2 * b_ - 1), c_ * (2 * c_ - 1), 4 * a_ * b_, 4 * b_ * c_, 4 * a_ * c_], 1); o = 0 * a_; dN = np.stack([np.stack([4 * a_ - 1, o, o, 4 * b_, o, 4 * c_], 1), np.stack([o, 4 * b_ - 1, o, 4 * a_, 4 * c_, o], 1), np.stack([o, o, 4 * c_ - 1, o, 4 * b_, 4 * a_], 1)], 2); dN = np.einsum('nia,nax->nix', dN, G[t, k])
        mk = lambda d: sp.csr_matrix((d.ravel(), con.ravel(), np.arange(0, con.size + 1, 6)), (len(con), s.nn)); s.Bv, s.B1, s.B2 = mk(N), mk(dN[:, :, 0]), mk(dN[:, :, 1]); s.Xb = s.Bv @ s.Xn; s.area = s.m_.sum(); s.Xi = np.linalg.inv((s.m_[:, None] * s.Xb).T @ s.Xb); W = sp.diags(s.m_); C = s.B1.T @ W @ s.B2; Q = s.B1.T @ W @ s.B1 + s.B2.T @ W @ s.B2; s.Sc = sp.bmat([[Q, C.T - C], [C - C.T, Q]], 'csr')
        co = np.flatnonzero(s.isc); s.ct = s.t[co]; e1, e2 = s.X0[s.ct[:, 1]] - s.X0[s.ct[:, 0]], s.X0[s.ct[:, 2]] - s.X0[s.ct[:, 0]]; j = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]; ga, gb = np.stack([e2[:, 1], -e2[:, 0]], 1) / j[:, None], np.stack([-e1[:, 1], e1[:, 0]], 1) / j[:, None]; s.cG, s.cw = np.stack([-ga - gb, ga, gb], 1), j / 2; s.free = np.flatnonzero((s.eta > 0) & (s.eta < 1)); s.coat = 0; s.d = np.zeros((s.nv, 2))
        s.cor = [int(np.argmin(abs(s.Xn - a * np.array(q)).sum(1))) for q in ((-1, -1), (1, -1), (1, 1), (-1, 1))]; T = np.flatnonzero(s.isf); s.ft, s.fk = np.repeat(T, 3), np.tile(np.arange(3), len(T))
    def F(s, xb): return np.stack([s.B1 @ xb, s.B2 @ xb], 2)
    def grid(s, xb):
        """block's places -> frame (middle, best straight map) and places of the grid's corners and inner points"""
        x = s.Bv @ xb; c = s.m_ @ x / s.area; A = (s.m_[:, None] * (x - c)).T @ s.Xb @ s.Xi; V = c + s.X0 @ A.T; o = ((xb[s.vn[s.skin]] - V[s.skin]) @ np.linalg.inv(A).T) * s.eta[:, None]
        if s.coat: o = s.d = s.relax(s.d, o)
        V = V + o @ A.T; V[s.bv] = xb[s.vn[s.bv]]; return c, A, V, V[s.t].mean(1)
    def relax(s, d, new):
        """coat's offsets (frame) of least distortion, sum of area x |F|^2 (1 + 1 / det^2) / 2 over its triangles, skin's offsets as in new; Newton with the convex part of each triangle's matrix, from the last offsets d"""
        n = len(s.free); num = -np.ones(s.nv, int); num[s.free] = np.arange(n); w = s.cw; F_ = lambda d: I2 + np.einsum('nix,niy->nxy', d[s.ct], s.cG); en = lambda F: (lambda J: float(w @ ((F**2).sum((1, 2)) * (1 + J**-2.))) / 2 if J.min() > 0 else np.inf)(det(F)); left = 1.
        ix = np.stack([num[s.ct], np.where(num[s.ct] < 0, -1, num[s.ct] + n)], 2).reshape(-1, 6); B = np.einsum('niy,xz->nxyiz', s.cG, I2).reshape(-1, 4, 6); I, J_ = np.repeat(ix, 6, 1).ravel(), np.tile(ix, (1, 6)).ravel(); ok = (I >= 0) & (J_ >= 0); gi = ix.ravel() >= 0
        while left:
            a = 1.                                   # share of the skin's way that keeps every triangle open
            while a > 1e-3:
                q = d + a * (new - d); q[s.free] = d[s.free] + a * (new[s.skin] - d[s.skin])[s.free] * s.eta[s.free, None]
                if np.isfinite(en(F_(q))): break
                a /= 2
            else: return new
            left = 0. if a == 1 else 1.; d = q; F = F_(d); e0 = en(F)
            for k in range(40):
                J = det(F)[:, None]; f = F.reshape(-1, 4); C = np.stack([f[:, 3], -f[:, 2], -f[:, 1], f[:, 0]], 1); ff = (f**2).sum(1)[:, None]; g = f * (1 + J**-2.) - ff * J**-3. * C; O = lambda a, b: a[:, :, None] * b[:, None, :]; dC = np.zeros((4, 4)); dC[0, 3] = dC[3, 0] = 1; dC[1, 2] = dC[2, 1] = -1; j = J[:, :, None]; f2 = ff[:, :, None]
                H = (1 + j**-2.) * np.eye(4) - 2 * j**-3. * (O(f, C) + O(C, f)) + 3 * f2 * j**-4. * O(C, C) - f2 * j**-3. * dC; l, V = np.linalg.eigh(H); H = np.einsum('nik,nk,njk->nij', V, np.maximum(l, 1e-9) * w[:, None], V); K = np.einsum('nai,nab,nbj->nij', B, H, B).ravel(); r = np.einsum('nai,na->ni', B, g * w[:, None]).ravel(); K = sp.csc_matrix((K[ok], (I[ok], J_[ok])), (2 * n, 2 * n)); r = np.bincount(ix.ravel()[gi], r[gi], 2 * n); y = -factor(K)(r); h = 1.
                while h > 1e-6:
                    q = d.copy(); q[s.free] += h * y.reshape(2, n).T; e = en(F_(q))
                    if e <= e0 + 1e-12 * abs(e0): break
                    h /= 2
                if h <= 1e-6: break
                d, F, e0 = q, F_(q), e
                if h * abs(y).max() < 1e-9: break
            s.its = k + 1
        return d
    def alive(s, c, A):                              # room functions are off only where the weight is one on their whole support
        Q = np.linalg.inv(A); on = False
        for p in (s.X.lo[s.ri], s.X.hi[s.ri]):
            for q in (s.Y.lo[s.rj], s.Y.hi[s.rj]): y = np.c_[p - c[0], q - c[1]] @ Q.T; on = on | (abs(y[:, 0]) > s.b0[0] + s.tip) | (abs(y[:, 1]) > s.b0[1] + s.tip)
        return on
    def lists(s, g): return np.r_[s.body, 4 + s.nb + np.flatnonzero(s.alive(*g[:2]) & ~s.wall)]
    def pieces(s, g):
        """band: its small triangles cut by the room's lines; water beyond: the room's cells cut by the rim"""
        c, A, V, z = g; Q = np.linalg.inv(A); P = np.stack([V[s.t[s.ft, s.fk]], V[s.t[s.ft, (s.fk + 1) % 3]], z[s.ft]], 1); n = np.full(len(P), 3); I = np.arange(len(P)); pad = lambda a, w: np.concatenate([a, np.repeat(a[:, -1:], w - a.shape[1], 1)], 1)
        for p, d in [(np.array([v, 0]), np.array([1., 0])) for v in s.X.b] + [(np.array([0, v]), np.array([0, 1.])) for v in s.Y.b]:
            q = (P - p) @ d; hit = (q.min(1) < -1e-14) & (q.max(1) > 1e-14)
            if not hit.any(): continue
            R = [(P[~hit], n[~hit], I[~hit])] + [(a, b, I[hit][h]) for a, b, h in split(P[hit], n[hit], p, d)]; w = max(q[0].shape[1] for q in R); P = np.concatenate([pad(q[0], w) for q in R]); n = np.concatenate([q[1] for q in R]); I = np.concatenate([q[2] for q in R])
        assert P.min() > -1e-9 and (P.max((0, 1)) < np.array(s.L) + 1e-9).all(), "the body's grid passes a wall"
        ring = fill(P, n, I, s.gp); X, Y = s.X.b, s.Y.b; i, j = [q.ravel() for q in np.meshgrid(np.arange(len(X) - 1), np.arange(len(Y) - 1), indexing='ij')]; G = np.stack([np.c_[X[i], Y[j]], np.c_[X[i + 1], Y[j]], np.c_[X[i + 1], Y[j + 1]], np.c_[X[i], Y[j + 1]]], 1); U = (G - c) @ Q.T
        far = (U[..., 0].min(1) >= s.R1[0]) | (U[..., 0].max(1) <= -s.R1[0]) | (U[..., 1].min(1) >= s.R1[1]) | (U[..., 1].max(1) <= -s.R1[1]); f4 = lambda G, n: fill(G, n, 0 * n, 4)[:2]; out = [f4(G[far], np.full(far.sum(), 4))]; R, n = G[~far], np.full((~far).sum(), 4)
        for k, sg in ((0, 1), (0, -1), (1, 1), (1, -1)):
            (a, na, _), (R, n, _) = split(R, n, c + sg * s.R1[k] * A[:, k], sg * Q[k])
            if len(a): out.append(f4(a, na))
        return ring, tuple(np.concatenate([q[i] for q in out]) for i in (0, 1))
    def funcs(s, g, dg, t, k, l, B=None):
        """body's functions at points: value, slopes, second slopes; with dg (speeds of the grid) also the rates of the first two at a fixed place of the grid, and the grid's speed there"""
        P, z = g[2][s.t], g[3]
        f, D, H = table(s.elem(P, z, s.o), slopes(P, z)[0], t, k, l, B)
        if dg is None: return f, D, H
        dP, dz = dg[2][s.t], dg[3]; Pc, zc = P + 1j * EPS * dP, z + 1j * EPS * dz; fc, Dc = table(s.elem(Pc, zc, s.o), slopes(Pc, zc)[0], t, k, l, B, False); V = np.einsum('ni,nix->nx', l, np.stack([dP[t, k], dP[t, (k + 1) % 3], dz[t]], 1)); return f, D, H, fc.imag / EPS, Dc.imag / EPS, V
    def mats(s, g, x=None, dg=None):
        """mass, viscous; with a state x and the grid's speeds dg: mass, rate + transport"""
        c, A = g[:2]; Q = np.linalg.inv(A); sets = []; rate = x is not None
        t, k, l = s.pt; R = s.funcs(g, dg, t, k, l, s.pB); J = slopes(g[2][s.t], g[3])[1]; s.J = J; w = s.pw * J[t, k]; w[s.inn] = s.m_; q = [s.dof[t], R[1], R[2], w, None, ~s.inn]
        if rate: f, D, H, ft, Dt, V = R; V = np.where(s.inn[:, None], 0, V); q[4] = Dt - np.einsum('nixy,ny->nix', H, V)
        sets.append(q); (p, w, I), (xo, wo) = s.pieces(g); t, k = s.ft[I], s.fk[I]; G = slopes(g[2][s.t], g[3])[0][t, k]; l = np.einsum('nax,nx->na', G, p - g[2][s.t[t, k]]); l[:, 0] += 1; R = s.funcs(g, dg, t, k, l); f, D, H = R[:3]
        y = (p - c) @ Q.T; one = lambda z, b: (lambda sg, q: (q[0], sg * q[1] / s.Bw, q[2] / s.Bw**2))(np.sign(z), smooth((abs(z) - b) / s.Bw)); (a, a1, a2), (b, b1, b2) = one(y[:, 0], s.b0[0]), one(y[:, 1], s.b0[1]); W = a * b; dW = np.stack([a1 * b, a * b1], 1) @ Q; HW = np.einsum('ax,nab,by->nxy', Q, np.stack([np.stack([a2 * b, a1 * b1], 1), np.stack([a1 * b1, a * b2], 1)], 2), Q)
        j, r, rr = s.room(p[:, 0], p[:, 1]); hes = lambda r: np.stack([np.stack([r[2], r[3]], 2), np.stack([r[3], r[4]], 2)], 3); r1, r2 = np.stack(rr[:2], 2), hes(rr); W_ = W[:, None, None]; dw = dW[:, None, :]
        mul = lambda w0, d0, h0, f, D, H: (w0 * D + f[:, :, None] * d0, w0[..., None] * H + D[:, :, :, None] * d0[:, :, None, :] + d0[:, :, :, None] * D[:, :, None, :] + f[:, :, None, None] * h0); h_ = HW[:, None]; ride, stay = mul(W_, dw, h_, f, D, H), mul(1 - W_, -dw, -h_, r, r1, r2); q = [np.concatenate([s.dof[t], j], 1), np.concatenate([ride[0], stay[0]], 1), np.concatenate([ride[1], stay[1]], 1), w, None, None]
        if rate:
            ft, Dt, V = R[3:]; ft = ft - np.einsum('nix,nx->ni', D, V); Dt = Dt - np.einsum('nixy,ny->nix', H, V); Wt = -(V * dW).sum(1); dWt = -np.einsum('nxy,ny->nx', HW, V) - dW @ (dg[1] @ Q); a_ = Wt[:, None, None]; b_ = dWt[:, None, :]
            q[4] = np.concatenate([a_ * D + W_ * Dt + ft[:, :, None] * dw + f[:, :, None] * b_, -a_ * r1 - r[:, :, None] * b_], 1)
        sets.append(q); j, r, rr = s.room(xo[:, 0], xo[:, 1]); q = [j, np.stack(rr[:2], 2), hes(rr), wo, None, None]; q[4] = 0 * q[1] if rate else None; sets.append(q); s.npt = [len(q[3]) for q in sets]; M = K = N = 0; mk = lambda d, i: sp.csr_matrix((d.ravel(), i.ravel(), np.arange(0, i.size + 1, i.shape[1])), (len(i), s.N))
        for i, D, H, w, T, wet in sets:
            w = w[:, None]; X, Y = mk(D[:, :, 0], i), mk(D[:, :, 1], i); wX, wY = mk(s.rho * w * D[:, :, 0], i).T, mk(s.rho * w * D[:, :, 1], i).T; M = M + wX @ X + wY @ Y
            if rate:
                if wet is not None: H = H * wet[:, None, None, None]      # in the block the grid is the matter: nothing blows through it
                u = np.einsum('ni,nix->nx', x[i], D); u = np.stack([u[:, 1], -u[:, 0]], 1); T = T + np.einsum('nixy,ny->nix', H, u); N = N + wX @ mk(T[:, :, 0], i) + wY @ mk(T[:, :, 1], i)
            else: v = s.nu * w * (1 if wet is None else wet[:, None]); a = H[:, :, 0, 0] - H[:, :, 1, 1]; b = 2 * H[:, :, 0, 1]; K = K + mk(v * a, i).T @ mk(a, i) + mk(v * b, i).T @ mk(b, i)
        return (M.tocsr(), N.tocsr()) if rate else (M.tocsr(), K.tocsr())
    def nodes(s, g):                                 # potential -> speeds of the block's nodes (x, then y)
        t, k, l = s.host; D = s.funcs(g, None, t, k, l)[1]; mk = lambda d: sp.csr_matrix((d.ravel(), s.dof[t].ravel(), np.arange(0, 12 * s.nn + 1, 12)), (s.nn, s.N)); return sp.vstack([mk(D[:, :, 1]), -mk(D[:, :, 0])], 'csr')
    def bend(s, F): return sp.hstack([sp.diags(F[:, 1, 1]) @ s.B1 - sp.diags(F[:, 1, 0]) @ s.B2, sp.diags(F[:, 0, 0]) @ s.B2 - sp.diags(F[:, 0, 1]) @ s.B1], 'csr')      # change of det F
    def stretch(s, F): J = det(F); X = sp.diags(F[:, 1, 1] / J) @ s.B1 - sp.diags(F[:, 1, 0] / J) @ s.B2; Y = sp.diags(F[:, 0, 0] / J) @ s.B2 - sp.diags(F[:, 0, 1] / J) @ s.B1; W = sp.diags(s.m_); return visc(X.T @ W @ X, X.T @ W @ Y, Y.T @ W @ Y, 1.)
def run(case, out, cell=.4, dt=.05, e=.25, G=None, Gx=1., T=None, h0=.03, g=.6, coat=.5, nq=3, gp=5, aug=16., tol=1e-6, most=15, mix=5, say=1, share=0, elem=1, fit=1):
    o = CASE[case]; G = float(G or o['G']) * Gx; T = float(T or o['T']); t0 = time.time(); s = Soft(cell, h0, g, coat, rho=o.get('rho', 100.), nq=nq, gp=gp, elem=bez if elem else plain); s.coat = fit; N = s.N; xb = s.Xn @ (rot(o['th']) @ o['F0']).T + C0; Sc = G * s.Sc; m = sp.diags(s.m_)
    def E_(xb): v = vec(xb - C0); return float(v @ (Sc @ v)) / 2 + aug * G / 2 * float(s.m_ @ (det(s.F(xb)) - 1)**2)
    q2 = lambda M, a: float(a @ (M @ a)) / 2; push = lambda t: o.get('f0', 0.) * gt(t) * vec(s.Bv.T @ (s.m_[:, None] * (PA + s.Xb @ PB.T))); g0 = s.grid(xb); M0, K = s.mats(g0); act = s.lists(g0); x = xo = np.zeros(N); S = s.nodes(g0); E = E0 = E_(xb); tot = 0.; rows = []
    print('N', N, 'on', len(act), 'body', s.nb, 'corners', s.nv, 'triangles', s.nt, 'block nodes', s.nn, 'points', s.npt, 'E0', round(E0, 4), 'sec', round(time.time() - t0, 1), flush=True)
    for n in range(1, round(T / dt) + 1):
        t = n * dt; g1 = s.grid(xb + dt * un(S @ x)); lat = slopes(g1[2][s.t], g1[3])[1] / s.J0; lat = lat / np.linalg.det(g1[1])
        if lat.min() <= 0: print('broken grid before', t, 'block' if lat[s.isb].min() <= 0 else 'coat', s.X0[s.t].mean(1)[lat.min(1).argmin()]); break
        M1, K = s.mats(g1); new = s.lists(g1); both = np.union1d(act, new); K0 = q2(M0, x); b = x; l1 = 0.
        if x.any():                                  # stage 1
            dg = [(q - p) / dt for p, q in zip(g0, g1)]; A = [[M0 / 2, 0], [0, M1 / 2]]
            for u in (.5 - 12**-.5, .5 + 12**-.5):
                Mq, Nq = s.mats([(1 - u) * p + u * q for p, q in zip(g0, g1)], x + u * (x - xo), dg); Z = dt / 2 * (Nq - Nq.T) / 2; p = (1 - u, u)
                for i in (0, 1):
                    for j in (0, 1): A[i][j] = A[i][j] + p[i] * p[j] * Z + (j - i) * Mq / 4
            f = np.r_[both, both + N]; A = sp.bmat(A, format='csr'); y = np.zeros(2 * N); y[f] = factor(A[f][:, f], False)(np.r_[M0 @ x, np.zeros(N)][f]); b = y[N:]; l1 = q2(M0, y[:N] - x)
        S = s.nodes(g1); R1 = S[:, new]; M1n, Kn_ = M1[new][:, new], K[new][:, new]; Se = R1.T @ Sc @ R1; vn, xn, tn, P, D, W, l2, lE, Eo, er = b, xb, t - dt, [], 0., 0., 0., 0., E, []
        for tau, mid in ((1 - e) * dt, True), (e * dt, False):      # stage 2: symmetric, positive
            if tau <= 0: continue
            z = 2 / tau if mid else 1 / tau; ld = push(tn + tau / 2 if mid else tn + tau); A0 = z * M1n + Kn_ + tau / 2 * Se * (2 if share and not mid else 1); rh = z * (M1 @ vn)[new] + R1.T @ (ld - Sc @ vec(xn - C0)); w = S @ vn; Ys, Rs = [], []; d0 = det(s.F(xn)) - 1
            for it in range(1, int(most) + 1):
                Fm = s.F(xn + tau / 2 * un(w)); A = A0; r = rh; V = 0.
                if not mid and not share: V = G * tau / 2 * (R1.T @ s.stretch(Fm) @ R1); A = A + V
                if aug: B = s.bend(Fm) @ R1; A = A + aug * G * tau / 2 * (B.T @ m @ B); r = r - aug * G * (B.T @ (s.m_ * d0))
                y = np.zeros(N); y[new] = factor(A)(r); nw = S @ y; r_ = nw - w; err = abs(r_).max() * tau
                if err < tol or it == most: break
                Ys.append(w); Rs.append(r_); Ys, Rs = Ys[-int(mix) - 1:], Rs[-int(mix) - 1:]; w = nw.copy()
                if len(Rs) > 1: dR, dY = np.diff(Rs, axis=0).T, np.diff(Ys, axis=0).T; w = w - (dY + dR) @ np.linalg.lstsq(dR, Rs[-1], rcond=1e-10)[0]      # mix the last passes
            P.append(it); er.append(err); D += tau * float(y @ (K @ y)); W += tau * float(ld @ nw); xn = xn + tau * un(nw); E1 = E_(xn); lE += tau * float(y[new] @ (V @ y[new])) if not mid and not share else (tau**2 / 2 * float(nw @ (Sc @ nw)) if not mid else 0.); l2 += 0. if mid else q2(M1, y - vn); vn = 2 * y - vn if mid else y; Eo = E1; tn += tau
        off = abs(xn[s.vn[s.bv]] - g1[2][s.bv]).max(); xb = xn; Kn = q2(M1, vn); step = Kn + Eo - K0 - E + D - W; tot += step; J = det(s.F(xb)); gn = s.grid(xb); la = slopes(gn[2][s.t], gn[3])[1] / s.J0 / np.linalg.det(gn[1]); c, A = gn[:2]
        rows.append(dict(t=t, E=Eo, K=Kn, D=D, W=W, step=step, total=tot, loss1=l1, loss2=l2, lossE=lE, handE=step + l1 + l2 + lE, vol=[J.min(), J.max()], where=s.Xb[J.argmin()].tolist(), latJ=[float(la[~s.isb].min()), float(la.max())], latB=float(la[s.isb].min()), vol_rms=float(np.sqrt(s.m_ @ (J - 1)**2 / s.area)), area=float(s.m_ @ J / s.area), off=float(off), strain_off=0., pose=[*c.tolist(), float(np.arctan2(A[1, 0] - A[0, 1], A[0, 0] + A[1, 1]))], corners=xb[s.cor].ravel().tolist(), passes=P, left=max(er), n=len(new), pts=int(sum(s.npt))))
        r = rows[-1]; xo, x, g0, M0, act, E = x, vn, g1, M1, new, Eo
        if say: print('%.4f E %.4f K %.4f step %+.1e | loss1 %.1e loss2 %.1e lossE %.1e hand %+.0e | vol %.4f %.4f rms %.1e area-1 %+.0e coat %.3f block %.3f off %.1e pass %s left %.0e n %d c %.4f %.4f %.4f %ds' % (t, Eo, Kn, step, l1, l2, lE, r['handE'], *r['vol'], r['vol_rms'], r['area'] - 1, r['latJ'][0], r['latB'], off, P, r['left'], r['n'], *r['pose'], time.time() - t0), flush=True)
        json.dump(dict(case=case, args=sys.argv[1:], E0=E0, N=N, rows=rows), open(out, 'w'))
        if not np.isfinite(Eo + Kn) or Eo + Kn > 5e4 or min(la.min(), J.min()) <= 0: print('broken', r['where'] if J.min() <= 0 else 'grid'); break
    print('sec %.0f, GB %.2f' % (time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20))
if __name__ == '__main__': kv = {a: float(b) for a, b in (z.split('=') for z in sys.argv[3:])}; run(sys.argv[1], sys.argv[2], **kv)
