"""a patch of split tetrahedra round a cube, faded into a lattice of cubic splines: A = w A_patch + (1-w) A_room, u = curl A"""
import numpy as np, sys, time, scipy.sparse as sp
from wf import *
from flow import *

class Axis:
    """cubic splines with continuous curvature on n equal cells of [-L,L], ends clamped"""
    def __init__(s, L, n):
        from scipy.interpolate import BSpline, PPoly
        s.L, s.n, s.H, s.nb = L, n, 2 * L / n, n + 3; k = np.linspace(-L, L, n + 1); s.k = k; s.t = np.r_[[-L] * 3, k, [L] * 3]
        s.c = np.zeros((n, 4, 4))                                   # cell, function, power of (x - left end)
        for j in range(s.nb):
            e = np.zeros(s.nb); e[j] = 1; p = PPoly.from_spline(BSpline(s.t, e, 3))
            for c in range(n):
                if 0 <= j - c < 4: s.c[c, j - c] = p.c[::-1, c + 3]
        s.grev = np.clip([s.t[j + 1:j + 4].mean() for j in range(s.nb)], -L, L); s.BS = BSpline
    def cell(s, x): return np.clip(((x + s.L) / s.H).astype(int), 0, s.n - 1)
    def ev(s, c, x):
        """(q,4) values, slopes, curvatures of the four functions of cell c (array)"""
        d = (x - s.k[c])[:, None]; a = s.c[c]
        return a[..., 0] + d * (a[..., 1] + d * (a[..., 2] + d * a[..., 3])), a[..., 1] + d * (2 * a[..., 2] + 3 * d * a[..., 3]), 2 * a[..., 2] + 6 * d * a[..., 3]
class Room:
    def __init__(s, L, n, base): s.ax = Axis(L, n); s.base = base; s.nb = s.ax.nb; s.nd = 3 * s.nb ** 3; s.o = np.stack(np.meshgrid(*[np.arange(4)] * 3, indexing='ij'), -1).reshape(-1, 3)
    def ids(s, c):
        """cell (3,) -> (3,64) numbers"""
        i = s.o + c; g = (i[:, 0] * s.nb + i[:, 1]) * s.nb + i[:, 2]; return s.base + 3 * g + np.arange(3)[:, None]
    def fun(s, c, X):
        """N (q,64), G (q,64,3), H (q,64,3,3) for points X in one cell c"""
        e = [s.ax.ev(np.full(len(X), c[d]), X[:, d]) for d in range(3)]
        T = lambda a, b, d: np.einsum('qi,qj,qk->qijk', e[0][a], e[1][b], e[2][d]).reshape(len(X), 64)
        N = T(0, 0, 0); G = np.stack([T(1, 0, 0), T(0, 1, 0), T(0, 0, 1)], -1); H = np.zeros((len(X), 64, 3, 3))
        for i, j, a in [(0, 0, (2, 0, 0)), (1, 1, (0, 2, 0)), (2, 2, (0, 0, 2)), (0, 1, (1, 1, 0)), (0, 2, (1, 0, 1)), (1, 2, (0, 1, 1))]: H[..., i, j] = H[..., j, i] = T(*a)
        return N, G, H
    def wall(s, fl):
        """numbers of the two outer layers from the value and slope of the exact potential on the walls (local numbers, values)"""
        from scipy.interpolate import BSpline
        a = s.ax; nb = s.nb; g = a.grev; C = np.linalg.inv(BSpline.design_matrix(g, a.t, 3).toarray()); c = np.full((nb, nb, nb, 3), np.nan)
        for d in range(3):
            o = [i for i in range(3) if i != d]; U, V = np.meshgrid(g, g, indexing='ij')
            for side in (0, 1):
                P = np.zeros((nb, nb, 3)); P[..., o[0]] = U; P[..., o[1]] = V; P[..., d] = a.L * (2 * side - 1)
                v = np.einsum('ia,jb,abk->ijk', C, C, fl.A(P)); w = np.einsum('ia,jb,abk->ijk', C, C, fl.dA(P)[..., d]) * a.H / 3
                m = np.moveaxis(c, d, 0)
                if side == 0: l0, l1, v1 = 0, 1, v + w
                else: l0, l1, v1 = nb - 1, nb - 2, v - w
                m[l1] = np.where(np.isnan(m[l1]), v1, m[l1]); m[l0] = np.where(np.isnan(m[l0]), v, m[l0]) if 0 else v
        t = np.flatnonzero(~np.isnan(c.ravel())); return t, c.ravel()[t]

class Weight:
    """1 near the body, 0 from the patch's outer faces on; product of three smooth steps (continuous curvature)"""
    def __init__(s, off, c, b): s.off, s.c, s.b = np.array(off), c, b
    def one(s, x):
        t = (abs(x) - s.c) / (s.b - s.c); i = (t > 0) & (t < 1); T = np.where(i, t, 0.); q = np.sign(x) / (s.b - s.c)
        return np.where(t >= 1, 0., 1 - T ** 3 * (10 - 15 * T + 6 * T * T)), np.where(i, -30 * T ** 2 * (1 - T) ** 2, 0) * q, np.where(i, -60 * T * (1 - T) * (1 - 2 * T), 0) * q * q
    def __call__(s, X):
        e = [s.one(X[..., d] - s.off[d]) for d in range(3)]; w = e[0][0] * e[1][0] * e[2][0]; g = np.zeros(X.shape); h = np.zeros(X.shape + (3,))
        for i in range(3):
            f = [e[d][int(d == i)] for d in range(3)]; g[..., i] = f[0] * f[1] * f[2]
            for j in range(3):
                f = [e[d][int(d == i) + int(d == j)] for d in range(3)]; h[..., i, j] = f[0] * f[1] * f[2]
        return w, g, h
def times(w, g, h, N, G, H):
    """slopes of weight times functions"""
    S = g[..., None, :, None] * G[..., None, :]
    return w[..., None] * N, w[..., None, None] * G + g[..., None, :] * N[..., None], w[..., None, None, None] * H + S + np.swapaxes(S, -1, -2) + h[..., None, :, :] * N[..., None, None]

class Faded:
    def __init__(s, M, L, nr, off, c, b, q=3):
        s.M, s.R, s.w, s.q = M, Room(L, nr, M.ndof()), Weight(off, c, b), q; s.n = M.ndof() + s.R.nd; s.b, s.off = b, np.array(off); s.plant = True
        s.band = (abs(M.P - s.off).max((1, 2)) > c)
    def bandpieces(s, q=None, batch=100):
        """for each tetrahedron in the fade: (ids, N?, G, H, W, X, list of (cell, mask, ids, G, H))"""
        lam, wt = tetrule(q or s.q); idx = np.flatnonzero(s.band)
        for a in range(0, len(idx), batch):
            sel = idx[a:a + batch]; X, N, G, H = s.M.shape(sel, lam); I = s.M.dofs(sel); W = s.M.svol[sel][:, :, None] * wt
            w, g, h = s.w(X); _, G1, H1 = times(w, g, h, N, G, H)
            for i in range(len(sel)):
                s.now = sel[i]; x = X[i].reshape(-1, 3); v, gg, hh = 1 - w[i].ravel(), -g[i].reshape(-1, 3), -h[i].reshape(-1, 3, 3)
                cl = np.stack([s.R.ax.cell(x[:, d]) for d in range(3)], -1); key = (cl[:, 0] * 1000 + cl[:, 1]) * 1000 + cl[:, 2]; key[v == 0] = -1; P = []
                for k in np.unique(key):
                    if k < 0: continue
                    m = np.flatnonzero(key == k); c = cl[m[0]]; _, G2, H2 = times(v[m], gg[m], hh[m], *s.R.fun(c, x[m])); P.append((k, m, s.R.ids(c), G2, H2))
                yield I[i], G1[i].reshape(-1, 28, 3), H1[i].reshape(-1, 28, 3, 3), W[i].ravel(), x, P
    def roompieces(s, q=4):
        """room cells, cut at the patch's outer faces, outside the patch"""
        g, wg = np.polynomial.legendre.leggauss(q); a = s.R.ax; br = []
        for d in range(3): br.append(np.unique(np.r_[a.k, s.off[d] - s.b, s.off[d] + s.b]))
        md = [(b[1:] + b[:-1]) / 2 for b in br]; hl = [(b[1:] - b[:-1]) / 2 for b in br]
        for i in range(len(md[0])):
            for j in range(len(md[1])):
                for k in range(len(md[2])):
                    m = np.array([md[0][i], md[1][j], md[2][k]])
                    if (abs(m - s.off) < s.b).all(): continue
                    X = np.stack(np.meshgrid(m[0] + hl[0][i] * g, m[1] + hl[1][j] * g, m[2] + hl[2][k] * g, indexing='ij'), -1).reshape(-1, 3)
                    W = (np.einsum('i,j,k->ijk', wg, wg, wg) * hl[0][i] * hl[1][j] * hl[2][k]).ravel(); c = np.array([a.cell(m[d:d + 1])[0] for d in range(3)])
                    _, G, H = s.R.fun(c, X); yield s.R.ids(c), G, H, W, X, c
    def matrix(s):
        n, M = s.n, s.M; K = sp.csr_matrix((n, n)); lam, w = tetrule(0); pure = np.flatnonzero(~s.band)
        for a in range(0, len(pure), 400):
            sel = pure[a:a + 400]; I = M.dofs(sel).reshape(-1, 84); _, _, _, H = M.shape(sel, lam); B = strainop(H) * np.sqrt(M.svol[sel][:, :, None] * w)[..., None, None, None]
            B = B.reshape(len(I), -1, 84); K = K + tocsr(I, np.swapaxes(B, 1, 2) @ B, n)
        RR = {}; tI, tV, cI, cJ, cV = [], [], [], [], []
        def flush(K):
            if tI: K = K + tocsr(np.array(tI), np.array(tV), n)
            if cI:
                r = np.repeat(np.array(cI), 192, 1).ravel(); c = np.tile(np.array(cJ), (1, 84)).ravel(); X = sp.coo_matrix((np.array(cV).ravel(), (r, c)), shape=(n, n)).tocsr(); K = K + X + X.T
            for l in (tI, tV, cI, cJ, cV): l.clear()
            return K
        for I, G, H, W, x, P in s.bandpieces():
            q = np.sqrt(W)[:, None, None, None]; B = (strainop(H) * q).reshape(-1, 84); tI.append(I.ravel()); tV.append(B.T @ B); B = B.reshape(len(W), -1, 84)
            for k, m, J, G2, H2 in P:
                B2 = (strainop(H2) * q[m]).reshape(-1, 192); cI.append(I.ravel()); cJ.append(J.ravel()); cV.append(B[m].reshape(-1, 84).T @ B2)
                v = B2.T @ B2
                if k in RR: RR[k][1] += v
                else: RR[k] = [J.ravel(), v]
            if len(cI) > 1500: K = flush(K)
        K = flush(K)
        for I, G, H, W, x, c in s.roompieces():
            B = (strainop(H) * np.sqrt(W)[:, None, None, None]).reshape(-1, 192); k = (c[0] * 1000 + c[1]) * 1000 + c[2]; v = B.T @ B
            if k in RR: RR[k][1] += v
            else: RR[k] = [I.ravel(), v]
        L = list(RR.values())
        for a in range(0, len(L), 500): K = K + tocsr(np.array([l[0] for l in L[a:a + 500]]), np.array([l[1] for l in L[a:a + 500]]), n)
        return K
    def errors(s, x, fl, q=4):
        """speed and strain error over everything, worst divergence; planted: the speeds faded instead of the potentials"""
        o = np.zeros(4); dv = [0, 0, 0]; M = s.M; s.eq = q
        def add(uh, gh, W, X):
            ue, ge = fl.u(X), fl.gu(X); D = gh - ge; D = D + np.swapaxes(D, -1, -2); De = ge + np.swapaxes(ge, -1, -2)
            o[:] += [(W * ((uh - ue) ** 2).sum(-1)).sum(), (W * (D ** 2).sum((-1, -2))).sum() / 2, (W * (ue ** 2).sum(-1)).sum(), (W * (De ** 2).sum((-1, -2))).sum() / 2]
            dv[0] = max(dv[0], abs(np.trace(gh, axis1=-2, axis2=-1)).max()); dv[1] = max(dv[1], abs(gh).max())
        cu = lambda G, y: np.einsum('ijk,qfj,kf->qi', EPS, G, y, optimize=True); cg_ = lambda H, y: np.einsum('ijk,qflj,kf->qil', EPS, H, y, optimize=True)
        lam, w = tetrule(3); pure = np.flatnonzero(~s.band)
        for t in range(0, len(pure), 200):
            sel = pure[t:t + 200]; X, N, G, H = M.shape(sel, lam); xx = x[M.dofs(sel)]
            add(np.einsum('ijk,nsqfj,nkf->nsqi', EPS, G, xx, optimize=True), np.einsum('ijk,nsqflj,nkf->nsqil', EPS, H, xx, optimize=True), M.svol[sel][:, :, None] * w, X)
        for I, G, H, W, X, P in s.bandpieces(q):
            u, g = cu(G, x[I]), cg_(H, x[I])
            for k, m, J, G2, H2 in P: u[m] += cu(G2, x[J]); g[m] += cg_(H2, x[J])
            add(u, g, W, X)
            if s.plant: dv[2] = max(dv[2], s.wrong(X, x, I, P))
        for I, G, H, W, X, c in s.roompieces(): add(cu(G, x[I]), cg_(H, x[I]), W, X)
        return np.sqrt(o), dv
    plant = False
    def wrong(s, X, x, I, P):
        """largest divergence of w u1 + (1-w) u2, u1 and u2 the speeds of the two tables alone"""
        t = s.now; lam, _ = tetrule(s.eq); _, N, G, H = s.M.shape([t], lam); u1 = np.einsum('ijk,qfj,kf->qi', EPS, G.reshape(-1, 28, 3), x[I]); w, g, h = s.w(X); big = 0
        for k, m, J, G2, H2 in P:
            c = np.array([k // 1000000, k // 1000 % 1000, k % 1000]); u2 = np.einsum('ijk,qfj,kf->qi', EPS, s.R.fun(c, X[m])[1], x[J]); big = max(big, abs((g[m] * (u1[m] - u2)).sum(1)).max())
        return big
    def told(s, fl):
        t, v = s.R.wall(fl); return s.M.ndof() + t, v

def patch(n, b, am, seed=1, half=.5, bend=None):
    """shell of tetrahedra from a cube's skin (half) to a box (b), n cells a cube side; off the skin and the rim corners shaken by am cells; bend moves inner corners"""
    h = 2 * half / n; k = max(1, round((b - half) / h)); a = np.r_[np.linspace(-b, -half, k + 1)[:-1], np.linspace(-half, half, n + 1), np.linspace(half, b, k + 1)[1:]]
    X, T = lattice([a] * 3, lambda c: (abs(c) > half).any(1)); m = abs(X).max(1); free = (m < b - 1e-9) & (m > half + 1e-9)
    X = jitter(X, am, min(h, (b - half) / k), free, seed); return X, T, h
def run(n, am, off=(.05, .08, -.04), L=1.5, b=1.1, c=.55, q=3, nr=None, drop=1e-8, cond=True, its='NOITS' not in __import__('os').environ, tell=True, fl=None, err=True):
    t0 = time.time(); X, T, h = patch(n, b, am); off = np.array(off); M = Mesh(X + off, T); nr = nr or round(2 * L / h); g = setgauge(h); S = Faded(M, L, nr, off, c, b, q)
    F = np.array([1., .5, -.7]); fl = fl or Stokeslet(F, off + [.1, .05, -.08]); K = S.matrix(); t1 = time.time()
    sk = M.skin(lambda P: abs(abs(P - off).max(-1) - .5) < 1e-9); wt, wv = S.told(fl); x = np.zeros(S.n); xi = M.interp(fl.A, fl.dA); x[sk] = xi[sk]; x[wt] = wv
    d = K.diagonal(); hid = np.flatnonzero(d <= drop * np.median(d[M.ndof():])); hid = np.setdiff1d(hid[hid >= M.ndof()], wt)
    told = np.unique(np.r_[sk, wt, hid]); x, o = solve(K, told, x, nv=M.nv, cond=cond, its=its, block=False); r = K @ x
    f = np.array([r[sk] @ M.interp(*rigid(np.eye(3)[i]))[sk] for i in range(3)]); fe = np.linalg.norm(f - F) / np.linalg.norm(F)
    o.update(patchdof=M.ndof() - len(sk), roomdof=S.R.nd - len(wt) - len(hid), hidden=int((d[hid] > 0).sum()))
    if err:
        e, dv = S.errors(x, fl); s = f"speed {e[0]/e[2]:.3e} strain {e[1]/e[3]:.3e} div/slope {dv[0]/dv[1]:.0e} planted {dv[2]/dv[1]:.0e}"
    else: s = ''
    if tell: print(f"fade n {n} jit {am} fade {c}..{b} q {q} gauge {g:.1e} cells room {nr} tets {M.nt} band {S.band.sum()} force err {fe:.3e} {s} | {fmt(o)} | {t1-t0:.0f}+{time.time()-t1:.0f} s", flush=True)
    return S, x, f, o, K, told
if __name__ == "__main__":
    import resource
    for n in [int(v) for v in sys.argv[1].split(',')]:
        for q in [int(v) for v in (sys.argv[3] if len(sys.argv) > 3 else '3').split(',')]: run(n, float(sys.argv[2]), q=q, drop=float(sys.argv[4]) if len(sys.argv) > 4 else 1e-8, **(dict(b=float(sys.argv[5]), c=float(sys.argv[6])) if len(sys.argv) > 6 else {}))
    print("peak GiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20)
