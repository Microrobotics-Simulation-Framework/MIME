"""Smallest values of a multilevel solve: weighted curl problem in a box room turned against the lattice, a ball inside. Numbers only."""
import sys, json, time
import numpy as np, scipy.sparse as sp
from scipy.interpolate import BSpline
from numpy.polynomial.legendre import leggauss
from sep import two
I6 = [(0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)]
def rot(a, b, c):
    f = lambda t: (np.cos(t), np.sin(t)); (ca, sa), (cb, sb), (cc, sc) = f(a), f(b), f(c)
    return np.array([[cc, -sc, 0], [sc, cc, 0], [0, 0, 1]]) @ np.array([[cb, 0, sb], [0, 1, 0], [-sb, 0, cb]]) @ np.array([[1, 0, 0], [0, ca, -sa], [0, sa, ca]])
class Geo:                                # jets: value, gradient, second derivatives
    def __init__(s, gap, r, D, R, ball=True):
        s.D = D; s.r = r; s.R = R; s.c = np.array([.5, .47, r + gap]); s.ball = ball      # ball over the floor of the unit room
    def faces(s, x):
        X = (x - .5) @ s.R + .5; out = []
        for k in range(3):
            for sg in (1, -1):
                d = X[:, k] if sg == 1 else 1 - X[:, k]; g = np.tile(sg * s.R[:, k], (len(x), 1)); out.append((d, g, None))
        if s.ball:
            Y = X - s.c; q = np.linalg.norm(Y, axis=1); u = (Y / q[:, None]) @ s.R.T
            out.append((q - s.r, u, (np.eye(3) - u[:, :, None] * u[:, None, :]) / q[:, None, None]))
        return out
    def cut(s, x):                        # chi, H_ball as jets
        fc = s.faces(x); wet = np.all([f[0] > 0 for f in fc], 0); D = s.D; m = len(x)
        def f_of(d, g, h, f, f1, f2):
            H = f2[:, None, None] * g[:, :, None] * g[:, None, :]
            if h is not None: H = H + f1[:, None, None] * h
            return [f, f1[:, None] * g, H]
        W = []
        for d, g, h in fc:
            d = np.where(wet, d, 1.); k = d < D
            W.append(f_of(d, g, h, np.where(k, 1/d - 2/D + d/D**2, 0), np.where(k, -1/d**2 + 1/D**2, 0), np.where(k, 2/d**3, 0)))
        add = lambda A, B: [a + b for a, b in zip(A, B)]
        room = W[0]
        for w in W[1:6]: room = add(room, w)
        T = add(room, W[6]) if s.ball else room; t = T[0] + 1 / D
        TI = f_of(t, T[1], T[2], 1/t, -1/t**2, 2/t**3)
        mul = lambda A, B: [A[0]*B[0], A[0][:, None]*B[1] + B[0][:, None]*A[1], A[0][:, None, None]*B[2] + B[0][:, None, None]*A[2] + A[1][:, :, None]*B[1][:, None, :] + B[1][:, :, None]*A[1][:, None, :]]
        cub = lambda A: f_of(A[0], A[1], A[2], A[0]**2*(3 - 2*A[0]), 6*A[0]*(1 - A[0]), 6 - 12*A[0])
        Hr = cub(mul(room, TI)); out = []
        if s.ball: Hb = cub(mul(W[6], TI)); c = [-a - b for a, b in zip(Hr, Hb)]; out = [Hb]
        else: c = [-a for a in Hr]
        c[0] = c[0] + 1; return wet, c, out
class Rig:
    def __init__(s, n, arm, p, D, gap, r, ang, off=(.31, .57, .13), ball=True):
        s.h = h = 1. / n; s.p = p; R = rot(*ang); s.geo = Geo(gap, r, D, R, ball); ext = np.abs(R).sum(1).max() / 2 + .001
        N = int(np.ceil(2 * ext * n)) + 1; N += N % 2; s.N = N; s.lo = .5 - N * h / 2 - np.array(off) * h * .5 + .25 * h
        m = p - 1; ed = [((0,), (m, p, p)), ((1,), (p, m, p)), ((2,), (p, p, m))] if arm != 'U' else [((c,), (p, p, p)) for c in range(3)]
        s.B = [('a', c[0], d) for c, d in ed]
        if arm in ('E', 'Eq0'): s.B.append(('q', 0, (p, p, p)))
        if arm in ('E', 'Eh') and ball: s.B.append(('q', 1, (p, p, p)))
        s.S = N + p + 1                   # index range -p .. N in every direction
    def cellrows(s, ijk, x, w):
        """rows sqrt(w) * d_k u_i at points of one cell for all functions alive there"""
        h = s.h; p = s.p; wet, chi, Hs = s.geo.cut(x)
        if not wet.any(): return None
        x = x[wet]; chi = [c[wet] for c in chi]; Hs = [[c[wet] for c in H] for H in Hs]; sw = np.sqrt(w[wet])
        X = (x - s.lo) / h - ijk; m = len(x); tab = {}
        for d in (p - 1, p):
            for e in range(3):
                for k in range(3):
                    b = BSpline.basis_element(np.arange(d + 2.)); f = (b.derivative(k) if k <= d else (lambda z: 0*z)) if k else b
                    tab[d, e, k] = np.array([f(X[:, e] + d - i) for i in range(d + 1)]) / h**k      # function index ijk - d + i
        out = []; ids = []
        for b, (kind, c, dg) in enumerate(s.B):
            def D(al): return np.einsum('ip,jp,kp->ijkp', *[tab[dg[e], e, al.count(e)] for e in range(3)], optimize=True).reshape(-1, m)
            v = D([]); g = [D([e]) for e in range(3)]; hh = {}
            for e, f in I6: hh[e, f] = hh[f, e] = D([e, f])
            U = np.zeros((3, 3, v.shape[0], m))
            P = chi if kind == 'a' else [chi, *Hs][c] if c == 0 or Hs else None
            if kind == 'a':               # u = curl(chi v e_c): u_i = eps_{i j c} d_j(chi v)
                for i, j, sg in (((c + 2) % 3, (c + 1) % 3, -1), ((c + 1) % 3, (c + 2) % 3, 1)):
                    for k in range(3):
                        U[i, k] += sg * (P[0] * hh[j, k] + P[1][:, j] * g[k] + P[1][:, k] * g[j] + P[2][:, j, k] * v)
            else:                         # u = grad q x grad H
                for i in range(3):
                    j, l = (i + 1) % 3, (i + 2) % 3
                    for k in range(3):
                        U[i, k] += hh[j, k]*P[1][:, l] + g[j]*P[2][:, l, k] - hh[l, k]*P[1][:, j] - g[l]*P[2][:, j, k]
            out.append((U * sw).transpose(2, 0, 1, 3).reshape(v.shape[0], -1))
            I = np.stack(np.meshgrid(*[ijk[e] - dg[e] + np.arange(dg[e] + 1) + p for e in range(3)], indexing='ij'), -1).reshape(-1, 3)
            ids.append(b * s.S**3 + (I[:, 0] * s.S + I[:, 1]) * s.S + I[:, 2])
        return np.concatenate(out), np.concatenate(ids)
    def matrix(s, g0=4, g1=9):
        h = s.h; parts = []; K = 0; tot = len(s.B) * s.S**3; r = []; c = []; v = []; cnt = 0
        def quad(g): z, w = leggauss(g); z = (z + 1) / 2; w = w / 2; Z = np.stack(np.meshgrid(z, z, z, indexing='ij'), -1).reshape(-1, 3); return Z, np.einsum('i,j,k->ijk', w, w, w).ravel()
        q0, q1 = quad(g0), quad(g1)
        for i in range(s.N):
            for j in range(s.N):
                for k in range(s.N):
                    ijk = np.array([i, j, k]); mid = s.lo + h * (ijk + .5); d = min(f[0][0] for f in s.geo.faces(mid[None]))
                    if d < -h * .87: continue
                    Z, w = q1 if d < h * .87 + min(s.geo.D, 2.5*h) else q0
                    o = s.cellrows(ijk, s.lo + h * (ijk + Z), w * h**3)
                    if o is None: continue
                    F, ids = o; Ke = F @ F.T; m = len(ids); r.append(np.repeat(ids, m).astype(np.int32)); c.append(np.tile(ids, m).astype(np.int32)); v.append(Ke.ravel()); cnt += m * m
                    if cnt > 4e7: K = K + sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(tot, tot)); r, c, v, cnt = [], [], [], 0
        if cnt: K = K + sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(tot, tot))
        d = K.diagonal(); s.id = np.nonzero(d > 1e-13 * d.max())[0]; return K[s.id][:, s.id].tocsr()
def node(s_id, S): b, r = np.divmod(s_id, S**3); i, r = np.divmod(r, S * S); j, k = np.divmod(r, S); return b, np.stack([i, j, k], -1)
def windows(ids, S, B, p, mw):            # functions in windows of mw nodes a direction, with the edge functions that touch them
    pos = np.full(len(B) * S**3, -1); pos[ids] = np.arange(len(ids)); out = []; off = []
    for b, (_, _, dg) in enumerate(B):
        G = np.stack(np.meshgrid(*[np.arange(mw if d == p else mw + 1) for d in dg], indexing='ij'), -1).reshape(-1, 3); off.append((b, G))
    C = np.stack(np.meshgrid(*[np.arange(-mw + 1, S)] * 3, indexing='ij'), -1).reshape(-1, 3); al = []
    for b, G in off:
        X = C[:, None] + G[None]; ok = np.all((X >= 0) & (X < S), -1); q = np.where(ok, b * S**3 + (X[..., 0] * S + X[..., 1]) * S + X[..., 2], 0); al.append(np.where(ok, pos[q], -1))
    A = np.concatenate(al, 1); return A[(A >= 0).any(1)]
class Patch:
    def __init__(s, K, A, cut=1e-9):
        s.A = A; s.n = K.shape[0]; s.I = np.zeros((len(A), A.shape[1], A.shape[1])); d = np.sqrt(K.diagonal()); s.d = d
        for q, a in enumerate(A):
            k = np.nonzero(a >= 0)[0]; i = a[k]; M = K[i][:, i].toarray() / np.outer(d[i], d[i]); w, V = np.linalg.eigh(M); g = w > cut * w[-1]
            s.I[q][np.ix_(k, k)] = (V[:, g] / w[g]) @ V[:, g].T
    def __call__(s, r):
        z = np.append(r / s.d, 0.)[s.A]; o = np.zeros(s.n + 1); y = np.einsum('pij,pj->pi', s.I, z); np.add.at(o, s.A.ravel(), y.ravel()); return o[:-1] / s.d
def run(n, arm, p=2, D=2., fixed=0., gap=.1, r=.2, ang=(.2, .35, .15), mw=2, seed=0, tol=1e-8, ball=1, cut=1e-9):
    t = time.time(); s = Rig(n, arm, p, fixed or D / n, gap, r, ang, ball=bool(ball)); K = s.matrix(); t1 = time.time() - t
    ids = s.id; S = s.S; N = s.N; L = [(K, None, Patch(K, windows(ids, S, s.B, p, mw), cut))]; sz = [K.shape[0]]
    while N % 2 == 0 and N > 3:
        N2 = N // 2; S2 = N2 + p + 1; mats = []            # fine index i (offset p) = 2 j + k
        def T1(d):
            M = sp.lil_matrix((S, S2)); c = two(d)
            for j in range(-p, N2 + 1):
                for k, v in enumerate(c):
                    if 0 <= 2*j + k + p < S: M[2*j + k + p, j + p] += v
            return M.tocsr()
        for (_, _, dg) in s.B: mats.append(sp.kron(T1(dg[0]), sp.kron(T1(dg[1]), T1(dg[2]))))
        T = sp.block_diag(mats).tocsr()[ids]; Kc = (T.T @ L[-1][0] @ T).tocsr(); d = Kc.diagonal(); idc = np.nonzero(d > 1e-13 * d.max())[0]
        T = T[:, idc]; Kc = Kc[idc][:, idc]; L.append((Kc, T.tocsr(), Patch(Kc, windows(idc, S2, s.B, p, mw), cut))); ids, S, N = idc, S2, N2; sz.append(len(idc))
    def M(r):
        rs = [r]
        for (_, T, _) in L[1:]: rs.append(T.T @ rs[-1])
        z = L[-1][2](rs[-1])
        for l in range(len(L) - 2, -1, -1): z = L[l + 1][1] @ z + L[l][2](rs[l])
        return z
    rng = np.random.default_rng(seed); d = K.diagonal(); b = K @ (rng.standard_normal(K.shape[0]) / np.sqrt(d)); r_ = b.copy(); z = M(r_); q = z.copy(); rz = r_ @ z; r0 = rz; al = []; be = []
    for it in range(1, 501):
        Kq = K @ q; a = rz / (q @ Kq); r_ -= a * Kq; z = M(r_); rn = r_ @ z; al.append(a); be.append(rn / rz); q = z + rn / rz * q; rz = rn
        if rz < tol**2 * r0: break
    m = len(al); T = np.diag([1 / al[0]] + [1 / al[i] + be[i-1] / al[i-1] for i in range(1, m)])
    for i in range(m - 1): T[i, i+1] = T[i+1, i] = np.sqrt(abs(be[i])) / al[i]
    e = np.linalg.eigvalsh(T); cnt = np.bincount(ids // S**3) if False else sz
    return dict(arm=arm, n=n, p=p, D=D, fixed=fixed, gap=gap, ball=ball, mw=mw, steps=it, lo=float('%.3g' % e[0]), hi=float('%.3g' % e[-1]), under=int((e < .02 * e[-1]).sum()), sizes=sz, nnz=int(K.nnz), patch=int(L[0][2].I.size), t=[round(t1), round(time.time() - t)])
if __name__ == '__main__':
    kw = dict(a.split('=') for a in sys.argv[2:]); out = []; ty = dict(p=int, mw=int, ball=int); keys = ('p', 'D', 'fixed', 'gap', 'r', 'mw', 'ball')
    for arm in kw['arm'].split(','):
        for n in map(int, kw['n'].split(',')):
            o = run(n, arm, **{k: ty.get(k, float)(kw[k]) for k in keys if k in kw}, cut=float(kw.get("cut", 1e-9))); out.append(o); print(*o.values(), flush=True); json.dump(out, open(sys.argv[1], 'w'))
