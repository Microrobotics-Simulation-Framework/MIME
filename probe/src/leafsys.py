"""leafsys.py: roots, moments and the flux of every wet part of a face, in the functions of space.py."""
import numpy as np, scipy.sparse as sp, bx, fd, mot, mg, space
from core import gauss
def bern3(X, a, l): t = (X - a) / l; return space.tens([space.bern(t[:, d], 2) for d in range(3)])
class Leaves:
    """what does not depend on the choice of functions: wet boxes, roots and data in Bernstein functions of each leaf's wet box"""
    def __init__(s, S, load=False):
        s.S = S; s.k = np.array([k for k, x in S.leaf]); s.I = np.array([x for k, x in S.leaf], np.int64); nl = s.nl = len(s.k); s.h = h = S.h0 / 2.**s.k; gx, gw = gauss(4); qx, qw = gauss(8); lo, hi = np.empty((nl, 3)), np.empty((nl, 3)); bx.extents(s.I, h, S.org, S.C, S.R, gx, gw, gx, gw, lo, hi); s.lo, s.hi = lo, hi; l = hi - lo
        refd = np.zeros((nl, 6), np.int64); at = {(int(k),) + tuple(x.tolist()): i for i, (k, x) in enumerate(zip(s.k, s.I))}
        for i in range(nl):
            if s.k[i] < S.L:
                for q in range(6): y = s.I[i].copy(); y[q // 2] += 2 * (q % 2) - 1; p = 2 * y - S.o[s.k[i] + 1]; refd[i, q] = ((p >= 0) & (p < S.n[s.k[i] + 1])).all()
        own = np.tile(np.arange(27), (nl, 1)); e = np.zeros((nl, 3, 2), np.int64); z = np.ones((nl, 3, 2)); deg = np.full((nl, 3), 2); N = np.tile(np.eye(27), (nl, 1, 1)); o = [np.empty((nl, 81, 81)), np.empty((nl, 4, 81)), np.empty((nl, 81)), np.empty((nl, 4)), np.empty((nl, 4, 4)), np.empty(nl), np.empty(nl), np.zeros(nl)]
        a = (s.I, h, S.org, S.C, S.R, float(S.lk[0]), gx, gw, gx, gw, qx, qw, own, e, lo, l, z, deg, N, refd, 2, 0)
        bx.asm2(*a[:5], np.array([1., 0, 0]), *a[5:], *o); s.Re = fd.strain_root(o[0]); s.Bv = o[1][:, 1:]; s.vol = o[6]
        if load: s.fe, s.ge, e0 = np.empty((nl, 81, 6)), np.empty((nl, 4, 6)), np.empty((nl, 6, 6)); V = np.eye(6); V[3:] /= S.R[0]; mot.asm6(*a, V, s.fe, s.ge, e0); D = e0.sum(0); s.D0 = np.tril(D) + np.tril(D, -1).T
        # wet parts of the faces: (finer side i, other side j, direction, sign, points, weights times w)
        P, W = np.empty((60000, 3)), np.empty(60000); m = np.empty((nl, 3)); s.part = []
        for i in range(nl): n = bx.cell_quad(S.org + h[i] * s.I[i], h[i], S.C, S.R, gx, gw, gx, gw, P, W); m[i] = W[:n] @ ((P[:n] - lo[i]) / l[i]) / W[:n].sum()
        s.mt = m; e1, e2 = np.empty(3), np.empty(3)
        for i in range(nl):
            k = int(s.k[i])
            for d in range(3):
                for t in (0, 1):
                    if refd[i, 2 * d + t]: continue
                    y = s.I[i].copy(); y[d] += 2 * t - 1; j = at.get((k,) + tuple(y.tolist())); 
                    if j is None: j = next((at[q] for q in ((r,) + tuple((y >> k - r).tolist()) for r in range(k - 1, -1, -1)) if q in at), None)
                    elif t == 0: continue
                    if j is None: continue
                    x = S.org + h[i] * s.I[i]; n = bx.face_quad(d, x[d] + h[i] * t, x[(d + 1) % 3], x[(d + 2) % 3], h[i], S.C, S.R, 0, qx, qw, P, W)
                    if n and W[:n].sum() > 0:
                        ph = np.array([sum(bx.phis(P[q], S.C, S.R, 0, e1, e2)[::2]) for q in range(n)]); s.part.append((i, j, d, 2 * t - 1, P[:n].copy(), W[:n] / (1 + float(S.lk[0]) * ph)))
        s.np = len(s.part)
class System:
    def __init__(s, LV, mode):
        S = LV.S; s.S, s.LV, s.mode = S, LV, mode; nl = LV.nl; s.M = M = mg.Mesh(S, S.L); s.sp = Sp = space.Space(S, M, LV.lo, LV.hi, mode); n = s.n = 3 * Sp.n; s.nl = nl; I3 = np.eye(3); s.cell = M.of_leaf; r, c, v, br, bc, bv, fr, fc, fv = ([] for _ in range(9)); s.loc = []; s.own = []
        for i in range(nl):
            q, X = Sp.local(M.of_leaf[i]); X3 = np.kron(X, I3); q3 = (3 * q[:, None] + np.arange(3)).ravel(); s.loc.append((q3, X3)); g = [j for j in Sp.incell[M.of_leaf[i]] if len(Sp.g[j].supp) == 1]; s.own.append((3 * Sp.cols(g)[:, None] + np.arange(3)).ravel())
            A = LV.Re[i] @ X3; a, b = np.indices(A.shape); r.append(81 * i + a.ravel()); c.append(q3[b.ravel()]); v.append(A.ravel()); A = LV.Bv[i] @ X3; a, b = np.indices(A.shape); br.append(3 * i + a.ravel()); bc.append(q3[b.ravel()]); bv.append(A.ravel())
        pi = np.array([(p[0], p[1]) for p in LV.part], np.int64).reshape(-1, 2); s.pi = pi; s.sg = np.array([p[3] for p in LV.part])
        for t, (i, j, d, sg, P, w) in enumerate(LV.part):
            a_, b_ = M.of_leaf[i], M.of_leaf[j]; js = Sp.incell[a_]; ok = np.concatenate([np.full(Sp.g[x].n, b_ in Sp.g[x].supp) for x in js]); q, X = Sp.local(a_); q = q[ok]; T = bern3(P, LV.lo[i], LV.hi[i] - LV.lo[i]) @ X[:, ok]; f = w @ T; fr.append(np.full(len(q), t)); fc.append(3 * q + d); fv.append(f)
            for u, sn in ((i, sg), (j, -sg)):
                Q = (P - LV.lo[u]) / (LV.hi[u] - LV.lo[u]) - LV.mt[u]; A = sn * (Q * w[:, None]).T @ T; a, b = np.indices(A.shape); br.append(3 * u + a.ravel()); bc.append(3 * q[b.ravel()] + d); bv.append(A.ravel())
        cat = np.concatenate; s.D = sp.csr_matrix((cat(v), (cat(r), cat(c))), (81 * nl, n)); s.F = sp.csr_matrix((cat(fv), (cat(fr), cat(fc))), (LV.np, n)); B = sp.csr_matrix((cat(bv), (cat(br), cat(bc))), (3 * nl, n)); s.kd = np.asarray(s.D.multiply(s.D).sum(0)).ravel(); assert (s.kd > 0).all()
        # flux out of leaf i through its parts: Inc (+ for the side whose outward normal has the sign of the part)
        t = np.arange(LV.np); s.Inc = sp.csr_matrix((cat([s.sg, -s.sg]).astype(float), (cat([pi[:, 0], pi[:, 1]]), cat([t, t]))), (nl, LV.np)); s.Bmraw = B; s.B0 = (s.Inc @ s.F).tocsr()
        s.Dt = s.D.T.tocsr(); s.scale()
    def scale(s):
        """moment rows made unit by their leaf's own functions (outer loop), and the four rows of a leaf scaled together for the cycle, as the first code does"""
        nl = s.nl; Q, M4, R3 = [], np.zeros((nl, 4, 4)), np.zeros((nl, 3, 3)); s.koo = np.ones(nl); Rw = s.Bmraw.tocsr(); B0 = s.B0.tocsr()
        for i in range(nl):
            q3, X3 = s.loc[i]; u = s.own[i]; pos = {int(x): t for t, x in enumerate(q3)}; iu = np.array([pos[int(x)] for x in u]); A = s.LV.Re[i] @ X3[:, iu]; sc = 1 / np.linalg.norm(A, axis=0); Uo, sv, Vt = np.linalg.svd(A * sc, full_matrices=False); s.koo[i] = sv[-1] / sv[0]
            B4 = sp.vstack([B0[i], Rw[3 * i:3 * i + 3]]).tocsr(); J = np.unique(B4.indices); B4 = B4[:, J].toarray(); o = np.isin(J, u); at = np.searchsorted(J[o], u); assert o.any()
            Bo = np.zeros((4, len(u))); Bo[:, :] = 0; po = {int(x): t for t, x in enumerate(J)}
            for t, x in enumerate(u):
                if int(x) in po: Bo[:, t] = B4[:, po[int(x)]]
            Wo = (Vt @ (Bo * sc).T) / sv[:, None]; W3 = Wo[:, 1:]; cs = np.linalg.norm(W3, axis=0); q, r = np.linalg.qr(W3 / cs); R3[i] = np.linalg.inv(r).T / cs; Q.append((u, sc[:, None] * (Vt.T @ (q / sv[:, None])))); Wt = np.vstack([Wo, B4[:, ~o].T / np.sqrt(s.kd[J[~o]])[:, None]]); cs = np.linalg.norm(Wt, axis=0); r = np.linalg.qr(Wt / cs, mode='r'); r = r * np.sign(np.diag(r))[:, None]; M4[i] = np.linalg.inv(r).T / cs
        bs = lambda A: sp.bsr_matrix((A, np.arange(nl), np.arange(nl + 1)), shape=(len(A[0]) * nl,) * 2).tocsr(); s.R3 = R3; s.Bm = (bs(R3) @ Rw).tocsr(); s.Bmt = s.Bm.T.tocsr(); r, c, v = [], [], []
        for i, (u, A) in enumerate(Q): a, b = np.indices(A.shape); r.append(u[a.ravel()]); c.append(3 * i + b.ravel()); v.append(A.ravel())
        s.Q = sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), (s.n, 3 * nl)); s.Qt = s.Q.T.tocsr()
        ix = np.concatenate([np.arange(nl)[:, None], nl + np.arange(3 * nl).reshape(nl, 3)], 1).ravel(); s.B = (bs(M4) @ sp.vstack([B0, Rw]).tocsr()[ix]).tocsr(); s.B.eliminate_zeros(); s.one = 1 / M4[:, 0, 0]; o = np.zeros(4 * nl); o[::4] = s.one; s.S.one = o / np.linalg.norm(o)
