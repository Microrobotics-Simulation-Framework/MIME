"""sel.py: extra coarse functions at a merge, chosen by one small eigenproblem at each entity between the merged cells.
Parents: the next coarser cells. A function's class is the set of parents it touches; one parent = inside. Classes are taken in order of falling number of parents.
For a class s with star w (the patch that holds it) and v in the rows:
 z = v's coefficients on s, less what earlier classes put there; c = the coarse functions first met on s (what the star cannot restore first, then least energy); y = z - E c; T y = the least-energy field in the star, in its rows, with coefficients y on s and nothing on earlier classes.
 v = E c + sum T y + fields inside one parent. Ratio: energy of T y against v's energy on the star's cells, over all v in the rows of those cells. Directions over tau: T y joins the coarse functions.
"""
import numpy as np, scipy.sparse as sp

CUT = 1e-10

def svdk(A):
    return np.linalg.svd(A, full_matrices=False)

def basis(D, G):
    """columns of D scaled; energy-orthonormal basis of the functions (cut) and of their part in the rows. returns (B, U, M parts)"""
    nr = np.linalg.norm(D, axis=0); d = np.where(nr > 0, 1 / np.where(nr > 0, nr, 1), 0)
    if D.shape[1] == 0: z = np.zeros((0, 0)); return z, np.zeros((D.shape[0], 0)), z, np.zeros(0), 0, np.eye(G.shape[0]), z, np.ones(G.shape[0]), 0
    U, s, V = svdk(D * d); k = s > CUT * s[0]; B = d[:, None] * (V[k].T / s[k]); U = U[:, k]
    M = G @ B; rn = np.linalg.norm(M, axis=1); big = np.linalg.norm(abs(G) @ abs(B), axis=1); ok = rn > 1e-13 * np.maximum(big, 1e-300); rs = np.where(ok, 1 / np.where(ok, rn, 1), 1.); M = np.where(ok[:, None], M * rs[:, None], 0.)
    Q, t, W = np.linalg.svd(M, full_matrices=True); r = int((t > CUT * max(t[0], 1e-300)).sum()) if len(t) and t[0] > 0 else 0
    return B, U, Q, t, r, None, W, rs, int((~k).sum())

class Sel:
    def __init__(s, l, E, kids, tau, wrong=0., more=True, mode='free', normal=None):
        """l: level (D, G, Sp, Sr, starcells, byc, drow). E: coarse functions on the level's functions. kids: cells of each parent. wrong: a planted error in c (control)
        mode 'free': the ratio's lower part is v's energy on the star's cells, v free outside. mode 'rows': it is the least energy of a field in the star with the same y that need not meet any row (the price of the rows; no larger problem than the star's own).
        normal: marks the functions that are normal values on a face's plane; then each class is taken in two, normal values first, and only they are tested"""
        s.l, s.tau, s.wrong = l, tau, wrong; n = l.n; nc = l.nb; pc = np.full(nc, -1)
        for p, k in enumerate(kids): pc[k] = p
        s.pc = pc; s.E = E.tocsr(); s.Ec = E.tocsc(); Sp = l.Sp; s.G = l.G.tocsr(); s.Dr = l.D.tocsr()
        o = np.argsort(l.drow, kind='stable'); b = np.concatenate([[0], np.cumsum(np.bincount(l.drow, minlength=nc))]); s.rows = [o[b[e]:b[e + 1]] for e in range(nc)]
        cells = [np.sort(Sp.indices[Sp.indptr[j]:Sp.indptr[j + 1]]) for j in range(n)]; par = [tuple(np.unique(pc[c])) for c in cells]
        cl = {}
        for j in range(n):
            if len(par[j]) > 1: cl.setdefault(par[j], []).append(j)
        s.order = sorted(cl, key=lambda t: (-len(t), t)); s.proc = np.zeros(n, bool); s.used = np.zeros(E.shape[1], bool)
        s.in_ = [[] for _ in range(n)]                        # classes whose E c or T y reaches function j
        at = {}
        for i, t in enumerate(l.starcells):
            for e in t: at.setdefault(int(e), []).append(i)
        s.st = l.starcells; s.out = []; s.maps = []; s.info = []; s.more, s.mode = more, mode; s.ext = []; whole = np.array([len(k) == 1 for k in kids])
        for t in s.order:
            J = np.array(cl[t]); U = np.unique(np.concatenate([cells[j] for j in J]))
            if all(whole[p] for p in t): s.proc[J] = True; s.used[np.unique(s.E[J].indices)] = True; s.info.append(dict(par=len(t), skip=1)); continue
            c = [i for i in at.get(int(U[0]), []) if np.isin(U, s.st[i]).all()]; nost = not c
            w = U if nost else s.st[min(c, key=lambda i: len(s.st[i]))]
            if normal is None: s.one(t, J, w, nost)
            else:
                for q, test in ((J[normal[J]], True), (J[~normal[J]], False)):
                    if len(q): s.one(t, q, w, nost, test)
    def inside(s, w):
        l = s.l; m = np.zeros(l.nb); m[w] = 1; q = np.unique(np.concatenate([l.Sr.indices[l.Sr.indptr[e]:l.Sr.indptr[e + 1]] for e in w])); return q, np.array([m[l.Sp.indices[l.Sp.indptr[j]:l.Sp.indptr[j + 1]]].all() for j in q])
    def one(s, t, J, w, nost, test=True):
        l = s.l; T, ins = s.inside(w); F = T[ins]; low = F[~s.proc[F] & ~np.isin(F, J)]; rr = np.concatenate([s.rows[e] for e in w]); gr = np.concatenate([l.byc[e] for e in w])
        DT = s.Dr[rr][:, T].toarray(); GT = s.G[gr][:, T].toarray(); iJ = np.searchsorted(T, J); il = np.searchsorted(T, low)
        # the least-energy completion on the lower functions
        B, U, Q, tt, r, _, W, rs, cut = basis(DT[:, il], GT[:, il]); GJ = GT[:, iJ] * rs[:, None]; DJ = DT[:, iJ]
        X0 = -(W[:r].T / tt[:r]) @ (Q[:, :r].T @ GJ) if r else np.zeros((B.shape[1], len(J))); H = DJ + U @ X0
        if B.shape[1] > r: K = W[r:].T; UK = U @ K; X1 = UK.T @ H; H = H - UK @ X1; X2 = UK.T @ H; H = H - UK @ X2; X0 = X0 - K @ (X1 + X2)
        Fz = Q[:, r:].T @ GJ; ab = abs(Q[:, r:].T) @ abs(GJ); Fz = np.where(abs(Fz) > 1e-12 * ab, Fz, 0.)        # an entry that is a sum of its own rounding is none
        # the coarse functions first met here. Ranks of net fluxes are read column by column: a column in the units of its own terms, then of length one
        def unit(X):
            f = Fz @ X; f = np.where(abs(f) > 1e-11 * (abs(Fz) @ abs(X)), f, 0.); n = np.linalg.norm(f, axis=0); return f / np.where(n > 0, n, 1), np.where(n > 0, 1 / np.where(n > 0, n, 1), 1.)
        Cs = np.unique(s.E[J].indices); Cs = Cs[~s.used[Cs]]; s.used[Cs] = True; Es = s.E[J][:, Cs].toarray(); dJ = 1 / np.linalg.norm(DJ, axis=0); nx = 0
        fj = np.linalg.norm(Fz, axis=0); fj = np.where(fj > 0, 1 / np.where(fj > 0, fj, 1), 0.)
        if Fz.size and s.more:                                     # net fluxes no coarse function carries (a face in several wet parts): one more function each, y on s alone
            FE, _ = unit(Es); u, q, v = np.linalg.svd(FE, full_matrices=False); u = u[:, q > 1e-8]; A = (Fz - u @ (u.T @ Fz)) * fj; a, q, b = np.linalg.svd(A, full_matrices=False); nx = int((q > 1e-8).sum())
            if nx: Ex = fj[:, None] * b[:nx].T; Ex = Ex / np.linalg.norm(DJ @ Ex, axis=0); Es = np.hstack([Es, Ex]); s.ext.append((J, Ex))
        Mc = np.zeros((Es.shape[1], len(J)))
        if Es.shape[1]:
            FE, de = unit(Es); EE = Es * de; u, q, v = np.linalg.svd(FE, full_matrices=True); k = int((q > 1e-8).sum()) if q.size else 0
            Mc = (v[:k].T / q[:k]) @ (u[:, :k].T @ Fz); N = v[k:].T; HE = H @ EE @ N; hn = np.linalg.norm(HE, axis=0); hn = np.where(hn > 0, hn, 1); Mc = Mc + N @ (np.linalg.lstsq(HE / hn, H - H @ (EE @ Mc), rcond=1e-12)[0] / hn[:, None]); Mc = de[:, None] * Mc
        if s.wrong: Mc = Mc * (1 + s.wrong)
        if s.mode == 'rows':
            Y = np.eye(len(J)) - Es @ Mc; H0 = DJ - U @ (U.T @ DJ); H0 = H0 - U @ (U.T @ H0); a, q, b = np.linalg.svd(Y * dJ, full_matrices=False); Y = a[:, q > 1e-10 * max(q[0], 1e-300)] if q[0] > 1e-10 else Y[:, :0]; k = 0; sg2 = np.zeros(0); left = 0.; k0 = 0
            if Y.shape[1]:
                r0 = np.linalg.norm(H0 @ Y, axis=0); Y = Y / r0; a, q, b = np.linalg.svd(H0 @ Y, full_matrices=False); g = q > CUT * q[0]; k0 = int((~g).sum()); Y = Y @ (b[g].T / q[g]); u, sg, v = np.linalg.svd(np.linalg.qr(H, mode='r') @ Y, full_matrices=False); sg2 = sg**2; k = int((sg2 > s.tau).sum()) if s.tau is not None and test else 0; left = float(np.linalg.norm(Fz @ Y, 2) / max(np.linalg.norm(Fz * dJ), 1e-300)) if Fz.size else 0.
            Fo = np.concatenate([J, low]); s.proc[J] = True
            if k: yk = Y @ (v[:k].T / sg[:k]); s.out.append((Fo, np.vstack([np.eye(len(J)), B @ X0]) @ yk, rr, H @ yk, w))
            s.info.append(dict(par=len(t), nJ=len(J), nC=len(Cs), cells=len(w), size=len(F), sel=k, more=nx, ratio=[float(x) for x in sg2[:8]], left=left, nost=int(nost), grew=0, cut=[cut, k0], test=test)); return
        # z as a map of v
        src = sorted(set(a for j in J for a in s.in_[j])); V = set(J.tolist())
        for a in src: V.update(s.maps[a]['V'].tolist())
        V = np.array(sorted(V)); Z = np.zeros((len(J), len(V))); Z[np.arange(len(J)), np.searchsorted(V, J)] = 1
        for a in src:
            m = s.maps[a]; q = np.searchsorted(V, m['V']); Z[:, q] -= s.E[J][:, m['C']].toarray() @ m['c']; pos = {int(f): i for i, f in enumerate(m['F'])}
            ii = [i for i, j in enumerate(J) if int(j) in pos]
            if ii: Z[np.ix_(ii, q)] -= m['T'][[pos[int(J[i])] for i in ii]] @ m['y']
        c = Mc @ Z; Y = Z - Es @ c; cx = Es[:, len(Cs):] @ c[len(Cs):]; c = c[:len(Cs)]; Tm = np.vstack([np.eye(len(J)), B @ X0]); Fo = np.concatenate([J, low])
        # the region: the star, with the stars of classes z depends on when one of its functions does not touch it
        om = np.unique(w); grew = 0
        while True:
            To = np.unique(np.concatenate([l.Sr.indices[l.Sr.indptr[e]:l.Sr.indptr[e + 1]] for e in om])); miss = V[~np.isin(V, To)]
            if len(miss) == 0: break
            grew += 1; om = np.unique(np.concatenate([om] + [l.Sp.indices[l.Sp.indptr[j]:l.Sp.indptr[j + 1]] for j in miss]))
        if grew: DO = s.Dr[np.concatenate([s.rows[e] for e in om])][:, To].toarray(); GO = s.G[np.concatenate([l.byc[e] for e in om])][:, To].toarray()
        else: DO, GO = DT, GT
        B2, _, Q2, t2, r2, _, W2, rs2, cut2 = basis(DO, GO); K = B2 @ W2[r2:].T
        YK = Y @ K[np.searchsorted(To, V)]; Hr = np.linalg.qr(H, mode='r'); u, sg, v = np.linalg.svd(Hr @ YK, full_matrices=False); sg2 = sg**2; k = int((sg2 > s.tau).sum()) if s.tau is not None and test else 0
        left = float(np.linalg.norm(Fz @ YK, 2) / max(np.linalg.norm(Fz * dJ), 1e-300)) if Fz.size else 0.
        i = len(s.maps); s.maps.append(dict(V=V, C=Cs, c=c, y=Y, T=Tm, F=Fo, J=J, x=cx)); s.proc[J] = True
        rch = set(Fo.tolist()); rch.update(np.unique(s.Ec[:, Cs].indices).tolist() if len(Cs) else [])
        for f in rch:
            if not s.proc[f]: s.in_[f].append(i)
        if k: yk = YK @ (v[:k].T / sg[:k]); s.out.append((Fo, Tm @ yk, rr, H @ yk, w))
        s.info.append(dict(par=len(t), nJ=len(J), nC=len(Cs), cells=len(w), size=len(To), sel=k, more=nx, ratio=[float(x) for x in sg2[:8]], left=left, nost=int(nost), grew=grew, cut=[cut, cut2], par_id=[int(x) for x in t]))
    def columns(s):
        l = s.l; m = sum(x[1].shape[1] for x in s.out); r, c, v, r2, c2, v2 = ([np.zeros(0, int)] for _ in range(6)); a = 0
        for F, X, rr, Y, w in s.out:
            k = X.shape[1]; q = np.arange(a, a + k); a += k
            r.append(np.repeat(F, k)); c.append(np.tile(q, len(F))); v.append(X.ravel()); r2.append(np.repeat(rr, k)); c2.append(np.tile(q, len(rr))); v2.append(np.where(abs(Y) > 1e-300, Y, 0).ravel())
        f = lambda v, r, c, n: sp.csc_matrix((np.concatenate(v).astype(float), (np.concatenate(r), np.concatenate(c))), (n, m)); return f(v, r, c, l.n), f(v2, r2, c2, l.D.shape[0])
    def extra(s):
        m = sum(x[1].shape[1] for x in s.ext); r, c, v, a = [], [], [], 0
        for J, X in s.ext: k = X.shape[1]; r.append(np.repeat(J, k)); c.append(np.tile(np.arange(a, a + k), len(J))); v.append(X.ravel()); a += k
        return sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), (s.l.n, m))
    def rebuild(s, v):
        """E c + sum T y for given v (columns): the rest must sit inside parents"""
        x = np.zeros_like(v)
        for m in s.maps: q = v[m['V']]; x += s.Ec[:, m['C']] @ (m['c'] @ q); np.add.at(x, m['F'], m['T'] @ (m['y'] @ q)); np.add.at(x, m['J'], m['x'] @ q)
        return x
