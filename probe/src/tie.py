"""leaf-cell rig with rows on each connected bit of fluid in a leaf and face-weighted links between bits of adjacent leaves"""
import numpy as np, scipy.sparse as sp, scipy.linalg as sl, scipy.sparse.linalg as spl, bz
from form import MU, spans
def cross(E, a, Y):
    """does the segment from point a to each point of Y meet a piece of E"""
    hit = np.zeros(len(Y), bool); d = Y - a
    for e in E:
        if e[0] == 0:
            P, v = e[2:4], e[4:6] - e[2:4]; den = d[:, 0] * v[1] - d[:, 1] * v[0]; q = P - a
            with np.errstate(all='ignore'): t = (q[0] * v[1] - q[1] * v[0]) / den; u = (q[0] * d[:, 1] - q[1] * d[:, 0]) / den
            hit |= (t > 0) & (t < 1) & (u >= 0) & (u <= 1)
        else:
            c, r = e[2:4], e[4]; f = a - c; A = (d ** 2).sum(1); B = d @ f; C = f @ f - r * r; D = B * B - A * C; k = np.flatnonzero((D > 0) & (A > 0))
            for sg in (-1, 1):
                t = (-B[k] + sg * np.sqrt(D[k])) / A[k]; m = (t > 0) & (t < 1); th = np.arctan2(*(f + t[:, None] * d[k]).T[::-1]); th = e[5] + (th - e[5]) % (2 * np.pi); hit[k[m & (th <= e[6])]] = True
    return hit
class TP(bz.LP):
    def side(p, c, q):
        """wet intervals of side q (0 left, 1 right, 2 low, 3 high) of leaf c: along-coordinate pairs"""
        x0, x1, y0, y1 = p.bx[c]; ax = 0 if q < 2 else 1; f = p.bx[c][q]; lo, hi = (y0, y1) if ax == 0 else (x0, x1)
        if not p.iscut[c]: return ax, f, [(lo, hi)]
        T = [lo, hi]
        for e in p.near[c]:
            if e[0] == 0:
                a, b = e[2 + ax], e[4 + ax]
                if (a - f) * (b - f) < 0: T.append(e[3 - ax] + (e[5 - ax] - e[3 - ax]) * (f - a) / (b - a))
            else:
                z = e[4] ** 2 - (f - e[2 + ax]) ** 2
                if z > 0:
                    for sg in (-1, 1):
                        y = sg * np.sqrt(z); th = np.arctan2(y, f - e[2]) if ax == 0 else np.arctan2(f - e[3], y); th = e[5] + (th - e[5]) % (2 * np.pi)
                        if th <= e[6]: T.append(e[3 - ax] + y)
        T = np.unique(np.clip(T, lo, hi)); m = .5 * (T[1:] + T[:-1]); P = np.stack([np.full(len(m), f), m] if ax == 0 else [m, np.full(len(m), f)], -1); ok = p.g.sd(P) > 0; out = []
        for u, v, k in zip(T[:-1], T[1:], ok):
            if k and v > u:
                if out and out[-1][1] == u: out[-1] = (out[-1][0], v)
                else: out.append((u, v))
        return ax, f, out
    def bits(p):
        """label the points of each leaf by connected bit; p.lab, p.nb_[c], p.pid[c]"""
        g = p.g; p.iscut = np.zeros(p.nleaf, bool); p.near = [None] * p.nleaf; bb = np.empty((len(g.E), 4))
        for i, e in enumerate(g.E):
            if e[0] == 0: bb[i] = (min(e[2], e[4]), max(e[2], e[4]), min(e[3], e[5]), max(e[3], e[5]))
            else: bb[i] = (e[2] - e[4], e[2] + e[4], e[3] - e[4], e[3] + e[4])
        for c in range(p.nleaf):
            B = p.bx[c]; m = np.flatnonzero((bb[:, 0] <= B[1]) & (bb[:, 1] >= B[0]) & (bb[:, 2] <= B[3]) & (bb[:, 3] >= B[2])); m = [i for i in m if spans(np.array(g.E[i]), B)]
            if m: p.iscut[c] = True; p.near[c] = g.E[m]
        p.lab = np.zeros(p.nq, int); p.nbit = np.ones(p.nleaf, int); p.sides = {}
        for c in np.flatnonzero(p.iscut):
            S = [p.side(c, q) for q in range(4)]; p.sides[c] = S; x0, x1, y0, y1 = p.bx[c]; n = sum(len(s[2]) for s in S)
            if n < 2: continue
            cor = [((0, y0), (2, x0)), ((0, y1), (3, x0)), ((1, y0), (2, x1)), ((1, y1), (3, x1))]; j = sum(any(v in iv for iv in S[q][2]) and any(w in iv for iv in S[r][2]) for (q, v), (r, w) in cor); arcs = n - j
            if arcs < 2: continue
            s = slice(p.st[c], p.st[c + 1]); X = p.X[s]; lab = np.full(len(X), -1); L = 0
            while (lab < 0).any():
                i = int(np.flatnonzero(lab < 0)[0]); lab[i] = L; stack = [i]
                while stack:
                    i = stack.pop(); u = np.flatnonzero(lab < 0)
                    if not len(u): break
                    u = u[~cross(p.near[c], X[i], X[u])]; lab[u] = L
                    if len(u): dd = X[u] - X[i]; stack += list({int(u[np.argmax(dd @ v)]) for v in np.array([[1, 0], [-1, 0], [0, 1], [0, -1], [1, 1], [-1, -1], [1, -1], [-1, 1]])}) + [int(v) for v in u[:: max(1, len(u) // 12)]]
                L += 1
            p.lab[s] = lab; p.nbit[c] = L
        if not p.split: p.lab[:] = 0; p.nbit[:] = 1
        p.first = np.r_[0, np.cumsum(p.nbit)]; p.nP = int(p.first[-1])
    def owner(p, c, P):
        if p.nbit[c] == 1: return 0
        s = slice(p.st[c], p.st[c + 1]); v = ~cross(p.near[c], P, p.X[s])
        if not v.any(): v = np.zeros(len(v), bool); v[np.argmin(((p.X[s] - P) ** 2).sum(1))] = True
        return int(np.bincount(p.lab[s][v]).argmax())
    def adj(p, c, q):
        """leaves that share side q of leaf c"""
        k, i, j = int(p.lv[c]), int(p.li[c]), int(p.lj[c]); i, j = i + (q == 1) - (q == 0), j + (q == 3) - (q == 2); kk, a, b = k, i, j
        while kk >= 0:
            if (kk, a, b) in p.at: return [p.at[kk, a, b]]
            kk, a, b = kk - 1, a // 2, b // 2
        out, todo = [], [(k, i, j)]
        while todo:
            kk, a, b = todo.pop()
            if (kk, a, b) in p.at: out.append(p.at[kk, a, b]); continue
            if kk >= p.Lf: continue
            f = [(2 * a + (q == 0), 2 * b + t) for t in (0, 1)] if q < 2 else [(2 * a + t, 2 * b + (q == 2)) for t in (0, 1)]; todo += [(kk + 1, *z) for z in f]
        return out
    def links(p):
        """(leaf, bit, leaf', bit', solid fraction of the bit's leaf outside the bit, wet part of the leaf's side they share)"""
        p.at = {(int(k), int(i), int(j)): c for c, (k, i, j) in enumerate(zip(p.lv, p.li, p.lj))}; out = []
        for c in np.flatnonzero(p.iscut):
            s = slice(p.st[c], p.st[c + 1]); A = np.bincount(p.lab[s], p.W[s], p.nbit[c]); sig = np.maximum(1 - A / p.hh[c] ** 2, 0)
            for q in range(4):
                ax, f, iv = p.sides[c][q]; phi = {}
                for N in p.adj(c, q):
                    lo, hi = p.bx[N][2:] if ax == 0 else p.bx[N][:2]
                    for u, v in iv:
                        u, v = max(u, lo), min(v, hi)
                        if v <= u: continue
                        M = np.array([f, .5 * (u + v)] if ax == 0 else [.5 * (u + v), f]); k = (p.owner(c, M), N, p.owner(N, M)); phi[k] = phi.get(k, 0.) + (v - u) / p.hh[c]
                out += [(c, P, N, Q, sig[P], w) for (P, N, Q), w in phi.items()]
        return out
    def loads(p):
        bz.form.Problem.loads(p); f = p.case.get('force')
        if f is not None: p.fS += p.fbS; p.fL += p.fbL
    def rhs(p, U):
        U = np.atleast_2d(U.T).T; p.load = 1. if any(p.case.get(k) for k in ('P_left', 'source', 'force')) else 0.; return p.KL @ U - p.load * p.fS[:, None], p.load * p.cq[:, None] - p.CL @ U
    def assemble(p, gam=0., gamp=None, split=1, facew=1, keep=False, Z=True):
        gamp = gam if gamp is None else gamp; p.split = split; p.kind = 'B'; lk = p.lk = p.h0 / 2 ** (p.Lf if getattr(p, 'wl', 1) else 0); p.ex, p.num = {}, {}; h, i0, nl, g = p.h0, p.i0, p.nl, p.g; s2 = np.sqrt(.5); nc = p.nleaf; p.bits()
        EX = [[p.expr(int(p.lv[c]), 2 * int(p.li[c]) + a, 2 * int(p.lj[c]) + b) for a in range(3) for b in range(3)] for c in range(nc)]; nn = p.nn = len(p.num); p.ns = 2 * nn
        ND = [np.array(sorted(set().union(*e)), int) for e in EX]; cnt = np.bincount(np.concatenate(ND), minlength=nn); p.nR = nR = 3 * p.nP; EE = []
        for ex, nd in zip(EX, ND):
            pos = {u: q for q, u in enumerate(nd)}; E = np.zeros((9, len(nd)))
            for a, e in enumerate(ex):
                for u, v in e.items(): E[a, pos[u]] = v
            EE.append(E)
        w_ = 1 / (1 + lk * p.Ph); dw_ = -(w_ * w_ * lk)[:, None] * p.dPh; frc = p.case.get('force'); fw = None if frc is None else g.rot(frc(g.W(p.X))); p.fbS, p.fbL = np.zeros(p.ns), np.zeros(nl)
        def grads(c, s):
            hk = p.hh[c]; x = (p.X[s] - i0 * h) / hk - (p.li[c], p.lj[c]); (Nx, dNx), (Ny, dNy) = bz.ber(x[:, 0]), bz.ber(x[:, 1]); w, dw = w_[s], dw_[s]; E = EE[c]
            N = (Nx[:, :, None] * Ny[:, None, :]).reshape(-1, 9); gx = ((dNx[:, :, None] * Ny[:, None, :]).reshape(-1, 9) / hk * w[:, None] + N * dw[:, :1]) @ E; gy = ((Nx[:, :, None] * dNy[:, None, :]).reshape(-1, 9) / hk * w[:, None] + N * dw[:, 1:]) @ E
            return x, gx, gy, (N @ E) * w[:, None]
        r_, c_, v_, rc, cc, vc = [], [], [], [], [], []; KL = np.zeros((p.ns, nl)); LL = np.zeros((nl, nl)); CL = np.zeros((nR, nl)); cq = np.zeros(nR); p.G = np.zeros((p.nP, 3, 3)); p.cen = np.zeros((p.nP, 2)); p.rad = np.zeros((p.nP, 2)); p.items = []; p.ar = np.zeros(p.nP); p.KD = []
        for c in range(nc):
            s = slice(p.st[c], p.st[c + 1]); nd = ND[c]; m = len(nd); W = p.W[s]; x, gx, gy, Nw = grads(c, s); a, b, e, dv = p.lift(p.X[s], p.F.sh[s], p.F.dsh[s]); o = np.zeros_like(gx); q2 = np.sqrt(2 * MU * W)[:, None]
            D = np.concatenate([np.hstack([gx, o, a]) * q2, np.hstack([o, gy, b]) * q2, np.hstack([gy, gx, e]) * (q2 * s2)]); M = D.T @ D; dof = np.r_[nd, nd + nn]
            r_.append(np.repeat(dof, 2 * m)); c_.append(np.tile(dof, 2 * m)); v_.append(M[:2 * m, :2 * m].ravel()); KL[dof] += M[:2 * m, 2 * m:]; LL += M[2 * m:, 2 * m:]
            if fw is not None:
                p.fbS[nd] += Nw.T @ (W * fw[s, 0]); p.fbS[nd + nn] += Nw.T @ (W * fw[s, 1])
            it = dict(x=p.xc[c], dof=dof, D=np.linalg.qr(D, 'r') if keep and len(D) > D.shape[1] else D if keep else None, rows=[]); p.items.append(it)
            for q in range(p.nbit[c]):
                k = slice(None) if p.nbit[c] == 1 else p.lab[s] == q; P = p.first[c] + q; Wk, t = W[k], x[k]; p.ar[P] = Wk.sum(); p.cen[P] = Wk @ t / Wk.sum(); t = t - p.cen[P]; p.rad[P] = np.sqrt((Wk @ t ** 2) / Wk.sum()); t = t / p.rad[P]
                R = np.stack([np.ones(len(t)), t[:, 0], t[:, 1]]) * Wk; p.G[P] = R @ np.stack([np.ones(len(t)), t[:, 0], t[:, 1]], -1); V = R @ np.hstack([gx[k], gy[k]])
                if Z and not p.open[c]: V[0, np.flatnonzero(np.tile(cnt[nd] == 1, 2))] = 0.
                ri = 3 * P + np.arange(3); CL[ri] = R @ dv[k]; cq[ri] = R @ p.Qs[s][k]; rc.append(np.repeat(ri, 2 * m)); cc.append(np.tile(dof, 3)); vc.append(V.ravel()); it['rows'].append((P, V))
        cat = np.concatenate; mk = lambda v, r, c, sh: sp.csr_matrix((cat(v), (cat(r), cat(c))), sh); p.K0 = p.K = mk(v_, r_, c_, (p.ns, p.ns)); p.C = mk(vc, rc, cc, (nR, p.ns)); p.KL, p.LL, p.CL, p.cq = KL, LL, CL, cq; p.T = sp.csr_matrix((nR, nR)); p.lk_ = []
        if gam > 0 or gamp > 0:
            jr, jc, jv, tr, tc, tv = [], [], [], [], [], []; p.lk_ = p.links()
            if not getattr(p, "xl", 1): p.lk_ = [l for l in p.lk_ if p.lv[l[0]] == p.lv[l[2]]]
            for c, q, N, Q, sig, phi in p.lk_:
                th = sig * (phi if facew else 1.)
                if th <= 0: continue
                s = np.arange(p.st[N], p.st[N + 1]); s = s if p.nbit[N] == 1 else s[p.lab[s] == Q]; W = p.W[s]; xc, ax, ay, _ = grads(c, s); xn, bx, by, _ = grads(N, s); nd = np.union1d(ND[c], ND[N]); ic, iN = np.searchsorted(nd, ND[c]), np.searchsorted(nd, ND[N])
                gx = np.zeros((len(s), len(nd))); gy = gx.copy(); gx[:, ic] += ax; gx[:, iN] -= bx; gy[:, ic] += ay; gy[:, iN] -= by; o = np.zeros_like(gx); q2 = np.sqrt(2 * MU * W * gam * th)[:, None]; D = np.concatenate([np.hstack([gx, o]) * q2, np.hstack([o, gy]) * q2, np.hstack([gy, gx]) * (q2 * s2)]); M = D.T @ D; dof = np.r_[nd, nd + nn]
                jr.append(np.repeat(dof, len(dof))); jc.append(np.tile(dof, len(dof))); jv.append(M.ravel())
                P, S = p.first[c] + q, p.first[N] + Q; tP, tS = (xc - p.cen[P]) / p.rad[P], (xn - p.cen[S]) / p.rad[S]; w2 = W * w_[s] ** 2 * gamp * th / MU; o1 = np.ones(len(s)); RS = np.stack([o1, tS[:, 0], tS[:, 1]])
                rr = p.hh[N] / p.hh[c]; e0 = np.array([p.li[N] * rr - p.li[c], p.lj[N] * rr - p.lj[c]]) + p.cen[S] * rr; A = np.eye(3); A[1:, 0] = (e0 - p.cen[P]) / p.rad[P]; A[1, 1], A[2, 2] = p.rad[S] * rr / p.rad[P]           # R_P = A R_S on the neighbour's bit
                Lc = np.linalg.cholesky((RS * w2) @ RS.T) if gamp > 0 else np.zeros((3, 3)); Lt = np.hstack([Lc.T @ A.T, -Lc.T]); ri = np.r_[3 * P + np.arange(3), 3 * S + np.arange(3)]; T = Lt.T @ Lt
                tr.append(np.repeat(ri, 6)); tc.append(np.tile(ri, 6)); tv.append(T.ravel())
                if keep: p.items.append(dict(x=max(p.xc[c], p.xc[N]), dof=dof, D=np.linalg.qr(D, 'r') if len(D) > D.shape[1] else D, rows=[], z=(P, S, Lt)))
            if jr: p.J = mk(jv, jr, jc, (p.ns, p.ns)); p.K = (p.K0 + p.J).tocsr(); p.T = mk(tv, tr, tc, (nR, nR))
        p.h = h / 2 ** p.Lf; p.loads() if not p.g.ends or True else None; p.h = h
        if p.flux: SS = sum(v[0] for v in p.flux.values()); T = sum(v[1] for v in p.flux.values()); p.C = sp.vstack([p.C, sp.csr_matrix(SS)]).tocsr(); p.CL = np.vstack([p.CL, T]); p.cq = np.r_[p.cq, p.qtot]; p.T = sp.block_diag([p.T, sp.csr_matrix((1, 1))]).tocsr()
    def reduce(p):
        d = p.K.diagonal(); p.kS = np.flatnonzero(d > 0); p.sc = 1 / np.sqrt(d[p.kS]); S = sp.diags(p.sc); K = (S @ p.K[p.kS][:, p.kS] @ S).tocsr(); C = (p.C[:, p.kS] @ S).tocsr(); r = np.sqrt(np.asarray(C.multiply(C).sum(1)).ravel() + p.T.diagonal()); p.kC = np.flatnonzero(r > 0); p.rs = 1 / r[p.kC]; Q = sp.diags(p.rs); p.Ts = (Q @ p.T[p.kC][:, p.kC] @ Q).tocsr(); return K, (Q @ C[p.kC]).tocsr()
def lu(p, U, ref=3, drop=None, tiny=0.):
    """pivoted, no shift; the closed box's constant pressure is fixed at row 1 of the largest bit"""
    f, c = p.rhs(U); K, C = p.reduce(); b, c, kC = -p.sc[:, None] * f[p.kS], p.rs[:, None] * c[p.kC], p.kC; keep = np.ones(len(kC), bool)
    if drop is not None: keep &= ~np.isin(kC, drop)
    if not p.flux: keep &= kC != 3 * int(np.argmax(p.ar))
    C, c, T = C[keep], c[keep], p.Ts[keep][:, keep]; n = K.shape[0]; A = sp.bmat([[K, C.T], [C, -T]]).tocsc(); F = spl.splu(A); r = np.r_[b, c]; z = F.solve(r)
    for _ in range(ref): z = z + F.solve(r - A @ z)
    y = np.zeros((len(kC), z.shape[1])); y[keep] = z[n:]; S, mu = p.back(z[:n], y); p.nnz = (A.nnz, F.L.nnz + F.U.nnz); return S, mu, float(abs(z[:n]).max()), float(np.linalg.norm(r - A @ z) / np.linalg.norm(r))
def qr(p, U, r=1e8, passes=2, B=24):
    """shift-free: orthogonal triangulation (a moving front) of energy rows and sqrt(r) times unit-length constraint rows; row links enter through three extra unknowns a link with unit energy. Nothing added, nothing dropped"""
    ns = p.ns; f, c0 = p.rhs(U); nm = f.shape[1]; assert not p.load; zs = [i for i, t in enumerate(p.items) if 'z' in t]; nz = 3 * len(zs); N = ns + nz; ZR = {}
    for q, i in enumerate(zs):
        P, S, Lt = p.items[i]['z']; id_ = ns + 3 * q + np.arange(3); ZR.setdefault(P, []).append((id_, Lt[:, :3].T)); ZR.setdefault(S, []).append((id_, Lt[:, 3:].T))
    d2 = np.r_[p.K.diagonal(), np.ones(nz)]; sc = np.zeros(N); sc[d2 > 0] = 1 / np.sqrt(d2[d2 > 0]); R_ = []; own = []
    for q, t in enumerate(p.items):
        D = t['D']; k = len(t['dof']); X = np.zeros((len(D), nm)) if D.shape[1] == k else D[:, k:] @ U; L = [(t['dof'], D[:, :k] * sc[t['dof']], X, None)]
        for P, V in t['rows']:
            z = ZR.get(P, []); dof = np.concatenate([t['dof']] + [v[0] for v in z]); A = np.hstack([V] + [v[1] for v in z]) * sc[dof]; b = -c0[3 * P:3 * P + 3]; n_ = np.sqrt((A ** 2).sum(1)); n_ = np.where(n_ > 0, 1 / np.where(n_ > 0, n_, 1), 0.); own.append((dof, A * n_[:, None], b * n_[:, None])); L.append((dof, own[-1][1], own[-1][2], len(own) - 1))
        R_.append((t['x'], L))
    for q in range(len(zs)): id_ = ns + 3 * q + np.arange(3); R_.append((p.items[zs[q]]['x'], [(id_, np.eye(3), np.zeros((3, nm)), None)]))
    order = np.argsort([t[0] for t in R_], kind='stable'); last = np.full(N, -1)
    for t, i in enumerate(order):
        for q in R_[i][1]: last[q[0]] = t
    y = [np.zeros((3, nm)) for _ in own]; out = []
    for ps in range(passes):
        front = np.zeros(0, int); R = np.zeros((0, nm)); Rs = []; done = 0
        for a0 in range(0, len(order), B):
            q = order[a0:a0 + B]; new = np.unique(np.concatenate([v[0] for i in q for v in R_[i][1]])); new = new[sc[new] > 0]; done += len(q); cols = np.union1d(front, new); fin = last[cols] < done; cols = np.r_[cols[fin], cols[~fin]]; nf = int(fin.sum()); pos = np.full(N, -1); pos[cols] = np.arange(len(cols)); rows = []
            if len(R): A = np.zeros((len(R), len(cols) + nm)); A[:, pos[front]] = R[:, :-nm]; A[:, -nm:] = R[:, -nm:]; rows.append(A)
            for i in q:
                for dof, M, b, w in R_[i][1]:
                    k = sc[dof] > 0
                    if w is not None: M, b = np.sqrt(r) * M, np.sqrt(r) * (b + y[w] / r)
                    A = np.zeros((len(M), len(cols) + nm)); A[:, pos[dof[k]]] = M[:, k]; A[:, -nm:] = b; rows.append(A)
            A = np.concatenate(rows)
            if len(A) < len(cols): A = np.concatenate([A, np.zeros((len(cols) - len(A), A.shape[1]))])
            R = sl.qr(A, mode='r', overwrite_a=True, check_finite=False)[0][:len(cols)]; Rs.append((cols, R[:nf].copy(), nf)); R = R[nf:, nf:]; front = cols[nf:]
        x = np.zeros((N, nm))
        for cols, r_, nf in Rs[::-1]:
            if nf: x[cols[:nf]] = sl.solve_triangular(r_[:, :nf], -r_[:, -nm:] - r_[:, nf:-nm] @ x[cols[nf:]], check_finite=False)
        F = np.zeros((nm, nm)); row = 0.
        for _, L in R_:
            for dof, M, b, w in L:
                e = M @ x[dof] + b
                if w is None: F += e.T @ e
                else: y[w] += r * e; F += y[w].T @ e; row += (e ** 2).sum()
        out.append(np.diag(F).tolist())
    piv = np.concatenate([abs(np.diag(r_)) for _, r_, nf in Rs if nf]); return out, float(piv.min()), float(abs(x[:ns]).max()), float(np.sqrt(row))
def strength(p):
    """least eigenvalue of the scaled energy matrix, and of the row matrix C K^-1 C' + T in the bits' own mass (and in mass + T), constant left out"""
    K, C = p.reduce(); n = K.shape[0]; lam = float(spl.eigsh(K, 1, sigma=0, which='LM', return_eigenvectors=False)[0]) if n > 50 else float(np.linalg.eigvalsh(K.toarray())[0])
    F = spl.splu(K.tocsc()); Cd = C.toarray(); S = Cd @ F.solve(Cd.T) + p.Ts.toarray(); S = .5 * (S + S.T); M = sl.block_diag(*p.G)[np.ix_(p.kC, p.kC)] * np.outer(p.rs, p.rs); one = np.zeros(p.nR); one[::3] = 1; v = (one[p.kC] / p.rs); out = []
    for Me in (M, M + p.Ts.toarray()):
        d = 1 / np.sqrt(np.diag(Me)); Li = np.linalg.inv(np.linalg.cholesky(Me * np.outer(d, d))) * d; u = np.linalg.solve(Li.T, v); u /= np.linalg.norm(u); H = Li @ S @ Li.T; H = .5 * (H + H.T) + 10 * np.outer(u, u); out.append(float(np.linalg.eigvalsh(H)[0]))
    return lam, out[0], out[1]
