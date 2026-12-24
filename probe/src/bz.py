"""Copy of an earlier rig: leaf basis in nodal or Bernstein form, rows 1, x, y a cell, shifted LU and a shift-free QR. Changed: the cut also returns the extent of the fluid in each cell; the QR takes a third row metric and says where its least pivot is."""
import json, time, numpy as np, scipy.sparse as sp, scipy.linalg as sl, scipy.sparse.linalg as spl, form, bench_cases as bc
from form import Geo, Fields, MU, spans
from volx import volume_boxes, boxes
from tw import twists, world
def nod(t): return np.stack([(1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)], -1), np.stack([-3 + 4 * t, 4 - 8 * t, 4 * t - 1], -1)
def ber(t): return np.stack([(1 - t) ** 2, 2 * t * (1 - t), t * t], -1), np.stack([-2 * (1 - t), 2 - 4 * t, 2 * t], -1)
SUB = np.array([[1, 0, 0], [.5, .5, 0], [.25, .5, .25], [0, .5, .5], [0, 0, 1]])                 # control values of the two halves from the parent's
INT = np.stack([nod(np.array(i / 4))[0] for i in range(5)])                                      # nodal values of the two halves from the parent's
class LP(form.Problem):
    def __init__(p, case, h, pose, split, L, tol=1e-4, ng=10, ext=0):
        p.case, p.h, p.h0, p.l, p.fac, p.L = case, h, h, h, False, L; g = p.g = Geo(case, h, pose, ext); p.nl = 3 * g.nb + 2
        i0, i1 = np.floor(g.lo / h).astype(int) - 1, np.ceil(g.hi / h).astype(int) + 1; p.i0 = i0; nx, ny = i1 - i0; p.reg = [np.ones((nx, ny), bool)]
        for k in range(1, L + 1):
            hp = h / 2 ** (k - 1); P = p.reg[k - 1]; I, J = np.nonzero(P); X = (np.stack([I, J], -1) + .5) * hp + i0 * h; on = split(p, X, hp) if len(X) else np.zeros(0, bool)
            if not on.any(): break
            Q = np.zeros_like(P); Q[I[on], J[on]] = True; p.reg.append(np.repeat(np.repeat(Q, 2, 0), 2, 1))
        p.Lf = len(p.reg) - 1; lv, li, lj = [], [], []
        for k in range(p.Lf + 1):
            A = p.reg[k].copy()
            if k < p.Lf: A &= ~p.reg[k + 1][::2, ::2]
            I, J = np.nonzero(A); lv.append(np.full(len(I), k)); li.append(I); lj.append(J)
        lv, li, lj = map(np.concatenate, (lv, li, lj)); hh = h / 2.0 ** lv; bx = np.stack([li * hh, (li + 1) * hh, lj * hh, (lj + 1) * hh], -1) + np.array([i0[0], i0[0], i0[1], i0[1]]) * h
        X, W, c, F, ext_ = volume_boxes(g, p.l, bx, np.arange(len(bx)), len(bx), tol, ng, False); p.nq = len(W); p.area = W.sum(); cs, st = np.unique(c, return_index=True); p.st = np.r_[st, len(c)]; p.nleaf = len(cs)
        p.lv, p.li, p.lj, p.hh, p.bx = lv[cs], li[cs], lj[cs], hh[cs], bx[cs]; p.ext = ext_[cs]; p.xc = p.bx[:, 0] + p.bx[:, 1]; q = case.get('source'); p.Qs = np.zeros(p.nq) if q is None else q(g.W(X)); p.qtot = W @ p.Qs
        p.X, p.W, p.F = X, W, F; p.Ph = (1 / F.w - 1) / p.l; p.dPh = -F.dw / (F.w ** 2 * p.l)[:, None]; p.pc = np.add.reduceat(W, p.st[:-1]) / p.hh ** 2      # piece over its cell
        # cells through which an open end runs: there the zero does not hold
        p.open = np.zeros(p.nleaf, bool)
        for P, Q in g.ends.values():
            s = np.array([0, 0, *g.L(P), *g.L(Q), 0, 0], float); p.open |= np.array([bool(spans(s, b)) for b in p.bx])
    def free(p, k, I, J):
        """control point (I, J) of level k is an unknown of level k: every level-k cell that touches it exists"""
        R = p.reg[k]; a = ((I - 1) // 2, I // 2); b = ((J - 1) // 2, J // 2); return all(0 <= i < R.shape[0] and 0 <= j < R.shape[1] and R[i, j] for i in a for j in b)
    def expr(p, k, I, J):
        """what stands at point (I, J) of level k, as a combination of unknowns"""
        e = p.ex.get((k, I, J))
        if e is not None: return e
        up = k > 0 and (p.kind == 'N' and I % 2 == 0 and J % 2 == 0)
        if k == 0 or (p.free(k, I, J) and not up): e = {p.num.setdefault((k, I, J), len(p.num)): 1.0}
        else:
            n = p.reg[k - 1].shape; ci, cj = min(I // 4, n[0] - 1), min(J // 4, n[1] - 1); T = INT if p.kind == 'N' else SUB; a, b = T[I - 4 * ci], T[J - 4 * cj]; e = {}
            for i in range(3):
                for j in range(3):
                    if a[i] * b[j] != 0:
                        for u, v in p.expr(k - 1, 2 * ci + i, 2 * cj + j).items(): e[u] = e.get(u, 0.) + a[i] * b[j] * v
            e = {u: v for u, v in e.items() if v != 0}
        p.ex[k, I, J] = e; return e
    def assemble(p, arm, zero=None):
        p.arm = arm; p.kind = arm[0]; Z = arm.endswith(('Z', 'A')) if zero is None else zero; ALL = arm.endswith('A'); lk = p.h0 if arm[1] == '0' else p.h0 / 2 ** p.Lf; p.lk = lk; p.ex, p.num = {}, {}; h, i0, nl, g = p.h0, p.i0, p.nl, p.g; s2 = np.sqrt(.5); nc = p.nleaf
        EX = [[p.expr(int(p.lv[c]), 2 * int(p.li[c]) + a, 2 * int(p.lj[c]) + b) for a in range(3) for b in range(3)] for c in range(nc)]; nn = p.nn = len(p.num); p.ns = 2 * nn
        ND = [np.array(sorted(set().union(*e)), int) for e in EX]; cnt = np.bincount(np.concatenate(ND), minlength=nn); p.cnt = cnt
        fn = nod if p.kind == 'N' else ber; r_, c_, v_, rc, cc, vc, GG, p.cells = [], [], [], [], [], [], [], []; KL = np.zeros((p.ns, nl)); LL = np.zeros((nl, nl)); nR = 3 * nc; CL = np.zeros((nR, nl)); cq = np.zeros(nR); p.zer = []
        for c in range(nc):
            s = slice(p.st[c], p.st[c + 1]); hk = p.hh[c]; ex, nd = EX[c], ND[c]; pos = {u: q for q, u in enumerate(nd)}; E = np.zeros((9, len(nd)))
            for a, e in enumerate(ex):
                for u, v in e.items(): E[a, pos[u]] = v
            x = (p.X[s] - i0 * h) / hk - (p.li[c], p.lj[c]); (Nx, dNx), (Ny, dNy) = fn(x[:, 0]), fn(x[:, 1]); w = 1 / (1 + lk * p.Ph[s]); dw = -(w * w * lk)[:, None] * p.dPh[s]
            N = (Nx[:, :, None] * Ny[:, None, :]).reshape(-1, 9); gx = ((dNx[:, :, None] * Ny[:, None, :]).reshape(-1, 9) / hk * w[:, None] + N * dw[:, :1]) @ E; gy = ((Nx[:, :, None] * dNy[:, None, :]).reshape(-1, 9) / hk * w[:, None] + N * dw[:, 1:]) @ E
            m = len(nd); W = p.W[s]; a, b, e, dv = p.lift(p.X[s], p.F.sh[s], p.F.dsh[s]); o = np.zeros_like(gx); q2 = np.sqrt(2 * MU * W)[:, None]
            D = np.concatenate([np.hstack([gx, o, a]) * q2, np.hstack([o, gy, b]) * q2, np.hstack([gy, gx, e]) * (q2 * s2)]); M = D.T @ D; dof = np.r_[nd, nd + nn]
            t = x - (W @ x) / W.sum(); t = t / np.sqrt((W @ t ** 2) / W.sum()); R = np.stack([np.ones(len(t)), t[:, 0], t[:, 1]]); G = (R * W) @ R.T; V = (R * W) @ np.hstack([gx, gy])
            if Z and (ALL or not p.open[c]):                              # A: the zero written in every cell, open ends too (a check of where it holds)
               
                z = np.flatnonzero(np.tile(cnt[nd] == 1, 2)); p.zer.append((c, V[0, z].copy(), np.sqrt(np.diag(M)[z] * W.sum()))); V[0, z] = 0.       # Z: the function lives in this cell alone, so it vanishes on the piece's whole boundary
            ri = 3 * c + np.arange(3); Cl = R * W @ dv; p.cells.append((dof, m, np.linalg.qr(D, 'r') if len(D) > D.shape[1] else D, V, Cl, G))
            r_.append(np.repeat(dof, 2 * m)); c_.append(np.tile(dof, 2 * m)); v_.append(M[:2 * m, :2 * m].ravel()); KL[dof] += M[:2 * m, 2 * m:]; LL += M[2 * m:, 2 * m:]
            rc.append(np.repeat(ri, 2 * m)); cc.append(np.tile(dof, 3)); vc.append(V.ravel()); GG.append(G); CL[ri] = Cl; cq[ri] = R * W @ p.Qs[s]
        cat = np.concatenate; p.K = sp.csr_matrix((cat(v_), (cat(r_), cat(c_))), (p.ns, p.ns)); p.C = sp.csr_matrix((cat(vc), (cat(rc), cat(cc))), (nR, p.ns)); p.KL, p.LL, p.CL, p.cq = KL, LL, CL, cq
        p.h = h / 2 ** p.Lf; p.loads(); p.h = h
        if p.flux: SS = sum(v[0] for v in p.flux.values()); T = sum(v[1] for v in p.flux.values()); p.C = sp.vstack([p.C, sp.csr_matrix(SS)]).tocsr(); p.CL = np.vstack([p.CL, T]); p.cq = np.r_[p.cq, p.qtot]
        p.nz = (sum(len(z[1]) for z in p.zer), max((float((abs(z[1]) / np.maximum(z[2], 1e-300)).max()) for z in p.zer if len(z[1])), default=0.))       # how many, and the largest one against its natural size sqrt(K_ii area)
    def basis(p, X):
        """values at points in the leaf basis (used by the open ends)"""
        g, h = p.g, p.h0; F = Fields(g, X, p.l, False); w = 1 / (1 + p.lk * (1 / F.w - 1) / p.l); n = len(X); fn = nod if p.kind == 'N' else ber; r, c, v = [], [], []
        for q in range(n):
            for k in range(p.Lf, -1, -1):
                t = (X[q] - p.i0 * h) / (h / 2 ** k); i = np.floor(t).astype(int)
                if p.reg[k][i[0], i[1]]: break
            a, b = fn(t[0] - i[0])[0], fn(t[1] - i[1])[0]
            for y in range(3):
                for z in range(3):
                    for u, f in p.expr(k, 2 * int(i[0]) + y, 2 * int(i[1]) + z).items():
                        if u < p.nn: r.append(q); c.append(u); v.append(a[y] * b[z] * f * w[q])
        r, c, v = map(np.array, (r, c, v)); S = sp.csr_matrix((np.r_[v, v], (np.r_[r, r + n], np.r_[c, c + p.nn])), (2 * n, p.ns)); T = np.zeros((2 * n, p.nl))
        for k in range(g.nb + 1):
            T[:n, 3 * k] = T[n:, 3 * k + 1] = F.sh[:, k]
            if k < g.nb: z = X - g.cen[k]; T[:n, 3 * k + 2] = -z[:, 1] * F.sh[:, k]; T[n:, 3 * k + 2] = z[:, 0] * F.sh[:, k]
        return S, T
def lu(p, U, eps=1e-14, delta=1e-15, ref=3, pin=False, drop=None):
    """pivoted LU of the scaled saddle. pin: no shift at all; the constant pressure of a closed box is taken out by leaving out row 1 of the cell with the largest piece. drop: rows left out (a diagnosis)"""
    f, c = p.rhs(U); K, C = p.reduce(); b, c, kC, rs = -p.sc[:, None] * f[p.kS], p.rs[:, None] * c[p.kC], p.kC, p.rs; keep = np.ones(len(kC), bool)
    if drop is not None: keep &= ~np.isin(kC, drop)
    if pin and not p.flux: keep &= kC != 3 * int(np.argmax(p.pc * p.hh ** 2))
    C, c = C[keep], c[keep]; n, m = K.shape[0], C.shape[0]; A = sp.bmat([[K + eps * sp.eye(n), C.T], [C, -delta * sp.eye(m)]]).tocsc(); F = spl.splu(A); r = np.r_[b, c]; z = F.solve(r); A0 = sp.bmat([[K, C.T], [C, None if delta == 0 else -delta * sp.eye(m)]]).tocsr() if eps else A
    for _ in range(ref): z = z + F.solve(r - A @ z)
    y = np.zeros((len(kC), z.shape[1])); y[keep] = z[n:]; S, mu = p.back(z[:n], y); return S, mu, float(abs(z[:n]).max()), float(np.linalg.norm(r - A @ z) / np.linalg.norm(r))
def qr(p, U, r=1e8, metric='unit', passes=2, B=24):
    """shift-free: orthogonal triangulation (a moving front) of the strain rows and sqrt(r) times the constraint rows, nothing added, nothing dropped; multiplier passes repeat it with the row's right-hand side moved.
    metric 'mass': rows in their piece's mass ; 'unit': each row to unit length in the scaled unknowns (as the LU sees them)"""
    ns, cs = p.ns, p.cells; d2 = np.zeros(ns); nm = U.shape[1]
    for nd, m, D, V, cl, G in cs: d2[nd] += (D[:, :2 * m] ** 2).sum(0)
    sc = np.zeros(ns); sc[d2 > 0] = 1 / np.sqrt(d2[d2 > 0]); p.rowmin = 1.; order = np.argsort(p.xc, kind='stable'); last = np.full(ns, -1); ROW = []
    for t, i in enumerate(order): last[cs[i][0]] = t
    for nd, m, D, V, cl, G in cs:
        if metric == 'block':
            A, b = V * sc[nd], cl @ U; n_ = np.sqrt((A ** 2).sum(1)); z = n_ > 0; q_, r_ = np.linalg.qr((A[z] / n_[z, None]).T); A, b = np.zeros_like(A), np.zeros_like(b); bz_ = (cl @ U)[z] / n_[z, None]; A[z] = q_.T; b[z] = np.linalg.solve(r_.T, bz_); p.rowmin = min(p.rowmin, float(abs(np.diag(r_)).min())); ROW.append((A, b)); continue
        q = 1 / np.sqrt(np.diag(G)); T = np.linalg.inv(np.linalg.cholesky(G * q[:, None] * q)) * q; A, b = T @ V * sc[nd], T @ (cl @ U)
        if metric == 'unit': n_ = np.sqrt((A ** 2).sum(1)); n_ = np.where(n_ > 0, 1 / np.where(n_ > 0, n_, 1), 0.); A, b = A * n_[:, None], b * n_[:, None]
        ROW.append((A, b))
    y = np.zeros((len(cs), 3, nm)); out = []
    for ps in range(passes):
        front = np.zeros(0, int); R = np.zeros((0, nm)); Rs = []; tdone = 0
        for a0 in range(0, len(order), B):
            q = order[a0:a0 + B]; new = np.unique(np.concatenate([cs[i][0] for i in q])); new = new[sc[new] > 0]; tdone += len(q); cols = np.union1d(front, new); fin = last[cols] < tdone; cols = np.r_[cols[fin], cols[~fin]]; nf = int(fin.sum()); pos = np.full(ns, -1); pos[cols] = np.arange(len(cols)); rows = []
            if len(R): A = np.zeros((len(R), len(cols) + nm)); A[:, pos[front]] = R[:, :-nm]; A[:, -nm:] = R[:, -nm:]; rows.append(A)
            for i in q:
                nd, m, D, V, cl, G = cs[i]; k = sc[nd] > 0
                for M, b in ((D[:, :2 * m] * sc[nd], D[:, 2 * m:] @ U), (np.sqrt(r) * ROW[i][0], np.sqrt(r) * (ROW[i][1] + y[i] / r))): A = np.zeros((len(M), len(cols) + nm)); A[:, pos[nd[k]]] = M[:, k]; A[:, -nm:] = b; rows.append(A)
            A = np.concatenate(rows); R = sl.qr(A, mode='r', overwrite_a=True, check_finite=False)[0][:len(cols)]; Rs.append((cols, R[:nf].copy(), nf)); R = R[nf:, nf:]; front = cols[nf:]
        x = np.zeros((ns, nm))
        for cols, r_, nf in Rs[::-1]:
            if nf: x[cols[:nf]] = sl.solve_triangular(r_[:, :nf], -r_[:, -nm:] - r_[:, nf:-nm] @ x[cols[nf:]], check_finite=False)
        F = np.zeros((nm, nm)); row = 0.
        for i, (nd, m, D, V, cl, G) in enumerate(cs): e = D[:, :2 * m] @ (sc[nd][:, None] * x[nd]) + D[:, 2 * m:] @ U; F += e.T @ e; e = ROW[i][0] @ x[nd] + ROW[i][1]; y[i] += r * e; F += y[i].T @ e; row += (e ** 2).sum()
        out.append(np.diag(F).tolist())
    pc_ = np.concatenate([cols[:nf] for cols, r_, nf in Rs if nf])
    piv = np.concatenate([abs(np.diag(r_)) for _, r_, nf in Rs if nf]); p.pivcol = int(pc_[piv.argmin()]); return out, float(piv.min()), float(abs(x).max()), float(np.sqrt(row))
