"""Functions of a lattice line written on an interval of its own; rows as flux sums; pieces across one film as one block of rows.
Arms: basis letter, length letter, then S (the piece's own box, control), L (line intervals, rows by blocks), M (line intervals, rows a piece), N (L, but the piece whose own rows are left out of its block is the largest one, not the last), E (N, with a block wherever either piece ends inside its cell on the far side), D (every interval = the cell, rows by blocks: control), G (every interval = the cell, rows a piece: control)."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spl, scipy.linalg as sl, bz, boxp, gw
from bz import MU
from spd_solve import System
IJ = [(a, b) for a in range(3) for b in range(3)]
def bern(t, v, l): return np.stack([v * v, 2 * t * v, t * t], -1), np.stack([-2 * v, 2 * (v - t), 2 * t], -1) / l
class LW(boxp.BP):
    def lines(p, EX, cellwise):
        """interval of each of the 3 + 3 lines of every leaf; ends: True = no other piece holds the end's unknown"""
        nn = p.nn; sup = [set() for _ in range(nn)]; hung = np.zeros(nn, bool); p.iv, p.fr = [], []; p.nlat = 0; real = {v: k for k, v in p.num.items()}
        for c, ex in enumerate(EX):
            k, i, j = int(p.lv[c]), 2 * int(p.li[c]), 2 * int(p.lj[c])
            for (a, b), e in zip(IJ, ex):
                for u in e:
                    sup[u].add(c)
                    if real[u] != (k, i + a, j + b): hung[u] = True
        p.sup, p.hung, p.real = sup, hung, real
        S = lambda e: set().union(*(sup[u] for u in e)); cut = p.pc < 1 - 1e-9
        for c, ex in enumerate(EX):
            k, i, j = int(p.lv[c]), 2 * int(p.li[c]), 2 * int(p.lj[c]); I = np.zeros((2, 3, 2)); F = np.zeros((2, 3, 2), bool)
            for d in (0, 1):
                for q in range(3):
                    z = [ex[3 * r + q] if d == 0 else ex[3 * q + r] for r in range(3)]; key = (k, i + 1, j + q) if d == 0 else (k, i + q, j + 1); lo, hi = p.bx[c][2 * d:2 * d + 2]; m = p.num.get(key)
                    if m is None or hung[m]: I[d, q] = lo, hi; p.nlat += bool(cut[c]); continue
                    s = sup[m]; f = [S(z[0]) <= s, S(z[2]) <= s]; F[d, q] = f
                    if not cellwise:
                        o = list(s)
                        if f[0]: lo = min(p.ext[x][2 * d] for x in o)
                        if f[1]: hi = max(p.ext[x][2 * d + 1] for x in o)
                    I[d, q] = lo, hi
            p.iv.append(I); p.fr.append(F)
    def nine(p, c, X, grad=True):
        I = p.iv[c]; V = np.empty((2, 3, 3, len(X))); D = np.empty_like(V)
        for d in (0, 1):
            for q in range(3):
                lo, hi = I[d, q]; l = hi - lo; v, g = bern((X[:, d] - lo) / l, (hi - X[:, d]) / l, l); V[d, :, q], D[d, :, q] = v.T, g.T          # [direction, function, line]
        N = np.stack([V[0, a, b] * V[1, b, a] for a, b in IJ], -1)
        return (N, np.stack([D[0, a, b] * V[1, b, a] for a, b in IJ], -1), np.stack([V[0, a, b] * D[1, b, a] for a, b in IJ], -1)) if grad else N
    def assemble(p, arm, zero=None):
        suf = arm[2:]
        if suf not in ('L', 'M', 'D', 'G', 'N', 'E', 'Q', 'O', 'R', 'T'):
            boxp.BP.assemble(p, arm, zero); p.st_of = np.arange(p.nleaf)
            if suf in ('S', 'X', 'F'): p.blocks([[c] for c in range(p.nleaf)], None)
            return
        if p.flux_ends(): raise NotImplementedError('open ends')
        if not hasattr(p, 'FC'): p.faces(ng=getattr(p, 'fng', 10))
        p.arm = arm; p.kind = arm[0]; lk = p.lk = p.h0 if arm[1] == '0' else p.h0 / 2 ** p.Lf; p.ex, p.num = {}, {}; nl, g, nc = p.nl, p.g, p.nleaf; s2 = np.sqrt(.5)
        EX = [[p.expr(int(p.lv[c]), 2 * int(p.li[c]) + a, 2 * int(p.lj[c]) + b) for a, b in IJ] for c in range(nc)]; nn = p.nn = len(p.num); p.ns = 2 * nn; p.lines(EX, suf in 'DG')
        ND = p.ND = [np.array(sorted(set().union(*e)), int) for e in EX]; p.cnt = np.bincount(np.concatenate(ND), minlength=nn); p.odd = []; p.kindof = np.zeros((nc, 2), int); p.flux = {}; p.OS = {}
        par = list(range(nc))
        def find(c):
            while par[c] != c: c = par[c]
            return c
        if suf in 'LDNEQORT':
            for (c, o, d, sd), *_ in p.FC:
                f1, f2 = p.fr[c][d, 1, 0 if sd else 1], p.fr[o][d, 1, 1 if sd else 0]
                if (f1 or f2) if suf == 'E' else (f1 and f2): par[find(c)] = find(o)                                   # both pieces end inside their cells on the far side
        rt = [find(c) for c in range(nc)]; mem = {}
        for c in range(nc): mem.setdefault(rt[c], []).append(c)
        if suf in 'NEQORT': mem = {r: sorted(cs, key=lambda c: p.pc[c] * p.hh[c] ** 2) for r, cs in mem.items()}
        p.st_of = np.array(rt)
        def frame(cs):
            E = p.ext[cs]; b = np.array([E[:, 0].min(), E[:, 2].min()]); l = np.array([E[:, 1].max(), E[:, 3].max()]) - b; q = np.concatenate([np.arange(p.st[c], p.st[c + 1]) for c in cs]); W = p.W[q]; return b, l, (W @ ((p.X[q] - b) / l)) / W.sum()
        p.EE = []
        for c in range(nc):
            E = np.zeros((9, len(ND[c]))); q = {u: i for i, u in enumerate(ND[c])}
            for a, e in enumerate(EX[c]):
                for u, v in e.items(): E[a, q[u]] = v
            p.EE.append(E)
        if suf in 'QORT': gw.build(p, EX, p.sup, p.hung, p.real)
        TM = [frame([c]) for c in range(nc)]; TS = {r: frame(cs) for r, cs in mem.items() if len(cs) > 1}
        R3 = lambda X, f: np.stack([np.ones(len(X)), *(((X - f[0]) / f[1] - f[2]).T)]); POS, DD, VV, VS, LS = [], [], [], {}, {}; KL = np.zeros((p.ns, nl)); LL = np.zeros((nl, nl)); r_, c_, v_ = [], [], []
        for c in range(nc):
            s = slice(p.st[c], p.st[c + 1]); X, W = p.X[s], p.W[s]; nd = ND[c]; pos = {u: q for q, u in enumerate(nd)}; POS.append(pos); w = 1 / (1 + lk * p.Ph[s]); dw = -(w * w * lk)[:, None] * p.dPh[s]; N, Gx, Gy = gw.full(p, c, X)
            gx, gy = Gx * w[:, None] + N * dw[:, :1], Gy * w[:, None] + N * dw[:, 1:]; m = len(nd); a, b, e, dv = p.lift(X, p.F.sh[s], p.F.dsh[s]); z = np.zeros_like(gx); q2 = np.sqrt(2 * MU * W)[:, None]
            D = np.concatenate([np.hstack([gx, z, a]) * q2, np.hstack([z, gy, b]) * q2, np.hstack([gy, gx, e]) * (q2 * s2)]); M = D.T @ D; dof = np.r_[nd, nd + nn]; R = R3(X, TM[c]); G = (R * W) @ R.T; la, lb = p.lval(X, p.F.sh[s])
            def part(f):
                V = np.zeros((3, 2 * m)); V[1, :m] = -(W * w) @ N / f[1][0]; V[2, m:] = -(W * w) @ N / f[1][1]; Cl = np.zeros((3, nl)); Cl[1] = -W @ la / f[1][0]; Cl[2] = -W @ lb / f[1][1]
                for bd, Y, wy, ny, Yc, wc, nc_ in p.WL[c]:
                    sh = np.zeros((len(Y), g.nb + 1)); sh[:, bd] = 1.; ya, yb = p.lval(Y, sh); T = R3(Y, f) * wy; T[0] = 0.; Cl += T @ (ya * ny[:, :1] + yb * ny[:, 1:]); ya, yb = p.lval(Yc, sh); Cl[0] += wc @ (ya * nc_[:, :1] + yb * nc_[:, 1:])
                return V, Cl
            V, Cl = part(TM[c]); VV.append(V); DD.append((dof, m, D, M, Cl, G))
            if rt[c] in TS: VS[c], LS[c] = part(TS[rt[c]])
        for (c, o, d, sd), X, wt, Ph, sh in p.FC:
            ij = [6 * sd + q for q in range(3)] if d == 0 else [3 * q + 2 * sd for q in range(3)]; w = 1 / (1 + lk * Ph)
            f = gw.full(p, c, X, False) * (w * wt)[:, None]; k = np.flatnonzero(abs(p.EE[c][ij]).max(0) > 0); f = f[:, k]; us = ND[c][k]; lf = p.lval(X, sh)[d] * wt[:, None]; sg = 1. if sd else -1.
            for q, sn in ((c, sg), (o, -sg)):
                col = np.array([POS[q][u] for u in us]) + d * len(ND[q]); R = R3(X, TM[q]) * sn; VV[q][:, col] += R @ f; DD[q][4][:] += R @ lf
                if rt[q] in TS and rt[c] != rt[o]: R = R3(X, TS[rt[q]]) * sn; VS[q][:, col] += R @ f; LS[q] += R @ lf                          # inner faces of a block are never computed
        p.cells = []
        for c in range(nc):
            dof, m, D, M, Cl, G = DD[c]; p.cells.append((dof, m, np.linalg.qr(D, 'r') if len(D) > D.shape[1] else D, VV[c], Cl, G)); r_.append(np.repeat(dof, 2 * m)); c_.append(np.tile(dof, 2 * m)); v_.append(M[:2 * m, :2 * m].ravel()); KL[dof] += M[:2 * m, 2 * m:]; LL += M[2 * m:, 2 * m:]
        cat = np.concatenate; p.K = sp.csr_matrix((cat(v_), (cat(r_), cat(c_))), (p.ns, p.ns)); p.KL, p.LL = KL, LL; p.fS, p.fL = np.zeros(p.ns), np.zeros(nl); p.nz = (0, 0.); p.shape(); p.blocks(list(mem.values()), (VS, LS))
    def blocks(p, mem, S):
        """rows of every block, orthonormal over its functions at unit energy: C, CL; z: the constant pressure in these rows"""
        d = p.K.diagonal(); sc = np.where(d > 0, 1 / np.sqrt(np.where(d > 0, d, 1)), 0.); ri, ci, vi = [], [], []; p.CL = np.zeros((3 * p.nleaf, p.nl)); p.z = np.zeros(3 * p.nleaf); p.cq = np.zeros(3 * p.nleaf); p.rowmin = 1.; p.nstack = sum(len(c) > 1 for c in mem); p.bigst = max(len(c) for c in mem)
        for cs in mem:
            dof = np.unique(np.concatenate([p.cells[c][0] for c in cs])); A = np.zeros((3 * len(cs), len(dof))); L = np.zeros((3 * len(cs), p.nl)); pos = [np.searchsorted(dof, p.cells[c][0]) for c in cs]
            if len(cs) == 1: A[:, pos[0]] = p.cells[cs[0]][3]; L[:] = p.cells[cs[0]][4]
            else:
                for c, q in zip(cs, pos): A[:3, q] += S[0][c]; L[:3] += S[1][c]
                for k, (c, q) in enumerate(zip(cs[:-1], pos)): A[3 * k + 3:3 * k + 6, q] = p.cells[c][3]; L[3 * k + 3:3 * k + 6] = p.cells[c][4]
            B = A * sc[dof]; n = np.sqrt((B ** 2).sum(1)); assert (n > 0).all(); Q, R = np.linalg.qr((B / n[:, None]).T); p.rowmin = min(p.rowmin, float(abs(np.diag(R)).min())); row = np.concatenate([3 * c + np.arange(3) for c in cs])
            on = sc[dof] > 0; V = Q.T[:, on] / sc[dof][on]; p.CL[row] = sl.solve_triangular(R.T, L / n[:, None], lower=True); p.z[row[0]] = n[0] * R[0, 0]; ri.append(np.repeat(row, on.sum())); ci.append(np.tile(dof[on], len(row))); vi.append(V.ravel())
        c = np.concatenate; p.C = sp.csr_matrix((c(vi), (c(ri), c(ci))), (3 * p.nleaf, p.ns)); p.unit = True
def loadvec(p, fs):
    """body forces f(world points) -> (n, 2) world, one column each, against the lattice functions"""
    F = np.zeros((p.ns, len(fs))); fv = [p.g.rot(f(p.g.W(p.X))) for f in fs]
    for c in range(p.nleaf):
        s = slice(p.st[c], p.st[c + 1]); v = np.stack([f[s] for f in fv])
        if not v.any(): continue
        N = gw.full(p, c, p.X[s], False) if p.arm[2:] in 'LMDGNEQORT' else p.values(c, p.X[s]); N = N * (p.W[s] / (1 + p.lk * p.Ph[s]))[:, None]
        for k in range(len(fs)): F[p.ND[c], k] += v[k, :, 0] @ N; F[p.ND[c] + p.nn, k] += v[k, :, 1] @ N
    return F
def answers(p, S, mu, U, F): n = U.shape[1]; R = p.forces(S, mu, np.hstack([U, np.zeros((p.nl, F.shape[1]))])); return [float(abs(U[:, k] @ R[:, k])) for k in range(n)] + [float(F[:, k] @ S[:, n + k]) for k in range(F.shape[1])]
def energy(p, S, U):
    e = 0
    for dof, m, D, V, Cl, G in p.cells: e = e + ((D[:, :2 * m] @ S[dof]) ** 2).sum(0)
    return e
def lu(p, U, F, eig=True):
    n = U.shape[1]; UU = np.hstack([U, np.zeros((p.nl, F.shape[1]))]); FF = np.hstack([np.zeros((p.ns, n)), F]); p.load = 0.; K, C = p.reduce(); b = p.sc[:, None] * (FF - p.KL @ UU)[p.kS]; c = -p.rs[:, None] * (p.CL @ UU)[p.kC]; pin = 3 * int(np.argmax(p.pc * p.hh ** 2)); keep = p.kC != pin
    A = sp.bmat([[K, C[keep].T], [C[keep], None]]).tocsc(); f = spl.splu(A); r = np.r_[b, c[keep]]; z = f.solve(r)
    for _ in range(3): z = z + f.solve(r - A @ z)
    N = K.shape[0]; y = np.zeros((len(p.kC), z.shape[1])); y[keep] = z[N:]; S, mu = p.back(z[:N], y); o = dict(lu=answers(p, S, mu, U, F), res=float(np.linalg.norm(r - A @ z) / np.linalg.norm(r)), lcoef=float((abs(z[:N]).max(0) / np.sqrt(energy(p, S, U))).max()))
    if eig:
        try:
            kf = spl.splu(K.tocsc()); lk = spl.eigsh(spl.LinearOperator((N, N), matvec=kf.solve, dtype=float), k=1, which='LM', tol=1e-4, return_eigenvectors=False)[0]; o['lamK'] = float(1 / lk)
        except Exception as e: o['lamK'] = None; o['eK'] = repr(e)[:80]
        zz = p.z[p.kC] / p.rs; zz = zz / np.linalg.norm(zz); o['znull'] = float(abs(C.T @ zz).max()); m = len(zz)
        def si(v): v = v.ravel(); v = v - zz * (zz @ v); q = np.zeros(m); q[keep] = -f.solve(np.r_[np.zeros(N), v[keep]])[N:]; return q - zz * (zz @ q)
        try: o['lamS'] = float(1 / spl.eigsh(spl.LinearOperator((m, m), matvec=si, dtype=float), k=1, which='LM', tol=1e-4, return_eigenvectors=False)[0])
        except Exception as e: o['lamS'] = None; o['eS'] = repr(e)[:80]
    return o
def spd(p, U, F, r=1e4, stop=1e-10):
    n = p.ns; L = n + np.arange(p.nl); E = [(np.r_[dof, L], D) for dof, m, D, V, Cl, G in p.cells]; B = sp.hstack([p.C, sp.csr_matrix(p.CL)]).tocsr(); fr = np.ones(n + p.nl, bool); fr[n:] = False
    S = System(None, B, np.ones(3 * p.nleaf), free=fr, rows=(E, None)); S.A = None; S.xr = np.stack([p.bx[:, 0] + p.bx[:, 1], p.bx[:, 2] + p.bx[:, 3]], -1) / 2; k = U.shape[1]; a0 = np.zeros((n + p.nl, k + F.shape[1])); a0[n:, :k] = U; f = np.zeros_like(a0); f[:n, k:] = F
    out, ps, xs, ok, rel = [], [], [], [], []
    for q in ([slice(0, k)] + ([slice(k, k + F.shape[1])] if F.shape[1] else [])):                                # body motions and body forces apart, one factor: passes of each
        a, y = S.spd(np.zeros((3 * p.nleaf, a0[:, q].shape[1])), a0[:, q], f[:, q] if q.start else None, r=r, stop=stop, rows=(E, S.xr)); ps.append(int(S.iters)); ok.append(bool(S.ok)); en = energy(p, a[:n], U[:, :0]) if q.start else 0
        if not q.start: out += [float(abs(U[:, j] @ S.react[n:, j])) for j in range(k)]; en = np.array([sum(((D @ a[np.r_[dof, L], j]) ** 2).sum() for dof, m, D, V, Cl, G in p.cells) for j in range(k)])
        else: out += [float(F[:, j] @ a[:n, k + j]) if a.shape[1] > k else float(F[:, j] @ a[:n, j]) for j in range(F.shape[1])]
        xs.append(float((abs(a[S.i] / S.sc[:, None]).max(0) / np.sqrt(np.maximum(en, 1e-300))).max()))
    return dict(spd=out, piv=float(S.least), passes=ps, ok=ok, coef=max(xs))
def paid(p):
    """least part of rows x, y a cut piece's own functions pay, in the rows' own norm over all functions of the piece at unit energy"""
    d = p.K.diagonal(); sc = np.where(d > 0, 1 / np.sqrt(np.where(d > 0, d, 1)), 0.); best = (np.inf, 0., 0.)
    for c, (dof, m, D, V, Cl, G) in enumerate(p.cells):
        o = np.flatnonzero(np.tile(p.cnt[dof[:m]] == 1, 2))
        if p.pc[c] > 1 - 1e-9 or not len(o): continue
        Bp = (V * sc[dof])[1:]; Do = D[:, o] * sc[dof][o]; u, q, vt = np.linalg.svd(Do, full_matrices=False); Y = (Bp[:, o] @ vt.T) / np.maximum(q, 1e-300); T = np.linalg.qr(Bp.T)[1]
        try: Y = np.linalg.solve(T.T, Y); e = float(np.linalg.eigvalsh(Y @ Y.T)[0])
        except np.linalg.LinAlgError: e = float('nan')
        if e < best[0]: b = p.ext[c]; w = sorted([b[1] - b[0], b[3] - b[2]]); best = (e, float(p.pc[c]), float(w[1] / w[0]))
    return best
