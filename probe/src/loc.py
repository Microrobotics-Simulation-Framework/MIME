"""loc.py: the solver's cycle and tree with every function, row and cell stored once. Built level by level from the unchanged set-up (mg.MG): same numbers, same map.
A function that a coarser level takes over unchanged (row and column of the transfer both one single 1, every cell of its support taken over too) keeps its slot. A cell taken over keeps its root block.
Sweep state: b (a slot a function), x (same), y = root times correction (a slot a root row of a cell). A coarse visit goes on with the same b, x, y; only merged cells and their children need work:
   down:  b_new = P'(b - D'y) over the children;   up:  x_old += P x_new,  y_children += D (P x_new)."""
import numpy as np, scipy.sparse as sp, mg
from numba import njit
from scipy.linalg import solve_triangular
class Box: pass
def tri(X):
    """root block (rows, q) to an upper trapezoid with the same X'X"""
    return np.linalg.qr(X, mode='r')
@njit(cache=False)
def packt(R, out):
    r, q = R.shape; o = 0
    for j in range(q):
        for k in range(min(j + 1, r)): out[o] = R[k, j]; o += 1
    return o
@njit(cache=False)
def dmul(cells, vc, vp, vi, bp, br, bv, yp, x, y, sgn):          # y_e += sgn D_e x
    m = x.shape[1]
    for v in cells:
        e = vc[v]; o = bp[e]; r = br[e]; y0 = yp[e]
        for j in range(vp[v + 1] - vp[v]):
            c = vi[vp[v] + j]; h = min(j + 1, r)
            for k in range(h):
                d = sgn * bv[o + k]
                for t in range(m): y[y0 + k, t] += d * x[c, t]
            o += h
@njit(cache=False)
def dtmul(cells, vc, vp, vi, bp, br, bv, yp, y, z, sgn):         # z += sgn D_e' y_e
    m = z.shape[1]
    for v in cells:
        e = vc[v]; o = bp[e]; r = br[e]; y0 = yp[e]
        for j in range(vp[v + 1] - vp[v]):
            c = vi[vp[v] + j]; h = min(j + 1, r)
            for k in range(h):
                d = sgn * bv[o + k]
                for t in range(m): z[c, t] += d * y[y0 + k, t]
            o += h
@njit(cache=False)
def sweeps(pp, pi, cp, ci, sq, sv, sn, vc, vp, vi, bp, br, bv, yp, b, x, y, pos, rev):
    m = b.shape[1]; npat = len(pp) - 1
    for a in range(npat):
        p = npat - 1 - a if rev else a; n = pp[p + 1] - pp[p]; r = np.empty((n, m)); w = sn[p]; S = np.zeros((abs(w), n)) if w != 0 else np.empty((n, n)); o = sq[p]
        for i in range(n):
            c = pi[pp[p] + i]; pos[c] = i
            for t in range(m): r[i, t] = b[c, t]
            if w > 0:
                for j in range(min(i + 1, w)): S[j, i] = sv[o]; o += 1
            elif w < 0:
                for j in range(-w): S[j, i] = sv[o]; o += 1
            else:
                for j in range(i + 1): S[i, j] = sv[o]; S[j, i] = sv[o]; o += 1
        for g in range(cp[p], cp[p + 1]):
            v = ci[g]; e = vc[v]; o = bp[e]; rk = br[e]; y0 = yp[e]
            for j in range(vp[v + 1] - vp[v]):
                i = pos[vi[vp[v] + j]]; h = min(j + 1, rk)
                if i >= 0:
                    for k in range(h):
                        d = bv[o + k]
                        for t in range(m): r[i, t] -= d * y[y0 + k, t]
                o += h
        z = S.T @ (S @ r) if w != 0 else S @ r
        for g in range(cp[p], cp[p + 1]):
            v = ci[g]; e = vc[v]; o = bp[e]; rk = br[e]; y0 = yp[e]
            for j in range(vp[v + 1] - vp[v]):
                i = pos[vi[vp[v] + j]]; h = min(j + 1, rk)
                if i >= 0:
                    for k in range(h):
                        d = bv[o + k]
                        for t in range(m): y[y0 + k, t] += d * z[i, t]
                o += h
        for i in range(n):
            c = pi[pp[p] + i]; pos[c] = -1
            for t in range(m): x[c, t] += z[i, t]
@njit(cache=False)
def packs(Y, out):
    S = Y @ Y.T; o = 0
    for i in range(S.shape[0]):
        for j in range(i + 1): out[o] = S[i, j]; o += 1
@njit(cache=False)
def pmul(f, ip, ic, iv, x):                                       # x[f] += P x
    for a in range(len(f)):
        for k in range(ip[a], ip[a + 1]):
            for t in range(x.shape[1]): x[f[a], t] += iv[k] * x[ic[k], t]
@njit(cache=False)
def ptmul(f, ip, ic, iv, r, z):                                   # z += P' r[f]
    for a in range(len(f)):
        for k in range(ip[a], ip[a + 1]):
            for t in range(z.shape[1]): z[ic[k], t] += iv[k] * r[f[a], t]
i4 = lambda a: np.array(a, dtype=np.int32)
i8 = lambda a: np.array(a, dtype=np.int64)
cum = lambda a: np.concatenate([[0], np.cumsum(np.asarray(list(a), np.int64))]).astype(np.int64)
def tri80(X):
    """Householder triangle of X (q, n) in 80-bit numbers, rounded once at the end"""
    A = np.array(X, np.longdouble)
    for j in range(min(A.shape)):
        v = A[j:, j].copy(); a = np.sqrt(v @ v)
        if a == 0: continue
        v[0] += a if v[0] >= 0 else -a; w = v @ v
        if w == 0: continue
        A[j:, j:] -= np.multiply.outer(v, (v @ A[j:, j:]) * (2 / w))
    return np.triu(A)[:min(A.shape)].astype(float)
@njit(cache=False)
def zero(cells, vc, yp, y):
    for v in cells: y[yp[vc[v]]:yp[vc[v] + 1]] = 0.
def rebuild(M, **k):
    """another slot form of the same (kept) set-up"""
    s = Loc(M, **k)
    for l, n in zip(M.lev[:-1], M.lev[1:]): s.push(l, n)
    s.finish(M.lev[-1]); s.offsets(); s.name = 'new'; return s
class Loc:
    def __init__(s, M, prod=False, turn='qr', fresh=False):
        s.prod = prod; s.turn = turn; s.fresh = fresh; s.perm = i4(M.perm); s.rowb = i4(M.rowb); s.lev = []; s.nf = s.nr = 0; s._b = []; s._br = []; s._vc = []; s._vi = []; s.chk = dict(block=0., same_fail=0); s.nver_extra = 0
    # ---- building
    def block(s, X):
        e = len(s._b); r, q = X.shape; X = tri(X); r = X.shape[0]; h = np.minimum(np.arange(q) + 1, r); o = np.empty(int(h.sum())); packt(np.ascontiguousarray(X), o); s._b.append(o); s._br.append(r); return e
    def version(s, e, ix): s._vc.append(e); s._vi.append(i4(ix)); return len(s._vc) - 1
    def cellblocks(s, l, cells):
        """dense root block and level column numbers of the named cells"""
        D = l.D.tocsr(); o = np.argsort(l.drow, kind='stable'); lo = np.searchsorted(l.drow[o], cells); hi = np.searchsorted(l.drow[o], cells, side='right')
        for e, a, b in zip(cells, lo, hi):
            X = D[o[a:b]]; q = np.unique(X.indices); Y = np.zeros((b - a, len(q))); X = X.tocoo(); Y[X.row, np.searchsorted(q, X.col)] = X.data; yield e, q, Y
    def patches(s, l, q):
        pl = l.pl; yp, yv = l.pack[2], l.pack[3]; nq = l.pack[8]; q.pp = cum([len(p) for p in pl]); q.pi = i4(np.concatenate([s.fs[p] for p in pl])); sc = l.starcells if hasattr(l, 'starcells') else [np.arange(l.M.nc)]
        q.cp = cum([len(c) for c in sc]); q.ci = i4(np.concatenate([s.cv[c] for c in sc])); n = np.array([len(p) for p in pl], np.int64)
        if s.prod:                                                # the product Y Y', packed
            q.sn = np.zeros(len(n), np.int32); q.sq = cum(n * (n + 1) // 2); q.sv = np.empty(q.sq[-1])
            for p in range(len(pl)): packs(np.ascontiguousarray(yv[yp[p]:yp[p + 1]].reshape(n[p], nq[p])), q.sv[q.sq[p]:q.sq[p + 1]])
        elif s.turn == 'full': q.sn = i4(-nq); q.sq = cum(n * nq); q.sv = np.array(yv)
        else:                                                     # Y turned from the right into a lower trapezoid L with L L' = Y Y'
            q.sn = i4(nq); q.sq = cum(n * nq - nq * (nq - 1) // 2); q.sv = np.empty(q.sq[-1])
            for p in range(len(pl)): packt(np.ascontiguousarray((tri80 if s.turn == 'ext' else tri)(yv[yp[p]:yp[p + 1]].reshape(n[p], nq[p]).T)), q.sv[q.sq[p]:q.sq[p + 1]])
    def first(s, l):
        s.n = l.n; s.fs = np.arange(l.n); s.nf = l.n; s.rs = np.arange(l.G.shape[0]); s.nr = len(s.rs); s.cv = np.empty(l.M.nc, np.int64)
        for e, c, X in s.cellblocks(l, np.arange(l.M.nc)): s.cv[e] = s.version(s.block(X), c)
        s.leafv = i4(s.cv)
    def push(s, l, n):
        """level l is finished, n is the next coarser one"""
        if not s.lev: s.first(l)
        q = Box(); q.K = int(l.M.K); s.patches(l, q); s.lev.append(q)
        same = np.array([len(k) == 1 and l.M.k[k[0]] == n.M.k[c] for c, k in enumerate(l.kids)]); ch = np.zeros(l.M.nc, bool); ch[np.concatenate([l.kids[c] for c in np.flatnonzero(~same)])] = True      # ch: children of merged cells
        q.ch = i4(s.cv[ch]); P = l.P.copy(); P.eliminate_zeros(); rn = np.diff(P.indptr); cn = np.bincount(P.indices, minlength=P.shape[1]); one = np.flatnonzero(rn == 1); one = one[P.data[P.indptr[one]] == 1.]; c1 = P.indices[P.indptr[one]]
        S = one[cn[c1] == 1]; touch = np.asarray(l.Sp.tocsr()[np.flatnonzero(ch)].sum(0)).ravel() > 0; S = S[~touch[S]]; Sc = P.indices[P.indptr[S]]                                              # functions taken over
        fs = np.full(l.D.shape[1], -1, np.int64); gs = np.full(n.D.shape[1], -1, np.int64); gs[Sc] = s.fs[S]; N = np.flatnonzero(gs < 0); gs[N] = np.arange(s.nf, s.nf + len(N)); s.nf += len(N); A = np.setdiff1d(np.arange(l.D.shape[1]), S)
        q.N = (int(gs[N[0]]), int(s.nf)) if len(N) else (0, 0); u = np.isin(A, one); U = A[u]; W = A[~u]; q.uf = i4(s.fs[U]); q.uc = i4(gs[P.indices[P.indptr[U]]]); X = P[W]; q.wf = i4(s.fs[W]); q.ip = i4(X.indptr); q.ic = i4(gs[X.indices]); q.iv = np.array(X.data); q.nA = len(A); q.nS = len(S)
        assert (q.uc >= q.N[0]).all() and (q.ic >= q.N[0]).all()
        # rows and the tree, one dense block a merged cell: x_e = T_e r, r_new = W_e r
        rs = np.full(n.G.shape[0], -1, np.int64); R = l.R.tocsr(); Rc = l.R.tocsc(); G = l.G.tocsr(); Tr = l.Tt.tocsr(); nrow = [np.flatnonzero(n.grow == c) for c in range(n.M.nc)] if n.M.nc < 200 else np.split(np.argsort(n.grow, kind='stable'), np.cumsum(np.bincount(n.grow, minlength=n.M.nc))[:-1])
        cd = dict((int(e), i) for i, e in enumerate(l.Tcells)); Tc = l.Tt.tocsc(); rows_ = []; new_ = []; cols_ = []; T_ = []; W_ = []; GT = None
        for c in range(n.M.nc):
            if same[c]: r0 = l.byc[l.kids[c][0]]; rs[nrow[c]] = s.rs[r0]; continue
            rows = np.concatenate([l.byc[e] for e in l.kids[c]]); k = nrow[c]; rs[k] = np.arange(s.nr, s.nr + len(k)); s.nr += len(k); t = np.asarray(R[k][:, rows].todense()); cols = np.unique(Tc[:, rows].indices); T = np.asarray(Tc[:, rows][cols].todense()) if len(cols) else np.zeros((0, len(rows)))
            W_.append((t - (t @ np.asarray(G[rows][:, cols].todense())) @ T if len(cols) else t).ravel()); T_.append(T.ravel()); rows_.append(s.rs[rows]); new_.append(rs[k].copy()); cols_.append(s.fs[cols])
        cat = lambda L, d: np.array(np.concatenate(L), dtype=d); q.trp, q.tr = cum(map(len, rows_)), cat(rows_, np.int32); q.tnp, q.tn = cum(map(len, new_)), cat(new_, np.int32); q.tcp, q.tc = cum(map(len, cols_)), cat(cols_, np.int32); q.T = cat(T_, float); q.W = cat(W_, float)
        # cells: a cell taken over keeps its block; it gets a second index list only if one of its functions was replaced
        cv = np.full(n.M.nc, -1, np.int64); inv = np.full(s.nf, -1, np.int64); inv[s.fs[one]] = gs[c1]
        for c in np.flatnonzero(same):
            v = s.cv[l.kids[c][0]]; ix = s._vi[v]; jx = inv[ix]
            if (jx < 0).any(): s.chk['same_fail'] += 1; raise ValueError('a cell taken over holds a function that is not one coarse function')
            if (jx == ix).all(): cv[c] = v
            else: cv[c] = s.version(s._vc[v], jx); s.nver_extra += 1
        for c, k, X in s.cellblocks(n, np.flatnonzero(~same)): cv[c] = s.version(s.block(X), gs[k])
        q.cells = i4(s.cv); s.fs, s.rs, s.cv = gs, rs, cv
    def finish(s, l):
        q = Box(); q.K = int(l.M.K); s.patches(l, q); s.lev.append(q); s.T0 = np.array(l.T0); s.f0 = i4(s.fs); s.r0 = i4(s.rs)
        s.bp = cum([len(b) for b in s._b]); s.bv = np.concatenate(s._b); s.br = i4(s._br); s.yp = cum(s._br); s.vc = i4(s._vc); s.vp = cum([len(v) for v in s._vi]); s.vi = np.concatenate(s._vi); s._b = s._br = s._vc = s._vi = None; s.fs = s.rs = s.cv = None; s.pos = np.full(s.nf, -1, np.int32); s.g = (s.vc, s.vp, s.vi, s.bp, s.br, s.bv, s.yp)
        for q in s.lev:
            if hasattr(q, 'cells'): del q.cells
    # ---- use
    def D(s, u):                                                  # root of the leaves times u
        x = np.ascontiguousarray(u[s.perm] if u.ndim == 2 else u[s.perm][:, None], float); y = np.zeros((int(s.yp[s.vc[s.leafv[-1]] + 1]), x.shape[1])); dmul(s.leafv, *s.g, x, y, 1.); return y if u.ndim == 2 else y[:, 0]
    def Dt(s, y):
        z = np.zeros((s.n, y.shape[1] if y.ndim == 2 else 1)); dtmul(s.leafv, *s.g, np.ascontiguousarray(y if y.ndim == 2 else y[:, None]), z, 1.); return s.out(z if y.ndim == 2 else z[:, 0])
    def out(s, x): u = np.empty_like(x[:s.n]); u[s.perm] = x[:s.n]; return u
    def cycle(s, r):
        o = r.ndim == 1; r = r[:, None] if o else r; m = r.shape[1]; b = np.zeros((s.nf, m)); b[:s.n] = r[s.perm]; s.w = {m: np.zeros((s.nf, m))}; x = np.zeros_like(b); y = np.zeros((int(s.yp[-1]), m))
        sw = lambda q, rev: sweeps(q.pp, q.pi, q.cp, q.ci, q.sq, q.sv, q.sn, *s.g, b, x, y, s.pos, rev)
        for q in s.lev[:-1]:
            sw(q, False); w = s.w[m]; dtmul(q.ch, *s.g, y, w, 1.)   # w: D'y over the children only; the other cells' terms cancel against the coarse level's
            w[q.uf] = b[q.uf] - w[q.uf]; w[q.wf] = b[q.wf] - w[q.wf]; np.add.at(b, q.uc, w[q.uf]); ptmul(q.wf, q.ip, q.ic, q.iv, w, b); w[q.uf] = 0.; w[q.wf] = 0.
        sw(s.lev[-1], False)
        for q in s.lev[-2::-1]:
            old = x[q.uf].copy(), x[q.wf].copy(); x[q.uf] = x[q.uc]; x[q.wf] = 0.; pmul(q.wf, q.ip, q.ic, q.iv, x); 
            if s.fresh:                                           # y of the children read afresh from x
                x[q.uf] += old[0]; x[q.wf] += old[1]; zero(q.ch, s.vc, s.yp, y); dmul(q.ch, *s.g, x, y, 1.)
            else: dmul(q.ch, *s.g, x, y, 1.); x[q.uf] += old[0]; x[q.wf] += old[1]
            sw(q, True)
        s.w = None; u = s.out(x); return u[:, 0] if o else u
    def tree(s, g):
        o = g.ndim == 1; g = g[:, None] if o else g; r = np.zeros((s.nr, g.shape[1])); r[:len(s.rowb)] = g[s.rowb]; x = np.zeros((s.nf, g.shape[1]))
        for q in s.lev[:-1]:
            for e in range(len(q.trp) - 1): w, v, c, T, W = s.tb(q, e); x[c] += T @ r[w]; r[v] = W @ r[w]
        x[s.f0] += s.T0 @ r[s.r0]
        for q in s.lev[-2::-1]: x[q.uf] += x[q.uc]; pmul(q.wf, q.ip, q.ic, q.iv, x)
        u = s.out(x); return u[:, 0] if o else u
    def tb(s, q, e):
        w = q.tr[q.trp[e]:q.trp[e + 1]]; v = q.tn[q.tnp[e]:q.tnp[e + 1]]; c = q.tc[q.tcp[e]:q.tcp[e + 1]]; return w, v, c, q.T[q.to[e]:q.to[e + 1]].reshape(len(c), len(w)), q.W[q.wo[e]:q.wo[e + 1]].reshape(len(v), len(w))
    def offsets(s):
        for q in s.lev[:-1]: a, b, c = np.diff(q.trp), np.diff(q.tnp), np.diff(q.tcp); q.to = cum(a * c); q.wo = cum(a * b)
    def treeT(s, f):
        o = f.ndim == 1; f = f[:, None] if o else f; x = np.zeros((s.nf, f.shape[1])); x[:s.n] = f[s.perm]; p = np.zeros((s.nr, f.shape[1]))
        for q in s.lev[:-1]:
            for e in range(len(q.trp) - 1): w, v, c, T, W = s.tb(q, e); p[w] = T.T @ x[c]
            np.add.at(x, q.uc, x[q.uf]); ptmul(q.wf, q.ip, q.ic, q.iv, x, x)
        p[s.r0] = s.T0.T @ x[s.f0]
        for q in s.lev[-2::-1]:
            for e in range(len(q.trp) - 1): w, v, c, T, W = s.tb(q, e); p[w] += W.T @ p[v]
        u = np.empty((len(s.rowb), f.shape[1])); u[s.rowb] = p[:len(s.rowb)]; return u[:, 0] if o else u
    # ---- counts: numbers read in one step for one vector
    def work(s, nB):
        h = np.diff(s.bp); h = h[s.vc]; full = lambda v: int(h[v].sum()); L = full(s.leafv); lev = []
        for i, q in enumerate(s.lev):
            t = 0; last = i == len(s.lev) - 1
            for p in range(len(q.pp) - 1):
                s.pos[q.pi[q.pp[p]:q.pp[p + 1]]] = 1
                for v in q.ci[q.cp[p]:q.cp[p + 1]]: ix = s.vi[s.vp[v]:s.vp[v + 1]]; k = np.minimum(np.arange(len(ix)) + 1, s.br[s.vc[v]]); t += int(k[s.pos[ix] >= 0].sum())
                s.pos[q.pi[q.pp[p]:q.pp[p + 1]]] = -1
            nP = 0 if last else len(q.iv) + len(q.uf)
            lev.append(dict(K=q.K, sweep=(1 if last else 2) * (2 * t + (2 if q.sn.any() else 1) * len(q.sv)), mesh=0 if last else 2 * full(q.ch) + 2 * nP, tree=int(s.T0.size) if last else len(q.T) + len(q.W) + nP, patches=len(q.pp) - 1, S=len(q.sv), P=nP, T=0 if last else len(q.T), nA=getattr(q, 'nA', 0), nS=getattr(q, 'nS', 0)))
        w = dict(loop=8 * L + nB, sweep=sum(l['sweep'] for l in lev), mesh=sum(l['mesh'] for l in lev), tree=sum(l['tree'] for l in lev)); w['step'] = sum(w.values()); return w, lev
class MGL(mg.MG):
    """the unchanged set-up that hands each finished level to a Loc; strip: the level is then thrown away"""
    strip = False; make = True; prod = False; opt = {}
    def merge(s, l, tol):
        super().merge(l, tol); n = s.lev[-1]
        if not s.make: return
        if not hasattr(s, 'loc'): s.loc = Loc(s, s.prod, **s.opt)
        s.loc.push(l, n)
        if s.strip: k = l.M.K; l.__dict__.clear(); l.Kk = k
    def last(s, l, tol):
        super().last(l, tol)
        if s.make:
            s.loc.finish(l); s.loc.offsets()
            if s.strip: l.__dict__.clear()
