"""whole.py: the level hierarchy of mg.py with, beside its row-keeping patch factors, WHOLE patch factors of K + r B'B for given r, and the symmetric cycle with them.
Same patches, same weak-function cut, same transfers. The coarse form of K + r B'B is exact through the same transfers: Dc'Dc + r Gc'Gc.
A factor is a lower trapezoid Y (packed by rows) with Y Y' the inverse on the patch."""
import numpy as np, scipy.sparse as sp, mg
from numba import njit
KC = 0.                                                                      # another cut for the whole patches only (0: the unchanged one)
def dense(D, cols):
    lo, hi = D.indptr[cols], D.indptr[cols + 1]; ii = np.concatenate([np.arange(a, b) for a, b in zip(lo, hi)]); jj = np.repeat(np.arange(len(cols)), hi - lo); ru, rl = np.unique(D.indices[ii], return_inverse=True)
    A = np.zeros((len(ru), len(cols))); A[rl, jj] = D.data[ii]; return A
def whole(D, G, cols, rows, rs):
    A = dense(D, cols); n = len(cols); dc = 1 / np.linalg.norm(A, axis=0); A = np.linalg.qr(np.vstack([A * dc, np.zeros((max(0, n - len(A)), n))]), mode='r'); _, sa, Va = np.linalg.svd(A); kp = sa > (KC or mg.KCUT) * sa[0]; F = Va[kp].T / sa[kp]
    at = np.full(G.shape[0], -1); at[rows] = np.arange(len(rows)); g = np.zeros((len(rows), n))
    for j, c in enumerate(cols): q = slice(G.indptr[c], G.indptr[c + 1]); i = at[G.indices[q]]; assert (i[G.data[q] != 0] >= 0).all(); g[i[i >= 0], j] = G.data[q][i >= 0]
    _, sv, Vt = np.linalg.svd(g * dc @ F, full_matrices=True); k = F.shape[1]; s2 = np.zeros(k); s2[:len(sv)] = sv**2; W = dc[:, None] * (F @ Vt.T); out = []; low = np.tri(n, k, dtype=bool)
    for r in rs: out.append(np.linalg.qr((W / np.sqrt(1 + r * s2)).T, mode='r').T[low])
    return k, out, float(s2[:min(len(sv), k)].min()) if len(sv) else 0.
class MGw(mg.MG):
    def __init__(s, S, Lf, rs, old=True, **kw): s.rs, s.old, s.W = list(rs), old, []; super().__init__(S, Lf, **kw)
    def select(s, l):
        """the patch cells, as in stars()"""
        sets = {tuple(sorted(l.Sp.indices[l.Sp.indptr[j]:l.Sp.indptr[j + 1]])) for j in range(l.n)}; kept = []; where = [[] for _ in range(l.M.nc)]; fine = l.M.k == l.M.K
        for t in sorted(sets, key=lambda t: (-len(t), t)):
            f = set(t)
            if any(f <= kept[i][1] for i in where[t[0]]): continue
            for e in t: where[e].append(len(kept))
            kept.append((t, f))
        return [np.array(t) for t, f in sorted(kept) if not (l.M.K > 0 and not fine[np.array(t)].any())]
    def fill(s, l, sel):
        pl, ks, ys = [], [], [[] for _ in s.rs]; least = []
        for cols, rows in sel:
            k, out, m = whole(l.D, l.G, cols, rows, s.rs); least.append(m)
            if k: pl.append(cols); ks.append(k); [y.append(o) for y, o in zip(ys, out)]
        s.W.append(dict(pp=np.cumsum([0] + [len(c) for c in pl]).astype(np.int64), pi=np.concatenate(pl).astype(np.int64), kk=np.array(ks, np.int64), yp=np.cumsum([0] + [len(o) for o in ys[0]]).astype(np.int64) if ys else None, yv=[np.concatenate(y) for y in ys], least=least))
    def stars(s, l, tol):
        if s.old: super().stars(l, tol)
        else: l.pl, l.Y, l.E = [], [], []
        s.fill(l, [(s.inside(l, t), np.concatenate([l.byc[e] for e in t])) for t in s.select(l)])
    def merge(s, l, tol):
        super().merge(l, tol)
        if not s.old: l.Tt = l.TE = l.Pt = l.Sp = l.Sr = l.byc = l.svT = l.kids = l.C = l.Ct = None
    def last(s, l, tol): super().last(l, tol); s.fill(l, [(np.arange(l.n), np.arange(l.G.shape[0]))])
class Cyc:
    """the symmetric cycle for K + r B'B, r = M.rs[q]. drop: level index whose patches are left out (control)"""
    def __init__(s, M, q, r, drop=None):
        s.M, s.lev, s.drop = M, [], drop
        for l, w in zip(M.lev, M.W): D = sp.vstack([l.D, np.sqrt(r) * l.G]).tocsc() if r else l.D; D.sort_indices(); s.lev.append(dict(D=D, Dt=D.T, ix=(D.indptr.astype(np.int64), D.indices.astype(np.int64), D.data), pk=(w['pp'], w['pi'], w['yp'], w['yv'][q], w['kk']), P=getattr(l, 'P', None)))
    def c(s, b, i):
        l = s.lev[i]; x = np.zeros_like(b); y = np.zeros((l['D'].shape[0], b.shape[1])); on = i != s.drop
        if on: sweept(*l['ix'], *l['pk'], b, x, y, False)
        if i == len(s.lev) - 1: return x
        x += l['P'] @ s.c(np.ascontiguousarray(l['P'].T @ (b - l['Dt'] @ y)), i + 1); y = np.ascontiguousarray(l['D'] @ x)
        if on: sweept(*l['ix'], *l['pk'], b, x, y, True)
        return x
    def __call__(s, r): return s.M.out(s.c(np.ascontiguousarray(r[s.M.perm]), 0))
    def count(s):
        """stored numbers read in one step by the cycle, patch solves in it, numbers kept"""
        z = dict(sweep=0, mesh=0, solves=0, cells=0, kept_patch=0, kept_mesh=0, fine=int(s.lev[0]['D'].nnz))
        for i, l in enumerate(s.lev):
            last = i == len(s.lev) - 1; pp, pi, yp, yv, kk = l['pk']; t = int(np.diff(l['D'].indptr)[pi].sum()); f = 1 if last else 2; z['sweep'] += f * (2 * t + 2 * yv.size); z['solves'] += f * len(kk)
            z['mesh'] += 0 if last else 2 * l['D'].nnz + 2 * l['P'].nnz; z['kept_patch'] += yv.nbytes + pi.nbytes + pp.nbytes + yp.nbytes + kk.nbytes
            nb = lambda X: X.data.nbytes + X.indices.nbytes + X.indptr.nbytes
            z['kept_mesh'] += (nb(l['D']) if i else 0) + (0 if last else nb(l['P']))
        return {k: int(v) for k, v in z.items()}
@njit(cache=False)
def sweept(ip, ix, dv, pp, pi, yp, yv, kk, b, x, y, rev):
    m = b.shape[1]; npat = len(kk)
    for a in range(npat):
        p = npat - 1 - a if rev else a; k = kk[p]; n = pp[p + 1] - pp[p]; r = np.empty(m); c = np.zeros((k, m)); o = yp[p]
        for i in range(n):
            j = pi[pp[p] + i]
            for t in range(m): r[t] = b[j, t]
            for q in range(ip[j], ip[j + 1]):
                for t in range(m): r[t] -= dv[q] * y[ix[q], t]
            e = min(i + 1, k)
            for s in range(e):
                w = yv[o + s]
                for t in range(m): c[s, t] += w * r[t]
            o += e
        o = yp[p]
        for i in range(n):
            j = pi[pp[p] + i]; e = min(i + 1, k); r[:] = 0
            for s in range(e):
                w = yv[o + s]
                for t in range(m): r[t] += w * c[s, t]
            o += e
            for t in range(m): x[j, t] += r[t]
            for q in range(ip[j], ip[j + 1]):
                for t in range(m): y[ix[q], t] += dv[q] * r[t]
