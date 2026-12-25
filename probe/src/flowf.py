"""flow.py: a start, a put-back and a multiplier's read whose data are one flux a wet part of a face (Face) or one sum a leaf (Cell, the control). Data are pairs (y, m): y a part, m three moments a leaf."""
import numpy as np, scipy.sparse as sp
nr = np.linalg.norm
class Forest:
    """spanning forest of largest capacity over the parts, and the signed parts that cross each forest part's cut"""
    def __init__(s, nl, pi, sg, cap):
        s.nl = nl; a = np.where(sg > 0, pi[:, 0], pi[:, 1]); b = np.where(sg > 0, pi[:, 1], pi[:, 0]); s.a, s.b = a, b; up = np.arange(nl)                # a part carries flow from a to b
        def root(i):
            while up[i] != i: up[i] = up[up[i]]; i = up[i]
            return i
        s.order = np.argsort(-cap, kind='stable'); adj = [[] for _ in range(nl)]; t = []
        for p in s.order:
            u, v = root(a[p]), root(b[p])
            if u != v: up[u] = v; t.append(p); adj[a[p]].append((b[p], p)); adj[b[p]].append((a[p], p))
        s.t = np.array(t, np.int64); s.par, s.pp, s.dep, s.set, s.seq = np.full(nl, -1), np.full(nl, -1), np.zeros(nl, np.int64), np.full(nl, -1), []; ns = 0
        for r in range(nl):
            if s.set[r] >= 0: continue
            s.set[r] = ns; st = [r]
            while st:
                i = st.pop(); s.seq.append(i)
                for j, p in adj[i]:
                    if s.set[j] < 0: s.set[j] = ns; s.par[j] = i; s.pp[j] = p; s.dep[j] = s.dep[i] + 1; st.append(j)
            ns += 1
        s.ns = ns; s.pos = np.full(len(a), -1); s.pos[s.t] = np.arange(len(t)); r, c, v = [], [], []
        for p in range(len(a)):
            for q, w in s.way(a[p], b[p]): r.append(s.pos[q]); c.append(p); v.append(w)
        s.Z = sp.csr_matrix((v, (r, c)), (len(t), len(a))); s.Zt = s.Z.T.tocsr()
    def way(s, i, j):
        """forest parts on the way from i to j, + where the part runs along"""
        o = []
        while i != j:
            if s.dep[i] >= s.dep[j]: p = s.pp[i]; o.append((p, 1. if s.a[p] == i else -1.)); i = s.par[i]
            else: p = s.pp[j]; o.append((p, 1. if s.b[p] == j else -1.)); j = s.par[j]
        return o
    def route(s, g):
        """leaf sums (outflow) to flows on forest parts"""
        g = g.copy(); y = np.zeros((len(s.a),) + g.shape[1:])
        for i in s.seq[::-1]:
            if s.par[i] >= 0: p = s.pp[i]; y[p] = g[i] if s.a[p] == i else -g[i]; g[s.par[i]] += g[i]
        return y, g
class Face:
    kind = 'face'
    def __init__(s, Y):
        s.Y = Y; s.Q, s.Qt = Y.Q, Y.Qt; F = Y.F.tocsr(); cap = np.asarray(F.multiply(F).multiply(1 / Y.kd).sum(1)).ravel(); s.cap = cap; s.fo = fo = Forest(Y.nl, Y.pi, Y.sg, cap); Fc = F.tocsc(); Sp = Y.sp; cellof = Y.cell; leafof = np.empty(Y.nl, np.int64); leafof[cellof] = np.arange(Y.nl)
        rank = np.empty(len(cap), np.int64); rank[fo.order] = np.arange(len(cap)); inc = [[] for _ in range(Y.nl)]
        for p, (i, j) in enumerate(Y.pi): inc[i].append(p); inc[j].append(p)
        r, c, v = [], [], []; s.big = 0
        for k, t in enumerate(fo.t):
            i, j = cellof[Y.pi[t]]; js = [g for g in Sp.incell[i] if j in Sp.g[g].supp]; L = set().union(*(Sp.g[g].supp for g in js)); js = sorted({g for x in L for g in Sp.incell[x] if len(Sp.g[g].supp) > 1 and Sp.g[g].supp <= L}); J = (3 * Sp.cols(js)[:, None] + np.arange(3)).ravel(); lv = sorted(leafof[x] for x in L); at = {x: q for q, x in enumerate(lv)}
            ps = sorted({p for x in lv for p in inc[x] if Y.pi[p][0] in at and Y.pi[p][1] in at}, key=lambda p: rank[p]); ps = np.array(ps); f2 = Forest(len(lv), np.array([[at[x] for x in Y.pi[p]] for p in ps]), Y.sg[ps], -np.arange(len(ps)).astype(float)); dc = 1 / np.sqrt(Y.kd[J]); W = (f2.Z @ (F[ps][:, J] @ sp.diags(dc))).toarray().T; cw = nr(W, axis=0); q, R = np.linalg.qr(W / cw); s.fl = getattr(s, 'fl', 0) + 4 * W.shape[0] * W.shape[1]**2; e = np.zeros(len(cw)); at_ = f2.pos[np.flatnonzero(ps == t)[0]]; assert at_ >= 0; e[at_] = 1 / cw[at_]; x = dc * (q @ np.linalg.solve(R.T, e)); r.append(J); c.append(np.full(len(J), k)); v.append(x); s.big = max(s.big, len(J))
        s.C = sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), (Y.n, len(fo.t))); s.C.eliminate_zeros(); s.Ct = s.C.T.tocsr(); s.F, s.Ft = F, F.T.tocsr()
    def res(s, d, u): return d[0] - s.F @ u, d[1] - s.Y.Bm @ u
    def T(s, d): v = s.C @ (s.fo.Z @ d[0]); return v + s.Q @ (d[1] - s.Y.Bm @ v)
    def Tt(s, f): m = s.Qt @ f; return s.fo.Zt @ (s.Ct @ (f - s.Y.Bmt @ m)), m
    def Bt(s, p): return s.Ft @ p[0] + s.Y.Bmt @ p[1]
    def rows(s, d):
        """what is left of the rows, each cut against its own capacity"""
        q = s.fo.Z @ d[0]; w = 1 / np.sqrt(s.cap[s.fo.t]); return np.sqrt(((q * w[:, None])**2).sum(0) + (d[1]**2).sum(0))
    def size(s): return int(s.C.nnz * 12 + s.fo.Z.nnz * 5 + s.F.nnz * 12 + s.Q.nnz * 12)
