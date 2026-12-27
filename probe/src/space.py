"""space.py: the scalar functions of one mesh of cells. Nodes with the same set of live cells form a group; a group belongs to one lattice entity (vertex, edge, face, cell).
mode 'wet': each group's functions are Bernstein products on the wet box of its live cells, with factors that vanish on the entity's shared ends. mode 'lat': as before, lattice functions for every group but the cell's own."""
import itertools, os, numpy as np, scipy.sparse as sp
SPLIT = os.environ.get('SPLIT', '0') == '1'                             # 1: as before, a region's surface parts the nodes even where no finer leaf lives behind it: then a leaf's own functions fall into two sets that differ by the leaf's size only
O3 = np.array(list(itertools.product(range(3), repeat=3)))
TP = {2: np.array([.15, .5, .85]), 1: np.array([.25, .75]), 0: np.array([.5])}
def bern(t, n):
    if n == 2: return np.stack([(1 - t)**2, 2 * t * (1 - t), t * t], -1)
    return np.stack([1 - t, t], -1) if n == 1 else np.ones(t.shape + (1,))
VP = {n: np.linalg.inv(bern(TP[n], n)) for n in TP}
VI = np.array([[1, 0, 0], [-.5, 2, -.5], [0, 0, 1.]]); VI3 = np.kron(np.kron(VI, VI), VI)
def lag(t, j): return (1 - t) * (1 - 2 * t) if j == 0 else 4 * t * (1 - t) if j == 1 else t * (2 * t - 1)
def tens(L):
    r = L[0]
    for b in L[1:]: r = (r[:, :, None] * b[:, None, :]).reshape(len(r), -1)
    return r
def kron(L):
    r = L[0]
    for b in L[1:]: r = np.kron(r, b)
    return r
class Group:
    """own: offsets (0..2 a free direction) of the group's nodes in the closed entity"""
    __slots__ = 'kl Ac supp fr fx x0 h plane own lat n box a l e deg z N gap'.split()                    # no dictionary a group
    def __init__(s, S, kl, Ac, own, supp, lo, hi, mode):
        s.kl, s.Ac, s.supp = kl, Ac, supp; h = S.h0 / 2.**kl; s.fr = [d for d in range(3) if Ac[d] % 2]; s.fx = [d for d in range(3) if not Ac[d] % 2]; s.x0 = S.org[s.fr] + h / 2 * (Ac[s.fr] - 1); s.h = h; m = len(s.fr); s.plane = {d: S.org[d] + h / 2 * Ac[d] for d in s.fx}
        s.own = np.array(own, np.int64).reshape(len(own), m); s.lat = mode == 'lat' and m < 3; s.n = len(own); s.box = np.array([np.zeros(m), np.ones(m)]) * h + s.x0
        if m == 0 or s.lat: return
        a = np.maximum(s.x0, lo[s.fr]); b = np.minimum(s.x0 + h, hi[s.fr]); s.a, s.l = a, b - a; s.box = np.array([a, b]); M = np.ones((3,) * m, bool); M[tuple(s.own.T)] = False                                      # M: shared nodes
        s.e = np.array([[M.take(0, d).all(), M.take(2, d).all()] for d in range(m)]); s.deg = 2 - s.e.sum(1); s.z = np.stack([a + s.l - s.x0, s.x0 + h - a], 1); nf = int(np.prod(s.deg + 1)); s.N = None; on = np.zeros_like(M)
        for d in range(m):
            for t in (0, 1):
                if s.e[d, t]: on[(slice(None),) * d + (2 * t,)] = True
        if nf > s.n:
            f1 = [s.one(d, s.x0[d] + h * np.arange(3) / 2) for d in range(m)]; C = []; done = on.copy()
            for d in range(m if m == 3 else 0):                                          # shared edges of a cell
                u, v = [q for q in range(3) if q != d]
                for su, sv in itertools.product((0, 2), (0, 2)):
                    ix = [slice(None)] * 3; ix[u] = su; ix[v] = sv; ix = tuple(ix)
                    if M[ix].all() and not on[ix].all():
                        for i in range(s.deg[d] + 1): g = [None] * 3; g[d] = np.eye(s.deg[d] + 1)[i]; g[u] = f1[u][su]; g[v] = f1[v][sv]; C.append(kron(g))
                        done[ix] = True
            for ix in np.argwhere(M & ~done): C.append(kron([f1[d][ix[d]] for d in range(m)]))
            C = np.array(C); C /= np.linalg.norm(C, axis=1)[:, None]; w = np.linalg.svd(C); s.N = w[2][nf - s.n:].T; s.gap = float(w[1][:nf - s.n].min()); assert np.linalg.matrix_rank(C) == nf - s.n
        else: assert nf == s.n, (nf, s.n)
    def zf(s, d, x): return ((x - s.x0[d]) / s.z[d, 0] if s.e[d, 0] else 1.) * ((s.x0[d] + s.h - x) / s.z[d, 1] if s.e[d, 1] else 1.) * np.ones_like(x)
    def one(s, d, x): return bern((x - s.a[d]) / s.l[d], s.deg[d]) * s.zf(d, x)[:, None]
    def q(s, X):
        """the group's functions of the free directions at the points X (all three coordinates)"""
        if not s.fr: return np.ones((len(X), 1))
        if s.lat: t = [(X[:, d] - s.x0[i]) / s.h for i, d in enumerate(s.fr)]; return np.stack([np.prod([lag(t[i], j[i]) for i in range(len(j))], 0) for j in s.own], 1)
        r = tens([s.one(i, X[:, d]) for i, d in enumerate(s.fr)]); return r if s.N is None else r @ s.N
    def dual(s):
        """points on the closed entity and the matrix that turns values there into coefficients"""
        if s.fr and not s.lat: L = [s.a[i] + s.l[i] * TP[int(s.deg[i])] for i in range(len(s.fr))]; Y = np.array(list(itertools.product(*L))); M = kron([VP[int(s.deg[i])] / s.zf(i, L[i]) for i in range(len(s.fr))]); M = M if s.N is None else s.N.T @ M
        elif s.fr: Y = s.x0 + s.h / 2 * s.own; M = np.eye(s.n)
        else: Y = np.zeros((1, 0)); M = np.eye(1)
        X = np.empty((len(Y), 3)); X[:, s.fr] = Y
        for d in s.fx: X[:, d] = s.plane[d]
        return X, M
class Space:
    def __init__(s, S, M, lo, hi, mode):
        """M: cells (k, I, of_leaf); lo, hi: wet boxes of the leaves"""
        s.S, s.M, s.mode = S, M, mode; s.nc = M.nc; s.lo = np.full((s.nc, 3), np.inf); s.hi = -s.lo; np.minimum.at(s.lo, M.of_leaf, lo); np.maximum.at(s.hi, M.of_leaf, hi); s.k, s.I = M.k, M.I; look = {}; s.at = {(int(k),) + tuple(I.tolist()): c for c, (k, I) in enumerate(zip(s.k, s.I))}; F = 2**(S.L + 1)
        s.key = lambda k, A: tuple((int(x) * 2**(S.L - int(k))) for x in A)
        for c in range(s.nc):
            k, I = int(s.k[c]), s.I[c]; A = 2 * I + O3; sf = s.faces(k, I); on = np.zeros(27, bool)
            for e in sf: on |= np.all([O3[:, d] == 2 * t for d, t in e], 0)
            for a in A[~on]: s.node(look, k, a, c)
            if sf:
                Av = 2 * (I >> 1) + O3; ok = np.zeros(27, bool)
                for e in sf: ok |= np.all([Av[:, d] == I[d] + t for d, t in e], 0)
                for a in Av[ok]: s.node(look, k - 1, a, c)
        gr = {}
        for key, (k, a, cs) in look.items(): gr.setdefault((tuple(cs), k, s.planes(k, a) if SPLIT or any(s.k[c] > k for c in cs) else ()), []).append((key, k, a))          # on a refined region's surface: one group a side, one an edge, one a corner of the region
        s.g, s.of = [], {}; s.off = [0]; s.incell = [[] for _ in range(s.nc)]
        dim = lambda nd: max(int((a % 2).sum()) for _, _, a in nd)
        for (cs, _, _), nd in sorted(gr.items(), key=lambda t: (-len(t[0][0]), dim(t[1]), t[0])):
            m = max(range(len(nd)), key=lambda i: int((nd[i][2] % 2).sum())); k, Ac = nd[m][1], nd[m][2]; fr = np.flatnonzero(Ac % 2); D = np.array([a - Ac for _, q, a in nd]); assert all(q == k for _, q, a in nd) and (abs(D[:, fr]) <= 1).all() and (np.delete(D, fr, 1) == 0).all(), 'a group outside its entity'
            c = np.array(cs); g = Group(S, k, Ac, D[:, fr] + 1, frozenset(cs), s.lo[c].min(0), s.hi[c].max(0), mode); j = len(s.g); s.g.append(g); s.off.append(s.off[-1] + g.n)
            for key, _, _ in nd: s.of[key] = j
            for c in cs: s.incell[c].append(j)
        s.n = s.off[-1]; s.off = np.array(s.off); s.X = {}
    def node(s, look, k, a, c):
        z = look.setdefault(s.key(k, a), (k, a, [])); assert z[0] == k, 'surfaces that coincide'
        if not z[2] or z[2][-1] != c: z[2].append(c)
    def planes(s, k, a):
        r = k + 1; S = s.S
        if r < 1 or r > min(S.L, s.M.K): return ()
        ev = [d for d in range(3) if not a[d] % 2]; cs = {}
        for u in itertools.product(*[(int(a[d]) // 2 - 1, int(a[d]) // 2) if d in ev else (int(a[d]) // 2,) for d in range(3)]): cs[u] = S.refd(k, u)
        o = []
        for d in ev:
            if any(v is not cs[tuple(q - (i == d) for i, q in enumerate(u))] for u, v in cs.items() if u[d] == a[d] // 2): o.append((d, int(a[d])))
        return tuple(o)
    def faces(s, k, I):
        """faces, edges and corners of the cell (k, I) that touch a coarser leaf, each a tuple of (direction, side); none that lies on another"""
        S = s.S; o = []
        if k < 1: return o
        J = [int(x) >> 1 for x in I]; t = [int(x) & 1 for x in I]
        for m in ((1,) if os.environ.get('PLANT') else (1, 2, 3)):                    # PLANT: control only, edges and corners forgotten
            for D in itertools.combinations(range(3), m):
                if any(set(e) <= {(d, t[d]) for d in D} for e in o): continue
                if not S.refd(k - 1, tuple(J[d] + (2 * t[d] - 1 if d in D else 0) for d in range(3))): o.append(tuple((d, t[d]) for d in D))
        return o
    def direct(s, g, k, I, X):
        h = s.S.h0 / 2.**k; r = g.q(X)
        for d in g.fx: r = r * lag((X[:, d] - (s.S.org[d] + h * I[d])) / h, int(g.Ac[d] - 2 * I[d]))[:, None]
        return r
    def val(s, j, k, I, X):
        """group j seen from the cell (k, I); a group of the coarser lattice through the refined region's surface"""
        g = s.g[j]
        if g.kl == k: return s.direct(g, k, I, X)
        F = s.faces(k, I); h = s.S.h0 / 2.**k; r = 0.; Iv = I >> 1; assert g.kl == k - 1 and F
        for m in range(1, len(F) + 1):
            for Q in itertools.combinations(F, m):
                Y = X.copy(); f = -(-1.)**m * np.ones(len(X))
                for d, t in set().union(*Q): f = f * lag((X[:, d] - (s.S.org[d] + h * I[d])) / h, 2 * t); Y[:, d] = s.S.org[d] + h * (I[d] + t)
                r = r + f[:, None] * s.direct(g, k - 1, Iv, Y)
        return r
    def cols(s, js): return np.concatenate([np.arange(s.off[j], s.off[j + 1]) for j in js]) if len(js) else np.zeros(0, np.int64)
    def local(s, c):
        """Bernstein coefficients, on the cell's own wet box, of all functions alive there"""
        if c not in s.X: a, l = s.lo[c], s.hi[c] - s.lo[c]; P = a + l * O3 / 2; s.X[c] = (s.cols(s.incell[c]), VI3 @ np.concatenate([s.val(j, int(s.k[c]), s.I[c], P) for j in s.incell[c]], 1))
        return s.X[c]
def closed(s, g):
    """groups on the closed entity of g"""
    o = []
    for t in itertools.product((-1, 0, 1), repeat=len(g.fr)): a = g.Ac.copy(); a[g.fr] += np.array(t, np.int64); j = s.of.get(s.key(g.kl, a)); o += [j] if j is not None and j not in o else []
    return o
def transfer(f, c, par):
    """the functions of the coarser space c written in those of f; par: cell of f -> cell of c"""
    rows = {}; K = f.M.K; R, C, V = [], [], []; same = 0
    for i, g in enumerate(f.g):                                                            # larger supports first
        ps = {int(par[q]) for q in g.supp}; key = f.key(g.kl, g.Ac); jc = c.of.get(key)
        if jc is not None and g.kl == c.g[jc].kl and (g.Ac == c.g[jc].Ac).all() and g.n == c.g[jc].n and (g.own == c.g[jc].own).all() and (g.box == c.g[jc].box).all() and c.g[jc].supp == ps and (g.lat or not g.fr or (g.e == c.g[jc].e).all()): js = [jc]; E = np.eye(g.n); same += 1
        else:
            X, L = g.dual(); q0 = next((q for q in g.supp if f.k[q] == g.kl), None)
            if q0 is not None: k, I = g.kl, f.I[q0]; cf = [j for j in f.incell[q0] if j != i]
            else: q0 = min(g.supp); k, I = g.kl, f.I[q0] >> 1; cf = [j for j in closed(f, g) if j != i and f.g[j].kl == g.kl]
            cf = [j for j in cf if j < i and f.g[j].supp >= g.supp]
            if g.kl == K: q = int(par[q0]); kc, Ic = int(c.k[q]), c.I[q]; cc = c.incell[q]
            else:
                kc, Ic = k, I; q = c.at.get((k,) + tuple(I.tolist())); cc = c.incell[q] if q is not None else [j for j in closed(c, g) if c.g[j].kl == g.kl]
            js = sorted(j for j in cc if c.g[j].supp >= ps); E = np.concatenate([c.val(j, kc, Ic, X) for j in js], 1); w = np.cumsum([0] + [c.g[j].n for j in js]); at = {j: slice(w[t], w[t + 1]) for t, j in enumerate(js)}
            for j in cf:
                W = f.val(j, k, I, X)
                for jj, Z in rows[j]:
                    if jj in at: E[:, at[jj]] -= W @ Z
            E = L @ E
        z = []; w = 0
        for j in js: m = c.g[j].n; Z = E[:, w:w + m]; w += m; z.append((j, Z)); a, b = np.nonzero(Z); R.append(f.off[i] + a); C.append(c.off[j] + b); V.append(Z[a, b])
        rows[i] = z
    f.same = same; return sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), (f.n, c.n))
