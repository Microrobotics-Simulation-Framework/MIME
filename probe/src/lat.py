"""Graded square lattice, cut-cell points, pieces and shared unknowns (plane)."""
import numpy as np, numba as nb, scipy.sparse as sp, scipy.sparse.linalg as sl
from geo import *
NMAX = 1 << 20

class Tree:
    """square lattice of n x n cells of size h at corner o; leaves as (level, i, j)"""
    def __init__(s, o, n, h, want, kmax=30):
        s.o = np.array(o, float); s.n = n; s.h = h; L = {(0, i, j) for i in range(n) for j in range(n)}
        def cut(c): k, i, j = c; return [(k+1, 2*i+a, 2*j+b) for a in (0, 1) for b in (0, 1)]
        new = list(L)
        while new:
            nx = []
            H = np.array([h/2**c[0] for c in new]); X = np.array([[c[1], c[2]] for c in new])*H[:, None]+s.o
            for c, t in zip(new, want(X, H)):
                if t and c[0] < kmax: L.remove(c); q = cut(c); L.update(q); nx += q
            new = nx
        st = sorted(L, reverse=True)
        while st:                                  # neighbours across a side differ by one level at most
            nx = []
            for c in st:
                k, i, j = c
                if k < 2 or c not in L: continue
                for a, b in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    p = (k-1, (i+a) >> 1, (j+b) >> 1)
                    if min(p[1:]) < 0 or max(p[1:]) >= n << (k-1): continue
                    q = p
                    while q[0] > 0 and q not in L: q = (q[0]-1, q[1] >> 1, q[2] >> 1)
                    if q in L and q[0] < k-1: L.remove(q); w = cut(q); L.update(w); nx += w+[c]
            st = sorted(nx, reverse=True)
        s.L = sorted(L); s.id = {c: a for a, c in enumerate(s.L)}; s.K = max(c[0] for c in s.L)
        s.H = np.array([h/2**c[0] for c in s.L]); s.X = np.array([[c[1], c[2]] for c in s.L])*s.H[:, None]+s.o
        s.B = np.column_stack([s.X, s.H])
        # nodes: integers on the finest half spacing
        K = s.K; s.nid = {}; s.ln = np.empty((len(s.L), 9), int); 
        for a, (k, i, j) in enumerate(s.L):
            m = 1 << (K-k)
            for q in range(9):
                p = ((2*i+q % 3)*m, (2*j+q//3)*m); s.ln[a, q] = s.nid.setdefault(p, len(s.nid))
        s.hang = {}; s.chang = {}
        for a, (k, i, j) in enumerate(s.L):
            if k == K: continue
            m = 1 << (K-k); x, y = 2*i*m, 2*j*m
            for ax, off in ((0, 0), (0, 2*m), (1, 0), (1, 2*m)):
                P = lambda t: (x+t, y+off) if ax == 0 else (x+off, y+t)
                e = [s.nid[P(0)], s.nid[P(m)], s.nid[P(2*m)]]
                for t, c in ((m//2, (.375, .75, -.125)), (3*m//2, (-.125, .75, .375))):
                    if P(t) in s.nid: s.hang[s.nid[P(t)]] = list(zip(e, c))
                r = s.nid.get(P(m//2))
                if r is not None: s.chang[e[1]] = (e[0], e[2])
        s.corn = s.ln[:, [0, 2, 6, 8]]
    def lcorner(s):
        """the smallest leaf at a corner; a corner on a coarser side: mean of the ends"""
        v = np.full(len(s.nid), np.inf)
        for q in range(4): np.minimum.at(v, s.corn[:, q], s.H)
        def get(p):
            if p in s.chang: a, b = s.chang[p]; return .5*(get(a)+get(b))
            return v[p]
        return np.array([[get(p) for p in r] for r in s.corn])
    def find(s, X):
        """leaf of each point"""
        out = np.full(len(X), -1); Y = (X-s.o)/s.h
        todo = np.arange(len(X))
        for k in range(s.K+1):
            I = np.clip(np.floor(Y[todo]*2**k).astype(int), 0, (s.n << k)-1)
            key = I[:, 0]*NMAX*64+I[:, 1]; u, inv = np.unique(key, return_inverse=True)
            r = np.array([s.id.get((k, int(z//(NMAX*64)), int(z % (NMAX*64))), -1) for z in u])[inv]
            out[todo] = r; todo = todo[r < 0]
            if not len(todo): break
        return out

def q2(t):
    """1-D functions and slopes on 0..1"""
    return (np.stack([(1-t)*(1-2*t), 4*t*(1-t), t*(2*t-1)], 1), np.stack([4*t-3, 4-8*t, 4*t-1], 1))

def boxes(tree, bodies, old=(), other=None, cs=.5, cap=60):
    """integration boxes: leaves halved until no larger than the distance to a wall plus a part of its own size"""
    al = list(bodies)+list(old); B = np.column_stack([tree.B, np.arange(len(tree.B))]); done = []
    for it in range(40):
        ce = B[:, :2]+B[:, 2:3]/2; s = B[:, 2]; need = np.zeros(len(B), bool)
        for b in al:
            if isinstance(b, Disc): d = np.maximum(np.abs(b.dist(ce))-.71*s, 0); need |= s > d+cs*b.t*(1+1e-9)
        if other is not None:
            a = other.find(ce); need |= other.H[a] < s*.99
        done.append(B[~need]); B = B[need]
        if not len(B): break
        h = B[:, 2]/2; B = np.concatenate([np.column_stack([B[:, 0]+i*h, B[:, 1]+j*h, h, B[:, 3]]) for i in (0, 1) for j in (0, 1)])
    B = np.concatenate(done); B = B[np.argsort(B[:, 3], kind='stable')]
    ce = B[:, :2]+B[:, 2:3]/2; best = np.full(len(B), np.inf); sw = np.zeros(len(B), int)
    for b in al:
        d = np.abs(b.dist(ce))
        if isinstance(b, Disc): D = ce-b.c
        else:
            # normal of the nearest long side
            i = int(np.argmax(b.L)); D = np.repeat(b.N[i][None], len(ce), 0)
        t = np.abs(D[:, 0]) > np.abs(D[:, 1]); u = d < best; sw[u] = t[u]; best[u] = d[u]
    return B, sw

_z = np.zeros((0, 5)); _y = np.zeros((0, 9))
def points(tree, bodies, old=(), other=None, ng=6, cs=.5):
    g, w = np.polynomial.legendre.leggauss(ng); B, sw = boxes(tree, bodies, old, other, cs)
    C, E = pack(bodies); C2, E2 = pack(old)
    Q = quad(B, sw, C, E, C2, E2, (g+1)/2, w/2)
    return Q[:, :2].copy(), Q[:, 2].copy(), Q[:, 3].astype(int)

def pieces(tree, bodies, X, a, split=True):
    """piece number of each point; copies of node functions, one for each connected part of its support (convex bodies, one a leaf)"""
    n = len(tree.L); arcs = {}; bod = {}
    solids = [b for b in bodies if not b.outer]
    def out_int(P, d, s, b):
        """parameter interval of a side inside body b, or None"""
        if isinstance(b, Disc):
            D = P-b.c; B = D@d; q = B*B-(D@D-b.a**2)
            if q <= 0: return None
            lo, hi = -B-np.sqrt(q), -B+np.sqrt(q)
        else:
            lo, hi = -np.inf, np.inf
            for V, N in zip(b.V, b.N):
                h = (V-P)@N; c = d@N
                if abs(c) < 1e-15:
                    if h < 0: return None
                elif c > 0: hi = min(hi, h/c)
                else: lo = max(lo, h/c)
        lo, hi = max(lo, 0), min(hi, s)
        return (lo, hi) if hi > lo else None
    pid = {}; pts = {}
    pc = np.full(len(X), 0); cnt = np.ones(n, int)
    ce = tree.X+tree.H[:, None]/2
    near = [np.where(np.abs(b.dist(ce)) < tree.H*.8+(b.t if isinstance(b, Poly) else 0))[0] if isinstance(b, Disc) else
            np.where((b.dist(ce) < tree.H*.8))[0] for b in solids]
    hit = {}
    for ib, I in enumerate(near):
        for i in I: hit.setdefault(i, []).append(ib)
    order = np.argsort(a, kind='stable'); lo = np.searchsorted(a[order], np.arange(n+1))
    wet = {}
    for i, bs in hit.items():
        x0 = tree.X[i]; s = tree.H[i]; per = []
        for ib in bs:
            iv = []
            for e, (p, d) in enumerate((((0, 0), (1, 0)), ((s, 0), (0, 1)), ((s, s), (-1, 0)), ((0, s), (0, -1)))):
                r = out_int(x0+np.array(p), np.array(d, float), s, solids[ib])
                if r: iv.append((e*s+r[0], e*s+r[1]))
            if iv: per.append((ib, iv))
        if len(per) != 1: continue                       # no body, or several in one leaf: kept as one piece
        ib, iv = per[0]; iv.sort(); m = [list(iv[0])]
        for q in iv[1:]:
            if q[0] <= m[-1][1]+1e-13*s: m[-1][1] = max(m[-1][1], q[1])
            else: m.append(list(q))
        if len(m) > 1 and m[0][0] <= 1e-13*s and m[-1][1] >= 4*s*(1-1e-14): m[0][0] = m[-1][0]-4*s; m.pop()
        w = [(m[k][1], m[k+1][0] if k+1 < len(m) else m[0][0]+4*s) for k in range(len(m))]
        w = [q for q in w if q[1]-q[0] > 1e-13*s]
        wet[i] = w
        if len(w) > 1 and split:
            cnt[i] = len(w); idx = order[lo[i]:lo[i+1]]
            # centre: a point of the body inside the leaf
            b = solids[ib]; mids = np.array([np.mean([edgept(x0, s, q[0] % (4*s)), edgept(x0, s, q[1] % (4*s))], 0) for q in m]).mean(0)
            D = X[idx]-mids
            tx = np.where(D[:, 0] > 0, (x0[0]+s-mids[0])/np.where(D[:, 0] > 0, D[:, 0], 1), np.where(D[:, 0] < 0, (x0[0]-mids[0])/np.where(D[:, 0] < 0, D[:, 0], 1), np.inf))
            ty = np.where(D[:, 1] > 0, (x0[1]+s-mids[1])/np.where(D[:, 1] > 0, D[:, 1], 1), np.where(D[:, 1] < 0, (x0[1]-mids[1])/np.where(D[:, 1] < 0, D[:, 1], 1), np.inf))
            t = np.minimum(tx, ty); Pp = mids+t[:, None]*D-x0
            ed = np.where(ty < tx, np.where(D[:, 1] > 0, 2*s+(s-Pp[:, 0]), Pp[:, 0]), np.where(D[:, 0] > 0, s+Pp[:, 1], 3*s+(s-Pp[:, 1])))
            for k, q in enumerate(w):
                z = (ed-q[0]) % (4*s); pc[idx[z <= q[1]-q[0]]] = k
    off = np.concatenate([[0], np.cumsum(cnt)]); return pc+off[a], off, wet

def edgept(x0, s, t):
    e = min(int(t//s), 3); r = t-e*s
    return x0+np.array([(r, 0), (s, r), (s-r, s), (0, s-r)][e])

def build_dofs(tree, off, has, wet):
    """unknown numbers: for every piece the 9 local functions as combinations of unknowns"""
    n = len(tree.L); npc = off[-1]; nn = len(tree.nid)
    supp = [[] for _ in range(nn)]; comb = []
    for i in range(n):
        r = []
        for q in range(9):
            p = tree.ln[i, q]; z = tree.hang.get(p, [(p, 1.)]); r.append(z)
            for m, _ in z: supp[m].append(i)
        comb.append(r)
    multi = np.diff(off) > 1; I = []; J = []; V = []; nd = 0; own = {}
    def arcs(i):
        s = tree.H[i]
        if i not in wet: return [(0, 0., 4*s)] if has[off[i]] else []
        w = wet[i]
        return [(k if multi[i] else 0, q[0], q[1]) for k, q in enumerate(w)]
    def link(i, j):
        """pairs of pieces of two leaves that share wet side"""
        out = set(); hi, hj = tree.H[i], tree.H[j]; ai, aj = tree.X[i], tree.X[j]
        # segments on world lines
        def segs(i):
            s = tree.H[i]; x = tree.X[i]; r = []
            for k, a, b in arcs(i):
                for e in range(8):
                    lo, hi = max(a, e*s), min(b, (e+1)*s)
                    if hi-lo <= 1e-13*s: continue
                    p, q = lo-e*s, hi-e*s; f = e % 4
                    if f == 0: r.append((k, 0, x[1], x[0]+p, x[0]+q))
                    if f == 1: r.append((k, 1, x[0]+s, x[1]+p, x[1]+q))
                    if f == 2: r.append((k, 0, x[1]+s, x[0]+s-q, x[0]+s-p))
                    if f == 3: r.append((k, 1, x[0], x[1]+s-q, x[1]+s-p))
            return r
        tol = 1e-9*min(hi, hj)
        for k, f, c, a, b in segs(i):
            for k2, f2, c2, a2, b2 in segs(j):
                if f == f2 and abs(c-c2) < tol and min(b, b2)-max(a, a2) > 1e-13*min(hi, hj): out.add((off[i]+k, off[j]+k2))
        return out
    cache = {}
    for m in range(nn):
        S = sorted(set(supp[m]))
        if not S: continue
        pcs = [p for i in S for p in range(off[i], off[i+1]) if has[p]]
        if not pcs: continue
        if any(multi[i] for i in S):
            par = {p: p for p in pcs}
            def root(p):
                while par[p] != p: p = par[p]
                return p
            for u in range(len(S)):
                for v in range(u):
                    k = (S[u], S[v])
                    if k not in cache: cache[k] = link(*k)
                    for p, q in cache[k]:
                        if p in par and q in par: par[root(p)] = root(q)
            num = {}
            for p in pcs:
                r = root(p)
                if r not in num: num[r] = nd; nd += 1
                own[(m, p)] = num[r]
        else:
            for p in pcs: own[(m, p)] = nd
            nd += 1
    for i in range(n):
        for p in range(off[i], off[i+1]):
            if not has[p]: continue
            for q in range(9):
                for m, c in comb[i][q]: I.append(9*p+q); J.append(own[(m, p)]); V.append(c)
    return sp.csr_matrix((V, (I, J)), (9*npc, nd))

@nb.njit(cache=True)
def whichsolid(X, C, E):
    o = np.empty(len(X), np.int64)
    for i in range(len(X)): o[i] = solid(X[i, 0], X[i, 1], C, E, 0)
    return o

def nest(bodies, rho=1.6, beta=1., size=None):
    """split a cell larger than the body's size / rho and than beta times its distance"""
    def want(X, H):
        r = np.zeros(len(X), bool)
        for b, z in zip(bodies, size):
            if z is None: continue
            c = X+H[:, None]/2
            d = np.maximum(b.dist(c)-.71*H, 0) if not isinstance(b, Poly) else np.maximum(b.dist(c)-.71*H, 0)
            if isinstance(b, Poly):
                ins = np.all([(c-V)@N < 0 for V, N in zip(b.V, b.N)], 0); d = np.where(ins, 0, d)
            else: d = np.where(b.dist(c) < 0, 0, d)
            r |= H > np.maximum(z/rho, beta*d)*(1+1e-12)
        return r
    return want
