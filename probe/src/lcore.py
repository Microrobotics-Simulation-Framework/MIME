"""Plane slow flow on a graded square lattice: weighted 9-node functions, 1 x y rows a cell piece, rigid (or other) motions lifted.
u = w v + sum_b  lift_b U_b,  w = 1/(1 + l Phi).  l: 'W' the outer cell, 'N' the cells' own size, 'S' a size function of the pose alone."""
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

def modes(body, kinds):
    """velocity fields of a body about its centre"""
    c = body.c; out = []
    for k in kinds:
        def f(X, k=k):
            x, y = (X-c).T; o = np.zeros_like(x); e = o+1
            if k == 'x': U = (e, o); G = (o, o, o, o)
            elif k == 'y': U = (o, e); G = (o, o, o, o)
            elif k == 'r': U = (-y, x); G = (o, -e, e, o)              # dUx/dx, dUx/dy, dUy/dx, dUy/dy
            elif k == 's': U = (x, -y); G = (e, o, o, -e)
            elif k == 'g': U = (x, y); G = (e, o, o, e)
            elif k == 'b': U = (-x*y, x*x/2); G = (-y, -x, x, o)       # bending of a rod along x (thin: divergence -y)
            elif k == 'B': U = (-x*y, (x*x+y*y)/2); G = (-y, -x, x, y)  # the same, volume kept
            elif k == 'c': U = (-1.5*x*x*y, x**3/2); G = (-3*x*y, -1.5*x*x, 1.5*x*x, o)
            return np.stack(U, 1), np.stack(G, 1)
        out.append(f)
    return out

class Fun:
    """weight, lifts and l at points, for a tree, its corner values lc (n,4) or a size function S, and bodies"""
    def __init__(s, tree, bodies, mod, lc=None, S=None, wl=None):
        s.tree, s.bodies, s.mod, s.lc, s.S = tree, bodies, mod, lc, S
    def ell(s, X, a):
        if s.S is not None: return s.S(X)
        H = s.tree.H[a]; t = (X-s.tree.X[a])/H[:, None]; x, y = t.T; c = s.lc[a]
        l = c[:, 0]*(1-x)*(1-y)+c[:, 1]*x*(1-y)+c[:, 2]*(1-x)*y+c[:, 3]*x*y
        return l, np.stack([(c[:, 1]-c[:, 0])*(1-y)+(c[:, 3]-c[:, 2])*y, (c[:, 2]-c[:, 0])*(1-x)+(c[:, 3]-c[:, 1])*x], 1)/H[:, None]
    def __call__(s, X, a):
        l, gl = s.ell(X, a); ph = [b.phi(X) for b in s.bodies]
        P = sum(p for p, _ in ph); G = sum(g for _, g in ph)
        w = 1/(1+l*P); gw = -(w*w)[:, None]*(P[:, None]*gl+l[:, None]*G)
        L = []; dL = []
        for (p, g), M in zip(ph, s.mod):
            if not M: continue
            sh = l*p*w; gs = (p*w)[:, None]*gl+(l*w)[:, None]*g+(l*p)[:, None]*gw
            for f in M:
                U, D = f(X); L.append(sh[:, None]*U)
                dL.append(np.stack([sh*D[:, 0]+gs[:, 0]*U[:, 0], sh*D[:, 1]+gs[:, 1]*U[:, 0], sh*D[:, 2]+gs[:, 0]*U[:, 1], sh*D[:, 3]+gs[:, 1]*U[:, 1]], 1))
        n = len(X)
        return w, gw, (np.stack(L, 2) if L else np.zeros((n, 2, 0))), (np.stack(dL, 2) if dL else np.zeros((n, 4, 0)))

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
def points(tree, bodies, old=(), other=None, ng=6, cs=.5, cut=()):
    g, w = np.polynomial.legendre.leggauss(ng); B, sw = boxes(tree, bodies, old, other, cs)
    C, E = pack(bodies); C2, E2 = pack(list(old)+list(cut))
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
def element(N, D, Wt, pc, npc, L, dL, Q, mass, LO, UO):
    """piece matrices of the 18 local functions and the lifts: strain work, rows, mass, and mass against old fields UO"""
    nm = L.shape[2]; m = 18+nm; no = UO.shape[2]
    A = np.zeros((npc, m, m)); B = np.zeros((npc, 3, m)); M = np.zeros((npc, m, m)) if mass else np.zeros((1, m, m)); R = np.zeros((npc, m, no))
    e = np.empty((4, m)); v = np.empty((2, m))
    for k in range(len(Wt)):
        p = pc[k]; w = Wt[k]
        for i in range(9):
            e[0, i] = D[k, i, 0]; e[1, i] = 0; e[2, i] = D[k, i, 1]; e[3, i] = 0
            e[0, 9+i] = 0; e[1, 9+i] = D[k, i, 1]; e[2, 9+i] = D[k, i, 0]; e[3, 9+i] = 0
            v[0, i] = N[k, i]; v[1, i] = 0; v[0, 9+i] = 0; v[1, 9+i] = N[k, i]
        for i in range(nm):
            e[0, 18+i] = dL[k, 0, i]; e[1, 18+i] = dL[k, 3, i]; e[2, 18+i] = dL[k, 1, i]+dL[k, 2, i]
            v[0, 18+i] = L[k, 0, i]; v[1, 18+i] = L[k, 1, i]
        for i in range(m):
            a, b, c = 2*w*e[0, i], 2*w*e[1, i], w*e[2, i]
            for j in range(i+1): A[p, i, j] += a*e[0, j]+b*e[1, j]+c*e[2, j]
            d = w*(e[0, i]+e[1, i])
            B[p, 0, i] += d*Q[k, 0]; B[p, 1, i] += d*Q[k, 1]; B[p, 2, i] += d*Q[k, 2]
            if mass:
                a, b = w*v[0, i], w*v[1, i]
                for j in range(i+1): M[p, i, j] += a*v[0, j]+b*v[1, j]
                for j in range(no): R[p, i, j] += a*UO[k, 0, j]+b*UO[k, 1, j]
    for p in range(npc):
        for i in range(m):
            for j in range(i):
                A[p, j, i] = A[p, i, j]
                if mass: M[p, j, i] = M[p, i, j]
    return A, B, M, R

class Sys:
    """all matrices of one scene; U = P x + lifts q"""
    def __init__(s, tree, bodies, mod, kind='N', S=None, lc=None, fac=1., split=True, mass=False, old=None, oldb=(), ng=6, cs=.5, pts=None):
        s.tree, s.bodies = tree, bodies
        if lc is None: lc = np.full((len(tree.L), 4), tree.h) if kind == 'W' else tree.lcorner()
        s.fun = Fun(tree, bodies, mod, lc*fac, S if kind == 'S' else None)
        X, W, a = pts if pts is not None else points(tree, bodies, oldb, old.tree if old is not None and old.tree is not tree else None, ng, cs)
        s.X, s.W, s.a = X, W, a
        s.pc, s.off, s.wet = pieces(tree, bodies, X, a, split); npc = s.off[-1]
        s.area = np.bincount(s.pc, W, npc); has = s.area > 0; s.has = has
        w, gw, L, dL = s.fun(X, a); s.w = w
        N, D = s.basis(X, a, w, gw)
        H = tree.H[a]; cx = np.stack([np.bincount(s.pc, W*X[:, i], npc)/np.where(has, s.area, 1) for i in (0, 1)], 1)
        Q = np.column_stack([np.ones(len(X)), (X-cx[s.pc])/H[:, None]])
        s.qn = np.stack([np.bincount(s.pc, W*Q[:, i]**2, npc) for i in range(3)], 1)
        UO = old(X)[:, :, None] if old is not None else np.zeros((len(X), 2, 0))
        A, B, M, R = element(N, D, W, s.pc, npc, L, dL, Q, mass, L, UO)
        s.P1 = build_dofs(tree, s.off, has, s.wet); s.nd = s.P1.shape[1]; s.nm = L.shape[2]
        # full layout: local (piece, 18+nm) from (x unknowns, y unknowns, lifts)
        m = 18+s.nm; C = s.P1.tocoo(); p, q = C.row//9, C.row % 9
        I = np.concatenate([p*m+q, p*m+9+q]+[np.arange(npc)*m+18+k for k in range(s.nm)])
        J = np.concatenate([C.col, C.col+s.nd]+[np.full(npc, 2*s.nd+k) for k in range(s.nm)])
        V = np.concatenate([C.data, C.data, np.ones(npc*s.nm)])
        T = sp.csr_matrix((V, (I, J)), (npc*m, 2*s.nd+s.nm)); s.T = T
        blk = lambda Z: sp.bsr_matrix((Z, np.arange(npc), np.arange(npc+1)), (npc*Z.shape[1], npc*Z.shape[2]))
        s.A = (T.T@blk(A)@T).tocsr()
        k = np.repeat(has, 3) & (s.qn.ravel() > 0); sc = 1/np.sqrt(np.where(s.qn > 0, s.qn, 1)).ravel()[k]
        s.B = (sp.diags(sc)@(blk(B)@T).tocsr()[k]).tocsr(); s.rowleaf = np.repeat(np.repeat(np.arange(len(tree.L)), np.diff(s.off)), 3)[k]
        if mass: s.M = (T.T@blk(M)@T).tocsr(); s.R = T.T@R.reshape(npc*m, -1)
        s.unk = 2*s.nd
    def basis(s, X, a, w, gw):
        H = s.tree.H[a]; t = (X-s.tree.X[a])/H[:, None]
        (fx, dx), (fy, dy) = q2(t[:, 0]), q2(t[:, 1])
        n = (fy[:, :, None]*fx[:, None, :]).reshape(-1, 9)
        gx = (fy[:, :, None]*dx[:, None, :]).reshape(-1, 9)/H[:, None]; gy = (dy[:, :, None]*fx[:, None, :]).reshape(-1, 9)/H[:, None]
        return n*w[:, None], np.stack([gx*w[:, None]+n*gw[:, :1], gy*w[:, None]+n*gw[:, 1:]], 2)
    def kkt(s, K, eps=1e-12):
        n = s.unk; A = K[:n, :n]; B = s.B[:, :n]; d = 1/np.sqrt(A.diagonal()); Dg = sp.diags(d)
        m = B.shape[0]; Z = sp.bmat([[Dg@A@Dg, Dg@B.T], [B@Dg, -eps*sp.eye(m)]], format='csc')
        return d, sl.splu(Z, permc_spec='COLAMD')
    def resist(s):
        """matrix of the forces for unit motions, and the unknowns"""
        n = s.unk; d, lu = s.kkt(s.A); K = s.A.tocsc(); G = K[:n, n:].toarray(); g = s.B.tocsc()[:, n:].toarray()
        r = np.vstack([-d[:, None]*G, -g]); z = lu.solve(r)
        z += lu.solve(r-s.mul(d, z)); x = d[:, None]*z[:n]; s.res = np.abs(r-s.mul(d, z)).max()
        F = np.vstack([x, np.eye(s.nm)]); return F.T@(K@F), F
    def mul(s, d, z):
        n = s.unk; x = d[:, None]*z[:n]
        return np.vstack([d[:, None]*(s.A[:n, :n]@x+s.B[:, :n].T@z[n:]), s.B[:, :n]@x])

class Old:
    """a stored field, read as a function anywhere: its own value in its fluid, the body's motion where a body was"""
    def __init__(s, S, full, bodyvel):
        s.tree = S.tree; s.S = S; s.full = full; s.bodyvel = bodyvel; s.C, s.E = pack(S.bodies)
        s.loc = np.asarray((S.T@full)).reshape(S.off[-1], 18+S.nm)
    def __call__(s, X):
        S = s.S; a = S.tree.find(X); sol = whichsolid(X, s.C, s.E); U = np.zeros((len(X), 2)); f = sol < 0
        w, gw, L, dL = S.fun(X[f], a[f]); N, _ = S.basis(X[f], a[f], w, gw); c = s.loc[pieces(S.tree, S.bodies, X[f], a[f])[0]]
        q = c[:, 18:]
        U[f, 0] = (N*c[:, :9]).sum(1)+(L[:, 0]*q).sum(1); U[f, 1] = (N*c[:, 9:18]).sum(1)+(L[:, 1]*q).sum(1)
        for b in range(len(S.bodies)):
            k = sol == b
            if k.any(): U[k] = s.bodyvel[b](X[k])
        return U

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
def sizefun(bodies, h, rho=1.6, beta=1., size=None):
    """the placement rule's own size, before it is rounded to halvings: a continuous function of the pose"""
    def S(X):
        l = np.full(len(X), float(h)); g = np.zeros((len(X), 2))
        for b, z in zip(bodies, size):
            if z is None: continue
            D = X-b.c; R = np.hypot(*D.T); v = z/rho+beta*(R-b.a); u = v < l; l[u] = v[u]; g[u] = beta*(D/R[:, None])[u]
        return l, g
    return S
