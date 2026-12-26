"""small 3-D solver model. python s3d.py CELLS OFFSET PLATEGAP(0 = none) W(patch width) KIND(matched|equal)"""
import sys, time, numpy as np, scipy.sparse as sp, scipy.linalg as sl
nc, o, gap, wd, kind = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), sys.argv[5]; T0 = time.time()
side = 8.; h = side/nc; x0 = -o*h; lev = 1
while nc % 2**lev == 0 and nc//2**lev >= 3: lev += 1
mlt = 2**(lev-1); C = int(np.ceil((nc+o)/mlt-1e-12)*mlt); gx, gw = np.polynomial.legendre.leggauss(6)
def bsp(p, t):
    if p == 1: return np.stack([1-t, t], -1)
    if p == 2: return np.stack([(1-t)**2/2, (-2*t*t+2*t+1)/2, t*t/2], -1)
    return np.stack([(1-t)**3/6, (3*t**3-6*t**2+4)/6, (-3*t**3+3*t**2+3*t+1)/6, t**3/6], -1)
def ev(p, X):  # values of the degree p family (C + p functions) at X; index i: cells i-p .. i
    u = (np.atleast_1d(X)-x0)/h; c = np.clip(np.floor(u).astype(int), 0, C-1); v = bsp(p, u-c); M = np.zeros((len(u), C+p))
    for k in range(p+1): M[np.arange(len(u)), c+k] = v[:, k]
    return M
def der(p):  # degree p coefficients -> degree p-1 coefficients of the derivative
    D = np.zeros((C+p-1, C+p))
    for i in range(C+p):
        if i-1 >= 0: D[i-1, i] = 1/h
        if i < C+p-1: D[i, i] = -1/h
    return D
def qd(lo, hi, br=()):
    b = np.unique(np.concatenate([[lo, hi], [q for q in x0+h*np.arange(C+1) if lo < q < hi], [q for q in br if lo < q < hi]])); return (b[:-1, None]+np.diff(b)[:, None]*(gx+1)/2).ravel(), (np.diff(b)[:, None]*gw/2).ravel()
kr = lambda a, b, c: sp.kron(sp.kron(sp.csr_matrix(a), sp.csr_matrix(b), 'csr'), sp.csr_matrix(c), 'csr')
deg = lambda i, k: (2 if i == k else 3) if kind == 'matched' else 3          # potential component i, direction k
# derivative tables: function values and derivatives of the potential, in 1-D
def Kreg(lo, hi):
    """int D(v):D(v), v = curl A, over a box: through 1-D tables of A's factors"""
    tab = []
    for k in range(3):
        X, w = qd(lo[k], hi[k]); t = {}
        for p in (2, 3):
            f = [ev(p, X)]; f.append(ev(p-1, X)@der(p)); f.append(((ev(p-2, X) if p-2 > 0 else (lambda c: np.eye(C)[c])(np.clip(np.floor((X-x0)/h).astype(int), 0, C-1)))@der(p-1)@der(p))); t[p] = f
        tab.append((w, t))
    mem = {}
    def m1(k, p, a, q, b):
        if (k, p, a, q, b) not in mem: w, t = tab[k]; m = (t[p][a]*w[:, None]).T@t[q][b]; mem[k, p, a, q, b] = np.where(abs(m) > 1e-300, m, 0)
        return mem[k, p, a, q, b]
    # v_i = d_j A_k - d_k A_j ; dv[i][m] = list of (sign, component, derivative orders)
    e = lambda *d: tuple(d.count(q) for q in range(3)); v = [[(1, (i+2) % 3, ((i+1) % 3,)), (-1, (i+1) % 3, ((i+2) % 3,))] for i in range(3)]
    dv = lambda i, m: [(s, c, e(*d, m)) for s, c, d in v[i]]; terms = [(1., dv(i, i)) for i in range(3)]+[(.5, dv(i, j)+dv(j, i)) for i in range(3) for j in range(i+1, 3)]
    K = [[None]*3 for _ in range(3)]
    for wt, L in terms:
        for s, c, d in L:
            for s2, c2, d2 in L:
                if c2 < c: continue
                q = wt*s*s2*kr(*[m1(k, deg(c, k), d[k], deg(c2, k), d2[k]) for k in range(3)]); K[c][c2] = q if K[c][c2] is None else K[c][c2]+q
    for a in range(3):
        for b in range(a): K[a][b] = K[b][a].T
    return sp.bmat(K, 'csr')
def rowsbox(lo, hi, d):
    out = []; e = lambda k, j: 1 if k == j else 0
    def hats(k, a, b):
        m = max(1, int(round((b-a)/d))); dd = (b-a)/m; X, w = qd(a, b, a+dd*np.arange(1, m)); H = np.maximum(1-abs((X-a)/dd-np.arange(m+1)[:, None]), 0)*w; return X, H
    for n in range(3):
        for s in (lo[n], hi[n]):
            f = [None]*3
            for k in range(3):
                if k == n: f[k] = {(p, a): (ev(p-a, s)@der(p) if a else ev(p, s)) for p in (2, 3) for a in (0, 1)}
                else: X, H = hats(k, lo[k], hi[k]); f[k] = {(p, a): H@(ev(p-a, X)@der(p) if a else ev(p, X)) for p in (2, 3) for a in (0, 1)}
            for i in range(3):
                r = [None]*3
                for sg, c, d_ in ((1, (i+2) % 3, (i+1) % 3), (-1, (i+1) % 3, (i+2) % 3)): r[c] = sg*kr(*[f[k][deg(c, k), e(k, d_)] for k in range(3)])
                r[i] = sp.csr_matrix((next(q for q in r if q is not None).shape[0], int(np.prod([C+deg(i, k) for k in range(3)])))); out.append(sp.hstack(r, 'csr'))
    return sp.vstack(out, 'csr')
A0 = Kreg((0,)*3, (side,)*3); Bl = [rowsbox((0,)*3, (side,)*3, 2*h)]
if gap: lo, hi = (3., 3., gap), (5., 5., gap+.5); A0 = A0-Kreg(lo, hi); Bl.append(rowsbox(lo, hi, 2*h))
B = sp.vstack(Bl, 'csr'); dk = A0.diagonal(); on = np.flatnonzero(dk > 1e-22*dk.max()); K = A0[on][:, on]; B = B[:, on]; q = 1/np.sqrt(dk[on]); Q = sp.diags(q); K = (Q@K@Q).tocsr(); B = (B@Q).tocsr(); W = 1/np.maximum(np.asarray(B.multiply(B).sum(1)).ravel(), 1e-300); K = .5*(K+K.T)
A = (K+B.T@sp.diags(W)@B).tocsr(); N, m = len(on), B.shape[0]
def pro(p, c):  # coarse (c cells) to fine (2c)
    mk = (.25, .75, .75, .25) if p == 2 else (.125, .5, .75, .5, .125); P = np.zeros((2*c+p, c+p))
    for j in range(c+p):
        for k, v in enumerate(mk):
            i = 2*j-p+k
            if 0 <= i < 2*c+p: P[i, j] = v
    return P
P = (sp.diags(1/q)@sp.identity(A0.shape[0], format='csr')[on]).tocsr(); c = C; LV = []
for l in range(lev):
    Al = (P.T@(A@P)).tocsr(); dg = Al.diagonal(); act = np.flatnonzero(dg > 1e-20*dg.max()) if l else np.flatnonzero(dg > 0); s = np.zeros_like(dg); s[act] = 1/np.sqrt(dg[act]); Ps = (P@sp.diags(s)).tocsc(); Al = (sp.diags(s)@Al@sp.diags(s)).tocsr(); isa = dg*s*s > .5
    if l == lev-1 : pat = [act]
    else:
        n = [[c+deg(i, k) for k in range(3)] for i in range(3)]; of = np.cumsum([0]+[int(np.prod(z)) for z in n]); pat = []
        for a in np.ndindex(c+2, c+2, c+2):
            p = []
            for i in range(3):
                g = [np.arange(max(a[k]-(3-deg(i, k))*0, 0), min(a[k]+wd, n[i][k])) for k in range(3)]; p.append(of[i]+(g[0][:, None, None]*n[i][1]*n[i][2]+g[1][None, :, None]*n[i][2]+g[2][None, None, :]).ravel())
            p = np.concatenate(p); p = p[isa[p]]
            if len(p): pat.append(p)
    inv = []
    for p in pat:
        u, z = np.linalg.eigh(Al[p][:, p].toarray()); g = u > 1e-10*u[-1]; inv.append((p, z[:, g]/np.sqrt(u[g])))
    LV.append((Ps, inv))
    if l < lev-1:
        P = P@sp.block_diag([kr(*[pro(deg(i, k), c//2) for k in range(3)]) for i in range(3)], 'csr'); c //= 2
def Mp(r):
    y = 0*r
    for Ps, inv in LV:
        t = Ps.T@r; z = np.zeros_like(t)
        for p, F in inv: z[p] += F@(F.T@t[p])
        y += Ps@z
    return y
# exact answer and exact force block: dense pseudo-inverse through a small shift along the near kernel
Ad = A.toarray(); u, Zv = sl.eigh(Ad, overwrite_a=True) if N < 14000 else (None, None); ker = None
if u is not None: g = u > 1e-11*u[-1]; ker = int((~g).sum()); Zv = Zv[:, g]/np.sqrt(u[g]); sol = lambda r: Zv@(Zv.T@r)
SB = sp.diags(np.sqrt(W))@B; Y = Zv.T@SB.T.toarray(); Sc = Y.T@Y; us, zs = np.linalg.eigh(Sc); gs = us > 1e-9; Si = (zs[:, gs]/us[gs])@zs[:, gs].T
Ks = lambda z: np.concatenate([A@z[:N]+B.T@z[N:], B@z[:N]])
def minres(b, xs, prec):
    e0 = np.sqrt(xs@(A@xs)); z = 0*b; y = prec(b); b1 = np.sqrt(b@y); r1 = r2 = b.copy(); be, dbar, eps, phi, cs, sn, oldb = b1, 0., 0., b1, -1., 0., 0.; w1 = w2 = 0*b
    for it in range(1, 800):
        v = y/be; y = Ks(v)
        if it > 1: y = y-(be/oldb)*r1
        al = v@y; y = y-(al/be)*r2; r1, r2 = r2, y; y = prec(r2); oldb = be; be = np.sqrt(max(r2@y, 1e-300)); oe = eps; de = cs*dbar+sn*al; gb = sn*dbar-cs*al; eps = sn*be; dbar = -cs*be; g = max(np.hypot(gb, be), 1e-300); cs, sn = gb/g, be/g; t = cs*phi; phi = sn*phi
        w0, w1 = w1, w2; w2 = (v-oe*w0-de*w1)/g; z = z+t*w2; e = z[:N]-xs
        if np.sqrt(max(e@(A@e), 0)) < 1e-8*e0: return it
    return 800
rng = np.random.default_rng(1); r1, r2_ = [], []
for k in range(3):  # smooth loads on the VELOCITY: f.v with f a few cosines, through the room minus the plate
    b = 0.
    for _ in range(4):
        i = rng.integers(3); md = rng.integers(0, 3, 3); amp = rng.normal(); 
        def ld(lo_, hi_):
            f = []
            for kk in range(3):
                X, w_ = qd(lo_[kk], hi_[kk]); wv = w_*np.cos(np.pi*md[kk]*X/side+.4*(kk+1)); f.append({(p, a): wv@(ev(p-a, X)@der(p) if a else ev(p, X)) for p in (2, 3) for a in (0, 1)})
            r = [np.zeros(int(np.prod([C+deg(j, kk) for kk in range(3)]))) for j in range(3)]
            for sg, c_, d_ in ((1, (i+2) % 3, (i+1) % 3), (-1, (i+1) % 3, (i+2) % 3)): r[c_] = sg*np.einsum('i,j,k->ijk', *[f[kk][deg(c_, kk), 1 if kk == d_ else 0] for kk in range(3)]).ravel()
            return np.concatenate(r)
        b = b+amp*(ld((0,)*3, (side,)*3)-(ld(lo, hi) if gap else 0))
    b = np.concatenate([b[on]*q, np.zeros(m)]); x = sol(b[:N]); lam = Si@(SB@x); x = x-sol(SB.T@lam)
    sq = np.sqrt(W); r1.append(minres(b, x, lambda r: np.concatenate([Mp(r[:N]), W*r[N:]]))); r2_.append(minres(b, x, lambda r: np.concatenate([Mp(r[:N]), sq*(Si@(sq*r[N:]))])))
print(kind, 'cells', nc, 'offset', o, 'plate gap', gap, 'patch', wd, 'levels', lev, 'unknowns', N, 'exact kernel', ker, 'rows', m, 'rows lost', int((~gs).sum()), 'force block least %.1e' % us[gs][0], 'steps: diagonal', max(r1), '| forces whole', max(r2_), '| %.0fs' % (time.time()-T0), flush=True)
