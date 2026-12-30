"""cnt.py: counts of a form, from its own matrix. python cnt.py FORM TEST POINT cell=1 places=5 [fault=dup] -> out/cnt.jsonl
FORM: C B STR JOI FADE ADD GAP. For each place: unknowns, matrix entries, calculation points, functions alive at a point, condition number and steps of conjugate gradient to 1e-8 with a diagonal (d), a block a spline place (p), a block a body (b)."""
import sys, os, json, math, time, resource, numpy as np, scipy.sparse as sp, scipy.linalg as la, scipy.sparse.linalg as sla
H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, H)
import scene9
def cg(A, B, P, tol=1e-8, most=20000):
    """each load for itself; -> steps for each, steps until the work is right to 1e-3, work, true residual, the same to 1e-5"""
    o = []
    for b in B.T:
        z = 0*b; r = b.copy(); y = P(r); p = y; m = m0 = r@y; k = 0; W = [0.]
        while m > tol*tol*m0 and k < most: q = A@p; a = m/(p@q); z = z+a*p; r = r-a*q; y = P(r); n = r@y; p = y+n/m*p; m = n; k += 1; W.append(z@b)
        W = np.array(W); w = W[-1]; t = np.linalg.norm(b-A@z)/np.linalg.norm(b); o.append((k, int(np.argmax(abs(W/w-1) < 1e-3)), w, t, int(np.argmax(abs(W/w-1) < 1e-5))))
    return o
def blocks(A, g):                                  # g: number of the block of each unknown; solver of the block diagonal
    A = A.tocsr(); u, k = np.unique(g, return_inverse=True); order = np.argsort(k, kind='stable'); s = np.r_[0, np.cumsum(np.bincount(k))]; n = np.diff(s); one = order[s[:-1][n == 1]]; d = A.diagonal(); big = [order[s[i]:s[i+1]] for i in np.flatnonzero(n > 1)]; F = []; bad = 0
    for q in big:
        M = A[q][:, q].toarray(); e = 0.
        while True:
            try: F.append((q, la.cho_factor(M+e*np.eye(len(q)), lower=True))); break
            except la.LinAlgError: e = max(1e-15, 10*e); bad += 1
    def P(r):
        y = np.zeros_like(r); y[one] = r[one]/d[one]
        for q, L in F: y[q] = la.cho_solve(L, r[q], check_finite=False)
        return y
    return P, bad, int(n.max())
def ends(A):
    n = A.shape[0]
    if n <= 6000: e = la.eigvalsh(A.toarray(), check_finite=False); return e[0], e[-1]
    hi = sla.eigsh(A, 1, which='LA', return_eigenvectors=False, tol=1e-3)[0]
    try: return sla.eigsh(A.tocsc(), 1, sigma=0, return_eigenvectors=False, tol=1e-3)[0], hi
    except Exception: return float('nan'), hi
def wet(S, n=4000):
    x = np.random.default_rng(1).uniform(0, 1, (n, 2))*S.room; b = S.bodies[0]; r = np.random.default_rng(2); P = b.outline; e = np.roll(P, -1, 0)-P; L = np.hypot(*e.T); k = r.choice(len(P), n//2, p=L/L.sum()); y = P[k]+e[k]*r.uniform(0, 1, (n//2, 1)); m = np.stack([e[k, 1], -e[k, 0]], 1)/L[k, None]; y = y+m*10**r.uniform(-4, 0, (n//2, 1))
    V = P[r.integers(0, len(P), 400)] if len(P) > 8 else P[r.integers(0, 4, 400)]; y = np.r_[y, V+r.normal(size=(400, 2))*10**r.uniform(-4, -1, (400, 1))]; k = lambda z: z[(S.where(z) < 0) & (z > 0).all(1) & (z < S.room).all(1)]; x, y = k(x), k(y); return np.r_[x, y], len(x)
def alive(G, i):                                   # G: sparse rows of the derivatives; functions not nought at each point, columns i
    N = sum(abs(g.tocsr()[:, i]) for g in G).tocsr(); m = N.max(1).toarray().ravel(); N.data[N.data <= 1e-13*np.repeat(m, np.diff(N.indptr))] = 0; N.eliminate_zeros(); return N
def lat(S, form, cell, lift=1.):
    if form == 'C': import form1c as M
    else: import form1b as M
    f = M.Form(S, cell, lift=lift).build(); g = np.zeros(f.N); g[:f.nr] = 1/f.h**2
    for k, b in enumerate(f.b): q = f.of[k]+4; g[q:f.of[k+1]] = np.concatenate([(f.h/b.hb)**2*b.cost]*len(b.lays))
    g *= f.lift; dg = f.K.diagonal(); ok = dg > 0; nought = ~ok; ok[:f.nr] &= ~f.dead; i = np.flatnonzero(ok); D = dg[i]+g[i]; d = sp.diags(1/np.sqrt(D)); A = (d@f.K[i][:, i]@d+sp.diags(g[i]/D)).tocsr(); q = np.arange(f.N); body = np.zeros(f.N, bool)
    for k, b in enumerate(f.b): z = np.arange(f.of[k]+4, f.of[k+1]); q[f.of[k]:f.of[k]+4] = f.of[k]; q[z] = f.of[k]+4+(z-f.of[k]-4) % b.nq; body[f.of[k]:f.of[k+1]] = True
    b = f.b[0]; return dict(A=A, B=d@f.F[i], place=q[i], body=body[i], pts=f.pts, G=lambda x: alive(f.rows(x, S.where(x))[0][1:], i), nan=int((~np.isfinite(dg)).sum()), nought=int(nought.sum()), more=dict(levels=len(b.lat), layers=len(b.lays), lattice=int(b.nq), room=int((i < f.nr).sum())))
def stripped(S, cell):
    import formstr as M; got = {}; real = M.la
    class L:
        LinAlgError = la.LinAlgError
        def cho_factor(s, A, **k): got['A'] = A.copy(); return la.cho_factor(A, **k)
        def cho_solve(s, L, b): got.setdefault('b', b.copy()); return la.cho_solve(L, b)
    M.la = L(); B = [dict(poly=b.outline, mu=None, rho=b.rho, th=b.pose.th, K=None) for b in S.bodies]; f = M.Form(B, S.room, S.rho0, h=cell, hb=1.).solve(len(S.names), S.force); M.la = real; i = np.flatnonzero(abs(f.c).max(1) > 0); assert len(i) == f.n; q = np.arange(f.N); body = np.arange(f.N) >= f.R.n
    for G in f.G:
        n = G['S'].n; q[G['oh']:G['oh']+4] = G['oh']
        for l in G['or'].values():
            for at in l: q[at:at+n] = l[0]+np.arange(n)
    return dict(A=sp.csr_matrix(got['A']), B=got['b'], place=q[i], body=body[i], pts=f.npt, G=lambda x: alive(f.rows(x), i), nan=0, nought=f.N-f.n, more=dict(levels=len(f.G[0]['S'].lev), layers=len(f.ws), lattice=f.G[0]['S'].n, room=int((i < f.R.n).sum()), raised=f.up))
def joined(S, cell):
    sys.path.insert(0, H+'/joi'); import joi8, form as F; r = joi8.solve(S, cell); s = r['sc']; top = np.zeros(s.N)
    for a, z, m in s.fam: top[a:z] = math.sqrt(m)
    dg = np.sqrt((s.R**2).sum(0)); i = np.flatnonzero(dg > 0); l = F.SET['lift']*top[i]; d = 1/np.maximum(dg[i], l); T = s.R[:, i]*d; A = T.T@T+np.diag((l*d)**2); u = 1/np.sqrt(np.diag(A)); A = A*u[:, None]*u; sv = la.svdvals(np.r_[T, np.diag(l*d)]*u, check_finite=False); q = np.arange(s.N)+10**13; body = np.zeros(s.N, bool)
    for L in s.U+s.V+[z[2] for z in s.Z]:
        if len(s.U) and abs(L.h-s.h) < 1e-12: q[L.o:L.o+L.n] = L.k
    for a, b in zip(s.oB, s.b): q[a:a+4] = 10**14; body[a:a+b.n] = True
    ns = len(s.surf)
    for k, L, G in s.Z: body[G.o:G.o+G.n] = k < ns
    return dict(A=sp.csr_matrix(A), B=(d*u)[:, None]*s.F[i], place=q[i], body=body[i], pts=r['pts'], G=lambda x: alive(s.rows(x, S.where(x)+1), i), nan=int((~np.isfinite(dg)).sum()), nought=s.N-len(i), ends=(float(sv[-1]**2), float(sv[0]**2)), more=dict(surfaces=ns, layers=len(s.Ls), room=int((i < s.V[1].o+s.V[1].n).sum()), of_walls=int(sum(G.n for k, L, G in s.Z if k >= ns))))
def fade(S, cell, name):
    M = __import__(name); b = S.bodies[0]; F = M.Form(dict(R=scene9.R) if len(b.outline) > 8 else dict(box=scene9.BOX), S.room, S.rho0, c=cell); q = np.r_[b.pose.c, b.pose.th]; T = F.tables(q); m, K = F.mats(T); A = (S.rho0*m+K).tocsc(); on = M.alive(m, K); i = np.flatnonzero(on); i = i[i > 2]; d = sp.diags(1/np.sqrt(A.diagonal()[i])); g = np.full(F.N, True); g[4+F.nb:] = False
    def G(x):
        F.W0r = getattr(F, 'W0r', None); keep = F.Xr, F.Wr, F.W0r; F.Xr = x; F.Wr = np.ones(len(x)); F.W0r = np.ones(len(F.Xb)+len(x)); t = F.tables(q, F.W0r); F.Xr, F.Wr, F.W0r = keep; n = len(F.Xb); return alive([z[n:] for z in t], i)
    return dict(A=(d@A[i][:, i]@d).tocsr(), B=-(d@A[i][:, :3].toarray()), place=i, body=g[i], pts=F.np, G=G, nan=0, nought=int((~on).sum()), more=dict(room=int((i >= 4+F.nb).sum()), lattice=F.nb))
def add(S, cell):
    import run9add as R, two as M; b = S.bodies[0]; F = R.form('disc' if len(b.outline) > 8 else 'box', cell, S.rho0, L=tuple(S.room)); F.rho, F.rb = S.rho0, 0.; c = np.r_[b.pose.c, b.pose.th]; m, K = F.mats(c); A = (m+K).tocsc(); i = F.lists(c)[0][3:]; i = i[A.diagonal()[i] > 0]; d = sp.diags(1/np.sqrt(A.diagonal()[i])); g = np.full(F.N, True); g[4+F.nb:] = False
    def G(x):
        o = []; rw = F.rows(c)
        for j, D, w in rw[:1]+rw[1:]: k = np.random.default_rng(1).permutation(len(w))[:3000]; o.append([sp.csr_matrix((v[k].ravel(), (np.repeat(np.arange(len(k)), j.shape[1]), j[k].ravel())), (len(k), F.N)) for v in D[:5]])
        return alive([sp.vstack([a, b]) for a, b in zip(*o)], i)
    return dict(A=(d@A[i][:, i]@d).tocsr(), B=-(d@A[i][:, :3].toarray()), place=i, body=g[i], pts=sum(F.npt), G=G, nan=0, nought=int((F.lists(c)[0].size-3)-len(i)), more=dict(room=int((i >= 4+F.nb).sum()), lattice=int((i < 4+F.nb).sum()), own_points=1))
def gap(q, cell, a):
    """the seat's own pair (room 5 x 5, discs of radius 1, gap .001), both moved by q room cells"""
    import room2 as M; A, B, t, n = M.scene(.001, q/16, math.pi/4, nth=round(128/cell), neta=round(4/cell), L=.25, delta=.4); r = M.Room(n=round(80/cell)); s = M.build(A, B, r); K = (s['K']+a*s['M']).tocsc(); i = s['free']; d = sp.diags(1/np.sqrt(K.diagonal()[i])); g = np.arange(s['nz']) < s['offr']; g[s['nh']:] = True; return dict(A=(d@K[i][:, i]@d).tocsr(), B=-(d@K[i][:, s['lift']].toarray()), place=i, body=g[i], pts=s['npts'], G=None, nan=0, nought=int(s['nz']-6-len(i)), more=dict(room=s['nroom']))
def row(r, x=None, nw=0, fault=None, most=20000):
    A, B = r['A'].tocsr(), r['B']; n = A.shape[0]
    if fault == 'dup': j = n//2; v = A[:, j].toarray(); A = sp.bmat([[A, v], [v.T, [[1+1e-10]]]]).tocsr(); B = np.r_[B, B[j:j+1]]; r = dict(r, place=np.r_[r['place'], -5], body=np.r_[r['body'], r['body'][j]]); r.pop('ends', None)
    o = dict(n=A.shape[0], pts=r['pts'], nnz=int(A.nnz), nan=r['nan'], nought=r['nought'], **r['more']); lo, hi = r.get('ends') or ends(A); o.update(lo=float(lo), hi=float(hi), cond=float(hi/lo))
    if r['G'] is not None:
        N = r['G'](x); k = np.diff(N.indptr); b = np.asarray((N[:, r['body'][:N.shape[1]]] != 0).sum(1)).ravel(); both = (b > 0) & (b < k); nw = nw if len(k) == len(x) else len(k); o.update(most=int(k.max()), mean=float(k[:nw].mean()), band=float(k[both].mean()) if both.any() else 0., band_share=float(both[:nw].mean()), least=int(k.min()))
    try: w0 = np.einsum('ij,ij->j', B, la.cho_solve(la.cho_factor(A.toarray(), lower=True), B)) if A.shape[0] < 9000 else None
    except la.LinAlgError: w0 = None; o['no_cholesky'] = 1
    for t, g in (('d', None), ('p', r['place']), ('b', np.where(r['body'], -1, np.arange(A.shape[0])))):
        if g is None: D = A.diagonal(); P, bad, big = (lambda v: v/D), 0, 1
        else:
            P, bad, big = blocks(A, g)
        if t == 'p' and big == 1: o['p'] = o['d']; continue
        c = cg(A, B, P, most=most); o[t] = [z[0] for z in c]; o[t+'3'] = [z[1] for z in c]; o[t+'5'] = [z[4] for z in c]; o[t+'big'] = big; o[t+'raised'] = bad; o[t+'rest'] = max(z[3] for z in c)
        if w0 is not None: o[t+'off'] = float(max(abs(z[2]/w-1) for z, w in zip(c, w0) if abs(w) > 1e-9*abs(w0).max()))
    return o
def main(a):
    form, test, pt = a[:3]; o = dict(v.split('=') for v in a[3:]); cell = float(o.get('cell', 1)); os.makedirs('out', exist_ok=True)
    for q in [k*13 % 64/64 for k in ([int(o['at'])] if 'at' in o else range(int(o.get('places', 5))))]:
        t = time.time(); S = scene9.one(test, q, pt) if form != 'GAP' else None; r = gap(q, cell, scene9.POINT[pt]/.05*.64) if form == 'GAP' else {'C': lambda: lat(S, 'C', cell, float(o.get('lift', 1))), 'B': lambda: lat(S, 'B', cell, float(o.get('lift', 1))), 'STR': lambda: stripped(S, cell), 'JOI': lambda: joined(S, cell), 'FADE': lambda: fade(S, cell, 'fade9'), 'FADE2': lambda: fade(S, cell, 'fade9b'), 'ADD': lambda: add(S, cell)}[form](); x, nw = wet(S) if S else (None, 0); w = dict(form=form, test=test, point=pt, cell=cell, q=float(q), **row(r, x, nw, o.get('fault'), int(o.get('most', 20000)))); w['sec'] = round(time.time()-t, 1); w['gb'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20, 2); w['fault'] = o.get('fault') or ('lift%s' % o['lift'] if 'lift' in o else None); open('out/cnt.jsonl', 'a').write(json.dumps(w)+'\n'); print(json.dumps(w), flush=True)
if __name__ == '__main__':
    A = np.diag([1., 2, 3]); assert cg(A, np.ones((3, 1)), lambda v: v/np.diag(A))[0][0] == 1       # a matrix the scaling solves: one step
    main(sys.argv[1:])
