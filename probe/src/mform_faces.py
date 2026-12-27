"""Adapter: the frozen face-number form (fill.py, ff.py, mesh.py untouched) behind the bench interface. Adds only what is not the form: scene reading, several loads, inertia with the old flow, told speeds, reading of the flow."""
import math, numpy as np
from scipy.optimize import minimize
import fill, ff, mesh as ME, scene as S, mscene
OUT = 99; WALL = 90
class Answer: pass
# ------------------------------------------------ outlines: round runs of short sides become true arcs, shared pieces one face
def arcs(P):
    """pieces of a closed outline: ('L', p, q) or ('A', p, q, c, r, t0, t1). A run of 8 or more equal sides on one circle is an arc"""
    P = np.asarray(P, float); n = len(P); e = np.roll(P, -1, 0)-P; L = np.hypot(*e.T); tu = np.array([math.atan2(e[i-1, 0]*e[i, 1]-e[i-1, 1]*e[i, 0], e[i-1]@e[i]) for i in range(n)])      # turn at corner i
    same = [abs(L[i]-L[i-1]) < 1e-6*L[i] and 1e-6 < abs(tu[i]) < .2 for i in range(n)]; same = [q and abs(abs(tu[i])-abs(np.median([tu[j] for j in range(n) if same[j]]))) < 1e-6 or (q and any(abs(tu[i]-tu[j]) < 1e-9 for j in (i-1, (i+1) % n))) for i, q in enumerate(same)]
    if n >= 24 and all(same): brk = [round(k*n/4) for k in range(4)]
    else: brk = [i for i in range(n) if not same[i]]
    if not brk: brk = [0]
    o = []
    for a, b in zip(brk, brk[1:]+[brk[0]+n]):
        if b-a < 8: o += [('L', P[i % n], P[(i+1) % n]) for i in range(a, b)]; continue
        p, m, q = P[a % n], P[(a+(b-a)//2) % n], P[b % n]; A = 2*np.array([m-p, q-p]); c = np.linalg.solve(A, [m@m-p@p, q@q-p@p]); r = math.hypot(*(p-c)); t0 = math.atan2(*(p-c)[::-1]); t1 = t0+sum(math.atan2(*(lambda u, v: (u[0]*v[1]-u[1]*v[0], u@v))(P[i % n]-c, P[(i+1) % n]-c)) for i in range(a, b)); k = max(1, int(math.ceil(abs(t1-t0)/(math.pi/2)-1e-9))); t = np.linspace(t0, t1, k+1); X = [c+r*np.array([math.cos(u), math.sin(u)]) for u in t]; X[0], X[-1] = p, q
        o += [('A', X[i], X[i+1], c, r, t[i], t[i+1]) for i in range(k)]
    return o
def inscribed(V, half=None):
    """largest ellipse in a convex polygon (or in half planes n.x < b, V then gives centre and spread): centre, matrix B (x = c + B u)"""
    e = np.roll(V, -1, 0)-V; n = np.stack([e[:, 1], -e[:, 0]], 1)/np.hypot(*e.T)[:, None]; b = (n*V).sum(1); c = mscene.cen(V); w = V-c
    if half is not None: n, b = half
    w = V-c; q, s, r = np.linalg.svd(w, full_matrices=False); Z = r.T*np.sqrt(np.maximum((w@r.T).var(0), 1e-300)); m = n@Z; g = b-n@c        # scaled so that thin parts are easy
    f = lambda z: -math.log(max(z[2]*z[4], 1e-300)); con = dict(type='ineq', fun=lambda z: g/np.hypot(*m.T)-(m@z[:2]+np.hypot(m[:, 0]*z[2]+m[:, 1]*z[3], m[:, 1]*z[4]))/np.hypot(*m.T))
    r = minimize(f, [0, 0, .5, 0, .5], constraints=[con], bounds=[(None, None)]*2+[(1e-3, None), (None, None), (1e-3, None)], method='SLSQP', options=dict(maxiter=300, ftol=1e-12)); z = r.x; B = Z@np.array([[z[2], 0], [z[3], z[4]]]); return c+Z@z[:2], .999*B
def convex(P):
    """convex parts of a polygon: triangles joined as long as they stay convex"""
    P = np.asarray(P, float); n = len(P); cr = lambda a, b, c: (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    ok = lambda I: all(cr(P[I[i-2]], P[I[i-1]], P[I[i]]) > -1e-9*np.ptp(P) ** 2 for i in range(len(I)))
    if ok(list(range(n))): return [P]
    I = list(range(n)); T = []
    while len(I) > 3:
        best = None
        for k in range(len(I)):
            a, b, c = I[k-1], I[k], I[(k+1) % len(I)]
            if cr(P[a], P[b], P[c]) <= 1e-12: continue
            if any(cr(P[a], P[b], P[j]) >= 0 and cr(P[b], P[c], P[j]) >= 0 and cr(P[c], P[a], P[j]) >= 0 for j in I if j not in (a, b, c)): continue
            z = math.dist(P[a], P[c])
            if best is None or z < best[0]: best = (z, k, (a, b, c))
        T.append(list(best[2])); I.pop(best[1])
    T.append(I); go = True
    while go:
        go = False
        for i in range(len(T)):
            for j in range(i):
                sh = [(a, b) for a, b in zip(T[i], T[i][1:]+T[i][:1]) if (b, a) in set(zip(T[j], T[j][1:]+T[j][:1]))]
                if not sh: continue
                a, b = sh[0]; u = T[i][T[i].index(b):]+T[i][:T[i].index(b)]; v = T[j][T[j].index(a):]+T[j][:T[j].index(a)]; w = u+v[1:-1]
                if ok(w): T[i] = w; T.pop(j); go = True; break
            if go: break
    return [P[t] for t in T]
def grown(P, T):
    """hollow body: ellipses grown inside the whole outline from its convex parts, so that they overlap (a chain of small ones lets beams through between them)"""
    q = np.roll(P, -1, 0); L = np.hypot(*(q-P).T); n = np.maximum(1, np.ceil(L/L.sum()*600)).astype(int); Y = np.concatenate([a+(b-a)*(np.arange(k)/k)[:, None] for a, b, k in zip(P, q, n)]); o = []
    for V in sorted(T, key=lambda V: -mscene.area(V)):
        c, B = inscribed(V)
        for it in range(6):
            Ai = np.linalg.inv(B); Z = (Y-c)@Ai.T; r = np.hypot(*Z.T); N, b = [], []; left = np.ones(len(Y), bool)
            while left.any():
                i = np.nonzero(left)[0][r[left].argmin()]; m = Ai.T@Z[i]; m = m/np.hypot(*m); N.append(m); b.append(m@Y[i]); left &= (Y@m) < b[-1]-1e-12*0-1e-9
                if len(N) > 60: break
            th = 2*np.pi*np.arange(24)/24; W_ = c+np.c_[np.cos(th), np.sin(th)]@B.T; a0 = abs(np.linalg.det(B)); c1, B1 = inscribed(W_, (np.array(N), np.array(b)))
            if not np.isfinite(B1).all() or abs(np.linalg.det(B1)) < a0*.98: break
            c, B = c1, B1
            if abs(np.linalg.det(B)) < 1.02*a0: break
        if any(np.hypot(*(np.linalg.inv(E)@(c-d))) < .3 and abs(np.linalg.det(B)) < 1.1*abs(np.linalg.det(E)) for d, E in o): continue
        o.append((c, B))
    return o
def cores(sc, k):
    o = []
    for j, E in sc.cores.items():
        if j != k: o += E
    return np.array(o).reshape(-1, 6)
FEAT = S.feature
def feature(s, f, X):
    """points for the sums must be as close at a corner as the face numbers are there (half a cell / 2^7): the mesh asks for single corners one at a time"""
    q = FEAT(s, f, X); return np.minimum(q, .25*getattr(s, 'h', 1.)) if len(X) == 1 else q
ME.feature = feature
BASE = ff.Src
class Src(BASE):
    """as frozen, but over the polygon given; the room beyond the open sides takes up the rest (no flow of its own)"""
    def __init__(s, sc, k):
        s.null = k == OUT; s.disc = None; s.fs = [(f, 1.) for f in sc.F if k in f[3:5]]
        if not s.null: P = np.asarray(sc.polys[k]); s.loc = type('p', (), dict(P=[tuple(p) for p in P])); s.sg = [(('L', i, (i+1) % len(P)), 1.) for i in range(len(P))]; s.A = mscene.area(P)
    def __call__(s, X):
        if s.null: return np.zeros((len(X), 2)), np.zeros((len(X), 4))
        a, s.sc, b, s.fs = None, s.loc, s.fs, s.sg
        try: return BASE.__call__(s, X)
        finally: s.fs = b
ff.cores = cores; ff.Src = Src
def read(sc):
    """scene of the form, scene for the mesh (rigid bodies filled in, for their mass)"""
    s = S.Scene(); room = np.array(sc['room']); nb = len(sc['bodies']); s.polys = {b+1: np.array(q['poly']) for b, q in enumerate(sc['bodies'])}; pc = {0: [('L', room[i], room[(i+1) % len(room)], i) for i in range(len(room))]}
    for k, P in s.polys.items(): pc[k] = arcs(P)
    pts = [p for L in pc.values() for f in L for p in f[1:3]]; key = {}; F = {}
    def split(f):
        if f[0] == 'A': return [f]
        p, q = f[1], f[2]; e = q-p; l2 = e@e; t = sorted({0., 1.}|{float((x-p)@e/l2) for x in pts if 1e-9 < (x-p)@e/l2 < 1-1e-9 and abs(e[0]*(x-p)[1]-e[1]*(x-p)[0])/math.sqrt(l2) < 1e-10}); return [('L', p+a*e, p+b*e)+tuple(f[3:]) for a, b in zip(t[:-1], t[1:])]
    s.ends = []; wall = []
    chain = {}; n = len(room); op = set(sc['open']); c = 0; st = min(op)+1 if op else 0
    for i in range(st, st+n):
        if i % n in op: c += 1
        else: chain[i % n] = c
    for i in chain: chain[i] = -1 if chain[i] == 0 else WALL+chain[i]
    for k, L in pc.items():
        for f in L:
            for g in split(f):
                i, j = s.pt(g[1]), s.pt(g[2]); A = (g[3][0], g[3][1], g[4], g[5], g[6]) if g[0] == 'A' else None
                if k == 0: F[(i, j)] = [g[0], i, j, 0, OUT if g[3] in op else chain[g[3]], A, g[3]]
                elif (i, j) in F and F[(i, j)][3] == 0 and F[(i, j)][4] < 0 or (i, j) in F and F[(i, j)][4] >= WALL: F[(i, j)][3] = k
                elif (j, i) in F: F[(j, i)][4] = k
                else: F[(i, j)] = [g[0], i, j, k, 0, A, -1]
    s.F = [tuple(f) for f in F.values()]; inside = {}
    def at(P): T = min(convex(P), key=lambda V: -mscene.area(V)); return tuple(mscene.cen(T))
    s.cores = {}; mats = {}
    for b, q in enumerate(sc['bodies']):
        m = q['mat']; k = b+1; P = s.polys[k]; mats[k] = m; s.cores[k] = []
        T = convex(P)
        for c0, B in [(mscene.cen(P), np.eye(2)*math.sqrt(mscene.area(P)/math.pi)*.999)] if len(P) >= 100 else [inscribed(P)] if len(T) == 1 else grown(P, T):
            A = np.linalg.inv(B); s.cores[k].append([A[0, 0], A[0, 1], A[1, 0], A[1, 1], *c0])
        kind = 'rigid' if m['mu'] is None else 'swell' if m['lam'] is not None else 'keep'; s.region(k, kind, at(P), mu=m['mu'] or 1., K=m['lam'], c=tuple(mscene.cen(P)), held=False)
        if kind == 'rigid' and any(k in f[3:5] and min(f[3:5]) < 0 for f in s.F): raise NotImplementedError('rigid body sharing a side with the wall')
    from scipy.spatial import ConvexHull
    R = room; hv = [i for i in range(len(R)) if (ConvexHull(R).equations[:, :2]@R[i]+ConvexHull(R).equations[:, 2]).max() > -1e-9]                # walls are solid too: what sticks into the room is opaque like a body
    hs = sorted(hv); s.cores[-1] = []
    for a, b in zip(hs, hs[1:]+[hs[0]+len(R)]):
        I = [i % len(R) for i in range(a, b+1)]; q = R[I][::-1]
        if len(I) > 2 and mscene.area(q) > 1e-9*abs(mscene.area(R)):
            T = convex(q)
            for c0, B in [inscribed(q)] if len(T) == 1 else grown(q, T): A = np.linalg.inv(B); s.cores[-1].append([A[0, 0], A[0, 1], A[1, 0], A[1, 1], *c0])
    X, _ = mscene.points(sc, .2); d = np.min([mscene.segd(X, P) for P in [room]+list(s.polys.values())], 0)*~np.any([mscene.inpoly(X, P) for P in s.polys.values()]+[np.zeros(len(X), bool)], 0); s.region(0, 'keep', tuple(X[d.argmax()]))
    m = S.Scene(); m.P, m.F = s.P, s.F
    for k, r in s.R.items(): m.region(k, 'keep', r['at'])
    free = [k for k, m_ in mats.items() if m_['lam'] is not None and m_['mu'] is not None]; told = [k for k, m_ in mats.items() if m_['mu'] is not None and m_['lam'] is None and m_['rate']]
    if op: net = told+free
    else: net = told+free if len(told+free) > 1 else []
    o = {k: s.R[k] for k in [0]+[k for k in s.R if k and k not in net]+net}; s.R = o                 # the last one takes up what the others give
    for k in net: s.R[k]['net'] = True
    for c in sorted({f[4] for f in s.F if WALL <= f[4] < OUT}): s.R = {c: None, **s.R}; s.region(c, 'rigid', (0, 0), c=(0., 0.), held=True)
    if op: s.region(OUT, 'keep', (0, 0), net=True)
    mats[0] = sc['fluid']; return s, m, mats, told
def solve(sc, h=1., off=(.37, .21), old=None, fine=.6, d=5, cut=1e-11):
    s, sm, mats, told = read(sc); sm.h = h; mesh = ME.build(sm, fine, .4*h); return Run(sc, s, mats, told, mesh, h, off, old, d, cut)
class Run(Answer):
    def __init__(z, sc, s, mats, told, mesh, h, off, old, d, cut):
        f = z.f = ff.Form(s, h, off); z.sc, z.s, z.mats = sc, s, mats; X, T, reg, _ = mesh; _, x, w, _, _ = ME.points(X, T, d); nq = x.shape[1]; P, W, K = x.reshape(-1, 2), w.ravel(), np.repeat(reg, nq); a = sc['a']; z.lots = z.cells(P, K); lo = sc['loads']; m = len(lo); z.m = m
        rho = np.array([mats[k]['rho'] for k in range(len(mats))])[K]; wo = np.zeros_like(P) if old is None or not a else old.flow(P)[-1]; z.fix = {}; z.area = {k: mscene.area(p) for k, p in s.polys.items()}
        for (p, _), q in zip(f.pair, f.Q):
            if p in told: z.fix[q] = mats[p]['rate']*z.area[p]
        give = sc['given']
        for b, g in enumerate(give):
            if g is not None: z.fix.update({c: v for c, v in zip(f.mot[b+1][:3], g)})
        for k, r in s.R.items():
            if WALL <= k < OUT: z.fix.update({c: 0. for c in f.mot[k][:3]})
        force = lambda l, Y: np.array(l['f0'])+(Y-np.array(l['c']))@np.array(l['A']).T
        def assemble(mu, only=None):
            """matrix and right-hand sides: loads, then drive + rates + old flow; mu: viscosity of the fluid's points or None"""
            ent = []; H = np.zeros((0, 0)); R = {}
            for j, k in z.lots:
                nm, U = z.held(k, P, j); M_ = mats[k]; ww = W[j]; rig = M_['mu'] is None; rows = []
                if not rig: v = np.sqrt(ww*(M_['mu'] if mu is None or k else mu[j])); rows = [np.sqrt(2)*v[:, None]*U[..., 2], np.sqrt(2)*v[:, None]*U[..., 5], v[:, None]*(U[..., 3]+U[..., 4])]
                if not rig and M_['lam'] is not None: rows.append(np.sqrt(ww*M_['lam'])[:, None]*(U[..., 2]+U[..., 5]))
                mass = a*M_['rho'] if not (rig and give[k-1] is not None) else 0.; q = M_['k']+mass
                if q: rows += [np.sqrt(ww*q)[:, None]*U[..., 0], np.sqrt(ww*q)[:, None]*U[..., 1]]
                G = np.zeros((len(nm), m+1))
                for i, l in enumerate(lo):
                    if l.get('body', -7) == k-1: G[:, i] = np.einsum('n,nd,nmd->m', ww, force(l, P[j]), U[..., :2])
                for l in sc['drive']:
                    if l.get('body', -7) == k-1: G[:, m] += np.einsum('n,nd,nmd->m', ww, force(l, P[j]), U[..., :2])
                if mass and old is not None: G[:, m] += mass*np.einsum('n,nd,nmd->m', ww, wo[j], U[..., :2])
                if not rig and M_['lam'] is not None and M_['rate']: G[:, m] += M_['lam']*M_['rate']*(ww@(U[..., 2]+U[..., 5]))
                if rows: A = np.concatenate(rows); ent.append((nm, A.T@A))
                R.setdefault(0, []).append((nm, G))
                if len(ent) >= 200: H = f._put(H, ent)
            for i, l in enumerate(lo+list(sc['drive'])):
                if 'side' in l:
                    g, gw = np.polynomial.legendre.leggauss(6); c = np.r_[0, .5**np.arange(12, 4, -1), np.arange(1, 32)/32]; c = np.unique(np.r_[c, 1-c]); gw = (np.diff(c)[:, None]*gw/2).ravel(); g = (c[:-1, None]+np.diff(c)[:, None]*(g+1)/2).ravel()
                    for F_ in s.F:
                        if F_[6] != l['side'] or F_[4] != OUT: continue
                        if not f.Q:                                              # exact: what passes a side is the difference of the potential at its two ends, both on walls
                            for nd_, sg_ in ((F_[1], 1.), (F_[2], -1.)):
                                ch = [g_[4] for g_ in s.F if nd_ in g_[1:3] and g_[4] != OUT and g_[3] == 0][0]
                                if ch in f.mot: G = np.zeros((1, m+1)); G[0, min(i, m)] = sg_*l['p']; R[0].append((np.array([f.mot[ch][3]]), G))
                            continue
                        p, q = np.array(s.P[F_[1]]), np.array(s.P[F_[2]]); e = q-p; ni = np.array([-e[1], e[0]]); Y = p+g[:, None]*e+1e-9*ni
                        for j, k in z.cells(Y, np.zeros(len(g), int)): nm, U = z.cols(k, Y[j]); G = np.zeros((len(nm), m+1)); G[:, min(i, m)] = l['p']*np.einsum('n,nmd,d->m', gw[j], U[..., :2], ni); R[0].append((nm, G))
            H = f._put(H, ent); B = np.zeros((f.n, m+1))
            for nm, G in R[0]: B[nm] += G
            return H, B
        def lin(H, B, col):
            n = len(H); y = np.zeros((n, len(col))); fx = np.array(sorted(z.fix), int); val = np.array([z.fix[c] for c in fx]); d_ = np.sqrt(np.diag(H)); ke = d_ > 1e-12*d_.max(); ke[fx] = False; ix = np.nonzero(ke)[0]; b = B[:, col].copy()
            for i, c in enumerate(col):
                if c == m and len(fx): y[fx, i] = val; b[:, i] -= H[:, fx]@val
            ev, Z = np.linalg.eigh(H[np.ix_(ix, ix)]/d_[ix]/d_[ix][:, None]); g = ev > cut*ev[-1]; z.info = dict(unknowns=len(ix), stored=int(np.count_nonzero(np.triu(H))), steps=0, cells=len({(k, *np.floor((P[j[0]]-np.array(off))/h)) for j, k in z.lots}), dropped=int((~g).sum()), cond=float(ev[-1]/max(ev[0], 1e-300))); y[ix] = Z[:, g]@((Z[:, g].T@(b[ix]/d_[ix][:, None]))/ev[g][:, None])/d_[ix][:, None]; return y
        def rate(y):
            G = np.zeros(len(P))
            for j, k in z.lots:
                if k == 0: nm, U = z.held(k, P, j); q = np.einsum('nmk,m->nk', U, y[nm]); G[j] = 2*q[:, 2]**2+2*q[:, 5]**2+(q[:, 3]+q[:, 4])**2
            return G
        fl = mats[0]; muf = None; z.keep = {} if fl['n'] != 1 else None; z.room = 4e9/8                    # shear-dependent: functions at the points kept between passes, up to 4 GB
        if fl['n'] == 1:
            H, B = assemble(None); z.y = lin(H, B, list(range(m+1))); z.P = B[:, :m].T@z.y[:, :m]; res = H@z.y[:, m]-B[:, m]
        else:
            z.y = np.zeros((0, m+1)); PP = np.zeros(m); steps = 0
            for c in range(m+1):
                muf = np.full(len(P), fl['mu']); last = None
                for it in range(40):
                    H, B = assemble(muf); y = lin(H, B, [c])[:, 0]; steps += 1; p = float(B[:, c]@y); mn = fl['mu']*(1+rate(y)/fl['g0']**2)**((fl['n']-1)/2); 
                    if last is not None and abs(p-last) <= 3e-5*abs(p): break
                    last = p; muf = muf*(mn/muf)**(fl['n']**-.5 if fl['n'] < 1 else 1/fl['n'])
                if len(z.y) == 0: z.y = np.zeros((len(y), m+1))
                z.y[:, c] = y
                if c < m: PP[c] = p
            z.P = np.diag(PP); z.info['steps'] = steps; res = H@y-B[:, m]
        z.F = np.zeros((len(give), 3))
        for b, g in enumerate(give):
            if g is not None: z.F[b] = res[f.mot[b+1][:3]]
        z.W = 0.; ym = z.y[:, m]
        for j, k in z.lots:
            nm, U = z.cols(k, P[j]); q = np.einsum('nmk,m->nk', U, ym[nm]); M_ = mats[k]; ww = W[j]; v = q[:, :2]
            if M_['mu'] is not None: mu = M_['mu'] if muf is None or k else muf[j]; z.W += float((ww*mu*(2*q[:, 2]**2+2*q[:, 5]**2+(q[:, 3]+q[:, 4])**2)).sum())
            if M_['mu'] is not None and M_['lam'] is not None: z.W += M_['lam']*float(ww@(q[:, 2]+q[:, 5]-M_['rate'])**2)
            z.W += M_['k']*float(ww@(v*v).sum(1))
            if a and not (M_['mu'] is None and give[k-1] is not None): z.W += a*M_['rho']*float(ww@(v*(v-wo[j])).sum(1))
        z.keep = None; z.warn, z.mark = False, 0.; z.points = len(P)
    def held(z, k, P, j):
        if getattr(z, 'keep', None) is None: return z.cols(k, P[j])
        c = int(j[0])
        if c not in z.keep:
            r = z.cols(k, P[j])
            if z.room < r[1].size: return r
            z.room -= r[1].size; z.keep[c] = r
        return z.keep[c]
    def cells(z, P, K):
        c = np.floor((P-np.array(z.f.off))/z.f.h).astype(int); o = np.lexsort((c[:, 1], c[:, 0], K)); q = np.c_[K, c][o]; b = np.r_[0, np.nonzero((np.diff(q, axis=0) != 0).any(1))[0]+1, len(o)]; return [(o[i:min(i+400, e)], int(K[o[i]])) for a, e in zip(b[:-1], b[1:]) for i in range(a, e, 400) if e > a]
    def cols(z, k, X):
        if k in z.f.mot: c = z.s.R[k]['c']; U = np.zeros((len(X), 3, 6)); U[:, 0, 0] = 1; U[:, 1, 1] = 1; U[:, 2, 0] = c[1]-X[:, 1]; U[:, 2, 1] = X[:, 0]-c[0]; U[:, 2, 3] = -1; U[:, 2, 4] = 1; return np.array(z.f.mot[k][:3]), U
        return z.f.cols(k, X)
    def where(z, X):
        K = np.zeros(len(X), int); s = z.s
        for k in s.polys:
            V = []; fs = [f if f[3] == k else (f[0], f[2], f[1], k, f[3], None, 0) for f in s.F if k in f[3:5]]; nx = {f[1]: f for f in fs}; loops = []; left = dict(nx)
            c = np.zeros(len(X), bool)
            for f in fs:
                a, b = s.P[f[1]], s.P[f[2]]; m = (a[1] > X[:, 1]) != (b[1] > X[:, 1]); c ^= m & (X[:, 0] < (b[0]-a[0])*(X[:, 1]-a[1])/(b[1]-a[1]+1e-300)+a[0])
                if f[0] == 'A' and f[5]:
                    A = f[5]; e = (b[0]-a[0], b[1]-a[1]); sd = e[0]*(X[:, 1]-a[1])-e[1]*(X[:, 0]-a[0]); mid = A[0]+A[2]*math.cos((A[3]+A[4])/2)-a[0], A[1]+A[2]*math.sin((A[3]+A[4])/2)-a[1]; c ^= (np.hypot(X[:, 0]-A[0], X[:, 1]-A[1]) < A[2]) & (sd*(e[0]*mid[1]-e[1]*mid[0]) > 0)
            K[c] = k
        return K
    def flow(z, X):
        X = np.asarray(X, float); o = np.zeros((z.m+1, len(X), 2))
        ins = np.nonzero(mscene.inpoly(X, np.array(z.sc['room'])))[0] if len(X) else []            # nothing moves behind the walls
        if len(ins):
            for j, k in z.cells(X[ins], z.where(X[ins])): j = ins[j]; nm, U = z.cols(k, X[j]); nm = np.asarray(nm); ok = nm < len(z.y); o[:, j] = np.einsum('nmd,mc->cnd', U[:, ok, :2], z.y[nm[ok]])
        return o
