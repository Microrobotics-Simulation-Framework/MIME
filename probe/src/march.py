"""A small march in the plane round any form. The march owns: places, the time rule (two solves a step, share e = 1/4 plain), the carrying flow, what a soft body stores. The form owns: functions and points.
WHAT A FORM MUST HAND OUT (class below, one per form): x, wt, tag (points, weights, -1 water or body number), rows(X) -> sparse u, v, ux, uy, vx, vy at ANY place, N numbers. Nothing else is read.
The energy minimum (rows of the declared laws, squared and added) and its solve are the march's own.
Body: dict(shape rest polygon about its centre, c, th, and: law+V told | rb free rigid | mu [visc], G [shear stiffness], rb soft), scene format of scenes.py."""
import math, os, time, json, sys, numpy as np, scipy.sparse as sp, scipy.linalg as la, multiprocessing as mp
from strform import way, inpoly, jmul, jfun
CORES = int(os.environ.get('CORES', '1'))
def pmap(f, X, block=4000):
    """f on pieces of X, in worker copies of this process"""
    P = np.array_split(X, max(1, math.ceil(len(X)/block)))
    if CORES == 1 or len(P) == 1: return np.concatenate([f(p) for p in P])
    global JOB; JOB = f
    with mp.get_context('fork').Pool(CORES) as p: return np.concatenate(p.map(_call, P, chunksize=1))
def _call(p):
    if 'numba' in sys.modules: sys.modules['numba'].set_num_threads(1)
    return JOB(p)
def rot(t): c, s = math.cos(t), math.sin(t); return np.array([[c, -s], [s, c]])
def rigid(V, y): return np.stack([V[0]-V[2]*y[:, 1], V[1]+V[2]*y[:, 0]], 1)
def merge(H, T):
    """outline of two joined bodies as one: the part of T's outline off H is put into the side of H it stands on"""
    def onside(p, a, b): d = b-a; L = np.hypot(*d); y = p-a; t = (y@d)/L; return abs(y[0]*d[1]-y[1]*d[0])/L < 1e-7 and -1e-7 < t < L+1e-7
    n = len(H); on = np.array([[onside(p, H[i], H[(i+1) % n]) for i in range(n)] for p in T]); any_ = on.any(1); m = len(T); st = [j for j in range(m) if any_[j] and not any_[(j+1) % m]]
    if len(st) != 1: raise ValueError('joined outlines meet in %d places' % len(st))
    k = st[0]; c = [T[k]]; j = (k+1) % m
    while not any_[j]: c.append(T[j]); j = (j+1) % m
    c.append(T[j]); i = int(np.flatnonzero(on[k] & on[j])[0]); return np.concatenate([H[:i+1], np.array(c), H[i+1:]])
class Flow:
    join = ()                                      # (head, tail): for carrying they are one body that moves as the head does
    def group(s, P):
        P = list(P)
        for h, t in s.join: P[h] = merge(P[h], P[t]); P[t] = None
        return P
    """an answer of the form at its own place q: speeds at points, and carried on while bodies move"""
    def __init__(s, form, c, q, U, polys, hard, room):
        s.f, s.c, s.q, s.U, s.P, s.hard, s.room = form, c, np.array(q), np.array(U).reshape(-1, 3), polys, hard, room; nb = len(polys); s.k = np.zeros(nb)
        for b in range(nb if form else 0):         # the potential's constant on body b: what flows between the left wall and the body's middle
            a = np.array([0., s.q[b, 1]]); e = s.q[b, :2]; g, w = np.polynomial.legendre.leggauss(6); t = np.r_[0, np.geomspace(1e-4, .5, 14)]; t = np.unique(np.r_[t, 1-t]); T = (t[:-1, None]+np.diff(t)[:, None]*(g+1)/2).ravel(); W = (np.diff(t)[:, None]*w/2).ravel(); s.k[b] = W@s.at(a+T[:, None]*(e-a))[:, 1]*-(e-a)[0]
    def at(s, X):
        """as it stands"""
        o = np.zeros((len(X), 2)); todo = ((X > 0) & (X < s.room)).all(1)
        for b, P in enumerate(s.P):
            if s.hard[b]: m = inpoly(X, P); o[m] = rigid(s.U[b], X[m]-s.q[b, :2]); todo &= ~m
        i = np.flatnonzero(todo)
        if len(i) and s.f: o[i] = s.raw(X[i])
        return o
    def raw(s, X): r = s.f.rows(X); return np.stack([r[0]@s.c, r[1]@s.c], 1)
    def lifts(s, X, P):
        """for each body: 1 on it, 0 on all others and the walls, smooth between; jets"""
        n = len(X); D = [None if p is None else way(X, p) for p in P]; I = [None if p is None else inpoly(X, p) for p in P]; O = []
        for d in (0, 1):
            for sg, L in ((1., 0.), (-1., s.room[d])): j = np.zeros((6, n)); j[0] = np.maximum(sg*(X[:, d]-L), 1e-12); j[1+d] = sg; O.append(j)
        out = []
        for b in range(len(P)):
            if P[b] is None: out.append(None); continue
            E = np.zeros((6, n))
            for j, o in enumerate(D+O):
                if j == b or o is None: continue
                t = D[b]+o; a = jmul(D[b], jfun(t, 1/t[0], -1/t[0]**2, 2/t[0]**3)); a = jfun(a, a[0]**4, 4*a[0]**3, 12*a[0]**2); E = E+a-jmul(E, a)
            e = np.clip(E[0], 1e-300, 1); v = jfun(E, e**.25, .25*e**-.75, -.1875*e**-1.75); e = np.minimum(v[0], 1.); H = jfun(v, (1-e)**2*(1+2*e), -6*e*(1-e), 12*e-6)[:3]; H[:, I[b]] = 0; H[0, I[b]] = 1
            for j in range(len(P)):
                if j != b and P[j] is not None: H[:, I[j]] = 0
            out.append(H)
        return out
    def lift_part(s, X, H, q, V):
        u = np.zeros((len(X), 2))
        for b, (h, hx, hy) in ((b, q_) for b, q_ in enumerate(H) if q_ is not None): y = X-q[b, :2]; g = V[b, 0]*y[:, 1]-V[b, 1]*y[:, 0]-.5*V[b, 2]*(y**2).sum(1)+s.k[b]; u += h[:, None]*rigid(V[b], y)+np.stack([g*hy, -g*hx], 1)
        return u
    def moved(s, X, p, V):
        """bodies now at p with speeds V: their rigid motions there, plus the rest of the flow read at M(x) = x - sum lift (way of that bit of body since q); keeps volume, touches the bodies"""
        p, V = np.asarray(p), np.asarray(V).reshape(-1, 3); o = np.zeros((len(X), 2)); todo = ((X > 0) & (X < s.room)).all(1); P = [(z-s.q[b, :2])@rot(p[b, 2]-s.q[b, 2]).T+p[b, :2] for b, z in enumerate(s.P)]
        for b in range(len(P)):
            if s.hard[b]: m = inpoly(X, P[b]); o[m] = rigid(V[b], X[m]-p[b, :2]); todo &= ~m
        i = np.flatnonzero(todo)
        if not len(i): return o
        x = X[i]; go = lambda z, b: (z-s.q[b, :2])@rot(p[b, 2]-s.q[b, 2]).T+p[b, :2]; P0 = s.group(s.P); H = s.lifts(x, [None if z is None else go(z, b) for b, z in enumerate(P0)]); M = x.copy(); J = np.zeros((len(x), 2, 2)); J[:, 0, 0] = J[:, 1, 1] = 1
        for b, h in ((b, q_) for b, q_ in enumerate(H) if q_ is not None): y = x-p[b, :2]; R = rot(p[b, 2]-s.q[b, 2]).T; d = y@R.T+s.q[b, :2]-x; M += h[0][:, None]*d; J += d[:, :, None]*np.stack([h[1], h[2]], 1)[:, None, :]+h[0][:, None, None]*(R-np.eye(2))
        w = s.at(M)-s.lift_part(M, s.lifts(M, P0), s.q, s.U); px, py = -w[:, 1], w[:, 0]; u = s.lift_part(x, H, p, V); u[:, 0] += J[:, 0, 1]*px+J[:, 1, 1]*py; u[:, 1] -= J[:, 0, 0]*px+J[:, 1, 0]*py; o[i] = u; return o
def ride(X, f, tau, g, back=True):
    """4-stage rule through f(X, time since the start), over g ending (back) or starting at time tau"""
    s = -1 if back else 1; h = s*g; k1 = f(X, tau); k2 = f(X+h/2*k1, tau+h/2); k3 = f(X+h/2*k2, tau+h/2); k4 = f(X+h*k3, tau+h); return X+h/6*(k1+2*k2+2*k3+k4)
# ---------------------------------------------------------------- forms
def cutpoints(V, S, holes, size, ng):
    """triangles on all outlines; a piece is halved across its worst edge while size(edge ends) > 1: pieces may be long along a wall and thin across it. -> points, weights, middle of each point's triangle"""
    import triangle as tr
    t = tr.triangulate(dict(vertices=V, segments=S), 'pq20a.3'); T = t['vertices'][t['triangles']]; out = []
    while len(T):
        A, B = T, np.roll(T, -1, 1); bad = size(A.reshape(-1, 2), B.reshape(-1, 2)).reshape(-1, 3); k = bad.argmax(1); go = bad.max(1) > 1; out.append(T[~go]); T, k = T[go], k[go]; j = np.arange(len(T)); a, b, c = T[j, k], T[j, (k+1) % 3], T[j, (k+2) % 3]; e = (a+b)/2; T = np.concatenate([np.stack([a, e, c], 1), np.stack([e, b, c], 1)])
    T = np.concatenate(out); g, u = np.polynomial.legendre.leggauss(ng); g, u = (g+1)/2, u/2; p, q = np.meshgrid(g, g, indexing='ij'); r = np.stack([p.ravel(), (q*(1-p)).ravel()], 1); w = (np.outer(u, u)*(1-p)).ravel(); a, e, f = T[:, 0], T[:, 1]-T[:, 0], T[:, 2]-T[:, 0]; J = abs(e[:, 0]*f[:, 1]-e[:, 1]*f[:, 0]); x = a[:, None]+r[None, :, :1]*e[:, None]+r[None, :, 1:]*f[:, None]; return x.reshape(-1, 2), (J[:, None]*w).ravel(), T.mean(1), len(w)
class Str:
    """R8STR's stripped coat; its points are replaced by thin ones along the walls (own=1: the form's own)"""
    def __init__(s, bodies, room, al, h, look=0., own=0, pk=.8, ng=4, **o):
        import importlib; strform = importlib.import_module(os.environ.get('STRF', 'strform')); F_ = strform.Form
        if not own:
            class F_(strform.Form):
                def points(z):
                    U = [m['poly'] for m in z.M]; key = {}; V, S = [], set(); all_ = np.concatenate(U)
                    def node(p):
                        k = (round(float(p[0]), 9), round(float(p[1]), 9))
                        if k not in key: key[k] = len(V); V.append(p)
                        return key[k]
                    for p in [np.array([[0, 0], [1, 0], [1, 1], [0, 1.]])*z.L]+U:   # sides split where corners of other bodies lie on them
                        for a, b in zip(p, np.roll(p, -1, 0)):
                            c = [a, b]
                            if len(z.G) < len(z.M): d = b-a; L = np.hypot(*d); y = all_-a; t = y@d/L; c = all_[(abs(y[:, 0]*d[1]-y[:, 1]*d[0])/L < 1e-9) & (t > 1e-9) & (t < L-1e-9)]; c = [a, *c[np.argsort((c-a)@d)], b]
                            c = [node(q) for q in c]; S |= {(min(e), max(e)) for e in zip(c[:-1], c[1:]) if e[0] != e[1]}
                    V = np.array(V); S = np.array(sorted(S))
                    line = [np.diff(k) for k in z.R.k]; tiny = z.ws[-1]/2 if len(z.ws) > 1 else z.h/16
                    def size(a, b):
                        m = (a+b)/2; e = b-a; L = np.hypot(*e.T); o = L/(.7*z.h); tri = lambda c: np.repeat(c.reshape(-1, 3).min(1), 3)   # cells: the least of the triangle
                        for d in (0, 1): k = z.R.k[d]; c = np.min([line[d][np.clip(np.searchsorted(k, y[:, d], 'right')-1, 3, len(k)-5)] for y in (a*.98+b*.02, m, a*.02+b*.98)], 0); o = np.maximum(o, abs(e[:, d])/(1.2*tri(c)))
                        for G, p in zip(z.G, [G['poly'] for G in z.G]): f = lambda y: strform.segd(y, p); da, dm, db = f(a), f(m), f(b); o = np.maximum(o, np.maximum(abs(da-dm), abs(db-dm))*2/(np.minimum(np.minimum(da, db), dm)+tiny)); q = np.flatnonzero((dm < G['w']) | inpoly(m, p)); c = np.full(len(m), 1e9); c[q] = G['S'].cell((m[q]-G['mid'])@G['T']+G['mv']); o = np.maximum(o, L/(1.2*tri(c))); u, v = p-np.roll(p, 1, 0), np.roll(p, -1, 0)-p; K = p[abs(np.arctan2(u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0], (u*v).sum(1))) > .3]; o = np.maximum(o, L/(1.5*(np.min([np.hypot(*(m-c).T) for c in K], 0)+tiny))) if len(K) else o   # thin along faces, small only towards corners
                        return o/pk
                    z.x, z.wt, g, k = cutpoints(V, S, None, size, int(ng)); tag = np.full(len(g), -1)
                    for b, p in enumerate(U): tag[inpoly(g, p)] = b
                    z.tag = np.repeat(tag, k); z.npt = len(z.x)
        s.F = F_([dict(poly=b['poly'], mu=b['mu'], th=b['th']+look, K=None) for b in bodies], room, al, h=h, **o); s.x, s.wt, s.tag, s.N, s.rows = s.F.x, s.F.wt, s.F.tag, s.F.N, s.F.rows
class Lat:
    """R8LAT's form (LATF: its module) with its own functions, points, shares of the weights and helper term; laws, loads and solve are the march's"""
    def __init__(s, bodies, room, al, h, look=0., welds=(), ng=4, **o):
        import importlib, scene8; M = importlib.import_module(os.environ.get('LATF', 'latform')); P = [np.array(b['poly']) for b in bodies]
        S = scene8.Scene(dict(name='step', kind='dense', room=list(map(float, room)), rho=al, bodies=[dict(outline=p.tolist(), rest=p.tolist(), pose=dict(type='rigid', c=[0., 0.], th=0.), stiff='rigid' if b['mu'] is None else 1., rho=0.) for p, b in zip(P, bodies)], loads=[], welds=[list(w) for w in welds])); f = s.F = M.Form(S, h, ng=ng, **o); x, w, lab, own = f.points(); w = w.copy(); s.S = S; s.N = f.N
        def shares(q): G, Hs, r = f.rows(x[q], lab[q]); r = np.clip(r, 0, None); H = np.stack([r]+list(Hs)); return np.where(own[q] == -2, 1., H[np.maximum(own[q], -1)+1, np.arange(len(q))]/np.maximum(H.sum(0), 1e-300))      # -2: inside its body, no share
        w *= pmap(shares, np.arange(len(x)), 1500); k = np.argsort(np.floor(x[:, 0]*8)*1000+np.floor(x[:, 1]*8), kind='stable'); s.x, s.wt, s.tag = x[k], w[k], lab[k]
        g = np.zeros(f.N); g[:f.nr] = 1/f.h**2                       # its helper term: `lift` x what a whole function costs
        for k, b in enumerate(f.b): q = f.of[k]+4; z = [] if b.rigid else [b.cost/b.hb**2]; g[q:f.of[k+1]] = np.concatenate(z+[(f.h/b.hb)**2*b.cost]*len(b.lays))
        s.help = g*f.lift; s.off = np.flatnonzero(f.dead)
    def rows(s, X): X = np.asarray(X, float); G = s.F.rows(X, s.S.where(X))[0]; return [G[2], -G[1], G[4], G[5], -G[3], -G[4]]
FORMS = dict(str=Str, lat=Lat)
def minimum(f, al, mu, w, bodyload, lift=1e-13, block=4000, more=None):
    """least of: rubbing 2 mu |D|^2 + al |u - w|^2 + more; al, mu by tag; w: carried speeds at the points; bodyload(x, tag) -> list of force per area (points, 2); more(k, x, tag, r) -> (rows, wish): extra squares |rows c + wish|^2"""
    global ASM
    def one(q):
        x, wt, g = f.x[q], f.wt[q], f.tag[q]; r = f.rows(x); D = lambda v: sp.diags(np.sqrt(wt*v)); m, a = mu[g], al[g]; A = [D(2*m)@r[2], D(2*m)@r[5], D(m)@(r[3]+r[4]), D(a)@r[0], D(a)@r[1]]; F = []
        if w is not None: F.append(r[0].T@(wt*a*w[q, 0])+r[1].T@(wt*a*w[q, 1]))
        else: F.append(np.zeros(f.N))
        if more is not None:
            z = more(q, x, g, r, wt)
            if z is not None: A += z[0]; F[0] = F[0]-sum(a_.T@b_ for a_, b_ in zip(*z))
        for v in bodyload(x, g): v = v*wt[:, None]; F.append(r[0].T@v[:, 0]+r[1].T@v[:, 1])
        A = sp.vstack(A).tocsr(); return A.T@A, np.stack(F, 1)
    P = np.array_split(np.arange(len(f.x)), max(1, len(f.x)//block)); K = 0; F = 0
    if CORES > 1:
        ASM = one
        with mp.get_context('fork').Pool(CORES) as p:
            for a, b in p.imap_unordered(_asm, P): K = K+a; F = F+b
    else:
        for q in P: a, b = one(q); K = K+a; F = F+b
    K = K.toarray()
    if hasattr(f, 'help'): K[np.diag_indices(f.N)] += f.help; K[f.off] = 0; K[:, f.off] = 0
    dg = np.diag(K); lift = float(os.environ.get('LIFT', lift)); i = np.flatnonzero(dg > float(os.environ.get('DROP', 1e-26))*dg.max()); d = 1/np.sqrt(dg[i]); A = K[np.ix_(i, i)]*d[:, None]*d; b = d[:, None]*F[i]; I = np.diag_indices(len(i)); up = lift
    while True:
        M = A.copy(); M[I] += up
        try: L = la.cho_factor(M, lower=True, check_finite=False); break
        except la.LinAlgError: up *= 10
    z = la.cho_solve(L, b)
    for _ in range(6 if lift <= 1e-13 else 0): z += la.cho_solve(L, b-A@z)
    C = np.zeros_like(F); C[i] = d[:, None]*z; return C, F, dict(n=len(i), up=up/lift, res=float(abs(b-A@z).max()/max(abs(b).max(), 1e-300)))
def _asm(q): return ASM(q)
