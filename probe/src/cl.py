"""Carried lattices, plane. Each body owns a plain spline lattice in its own undeformed shape, carried by its map; potentials joined by shares.
solve(sc, h, old, **opt). sc: scene dict of mscene, room a box from (0, 0) with sides along the axes. A body may carry 'map': dict(kind='bend', k=curvature, c, th) with 'ref' = undeformed polygon."""
import math, numpy as np, scipy.linalg as sl
OPT = dict(L=3., L0=1., inf=1.5, prof=2, ridge=1e-13, nt=6, nd=6, oct=12, cort=5, nroom=5, lad=4., hb=.5, inner=1, wallk=1, bub=1, sub=.5, carry=1, lev=3, levo=0, levr=2.5, rcap=.5, fan=6, w0=.2, rm=0, lift=0, thin=0, off=(.37, .5))
# ---- numbers with first and second slopes in the room's x, y: (f, x, y, xx, xy, yy)
def mul(a, b): return np.stack([a[0]*b[0], a[1]*b[0]+a[0]*b[1], a[2]*b[0]+a[0]*b[2], a[3]*b[0]+2*a[1]*b[1]+a[0]*b[3], a[4]*b[0]+a[1]*b[2]+a[2]*b[1]+a[0]*b[4], a[5]*b[0]+2*a[2]*b[2]+a[0]*b[5]])
def fun(a, g0, g1, g2): return np.stack([g0, g1*a[1], g1*a[2], g2*a[1]**2+g1*a[3], g2*a[1]*a[2]+g1*a[4], g2*a[2]**2+g1*a[5]])
def inv(a): r = 1/a[0]; return fun(a, r, -r**2, 2*r**3)
def sqr(a): return mul(a, a)
def root(a): r = np.sqrt(a[0]); return fun(a, r, .5/r, -.25/r**3)
def con(c, a): o = np.zeros_like(a); o[0] = c; return o
def xy(X): o = np.zeros((2, 6, len(X))); o[0, 0], o[1, 0] = X.T; o[0, 1] = 1; o[1, 2] = 1; return o[0], o[1]
class Map:
    """room place -> own place. straight: turn and shift. bend: the middle line is an arc of curvature k; a strip keeps its middle length; along the thickness y -> radius chosen so that area is kept: exact for a sheet that keeps volume"""
    def __init__(s, b):
        m = b.get('map') or dict(k=0., c=[0., 0.], th=0.); s.k, s.c, s.th = m['k'], np.array(m['c'], float), m['th']; s.ref = np.array(b.get('ref') or b['poly'], float)
    def back(s, X):
        """own place as jets of the room place"""
        x, y = xy(X); c, d = math.cos(s.th), math.sin(s.th); p = c*x+d*y; q = -d*x+c*y; p[0] -= c*s.c[0]+d*s.c[1]; q[0] -= -d*s.c[0]+c*s.c[1]
        if abs(s.k) < 1e-12: return p, q
        # p = r sin t, q = 1/k - r cos t; own X1 = t/k, own Y: r^2 = 1/k^2 - 2 Y/k
        k = s.k; g = math.copysign(1., k); R = 1/abs(k); P = p; Q = R*con(np.ones(len(X)), p)-g*q; r2 = sqr(P)+sqr(Q); t = P[0]; w = np.arctan2(P[0], Q[0]); i = 1/r2[0]
        # slopes of the angle
        T = np.zeros_like(P); T[0] = w; dP, dQ = Q[0]*i, -P[0]*i; T[1:3] = dP*P[1:3]+dQ*Q[1:3]; a = -2*P[0]*Q[0]*i*i; bb = (P[0]**2-Q[0]**2)*i*i
        for n, (u, v) in enumerate(((1, 1), (1, 2), (2, 2))): T[3+n] = a*P[u]*P[v]+bb*(P[u]*Q[v]+Q[u]*P[v])-a*Q[u]*Q[v]+dP*P[3+n]+dQ*Q[3+n]
        Y = -.5*r2*abs(k); Y[0] += .5*R; return R*T, g*Y
    def forth(s, Z):
        p, q = np.asarray(Z, float).T; k = s.k
        if abs(k) > 1e-12: r = np.sqrt(np.maximum(1/k**2-2*q/k, 1e-12)); t = p*k; g = math.copysign(1., k); p, q = r*np.sin(abs(k)*p), (1/abs(k)-r*np.cos(t))*g
        c, d = math.cos(s.th), math.sin(s.th); return np.stack([c*p-d*q, d*p+c*q], 1)+s.c
def dist2(P, X, Y):
    """own places as jets -> 1/d^2 of a polygon's outline: half the integral of 1/r^3"""
    S = 0
    for a, b in zip(P, np.roll(P, -1, 0)):
        L = np.hypot(*(b-a)); t = (b-a)/L; n = np.array([t[1], -t[0]]); x1 = t[0]*X+t[1]*Y; x1[0] -= a@t; p = n[0]*X+n[1]*Y; p[0] -= a@n; x2 = x1.copy(); x2[0] -= L
        p2 = sqr(p); r1 = sqr(x1)+p2; r2 = sqr(x2)+p2; i1, i2 = inv(root(r1)), inv(root(r2)); c1, c2 = mul(x1, i1), mul(x2, i2)       # integral = (c1 - c2)/p^2
        o = np.zeros_like(X); same = c1[0]*c2[0] > .25
        k = ~same; o[:, k] = mul((c1-c2)[:, k], inv(p2[:, k]))
        k = same; o[:, k] = mul((inv(r2[:, k])-inv(r1[:, k])), inv((c1+c2)[:, k])); S = S+.5*o
    return S
def spl(u, n0):
    """quadratic B-splines on whole numbers: first index and three values with two slopes"""
    i = np.floor(u).astype(int); f = u-i; o = np.ones_like(f); return i-n0, np.stack([[.5*(1-f)**2, f-1, o], [.5+f-f*f, 1-2*f, -2*o], [.5*f*f, f, o]])
def knots(x, T):
    """quadratic splines on knots T (open ends), index of the first and values"""
    i = np.clip(np.searchsorted(T, x, 'right')-1, 0, len(T)-2); t = np.r_[T[0], T[0], T, T[-1], T[-1]]; k = i+2; V = np.zeros((3, 3, len(x)))
    for d in range(3):
        c = [np.zeros(len(x)) for _ in range(3)]; c[d][:] = 1                              # de Boor by hand, slopes from coefficients
        g = lambda j: t[k+j]
        a1 = c[0]; a2 = c[1]; a3 = c[2]; w1 = (x-g(-1))/(g(1)-g(-1)); w2 = (x-g(0))/(g(2)-g(0)); b1 = (1-w1)*a1+w1*a2; b2 = (1-w2)*a2+w2*a3; w = (x-g(0))/(g(1)-g(0))
        e1 = 2*(a2-a1)/(g(1)-g(-1)); e2 = 2*(a3-a2)/(g(2)-g(0)); V[d] = [(1-w)*b1+w*b2, (1-w)*e1+w*e2, (e2-e1)/(g(1)-g(0))]
    return i, V
def tens(X, Y, i, a, j, b, n):
    """nine products as jets; own places X, Y as jets"""
    A = np.stack([fun(X, *a[k]) for k in range(3)]); B = np.stack([fun(Y, *b[k]) for k in range(3)]); return np.stack([np.stack([(i+k)*n+j+l for l in range(3)], 1) for k in range(3)], 1).reshape(len(i), 9), np.stack([mul(A[k], B[l]) for k in range(3) for l in range(3)], 2)
class Form:
    def __init__(s, sc, h, **o):
        s.o = dict(OPT, **o); s.sc = sc; s.h = h; R = np.array(sc['room']); assert abs(R[0]).max() < 1e-12; s.W, s.H = R[2]; s.hb = s.o['hb']*h; s.b = sc['bodies']; s.nb = len(s.b); s.a = sc['a']; s.giv = sc['given']; s.map = [Map(b) for b in s.b]; s.L = s.o['L']*h
        ln = lambda m: sorted(l for l in [math.sqrt(m['mu']/(s.a*m['rho']+m['k']))*s.o['lad']**j for j in range(8)] if l < h/2) if m['mu'] and s.a*m['rho']+m['k'] > 0 else []
        s.lay = ln(sc['fluid']); s.lin = [ln(b['mat']) if s.o['inner'] else [] for b in s.b]
        def T(W):
            n = int(round(W/h)); u = list(np.linspace(0, W, n+1)); e = [l for l in s.lay if l < .5*W/n] if s.o['wallk'] else []; return np.array(sorted(u+e+[W-x for x in e]))
        s.T = T(s.W), T(s.H); s.n = [len(t)+1 for t in s.T]; s.col = {}; s.N = 0; at = lambda k, n: (s.col.__setitem__(k, s.N), setattr(s, 'N', s.N+n)); at('room', s.n[0]*s.n[1]); s.box = []; s.ty = []; s.fine = {}; s.off = []
        for i, b in enumerate(s.b):
            P = s.map[i].ref; e = s.L+(s.o['inf']+1)*s.hb; P = P if s.o['carry'] else np.array(b['poly']); lo = np.floor((P.min(0)-e)/s.hb-.013).astype(int)-3; hi = np.ceil((P.max(0)+e)/s.hb).astype(int)+4; m = hi-lo; s.box.append((lo, m))
            q = P[:, 1].max(); t_ = [0., q]                                          # look 'thin': own lines across follow the thickness, doubling outwards up to the own cell
            while t_[-1] < (hi[1]+1)*s.hb: t_.append(t_[-1]+min(s.hb, max(t_[-1]-q, q)))
            s.ty.append(np.r_[-np.array(t_[:0:-1]), t_]); ny = len(s.ty[i])+1 if s.o['thin'] else m[1]
            at(('own', i), 4 if b['mat']['mu'] is None else m[0]*ny)
            for p in range(s.o['prof']+len(s.lay)*(1+s.o['lift'])): at(('out', i, p), m[0]*m[1])
            for p in range(len(s.lin[i])): at(('in', i, p), m[0]*m[1])
            for v in range(1, max(s.o['lev'], s.o['levo'])+1):
                f = s.hb/2**v; q = np.arange(m[0]*2**v+6)[:, None], np.arange(m[1]*2**v+6)[None]; X0 = s.lat0(i, v); c = np.stack(np.broadcast_arrays((q[0]+1.5)*f+X0[0], (q[1]+1.5)*f+X0[1]), 2); s.fine[i, v] = dict(n=c.shape[1], x0=X0, f=f)
                for kind, sh in (('own', 0.), ('out', s.o['inf']*s.hb)):
                    if kind == 'own' and (v > s.o['lev'] or b['mat']['mu'] is None) or kind == 'out' and v > s.o['levo']: continue
                    if kind == 'own': near = min_d(c, P) < s.o['levr']*f
                    else: near = min_d(c, P) < s.o['levr']*f+sh
                    for p in range(1 if kind == 'own' else s.o['prof']): at((kind+'f', i, v, p), c.shape[0]*c.shape[1]); s.off += [(s.col[kind+'f', i, v, p], ~near.ravel())]
            if s.o['rm'] and b['mat']['mu'] is not None: at(('rm', i), 4)
            if s.o['bub'] and b['mat']['mu'] is not None: at(('bub', i), m[0]*m[1])
        g = np.arange(s.n[0])[:, None]*s.n[1]+np.arange(s.n[1])[None]; dead = np.ones_like(g, bool); dead[2:-2, 2:-2] = False; s.dead = np.zeros(s.N, bool); s.dead[g[dead]] = True
        for c, z in s.off: s.dead[c:c+len(z)] = z
        al = ~s.dead; s.new = np.where(al, np.cumsum(al), 0); s.N = int(al.sum())+1; s.dead = np.zeros(s.N, bool); s.dead[0] = True                # only living functions get a place; 0 = nothing
    def lat0(s, i, v): lo, m = s.box[i]; return ((lo[0]-s.o['off'][0])*s.hb, (lo[1]-s.o['off'][1])*s.hb)
    def lattf(s, i, v, X, Y):
        L = s.fine[i, v]; X, Y = X/L['f'], Y/L['f']; X[0] -= L['x0'][0]/L['f']; Y[0] -= L['x0'][1]/L['f']; a = spl(X[0], 0); b = spl(Y[0], 0); return tens(X, Y, a[0]-2, a[1], b[0]-2, b[1], L['n'])
    def lown(s, i, X, Y):
        if not s.o['thin']: return s.latt(i, X, Y)
        lo, m = s.box[i]; x = X/s.hb; x[0] += s.o['off'][0]; a = spl(x[0], lo[0]); T = s.ty[i]; j, b = knots(np.clip(Y[0], T[0], T[-1]), T); return tens(x, Y, a[0]-2, a[1], j, b, len(T)+1)
    def latt(s, i, X, Y, shift=None):
        lo, m = s.box[i]; X, Y = X/s.hb, Y/s.hb; X[0] += s.o['off'][0]; Y[0] += s.o['off'][1]; a = spl(X[0], lo[0]); b = spl(Y[0], lo[1]); return tens(X, Y, a[0]-2, a[1], b[0]-2, b[1], m[1])
    def shares(s, X):
        """everything that depends on the place: own places, distances, shares; X outside all bodies"""
        n = len(X); own = [m.back(X) for m in s.map]; D = []; E = []
        one = np.zeros((6, n)); one[0] = 1; e0 = one/(s.o['L0']*s.h); S1 = e0.copy()
        for i, m in enumerate(s.map):
            q = dist2(m.ref, *own[i]); d = inv(root(q)); t = one-d/s.L; far = t[0] <= 0; t[:, far] = 0; e = mul(root(q), sqr(t)); D.append(d); E.append(e); S1 = S1+e
        x, y = xy(X); wl = []                                                      # still walls take part in the shares; the room's functions, still there, fill the walls' part
        for q in (x, con(np.full(n, s.W), x)-x, y, con(np.full(n, s.H), y)-y):
            t = one-q/s.L; t[:, t[0] <= 0] = 0; e = mul(inv(q), sqr(t)); wl.append(e); S1 = S1+e
        r = inv(S1); wl = [mul(e, r) for e in wl]; sh = [mul(e0, r)]+[mul(e, r) for e in E]; C = [3*sqr(x)-2*mul(x, sqr(x)) for x in sh]; w = sum(3*sqr(x)-2*mul(x, sqr(x)) for x in wl); C[0] = C[0]+w; t = inv(sum(C)); return own, D, E, sh, [mul(c, t) for c in C], r
    def split(s, D, x, y):
        e = [np.full(len(x), s.o['w0']/s.h)]+[1/d[0]*np.maximum(1-d[0]/s.L, 0)**2 for d in D]; t = sum(e); wl = [np.maximum(1/q-1/s.L, 0)*np.maximum(1-q/s.L, 0) for q in (x, s.W-x, y, s.H-y)]; t = t+sum(wl); S = lambda q: q*q*(3-2*q); c = [S(q/t) for q in e]; c[0] = c[0]+sum(S(q/t) for q in wl); t = sum(c); return [q/t for q in c]
    def cols(s, X, where):
        """index (n, m) and jets (6, n, m) of all functions at places X of stuff where (0 fluid, i+1 body)"""
        ix, J = [], []
        if where:
            i = where-1; own = s.map[i].back(X); pl = own if s.o['carry'] else xy(X)
            if s.b[i]['mat']['mu'] is None: s.rig(i, X, None, ix, J)
            else:
                k, B = s.lown(i, *pl); ix.append(k+s.col[('own', i)]); J.append(B); k, B = s.latt(i, *pl)
                for v in range(1, s.o['lev']+1): kf, Bf = s.lattf(i, v, *pl); ix.append(kf+s.col['ownf', i, v, 0]); J.append(Bf)
                if s.o['rm']: s.rig(i, X, None, ix, J)
                if s.lin[i]:
                    d = inv(root(dist2(s.map[i].ref, *own)))
                    for p, l in enumerate(s.lin[i]): e = np.exp(-d[0]/l); f = fun(d, d[0]-l*(1-e), 1-e, e/l); ix.append(k+s.col[('in', i, p)]); J.append(mul(f[:, :, None], B))
                if s.o['bub']: q = inv(dist2(s.map[i].ref, *own)); ix.append(k+s.col[('bub', i)]); J.append(mul(q[:, :, None], B))
        else:
            own, D, E, sh, C, r = s.shares(X); x, y = xy(X); a, A = knots(X[:, 0], s.T[0]); b, B = knots(X[:, 1], s.T[1]); k, V = tens(x, y, a, A, b, B, s.n[1]); ix.append(k); J.append(mul(C[0][:, :, None], V)); s.part = s.split(D, x[0], y[0])
            for i in range(s.nb):
                on = E[i][0] > 0; Ci = C[i+1]
                if not on.any(): continue
                if s.b[i]['mat']['mu'] is None: s.rig(i, X, Ci, ix, J)
                else: k, V = s.lown(i, *(own[i] if s.o['carry'] else (x, y))); ix.append(np.where(on[:, None], k+s.col[('own', i)], 0)); J.append(mul(Ci[:, :, None], V)*on[:, None])
                if s.b[i]['mat']['mu'] is not None:
                    if s.o['rm']: s.rig(i, X, Ci, ix, J)
                    for v in range(1, s.o['lev']+1): kf, Vf = s.lattf(i, v, *(own[i] if s.o['carry'] else (x, y))); ix.append(np.where(on[:, None], kf+s.col['ownf', i, v, 0], 0)); J.append(mul(Ci[:, :, None], Vf)*on[:, None])
                # opened-up place: own place pushed out along the slope of the distance
                Q = dist2g(s.map[i].ref, own[i]); pl = own[i] if s.o['carry'] else (x, y); Z = [pl[c]+s.o['inf']*s.hb*Q[c] for c in (0, 1)]; k, V = s.latt(i, *Z); lo, m = s.box[i]; k = np.clip(k, 0, m[0]*m[1]-1); one = con(np.ones(len(X)), r); q = mul(mul(sh[i+1], one-sh[i+1]), r)
                P = [q, mul(q, sh[i+1]), mul(q, sqr(sh[i+1])), mul(q, mul(sqr(sh[i+1]), sh[i+1]))][:s.o['prof']]
                for v in range(1, s.o['levo']+1):
                    kf, Vf = s.lattf(i, v, *Z); L_ = s.fine[i, v]; top = L_['n']*(m[0]*2**v+6)-1
                    for p, f in enumerate(P): ix.append(np.where(on[:, None], np.clip(kf, 0, top)+s.col['outf', i, v, p], 0)); J.append(mul(f[:, :, None], Vf)*on[:, None])
                for l in s.lay: d = D[i]; e = np.exp(-d[0]/l); P.append(mul(fun(d, d[0]-l*(1-e), 1-e, e/l), Ci))
                if s.o['lift']:
                    for l in s.lay: d = D[i]; z = d[0]/l; e = np.exp(-z); P.append(mul(fun(d, 1-e*(1+z), z*e/l, (1-z)*e/l**2), Ci))
                for p, f in enumerate(P): ix.append(np.where(on[:, None], k+s.col[('out', i, p)], 0)); J.append(mul(f[:, :, None], V)*on[:, None])
        ix = s.new[np.concatenate(ix, 1)]; J = np.concatenate(J, 2); return ix, J*(ix > 0)
    def rig(s, i, X, C, ix, J):
        c = cen(np.array(s.b[i]['poly'])); x, y = xy(X); x[0] -= c[0]; y[0] -= c[1]; o = np.stack([con(np.ones(len(X)), x), y, -x, -.5*(sqr(x)+sqr(y))], 2); J.append(o if C is None else mul(C[:, :, None], o)); ix.append(np.tile(s.col[('own' if s.b[i]['mat']['mu'] is None else 'rm', i)]+np.arange(4), (len(X), 1)))
    # ---- points: inside each body on its own shape; round it in columns that halve towards the face and the corners; the room's lattice for the rest
    def points(s):
        o = s.o; g = np.polynomial.legendre.leggauss; out = []; s.cnt = {}
        def grade(L, k, r=.5): return L*np.r_[0, r**np.arange(k, -1, -1)]
        def gl(T, n): x, w = g(n); a, b = np.asarray(T[:-1]), np.asarray(T[1:]); return ((a+b)/2+np.outer(x, (b-a)/2)).T.ravel(), (np.outer(w, (b-a)/2)).T.ravel()
        def two(L, k, m): e = grade(L/2, k); t = np.r_[e, (L-e[::-1])[1:]]; f = [t[0]]; [f.extend(np.linspace(a, b, max(1, int(np.ceil((b-a)/m-1e-9)))+1)[1:]) for a, b in zip(t[:-1], t[1:])]; return np.array(f)
        gap = 1.
        for i in range(s.nb):
            for j in range(s.nb):
                if i != j: gap = min(gap, gapof(np.array(s.b[i]['poly']), np.array(s.b[j]['poly'])))
        s.gap = gap; o = dict(o, oct=max(o['oct'], int(np.ceil(np.log2(2*s.L/max(gap, 1e-7))))))
        for i, b in enumerate(s.b):
            P = s.map[i].ref; e = np.roll(P, -1, 0)-P; Ls = np.hypot(*e.T); t = e/Ls[:, None]; n = np.stack([t[:, 1], -t[:, 0]], 1); assert len(P) == 4                  # tests: bars
            kin = 0 if not s.lin[i] else max(0, int(np.ceil(np.log2(Ls.min()/2/min(s.lin[i]))))); kc = lambda L: max(0, int(np.ceil(np.log2(L/s.hb*2**max(s.o['lev'], s.o['levo']))))); u, wu = gl(two(Ls[0], max(2, kin, kc(Ls[0])), .5*s.hb), 4); v, wv = gl(two(Ls[1], max(kin, kc(Ls[1])), .5*s.hb), 4); Z = P[0]+np.repeat(u, len(v))[:, None]*t[0]+np.tile(v, len(u))[:, None]*t[1]; out.append((i+1, s.map[i].forth(Z), np.outer(wu, wv).ravel(), None))      # the map keeps area
            t_ = np.unique(np.r_[grade(s.L, o['oct']), s.L*.75]); z_ = [t_[0]]; [z_.extend(np.linspace(a_, b_, max(1, int(np.ceil((b_-a_)/(o['rcap']*s.hb)-1e-9)))+1)[1:]) for a_, b_ in zip(t_[:-1], t_[1:])]; r, wr = gl(np.array(z_), o['nd'])
            for k in range(4):
                u, wu = gl(two(Ls[k], o['cort'], .5*s.hb), o['nt']); Z = P[k]+np.repeat(u, len(r))[:, None]*t[k]+np.tile(r, len(u))[:, None]*n[k]; out.append((0, s.map[i].forth(Z), np.outer(wu, wr).ravel(), i))
                x, w = gl(np.linspace(0, math.pi/2, o['fan']+1), 5); a0 = math.atan2(*n[k-1][::-1]); z = np.repeat(a0+x, len(r)); q = np.tile(r, len(x)); Z = P[k]+q[:, None]*np.stack([np.cos(z), np.sin(z)], 1); out.append((0, s.map[i].forth(Z), np.outer(w, wr*r).ravel(), i))
        def cells(T): d = T[1]*.5**np.arange(1, 5); t = np.unique(np.r_[T, d, T[-1]-d]); f = [t[:1]]; [f.append(np.linspace(a, b, max(1, int(np.ceil((b-a)/(s.o['sub']*s.hb)-1e-9)))+1)[1:]) for a, b in zip(t[:-1], t[1:])]; return np.concatenate(f)
        x, wx = gl(cells(s.T[0]), o['nroom']); y, wy = gl(cells(s.T[1]), o['nroom']); out.append((0, np.stack([np.repeat(x, len(y)), np.tile(y, len(x))], 1), np.outer(wx, wy).ravel(), -1)); return out
    def solve(s, old=None):
        sc = s.sc; N = s.N; K = np.zeros((N, N)); m = len(sc['loads']); F = np.zeros((N, m+1)); rw = np.zeros(N); s.npt = 0; s.work = 0; from scipy.sparse import csr_matrix; s.store = []
        for where, X, w, who in s.points():
            if not where:
                ok = (X[:, 0] > 0) & (X[:, 0] < s.W) & (X[:, 1] > 0) & (X[:, 1] < s.H)
                for m_ in s.map: ok &= ~inp(X, m_)
                X, w = X[ok], w[ok]
            M = sc['fluid'] if not where else s.b[where-1]['mat']; hard = where and M['mu'] is None; told = where and s.giv[where-1] is not None
            for q in range(0, len(X), 20000):
                x, W = X[q:q+20000], w[q:q+20000]
                if not where: ix, J = s.cols(x, 0); p = s.part[who+1]; W = W*p; ok = W > 0; ix, J, x, W = ix[ok], J[:, ok], x[ok], W[ok]
                else: ix, J = s.cols(x, where)
                if not len(x): continue
                n, c = ix.shape; s.npt += n; s.work += n*c*c; rows = []; mk = lambda A: csr_matrix((A.ravel(), ix.ravel(), np.arange(n+1)*c), (n, N))
                if not hard: q_ = np.sqrt(W*M['mu'])[:, None]; rows += [mk(2*J[4]*q_), mk((J[5]-J[3])*q_)]
                ar = 0. if told else s.a*M['rho']; dr = ar+(0 if hard else M['k'])
                if dr: q_ = np.sqrt(W*dr)[:, None]; rows += [mk(J[2]*q_), mk(J[1]*q_)]
                for A in rows: K += (A.T@A).toarray()
                lf = lambda f: np.bincount(ix.ravel(), ((J[2]*f[:, :1]-J[1]*f[:, 1:])*W[:, None]).ravel(), N)
                if where:
                    for c_, l in enumerate(sc['loads']):
                        if l['body'] == where-1: F[:, c_] += lf(force(l, x))
                    for l in sc['drive']:
                        if l['body'] == where-1: F[:, m] += lf(force(l, x))
                if ar and old is not None: rw += lf(ar*old.flow(x)[-1])
        F[:, m] += rw; x0 = np.zeros(N); fix = s.dead.copy()
        for i in range(s.nb):
            if s.giv[i] is not None: c = s.new[s.col[('own', i)]]; x0[c+1:c+4] = s.giv[i]; fix[c+1:c+4] = True
        fr = np.flatnonzero(~fix); F[:, m] -= K@x0; k = K[np.ix_(fr, fr)]; d = np.diag(k).copy(); ok = d > 1e-32*d.max(); fr = fr[ok]; k = k[np.ix_(ok, ok)]; q = 1/np.sqrt(d[ok]); A = k*q*q[:, None]; b = F[fr]*q[:, None]; c = sl.cho_factor(A+s.o['ridge']*np.eye(len(q)), lower=True); z = sl.cho_solve(c, b)
        for _ in range(2): z += sl.cho_solve(c, b-A@z)
        Z = np.zeros((N, m+1)); Z[fr] = q[:, None]*z; Z[:, m] += x0; s.Z = Z; F[:, m] += K@x0; s.P = F[:, :m].T@Z[:, :m]; zz = Z[:, m]; s.W_ = float(zz@(K@zz)-zz@rw); s.F = np.zeros((s.nb, 3)); r = K@zz-F[:, m]
        for i in range(s.nb):
            if s.giv[i] is not None: c = s.new[s.col[('own', i)]]; s.F[i] = r[c+1:c+4]
        s.info = dict(unknowns=len(fr), points=s.npt, list=round(math.sqrt(s.work/s.npt), 1), stored=int(np.count_nonzero(np.triu(k)))); s.warn = False; s.mark = 0; s.K = K; return s
    def flow(s, X):
        X = np.asarray(X, float); o = np.zeros((s.Z.shape[1], len(X), 2)); wh = np.zeros(len(X), int)
        for i, m in enumerate(s.map): wh[inp(X, m)] = i+1
        for k in range(s.nb+1):
            j = np.flatnonzero(wh == k)
            for q in range(0, len(j), 20000): p = j[q:q+20000]; ix, J = s.cols(X[p], k); o[:, p, 0] = np.einsum('nm,nmj->jn', J[2], s.Z[ix]); o[:, p, 1] = -np.einsum('nm,nmj->jn', J[1], s.Z[ix])
        return o
def dist2g(P, own):
    """direction out of the body (slope of the distance in the own frame) as jets of the room place: weighted mean of the way to the outline, no nearest side"""
    X, Y = own; S = [0, 0]; T = 0
    for a, b in zip(P, np.roll(P, -1, 0)):
        L = np.hypot(*(b-a)); t = (b-a)/L; n = np.array([t[1], -t[0]]); x1 = t[0]*X+t[1]*Y; x1[0] -= a@t; p = n[0]*X+n[1]*Y; p[0] -= a@n; x2 = x1.copy(); x2[0] -= L; p2 = sqr(p); i1, i2 = inv(root(sqr(x1)+p2)), inv(root(sqr(x2)+p2)); c1, c2 = mul(x1, i1), mul(x2, i2); o = np.zeros_like(X); same = c1[0]*c2[0] > .25; k = ~same
        o[:, k] = mul((c1-c2)[:, k], inv(p2[:, k])); k = same; o[:, k] = mul((sqr(i2[:, k])-sqr(i1[:, k])), inv((c1+c2)[:, k]))
        A = mul(p, o); B = i2-i1                                                   # integrals of p/r^3 and of -x/r^3 along the side
        for c in (0, 1): S[c] = S[c]+n[c]*A+t[c]*B*(1.)
    q = inv(root(sqr(S[0])+sqr(S[1]))); return mul(S[0], q), mul(S[1], q)
def force(l, X):
    if 'fun' in l: return l['fun'](X)
    y = X-np.array(l['c']); return np.array(l['f0'])+y@np.array(l['A']).T
def min_d(c, P): return np.min([np.hypot(c[..., 0]-p[0], c[..., 1]-p[1]) for p in P], 0)
def gapof(P, Q):
    g = 1e9
    for A, B in ((P, Q), (Q, P)):
        for a, b in zip(B, np.roll(B, -1, 0)): t = np.clip((A-a)@(b-a)/((b-a)@(b-a)), 0, 1); g = min(g, np.hypot(*(A-a-t[:, None]*(b-a)).T).min())
    return g
def cen(P): q = np.roll(P, -1, 0); c = P[:, 0]*q[:, 1]-P[:, 1]*q[:, 0]; return ((P+q)*c[:, None]).sum(0)/(3*c.sum())
def inp(X, m):
    a, b = m.back(X); P = m.ref; o = np.ones(len(X), bool)
    for u, v in zip(P, np.roll(P, -1, 0)): d = v-u; o &= d[0]*(b[0]-u[1])-d[1]*(a[0]-u[0]) >= 0
    return o
def solve(sc, h=1., off=None, old=None, **o): return Form(sc, h, **o).solve(old)
