"""two.py: second code for form 1 in the plane, written from its written rules only (no line of the builder's code used).
solve(S, cell, ...) -> dict, the test seat's interface. Points: Gauss on fitted triangles (the builder: rays). psi's jets: rows 0 f, 1 x, 2 y, 3 xx, 4 xy, 5 yy.
Not covered: squeezable bodies."""
import time, numpy as np, scipy.sparse as sp
from math import comb
import fem8
DEF = dict(W=2., hb=.5, l1=.25, lift=1e-8, slot=5., circ=2., gap=2., lev=8, ng=5, most=.25, scale=2, tri=3., disc=0, reach=0., fine=1., face=1, water=0, union=0)
# ---------------------------------------------------------------- jets
def mul(a, b): return np.stack([a[0]*b[0], a[1]*b[0]+a[0]*b[1], a[2]*b[0]+a[0]*b[2], a[3]*b[0]+2*a[1]*b[1]+a[0]*b[3], a[4]*b[0]+a[1]*b[2]+a[2]*b[1]+a[0]*b[4], a[5]*b[0]+2*a[2]*b[2]+a[0]*b[5]])
def fun(a, f, f1, f2): return np.stack([f, f1*a[1], f1*a[2], f1*a[3]+f2*a[1]**2, f1*a[4]+f2*a[1]*a[2], f1*a[5]+f2*a[2]**2])
def con(c, n): o = np.zeros((6, n)); o[0] = c; return o
def line(x, a, n): o = np.zeros((6, len(x))); o[0] = (x-a)@n; o[1], o[2] = n; return o      # distance to a straight wall
# ---------------------------------------------------------------- smooth mean distance: 1/d^3 = (2/pi) sum of int ds/r^4
def Jn(p, a, b):
    """int_a^b ds/(p^2+s^2)^n, n = 2, 3, 4"""
    q = p*p; near = (a*b <= 0) | (q > .04*np.minimum(a*a, b*b)); o = np.zeros((3,)+p.shape)
    P, A, B, Q = p[near], a[near], b[near], q[near]; P = np.maximum(abs(P), 1e-300); ra, rb = Q+A*A, Q+B*B; J = (np.arctan2(B, P)-np.arctan2(A, P))/P
    for n in (1, 2, 3):
        J = (B/rb**n-A/ra**n)/(2*n*Q)+(2*n-1)/(2*n*Q)*J; o[n-1][near] = J
    f = ~near; A, B, Q = a[f], b[f], q[f]
    for n in (2, 3, 4):
        s = 0.; m = 2*n-1; ia, ib = 1/A, 1/B
        for k in range(14): s = s+(-1)**k*comb(n+k-1, k)*Q**k*(ia**(m+2*k)-ib**(m+2*k))/(m+2*k)
        o[n-2][f] = s
    return o
def mean(x, P):
    N = len(x); o = np.zeros((6, N)); e = np.roll(P, -1, 0)-P; L = np.hypot(*e.T); t = e/L[:, None]; k = max(1, 400000//len(P))
    for i in range(0, N, k):
        y = x[i:i+k]; r = P[None]-y[:, None]; a = (r*t).sum(2); b = a+L; p = r[..., 0]*-t[:, 1]+r[..., 1]*t[:, 0]           # foot along the side, signed way across
        p = np.where(abs(p) < 1e-13, 1e-13, p); J = Jn(p, a, b); ga, gb = 1/(p*p+a*a)**2, 1/(p*p+b*b)**2
        # moving the point by (dt, dn): a -> a - dt, p -> p - dn
        It, Ip = -(gb-ga), 4*p*J[1]; dga, dgb = -4*a*ga/(p*p+a*a), -4*b*gb/(p*p+b*b); Itt = dgb-dga; Ipp = -4*J[1]+24*p*p*J[2]; Itp = -4*p*(gb/(p*p+b*b)-ga/(p*p+a*a))
        n = np.stack([-t[:, 1], t[:, 0]], 1); c = 2/np.pi
        o[0, i:i+k] = c*J[0].sum(1); o[1, i:i+k] = c*(It@t[:, 0]+Ip@n[:, 0]); o[2, i:i+k] = c*(It@t[:, 1]+Ip@n[:, 1])
        for m, (u, v) in ((3, (0, 0)), (4, (0, 1)), (5, (1, 1))): o[m, i:i+k] = c*(Itt@(t[:, u]*t[:, v])+Ipp@(n[:, u]*n[:, v])+Itp@(t[:, u]*n[:, v]+t[:, v]*n[:, u]))
    I = o[0]; return fun(o, I**(-1/3), -1/3*I**(-4/3), 4/9*I**(-7/3))
# ---------------------------------------------------------------- the measure
def share(d, e): q = d+e; r = mul(d, fun(q, 1/q[0], -1/q[0]**2, 2/q[0]**3)); return fun(r, r[0]**4, 4*r[0]**3, 12*r[0]**2)       # (d/(d+e))^4
def both(a, b): return a+b-mul(a, b)               # s^4 of two limits together: 1 - (1 - a)(1 - b), without loss of digits near the face
def fade(s): return fun(s, 1-3*s[0]**2+2*s[0]**3, -6*s[0]+6*s[0]**2, -6+12*s[0])
def back(Z): q = np.maximum(Z[0], 1e-60); return fun(Z, q**.25, .25*q**-.75, -.1875*q**-1.75)
# ---------------------------------------------------------------- cubic splines
def spline(k, x):
    """k: knots (n + 4 functions' ends), any spacing; -> first function, values (4, n), slopes, second slopes"""
    i = np.clip(np.searchsorted(k, x, 'right')-1, 3, len(k)-5); n = len(x); B = [np.ones((1, n))]
    def up(N, p):
        o = np.zeros((p+1, n))
        for j in range(p): l, r = k[i+j+1-p], k[i+j+1]; w = N[j]/(r-l); o[j] += w*(r-x); o[j+1] += w*(x-l)
        return o
    def dn(N, p):                                  # slope of degree p from degree p - 1
        o = np.zeros((p+1, n))
        for j in range(p): l, r = k[i+j+1-p], k[i+j+1]; w = p*N[j]/(r-l); o[j] -= w; o[j+1] += w
        return o
    N1 = up(B[0], 1); N2 = up(N1, 2); N3 = up(N2, 3)
    d1 = dn(N2, 3); D2 = np.zeros((3, n))
    for j in range(2): l, r = k[i+j-1], k[i+j+1]; w = 2*N1[j]/(r-l); D2[j] -= w; D2[j+1] += w
    return i-3, N3, d1, dn(D2, 3)
class Lattice:
    def __init__(s, kx, ky): s.kx, s.ky, s.nx, s.ny = kx, ky, len(kx)-4, len(ky)-4
    def rows(s, x):                                # -> ids (16, n), jets (6, 16, n)
        i, *a = spline(s.kx, x[:, 0]); j, *b = spline(s.ky, x[:, 1]); f = lambda u, v: (u[:, None]*v[None]).reshape(16, -1); ids = ((i+np.arange(4)[:, None])[:, None]*s.ny+(j+np.arange(4)[:, None])[None]).reshape(16, -1); return ids, np.stack([f(a[0], b[0]), f(a[1], b[0]), f(a[0], b[1]), f(a[2], b[0]), f(a[1], b[1]), f(a[0], b[2])])
def even(c, lo, hi): a, b = int(np.floor(lo/c))-4, int(np.ceil(hi/c))+4; return c*np.arange(a, b+1)
# ---------------------------------------------------------------- how small a body's cell must be, at places on its outline
def samples(P, h, fine):
    e = np.roll(P, -1, 0)-P; L = np.hypot(*e.T); t = e/L[:, None]; T = np.arctan2(t[:, 0]*np.roll(t, -1, 0)[:, 1]-t[:, 1]*np.roll(t, -1, 0)[:, 0], (t*np.roll(t, -1, 0)).sum(1)); X, N, G = [], [], []; sharp = abs(T) > .1; run = np.r_[0, np.cumsum(sharp)[:-1]]; run[run == run.max()] = run[0] if not sharp[-1] else run.max()
    for i in range(len(P)):
        a, b = sharp[i-1], sharp[i]; m = max(1, int(np.ceil(L[i]/(h/16)))); q = (np.arange(m)+.5)/m*L[i]; g = L[i]/2*.75**np.arange(0, 60); g = g[g > 1e-3*h]; q = np.unique(np.r_[q, g, L[i]-g]); X.append(P[i]+q[:, None]*t[i]); N.append(np.tile([t[i, 1], -t[i, 0]], (len(q), 1))); G.append(np.full(len(q), i))
    return np.concatenate(X), np.concatenate(N), np.concatenate(G)
def touching(X, N, sg, only=False, pool=None):                            # width of the largest circle that touches the outline at X on the side sg*N, and whether the two faces look at each other
    w, look = np.full(len(X), 99.), np.zeros(len(X), bool)
    X1, N1 = (X, N) if pool is None else pool
    for i in range(0, len(X), 800):
        r = X1[None]-X[i:i+800, None]; c = sg*(r*N[i:i+800, None]).sum(2); q = (r*r).sum(2); d = np.where(c > 1e-3*np.sqrt(q)+1e-12, q/np.where(c > 0, c, 1), 99.); d = np.where(N[i:i+800]@N1.T < -1e-6, d, 99.) if only else d; j = d.argmin(1); k = np.arange(len(j)); w[i:i+800] = d[k, j]; look[i:i+800] = (N[i:i+800]*N1[j]).sum(1) < -1e-6
    return w, look
class Form:
    def __init__(s, S, h, own=1., lift=1., **k):
        s.S, s.h = S, h; o = s.o = {**DEF, **k}; s.eps = o['lift']*lift; s.hb = o['hb']*h*own; al = S.rho0; s.Ls = [o['l1']*h]
        if al: l = al**-.5; m = [l*4**i for i in range(9) if l*4**i < o['l1']*h*.999]; s.Ls = m+s.Ls
        s.lmin = min(s.Ls); s.B = S.bodies; s.nb = len(s.B); s.welded = {tuple(sorted(w)) for w in S.welds}; s.first = {}
        for i, j in s.welded: a, b = (i, j) if s.B[i].stiff >= s.B[j].stiff else (j, i); s.first.setdefault(b, []).append(a)
        s.demand()
    def demand(s):
        o, h = s.o, s.h; s.need = []; f = h if o['scale'] else 1.
        for i, b in enumerate(s.B):
            X, N, G = samples(b.outline, h, s.lmin); e_ = np.roll(b.outline, -1, 0)-b.outline; sd = np.stack([e_[:, 1], -e_[:, 0]], 1)/np.hypot(*e_.T)[:, None]; c = np.full(len(X), 99.); lim = np.zeros(len(X)); wi, li = touching(X, N, -1.); wo, lo = touching(X, N, 1.); top = o['lev']; fl = int(np.floor(np.log2(s.hb/(s.lmin*(f if o['scale'] > 1 else 1.)))+1e-9)); L = lambda c: np.clip(np.ceil(np.log2(s.hb/np.maximum(c, 1e-9))-1e-9), 0, top)
            lev = np.where(li, L(o['circ']*wi*f), np.minimum(L(o['circ']*wi*f), max(fl, 0))); lev = np.maximum(lev, np.where(lo, L(wo*f/o['slot']), np.minimum(L(o['circ']*wo*f), max(fl, 0)))); lev = np.maximum(lev, L(np.where(wo < 9, wo, 99.)*f/o['slot'])) if o['water'] else lev; 
            if o['union']:                         # joined bodies: the circle in the water touches the joined body's outline, whoever owns the face
                mates = [j for j in range(s.nb) if tuple(sorted((i, j))) in s.welded]
                if mates: q = [samples(s.B[j].outline, h, s.lmin) for j in mates]; w2 = touching(X, N, 1., pool=(np.concatenate([v[0] for v in q]), np.concatenate([v[1] for v in q])))[0]; free = np.min([fem8.segdist(X, s.B[j].outline) for j in mates], 0) > 1e-9; lev = np.maximum(lev, np.where(free & (w2 < 9), L(w2*f/o['slot']), 0))
            g = np.min([X[:, 0], X[:, 1], s.S.room[0]-X[:, 0], s.S.room[1]-X[:, 1]], 0)
            for j, z in enumerate(s.B):
                if j != i and tuple(sorted((i, j))) not in s.welded: g = np.minimum(g, fem8.segdist(X, z.outline))
            if o['face']: wf, lf = touching(X, N, 1., True); lev = np.maximum(lev, np.where(lf & (wf < 9), L(wf*f/o['slot']), 0))
            lev = np.maximum(lev, L(np.sqrt(2*g*h)/o['gap'])); lev = lev.astype(int); X0 = X
            for _ in range(12):                    # places on one side no further apart than the cell asked for there
                k = np.flatnonzero((G[1:] == G[:-1]) & (np.hypot(*(X[1:]-X[:-1]).T) > s.o['fine']*s.hb/2.**np.maximum(lev[1:], lev[:-1])))
                if not len(k): break
                X, lev, G = np.insert(X, k+1, (X[k]+X[k+1])/2, 0), np.insert(lev, k+1, np.maximum(lev[k], lev[k+1])), np.insert(G, k+1, G[k])
            if o['disc']:                          # the cell of a slot is asked for in the whole circle that touches both banks, not only on the banks
                N = sd[G]; wo, lo = touching(X, N, 1.); k = np.flatnonzero(lo & (wo < 9)); lk = L(wo*f/o['slot']).astype(int)[k]; a = 2*np.pi*np.arange(8)/8; c = X[k]+N[k]*wo[k, None]/2
                Q = [c]+[c+wo[k, None]/2*r*np.array([np.cos(z), np.sin(z)]) for r in (.5, 1.) for z in a]; X = np.concatenate([X]+Q); lev = np.concatenate([lev]+[lk]*len(Q))
            s.need.append((X, lev))
    def measure(s, x, lab):
        """-> for each body: H, [P_j], both already with the joined body's factor"""
        n = len(x); W = s.o['W']*s.h; R = s.S.room; walls = [line(x, np.zeros(2), np.array([1., 0])), line(x, np.zeros(2), np.array([0, 1.])), line(x, R, np.array([-1., 0])), line(x, R, np.array([0, -1.]))]; D = []
        for i, b in enumerate(s.B): d = np.zeros((6, n)); k = np.flatnonzero(lab != i); d[:, k] = mean(x[k], b.outline) if len(k) else 0; D.append(d)
        s.D = D; Hs, Ps = [], []
        for i in range(s.nb):
            H = np.zeros((6, n)); H[0, lab == i] = 1; P = [np.zeros((6, n)) for _ in s.Ls]; join = [j for j in range(s.nb) if tuple(sorted((i, j))) in s.welded]; ok = (lab != i) & (D[i][0] < W); other = [j for j in range(s.nb) if j != i and j not in join]
            ok &= ~np.isin(lab, other) & ~np.isin(lab, s.first.get(i, [])); k = np.flatnonzero(ok); d = D[i][:, k]; m = len(k)
            if m:
                q = d/W; Z = fun(q, q[0]**4, 4*q[0]**3, 12*q[0]**2)
                for e in [w[:, k] for w in walls]+[D[j][:, k] for j in other]: Z = both(Z, share(d, e))
                t = back(Z); H[:, k] = fade(t); u = con(1., m)-t; u = mul(d, mul(u, u))
                for a, l in enumerate(s.Ls): P[a][:, k] = mul(u, back(both(Z, share(d, con(l, m)))))
            Hs.append(H); Ps.append(P)
        for i in range(s.nb):
            for j in s.first.get(i, []): f = con(1., n)-Hs[j]; Hs[i] = mul(Hs[i], f); Ps[i] = [mul(p, f) for p in Ps[i]]
        return Hs, Ps
    def lattices(s):
        c = s.hb; s.L = []
        for b in s.B: P = b.outline; m = s.o['W']*s.h+4*c; lo, hi = P.min(0)-m, P.max(0)+m; s.L.append([Lattice(even(c/2**l, lo[0], hi[0]), even(c/2**l, lo[1], hi[1])) for l in range(s.need[len(s.L)][1].max()+1)])
        def wall(R):
            h = s.h; k = list(h*np.arange(1, int(round(R/h)))); g = []
            if s.S.rho0:
                q = h/2
                while True:
                    g.append(q)
                    if q <= s.lmin or len(g) > 12: break
                    q /= 2
            k = sorted([0.]+g+k+[R-v for v in g]+[R]); return np.array([0.]*3+k+[R]*3)
        s.room = Lattice(wall(s.S.room[0]), wall(s.S.room[1])); I, J = np.meshgrid(np.arange(s.room.nx), np.arange(s.room.ny), indexing='ij'); s.roomin = ((I > 1) & (J > 1) & (I < s.room.nx-2) & (J < s.room.ny-2)).ravel(); s.act = []
        for i in range(s.nb):
            a = []
            for l, Z in enumerate(s.L[i]):
                m = np.zeros(Z.nx*Z.ny, bool)
                if l:
                    X = s.need[i][0][s.need[i][1] >= l]; c = s.hb/2**l*s.o['reach']; hi = [Z.kx[-5], Z.ky[-5]]; lo = [Z.kx[4], Z.ky[4]]
                    for v in ([[0, 0]] if not c else [[0, 0], [c, c], [c, -c], [-c, c], [-c, -c]]): m[np.unique(Z.rows(np.clip(X+v, lo, hi))[0])] = True
                else: m[:] = True
                a.append(m)
            s.act.append(a)
    def rows(s, x, lab, weight=None):
        """sparse rows of psi_x, psi_y, 2 psi_xy, psi_yy - psi_xx at the places x (n each)"""
        Hs, Ps = s.measure(x, lab); n = len(x); one = con(1., n); out = []; info = []
        def put(Z, M, act, tag):
            k = np.flatnonzero(M[0] != 0)
            if not len(k): return
            ids, J = Z.rows(x[k]); m = M[:, k][:, None]; f = mul(m, J); ids = ids.ravel(); q = act[ids]; r = np.tile(k, 16)[q]; c = ids[q]; g = lambda v: v.reshape(-1)[q]; out.append((tag, Z.nx*Z.ny, r, c, [g(f[1]), g(f[2]), g(2*f[4]), g(f[5]-f[3])]))
        T = np.zeros((6, n))
        for i, b in enumerate(s.B):
            T = T+Hs[i]; X, Y = x[:, 0]-b.mid[0], x[:, 1]-b.mid[1]; z = np.zeros(n); q = b.J/b.area; r = [np.stack([z+1, z, z, z, z, z]), np.stack([Y, z, z+1, z, z, z]), np.stack([-X, z-1, z, z, z, z]), np.stack([-(X*X+Y*Y)/2, -X, -Y, z-1, z, z-1])]; R = [mul(Hs[i], v) for v in r]; k = np.flatnonzero(Hs[i][0] != 0); out.append((('R', i, 0), 4, np.tile(k, 4), np.repeat(np.arange(4), len(k)), [np.concatenate([g(v)[k] for v in R]) for g in (lambda f: f[1], lambda f: f[2], lambda f: 2*f[4], lambda f: f[5]-f[3])]))
            for l, Z in enumerate(s.L[i]):
                if not b.rigid: put(Z, Hs[i], s.act[i][l], ('c', i, l))
                for j in range(len(s.Ls)): put(Z, Ps[i][j], s.act[i][l], ('q%d' % j, i, l))
        put(s.room, one-T, s.roomin, ('room', -1, 0)); return out
    def build(s):
        S, o = s.S, s.o; s.lattices(); polys = [b.outline for b in s.B]; X, T, L = fem8.mesh(polys, S.room, o['tri'], 1., S.rho0**-.5 if S.rho0 else None, most=o['most']*s.h); r, w = fem8.rule(int(o['ng'])); A = X[T]; a, e, f = A[:, 0], A[:, 1]-A[:, 0], A[:, 2]-A[:, 0]; dt = e[:, 0]*f[:, 1]-e[:, 1]*f[:, 0]; x = (a[:, None]+r[:, :1]*e[:, None]+r[:, 1:]*f[:, None]).reshape(-1, 2); w = (dt[:, None]*w).ravel(); lab = np.repeat(L, len(r)); s.pts = len(x)
        rig = np.array([b.rigid for b in s.B]+[False])[lab]; mu = np.sqrt(np.where(rig, 0., w*np.where(rig, 0., S.mu(lab)))); rh = np.sqrt(w*S.rho(lab)); base = {}; tot = 0; K = None; chunk = 60000; F = 0.; diag = None; s.col = {}; ch = []
        sizes = {}
        def tag(t, n):
            nonlocal tot
            if t not in base: base[t] = (tot, n); tot += n
            return base[t][0]
        order = [('room', -1, 0)]+[('R', i, 0) for i in range(s.nb)]+[(k, i, l) for i, b in enumerate(s.B) for l in range(len(s.L[i])) for k in ([] if b.rigid else ['c'])+['q%d' % j for j in range(len(s.Ls))]]
        for t in order: tag(t, s.room.nx*s.room.ny if t[0] == 'room' else 4 if t[0] == 'R' else s.L[t[1]][t[2]].nx*s.L[t[1]][t[2]].ny)
        s.base, s.tot = base, tot; laws = S.laws; s.A = []
        for i in range(0, len(x), chunk):
            y, l_, W = x[i:i+chunk], lab[i:i+chunk], w[i:i+chunk]; M = s.mats(y, l_); n = len(y); f = np.stack([S.force(j, y, l_) for j in range(len(S.loads))], 2)*W[:, None, None]; F = F+M[1].T@f[:, 0]-M[0].T@f[:, 1]; D = sp.diags; m_, r_ = mu[i:i+chunk], rh[i:i+chunk]; Q = [D(m_)@M[2], D(m_)@M[3]]
            if r_.any(): Q += [D(r_)@M[0], D(r_)@M[1]]
            for l in laws:
                if l.on == 'body':
                    k = np.flatnonzero(l_ == l.body)
                    if len(k): R = l.rows(y[k])*np.sqrt(W[k])[:, None]; N = [m[k] for m in M]; Q.append(D(R[:, 0])@N[1]-D(R[:, 1])@N[0]+D((R[:, 2]-R[:, 5])/2)@N[2]+s.grad(R, y[k], l_[k]))
            s.A.append(sp.vstack(Q).tocsr())
        for l in laws:
            if l.on == 'face': s.A.append(s.face(l))
        A = s.A = sp.vstack(s.A).tocsr(); s.F = np.asarray(F); K = (A.T@A).tocsr(); d = K.diagonal(); s.idx = np.flatnonzero(d > 0); hlp = np.zeros(tot)
        for t, (b0, n) in base.items():
            if t[0] in ('c',) or t[0][0] == 'q': hlp[b0:b0+n] = s.eps*d[b0:b0+n].max()
        s.hlp = hlp[s.idx]; s.K = K[s.idx][:, s.idx]; s.A = A[:, s.idx]; s.f = s.F[s.idx]; s.n = len(s.idx); return s
    def grad(s, R, y, l): raise NotImplementedError('body laws')
    def face(s, l): raise NotImplementedError('face laws')
    def mats(s, x, lab):
        r, c, v = [], [], [[], [], [], []]
        for t, n, r_, c_, f in s.rows(x, lab):
            b = s.base[t][0]; r.append(r_); c.append(c_+b); [v[i].append(f[i]) for i in range(4)]
        r, c = np.concatenate(r), np.concatenate(c); return [sp.csr_matrix((np.concatenate(q), (r, c)), (len(x), s.tot)) for q in v]
    def solve(s):
        d = 1/np.sqrt(s.K.diagonal()+s.hlp); D = sp.diags(d); Z = (D@(s.K+sp.diags(s.hlp))@D).tocsc(); A = s.A@D; h = s.hlp*d*d; b = s.f*d[:, None]
        for sh in (1e-14, 1e-13, 1e-12, 1e-11):
            Y = (Z+sp.diags(np.full(s.n, sh))).tocsr()
            if s.n < 6000:
                import scipy.linalg as la
                try: c = la.cho_factor(Y.toarray(), lower=True); go = lambda v: la.cho_solve(c, v); break
                except la.LinAlgError: continue
            else:
                import pypardiso; p = pypardiso.PyPardisoSolver(mtype=11); Y.sort_indices(); go = lambda v: p.solve(Y, v); break
        s.shift = sh; z = go(b); best = None
        for s.steps in range(1, 30):
            r = b-A.T@(A@z)-h[:, None]*z; s.res = float(((r*go(r)).sum(0)/(b*z).sum(0)).max())
            if s.res < 1e-13: break
            z = z+go(r)
        s.x = np.zeros((s.tot, z.shape[1])); s.x[s.idx] = d[:, None]*z; s.P = s.f.T@s.x[s.idx]; return s
    def at(s, x): x = np.asarray(x, float); l = s.S.where(x); M = s.mats(x, l); return np.stack([M[1]@s.x, -(M[0]@s.x)], 1)
def solve(S, cell=1., own=1., lift=1., **k):
    t = time.time(); f = Form(S, cell, own, lift, **k).build(); t1 = time.time(); f.solve(); return dict(P=f.P, n=f.n, pts=f.pts, steps=f.steps, stored=f.K.nnz, t_setup=t1-t, t_solve=time.time()-t1, warn=[] if f.res < 1e-9 else ['work missing %.0e' % f.res], at=f.at, form=f)
