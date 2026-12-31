"""One sphere of radius 1, alone or above the plane z = 0, slow flow (or one step from rest): u = curl A, three potentials.
A = wS (rigid motion + body table on two stereographic patches + grad phi) + (1 - wS) (box lattice). Least dissipation, dense matrix.
Everything is a scalar table read at the point; local second derivatives by jets."""
import numpy as np, scipy.linalg as sl, time, json, sys
VO = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]                 # order of second derivatives
VI = np.zeros((3, 3), int)
for i_, (a_, b_) in enumerate(VO): VI[a_, b_] = VI[b_, a_] = i_
EPS = np.zeros((3, 3, 3))
for i_, j_, k_ in ((0, 1, 2), (1, 2, 0), (2, 0, 1)): EPS[i_, j_, k_] = 1; EPS[i_, k_, j_] = -1
SC = np.array([2**.5]*3+[2.]*3)                                       # rows whose squares sum to 2 eps:eps
G = np.zeros((6, 3, 6))                                               # strain row r of potential k from second derivative h
for r_, (i_, l_) in enumerate(VO):
    for j_ in range(3):
        for k_ in range(3):
            G[r_, k_, VI[j_, l_]] += .5*EPS[i_, j_, k_]*SC[r_]; G[r_, k_, VI[j_, i_]] += .5*EPS[l_, j_, k_]*SC[r_]
def sp(a, b):
    """a b^T + b a^T in the order VO"""
    return np.stack([a[:, i]*b[:, j]+a[:, j]*b[:, i] for i, j in VO], 1)
class J:
    """value, slope, second derivatives at many points"""
    def __init__(s, v, g, H): s.v, s.g, s.H = v, g, H
    def __add__(s, o): return J(s.v+o.v, s.g+o.g, s.H+o.H) if isinstance(o, J) else J(s.v+o, s.g, s.H)
    __radd__ = __add__
    def __neg__(s): return J(-s.v, -s.g, -s.H)
    def __sub__(s, o): return s+(-o)
    def __rsub__(s, o): return -s+o
    def __mul__(s, o):
        if not isinstance(o, J): return J(s.v*o, s.g*o, s.H*o)
        return J(s.v*o.v, s.v[:, None]*o.g+o.v[:, None]*s.g, s.v[:, None]*o.H+o.v[:, None]*s.H+sp(s.g, o.g))
    __rmul__ = __mul__
    def f(s, v, d, dd): return J(v, d[:, None]*s.g, d[:, None]*s.H+.5*dd[:, None]*sp(s.g, s.g))
    def inv(s): return s.f(1/s.v, -1/s.v**2, 2/s.v**3)
    def sqrt(s): q = np.sqrt(s.v); return s.f(q, .5/q, -.25/q**3)
def step(x, a, b, deg):
    """0 below a, 1 above b (numbers); deg 1 has a kink at its ends (planted fault), 3, 5, 7 smooth"""
    t = np.clip((x.v-a)/(b-a), 0, 1); q = 1/(b-a); i = (t > 0) & (t < 1)
    if deg == 1: v, d, e = t, i*1., 0*t
    if deg == 3: v, d, e = t*t*(3-2*t), 6*t*(1-t), (6-12*t)*i
    if deg == 5: v, d, e = t**3*(10-15*t+6*t*t), 30*t*t*(1-t)**2, 60*t*(1-t)*(1-2*t)
    if deg == 7: v, d, e = t**4*(35-84*t+70*t*t-20*t**3), 140*t**3*(1-t)**3, 420*t*t*(1-t)**2*(1-2*t)
    return x.f(v, d*q, e*q*q)
class Spl:
    """cubic B-splines on clamped knots; read(x) gives value, first, second derivative of the functions in reach"""
    def __init__(s, br):
        s.b = np.asarray(br, float); s.nc = len(s.b)-1; s.n = s.nc+3; t = np.r_[[s.b[0]]*3, s.b, [s.b[-1]]*3]; s.C = np.zeros((s.nc, 4, 4))
        from scipy.interpolate import BSpline
        for i in range(s.n):
            f = BSpline.basis_element(t[i:i+5], extrapolate=False)
            for c in range(max(0, i-3), min(s.nc, i+1)):
                h = s.b[c+1]-s.b[c]; x = s.b[c]+h*np.array([.1, .35, .65, .9]); s.C[c, i-c] = np.polyfit((x-s.b[c])/h, f(x), 3)[::-1]
        s.h = np.diff(s.b)
    def read(s, x):
        c = np.clip(np.searchsorted(s.b, x, 'right')-1, 0, s.nc-1); i0, i1 = c.min(), c.max()+4; h = s.h[c]; u = (x-s.b[c])/h; C = s.C[c]; o = 0*u
        out = np.zeros((3, len(x), i1-i0)); q = np.arange(len(x))[:, None]; k = (c-i0)[:, None]+np.arange(4)
        out[0][q, k] = np.einsum('qap,pq->qa', C, np.array([o+1, u, u*u, u**3]))
        out[1][q, k] = np.einsum('qap,pq->qa', C, np.array([o, o+1, 2*u, 3*u*u])/h)
        out[2][q, k] = np.einsum('qap,pq->qa', C, np.array([o, o, o+2, 6*u])/h**2)
        return out, np.arange(i0, i1)
ORD = [(0, 0, 0), (1, 0, 0), (0, 1, 0), (0, 0, 1), (2, 0, 0), (0, 2, 0), (0, 0, 2), (0, 1, 1), (1, 0, 1), (1, 1, 0)]
def tens(a, b, c):
    n = a.shape[1]; return np.stack([np.einsum('qi,qj,qk->qijk', a[i], b[j], c[k], optimize=True).reshape(n, -1) for i, j, k in ORD], 1)
def chain(X, Y, D, W):
    """10 x 10 map at each point: derivatives in (X, Y, D) of F -> value, slope, second derivatives in space of W F"""
    n = len(X.v); M = np.zeros((n, 10, 10)); M[:, 0, 0] = 1; q = (X, Y, D)
    for i in range(3): M[:, 1:4, 1+i] = q[i].g; M[:, 4:, 1+i] = q[i].H; M[:, 4:, 4+i] = .5*sp(q[i].g, q[i].g)
    M[:, 4:, 7] = sp(Y.g, D.g); M[:, 4:, 8] = sp(X.g, D.g); M[:, 4:, 9] = sp(X.g, Y.g)
    if W is None: return M
    P = np.zeros((n, 10, 10)); P[:, range(10), range(10)] = W.v[:, None]; P[:, 1:4, 0] = W.g; P[:, 4:, 0] = W.H
    for r, (i, j) in enumerate(VO): P[:, 4+r, 1+j] += W.g[:, i]; P[:, 4+r, 1+i] += W.g[:, j]
    return P@M
def gl(n): x, w = np.polynomial.legendre.leggauss(n); return (x+1)/2, w/2
def grow(h0, h1, r, L, flat=0.):
    """break points from 0 to L: cells h0 up to `flat`, then growing by r up to h1"""
    b = [0.]; h = h0
    while b[-1] < L-1e-9: b.append(b[-1]+h); h = h if b[-1] < flat-1e-9 else min(h1, h*r)
    b = np.array(b)
    if len(b) > 2 and L-b[-2] < .5*(b[-1]-b[-2]): b = b[:-1]
    k = np.searchsorted(b, flat+1e-9)-1 if flat > 0 else 0
    f = b[k]; return np.r_[b[:k], f+(b[k:]-f)*(L-f)/(b[-1]-f)]
DEF = dict(delta=.1, mot='z', sym=1, H=24., Hz=24., hR=.4, flat=1.2, grR=1.6, hRm=99., hP=.3, hP0=None, hD=(.15, .2, .25, .3), l0=.15, l1=None, chi0=.35,
           cb=.35, na=6, nr=4, nm=4, sub=2, phi=1, con=1, slope=1, degw=5, degpi=5, degh=3, deg_chi=7, a=0., cen=(0., 0., 0.), rot=None, tau=1e-12, drop=1e-10, sq=.7, spec=0, gauge=0., hz0=None, cg=0, cond=0)
def turn(a, b, c):
    """how the two patches sit on the sphere: Rz(a) Ry(b) Rz(c)"""
    z = lambda t: np.array([[np.cos(t), -np.sin(t), 0], [np.sin(t), np.cos(t), 0], [0, 0, 1.]]); y = np.array([[np.cos(b), 0, np.sin(b)], [0, 1, 0], [-np.sin(b), 0, np.cos(b)]]); return z(a)@y@z(c)
class Form:
    def __init__(s, **kw):
        bad = set(kw)-set(DEF); assert not bad, bad
        s.p = p = {**DEF, **kw}; s.__dict__.update(p); s.wall = p['delta'] is not None
        s.kD = np.r_[0, np.cumsum(p['hD'])]; s.l1 = s.l1 or s.kD[-1]; assert s.l1 <= s.kD[-1]+1e-12
        s.sD = Spl(s.kD); c0 = s.cb; Xm = 2*np.sqrt(1-c0*c0)/(1-c0)
        ha = s.hP; h0 = s.hP0 or ha                                                    # patch cells: angle steps, finer in the middle if asked
        def patch(h0, fl): th = grow(h0, ha, 1.5, 2*np.arctan(Xm/2), fl); xx = 2*np.tan(th/2); xx[-1] = Xm; return Spl(np.r_[-xx[:0:-1], xx])
        s.sPs = [patch(h0, 0. if s.hP0 is None else 1.5*h0), patch(ha, 0.)]; s.Xm = Xm; s.R = turn(*s.rot) if s.rot else np.eye(3)
        r = grow(s.hR, s.hRm, s.grR, s.H, s.flat); s.sx = Spl(np.r_[-r[:0:-1], r]); s.sy = s.sx
        if s.wall: s.h = 1+s.delta; s.c = np.array([s.cen[0], s.cen[1], s.h]); s.sz = Spl(grow(s.hR, s.hRm, s.grR, s.Hz, 1+s.h))
        if s.wall and s.hz0:
            b = grow(s.hz0, s.hR, 1.5, 1+s.h); s.sz = Spl(np.r_[b[:-1], 1+s.h+grow(s.hR, s.hRm, s.grR, s.Hz-1-s.h)])
        if s.wall: pass
        else: s.c = np.array(s.cen, float); s.sz = s.sx
        s.par()
        s.t0 = time.time()
    # ---- unknowns and mirror planes
    def par(s):
        nx, ny, nz = s.sx.n, s.sy.n, s.sz.n; nPs, nD = [q.n for q in s.sPs], s.sD.n
        px, py = {'z': ([1, -1, -1], [-1, 1, -1]), 'x': ([-1, 1, 1], [-1, 1, -1])}[s.mot]; s.pp = px, py
        def table(n1, n2, n3, k, keep1, keep3, sx, sy):
            I = np.arange(n1*n2*n3); i, j, m = np.unravel_index(I, (n1, n2, n3)); sg = np.ones(len(I)); ok = keep1(i, n1) & keep1(j, n2) & keep3(m, n3); r = I
            if s.sym:
                i2, j2 = np.minimum(i, n1-1-i), np.minimum(j, n2-1-j)
                sg = np.where(i2 != i, sx, 1.)*np.where(j2 != j, sy, 1.); ok &= ~((2*i == n1-1) & (sx < 0)) & ~((2*j == n2-1) & (sy < 0)); r = np.ravel_multi_index((i2, j2, m), (n1, n2, n3))
            return np.where(ok, r, -1), sg
        inn = lambda i, n: (i >= 2) & (i < n-2); al = lambda i, n: i >= 0; up = lambda i, n: i >= 2
        s.red = {}; off = 0
        def put(key, r, sg):
            nonlocal off
            u = np.unique(r[r >= 0]); m = np.full(r.max()+2, -1); m[u] = np.arange(len(u))+off; s.red[key] = (np.where(r >= 0, m[r], -1), sg); off += len(u)
        for k in range(3): put(('R', k), *table(nx, ny, nz, k, inn, inn, px[k], py[k]))
        s.nR = off
        for P in range(2):
            for k in range(3): put(('P', P, k), *table(nPs[P], nPs[P], nD, k, al, up, px[k], py[k]))
        s.nP = off-s.nR
        if s.phi:
            for P in range(2): put(('F', P), *table(nPs[P], nPs[P], 1, 0, al, lambda i, n: i >= 0, -px[0], -py[1]))
        s.nF = off-s.nR-s.nP; s.nC = 0
        if s.con:
            for k in range(3):
                ok = (not s.sym) or (px[k] > 0 and py[k] > 0); s.red['C', k] = (np.array([off if ok else -1]), np.ones(1)); off += ok; s.nC += ok
        s.N = off
        s.L = [('U', 2)] if s.mot == 'z' and s.sym else [('U', 0), ('O', 1)] if s.sym else [('U', 0), ('U', 1), ('U', 2), ('O', 0), ('O', 1), ('O', 2)]
        s.M = s.N+2*len(s.L)
    # ---- one batch of points
    def geo(s, x):
        n = len(x); y = (x-s.c)@s.R; Z = np.zeros((n, 6)); o = np.ones((n, 1))
        s_ = [J(y[:, i], o*s.R[:, i], Z) for i in range(3)]; r = (s_[0]*s_[0]+s_[1]*s_[1]+s_[2]*s_[2]).sqrt(); D = r-1.; n3 = s_[2]*r.inv(); g = {}
        f = 1-step(D, s.l0, s.l1, s.degw)
        if s.wall:
            DW = J(x[:, 2], o*np.array([0, 0, 1.]), Z); g['H'] = D+DW; t = D*g['H'].inv(); g['t'] = t; h = step(t, 0., 1., s.degh); f2 = 1-step(D, .6*s.l0, .9*s.l1, 5)
            g['wS'] = f*(1-h); g['w2'] = f2*(1-step(t, 0., 1., 5))
        else: g['wS'] = f; g['w2'] = 1-step(D, .6*s.l0, .9*s.l1, 5)
        g.update(y=s_, r=r, D=D, f=f, n3=n3, p1=step(n3, -s.cb, s.cb, s.degpi)); return g
    def batch(s, x, w):
        k = w > 0
        if not k.any(): return
        x, w = x[k], w[k]; nq = len(x); g = s.geo(x); D, wS = g['D'], g['wS']; wR = 1-wS; near = D.v < s.l1; blk = []; Ls = []; rows = 9 if s.a else 6
        s.npt += nq
        def add(H, gr, key, ids):
            """second derivatives (nq,6,nf), slopes (nq,3,nf) of a scalar table -> three potentials"""
            for k in range(3):
                B = np.tensordot(H, G[:, k], (1, 1)).transpose(0, 2, 1)
                if s.a: B = np.concatenate([B, s.a**.5*np.tensordot(gr, EPS[:, :, k], (1, 1)).transpose(0, 2, 1)], 1)
                blk.append((B, *(z[ids] for z in s.red[key+(k,)])))
        # room
        (a, ia), (b, ib), (c, ic) = s.sx.read(x[:, 0]), s.sy.read(x[:, 1]), s.sz.read(x[:, 2]); T = tens(a, b, c)
        I = lambda i: J(x[:, i], np.eye(3)[[i]*nq], np.zeros((nq, 6)))
        T = chain(I(0), I(1), I(2), wR)@T; ids = np.ravel_multi_index([q.ravel() for q in np.meshgrid(ia, ib, ic, indexing='ij')], (s.sx.n, s.sy.n, s.sz.n)); add(T[:, 4:], T[:, 1:4], ('R',), ids)
        # body patches
        gw = np.zeros((nq, 6, 9))
        def Lm(gA, HA_fn): pass
        for P in range(2):
            pi = g['p1'] if P else 1-g['p1']; m = near & (pi.v > 0) if s.degpi > 1 else near & (pi.v > 0)
            if not m.any(): continue
            q = np.nonzero(m)[0]; S = lambda j: J(j.v[q], j.g[q], j.H[q]); y = [S(t) for t in g['y']]; r = S(g['r']); sg = 1. if P else -1.; den = (r+sg*y[2]).inv()
            X, Y = 2*y[0]*den, 2*y[1]*den; Dq = S(D); W = S(wS)*S(pi)
            (a, ia), (b, ib), (c, ic) = s.sPs[P].read(X.v), s.sPs[P].read(Y.v), s.sD.read(Dq.v)
            T = chain(X, Y, Dq, W)@tens(a, b, c); full = np.zeros((nq, 10, T.shape[2])); full[q] = T
            ids = np.ravel_multi_index([z.ravel() for z in np.meshgrid(ia, ib, ic, indexing='ij')], (s.sPs[P].n, s.sPs[P].n, s.sD.n)); add(full[:, 4:], full[:, 1:4], ('P', P), ids)
            if s.phi:
                one = np.zeros((3, len(q), 1)); one[0] = 1; T = chain(X, Y, Dq, S(pi))@tens(a, b, one); ws = S(wS)
                B = np.zeros((nq, rows, T.shape[2])); gF, HF = T[:, 1:4], T[:, 4:][:, VI]            # (q,3,nf), (q,3,3,nf)
                Hw = ws.H[:, VI]
                dU = np.einsum('ijk,qjl,qkf->qilf', EPS, Hw, gF, optimize=True)+np.einsum('ijk,qj,qklf->qilf', EPS, ws.g, HF, optimize=True)
                for rr, (i, l) in enumerate(VO): B[q, rr] = .5*SC[rr]*(dU[:, i, l]+dU[:, l, i])
                if s.a: B[q, 6:] = s.a**.5*np.einsum('ijk,qj,qkf->qif', EPS, ws.g, gF, optimize=True)
                ids = np.ravel_multi_index([z.ravel() for z in np.meshgrid(ia, ib, indexing='ij')], (s.sPs[P].n, s.sPs[P].n)); blk.append((B, *(z[ids] for z in s.red['F', P])))
        def vec(A):
            """rows of one vector potential given by jets (None = 0)"""
            B = np.zeros((nq, rows, 1))
            for k in range(3):
                if A[k] is not None:
                    B[:, :6, 0] += A[k].H@G[:, k].T
                    if s.a: B[:, 6:, 0] += s.a**.5*A[k].g@EPS[:, :, k].T
            return B
        one = np.ones(1)
        if s.con:
            for k in range(3): blk.append((vec([wS if i == k else None for i in range(3)]), *s.red['C', k]))
        X = [J(x[:, i]-s.c[i], np.eye(3)[[i]*nq], np.zeros((nq, 6))) for i in range(3)]; ri = g['r'].inv()
        for v in range(2):
            W = g['w2'] if v else wS
            for q, (t, d) in enumerate(s.L):
                if t == 'U':
                    XX = [X[0], X[1], X[2]+1.] if v and s.wall else X; i, j = (d+1)%3, (d+2)%3; A = [None]*3; A[i] = -.5*W*XX[j]; A[j] = .5*W*XX[i]          # U x X / 2
                    if s.slope and s.wall and not v: tt = g['t']; q2 = g['f']*(2*tt*tt*(1-tt)*(1-tt)*g['H']); A[i] = A[i]+.5*q2*(X[j]*ri); A[j] = A[j]-.5*q2*(X[i]*ri)
                    if not s.wall and not s.a:
                        gx = .75*ri-.25*ri*ri*ri; A[i] = A[i]-(1-W)*gx*X[j]; A[j] = A[j]+(1-W)*gx*X[i]
                else:
                    A = [None]*3; A[d] = -.5*W*(g['r']*g['r']-1.*bool(v))
                    if s.slope and s.wall and not v: tt = g['t']; A[d] = A[d]+g['f']*(2*tt*tt*(1-tt)*(1-tt)*g['H'])
                blk.append((vec(A), np.array([s.N+v*len(s.L)+q]), one))
        ids = np.concatenate([b[1] for b in blk]); sg = np.concatenate([b[2] for b in blk]); keep = np.nonzero(ids >= 0)[0]
        B = np.concatenate([b[0] for b in blk], 2).reshape(nq*rows, -1); o = keep[np.argsort(ids[keep], kind='stable')]; u, st = np.unique(ids[o], return_index=True)
        B = B[:, o]*sg[o]*np.repeat(np.sqrt(w), rows)[:, None]
        if len(u) < len(o): B = np.add.reduceat(B, st, axis=1)
        s.nfun = max(s.nfun, int((np.abs(B).reshape(nq, rows, -1).max(1) > 0).sum(1).max())); K = B.T@B; s.K[np.ix_(u, u)] += K
    # ---- the points
    def points(s):
        fac = 4. if s.sym else 1.; chi = lambda r: 1-step(J(r-1, np.zeros((len(r), 3)), np.zeros((len(r), 6))), s.chi0, s.l1, s.deg_chi).v
        # (1) laid out from the body
        xg, wg = gl(s.na); sm = np.sqrt(2*s.delta) if s.wall else 1.
        nad = s.R.T@np.array([0, 0, -1.])
        def split(x0, x1, y0, y1, sg):
            """REPAIR 1: a cell of points is quartered until its size on the sphere is under sq x max(film width, angle to the point nearest the wall)"""
            X, Y = np.meshgrid(np.linspace(x0, x1, 5), np.linspace(y0, y1, 5)); e = (X*X+Y*Y)/4; n = np.stack([X/(1+e), Y/(1+e), sg*(1-e)/(1+e)])
            ang = np.arccos(np.clip(np.tensordot(nad, n, 1), -1, 1)).min() if s.wall else 9.; size = max(x1-x0, y1-y0)/(1+e.min())
            if size <= s.sq*max(sm, ang)+1e-9: return [(x0, x1, y0, y1)]
            a, b = (x0+x1)/2, (y0+y1)/2; return split(x0, a, y0, b, sg)+split(a, x1, y0, b, sg)+split(x0, a, b, y1, sg)+split(a, x1, b, y1, sg)
        br = np.unique(np.round(np.r_[s.kD[s.kD <= s.l1+1e-12], s.l0, s.chi0, s.l1], 12)); rg, rw = gl(s.nr)
        Xm = s.Xm
        for P in range(2):
            q = s.sPs[P].b; q = q[q > -1e-12] if s.sym else q; cel = [c for i in range(len(q)-1) for j in range(len(q)-1) for c in split(q[i], q[i+1], q[j], q[j+1], 1. if P else -1.)]
            for x0, x1, y0, y1 in cel:
                if 1:
                    if np.hypot(min(abs(x0), abs(x1)), min(abs(y0), abs(y1))) >= Xm: continue
                    X, Y = (z.ravel() for z in np.meshgrid(x0+(x1-x0)*xg, y0+(y1-y0)*xg, indexing='ij')); W = np.outer(wg, wg).ravel()*(x1-x0)*(y1-y0)
                    e = (X*X+Y*Y)/4; sg = 1. if P else -1.; n = np.stack([X/(1+e), Y/(1+e), sg*(1-e)/(1+e)], 1); W = W/(1+e)**2
                    p1 = step(J(n[:, 2], np.zeros((len(n), 3)), np.zeros((len(n), 6))), -s.cb, s.cb, max(5, s.degpi)).v; W = W*(p1 if P else 1-p1)*fac; n = n@s.R.T
                    end = np.where(n[:, 2] < 0, s.h/np.maximum(-n[:, 2], 1e-9)-1, 1e9) if s.wall else 1e9+0*X
                    for a, b in zip(br[:-1], br[1:]):
                        lo, hi = np.minimum(a, end), np.minimum(b, end)
                        if (hi <= lo).all(): continue
                        r = 1+(lo[:, None]+(hi-lo)[:, None]*rg).ravel(); w = ((W*(hi-lo))[:, None]*rw).ravel()*r*r*chi(r); s.batch(s.c+np.repeat(n, s.nr, 0)*r[:, None], w)
        s.npb = s.npt
        # (2) laid out from the room
        bx = s.sx.b; bx = bx[bx > -1e-12] if s.sym else bx; bz = s.sz.b; cx = lambda b, c: (np.maximum(np.maximum(b[:-1]-c, c-b[1:]), 0), np.maximum(np.abs(b[:-1]-c), np.abs(b[1:]-c)))
        lx, ux = cx(bx, s.c[0]); ly, uy = cx(bx, s.c[1]); lz, uz = cx(bz, s.c[2])
        for i in range(len(bx)-1):
            for j in range(len(bx)-1):
                for k in range(len(bz)-1):
                    if ux[i]**2+uy[j]**2+uz[k]**2 <= (1+s.chi0)**2: continue
                    ne = lx[i]**2+ly[j]**2+lz[k]**2 < (1+s.l1)**2; m = s.sub if ne else 1; g_, w_ = gl(s.nm if ne or not s.wall else 4)
                    sx, sy, sz = (np.linspace(b[i_], b[i_+1], m+1) for b, i_ in ((bx, i), (bx, j), (bz, k)))
                    for a in range(m):
                        for b in range(m):
                            for c in range(m):
                                x = np.stack([z.ravel() for z in np.meshgrid(*(q_[z]+(q_[z+1]-q_[z])*g_ for q_, z in ((sx, a), (sy, b), (sz, c))), indexing='ij')], 1)
                                w = np.einsum('i,j,k->ijk', w_, w_, w_).ravel()*(sx[1]-sx[0])*(sy[1]-sy[0])*(sz[1]-sz[0])*fac; r = np.linalg.norm(x-s.c, axis=1); s.batch(x, w*(1-chi(r)))
    def build(s):
        s.K = np.zeros((s.M, s.M)); s.npt = 0; s.nfun = 0; s.points(); s.tb = time.time()-s.t0; return s
    def outer(s):
        """dissipation outside the box of the exact flow (sphere alone, unit speed along z or x)"""
        g, w = gl(40); x1 = np.r_[[-s.H+2*s.H*(g+i)/6 for i in range(6)]].ravel(); w1 = np.tile(w*2*s.H/6, 6); E = np.zeros(len(s.L)); f = 0
        for d in range(3):
            for sg in (-1, 1):
                A, B = np.meshgrid(x1, x1, indexing='ij'); x = np.zeros((A.size, 3)); x[:, d] = sg*s.H; x[:, (d+1)%3] = A.ravel(); x[:, (d+2)%3] = B.ravel(); W = np.outer(w1, w1).ravel(); x = x-s.c
                r = np.linalg.norm(x, axis=1); n = np.zeros(3); n[d] = sg
                for q, (t, e) in enumerate(s.L):
                    if t != 'U': continue
                    U = np.eye(3)[e]; xU = x@U; u = U*(.75/r+.25/r**3)[:, None]+x*(xU*(.75/r**3-.75/r**5))[:, None]
                    f1, df1 = .75/r+.25/r**3, -.75/r**2-.75/r**4; f2, df2 = .75/r**3-.75/r**5, -2.25/r**4+3.75/r**6; xn = x@n; un = U@n; p = 1.5*xU/r**3
                    # traction: -p n + (grad u + grad u^T) n
                    dun = U*(df1*xn/r)[:, None]+n*(xU*f2)[:, None]+x*(un*f2+xU*df2*xn/r)[:, None]
                    gun = x*(un*df1/r)[:, None]+n*(xU*f2)[:, None]+U*(f2*xn)[:, None]+x*(xn*xU*df2/r)[:, None]
                    E[q] -= W@((dun+gun-p[:, None]*n)*u).sum(1)
        return E
    def solve(s):
        K = s.K; N = s.N; nl = len(s.L); d = np.diag(K)[:N].copy(); ok = np.nonzero(d > s.drop*np.median(d[d > 0]))[0]; s.nu = len(ok); q = 1/np.sqrt(d[ok])
        b = K[np.ix_(ok, np.arange(N, s.M))]*q[:, None]; KL = K[N:, N:].copy(); A = K[np.ix_(ok, ok)]; del s.K, K; A *= q; A *= q[:, None]; out = {}
        if s.spec:
            e = sl.eigvalsh(A); out['eig'] = [float(z) for z in e[[0, 1, 2, 5, 10, 20, 50, 100, 200, 400, len(e)//4, len(e)//2, -1]]]; out['below'] = {f'1e-{k}': int((e < e[-1]*10.**-k).sum()) for k in (6, 7, 8, 9, 10, 11, 12, 13, 14)}
        # conjugate gradients with diagonal scaling (first motion)
        for tau in np.atleast_1d(s.tau):
            A2 = A.copy() if len(np.atleast_1d(s.tau)) > 1 else A; A2[range(s.nu), range(s.nu)] += tau
            if s.cg: s.cgrun(A2, b, KL, out)
            if s.cond:
                from scipy.sparse.linalg import eigsh, LinearOperator as LO
                top = eigsh(LO(A2.shape, matvec=lambda v: A2@v, dtype=float), k=1, which='LA', tol=1e-3, return_eigenvectors=False)[0]
                if s.cond > 1: s.block(A2, b, ok, out)
            try: c, lo = sl.cho_factor(A2.T, lower=True, overwrite_a=True, check_finite=False)
            except np.linalg.LinAlgError as err: out[f'{tau:g}'] = 'not positive: '+str(err); continue
            if s.cond: lam = 1/np.sort(eigsh(LO(A2.shape, matvec=lambda v: sl.cho_solve((c, lo), v, check_finite=False), dtype=float), k=4, which='LA', tol=1e-3, return_eigenvectors=False))[::-1]; out['condition'] = f'{top/lam[0]:.2e} (largest {top:.1f}, four smallest '+' '.join(f'{v:.1e}' for v in lam)+')'
            x = -sl.cho_solve((c, lo), b[:, :nl], check_finite=False); S = KL[:nl, :nl]+b[:, :nl].T@x; S2 = KL[nl:, :nl]+b[:, nl:].T@x
            out[f'{tau:g}'] = dict(S=S.tolist(), S2=S2.tolist(), cmax=float(np.abs(x).max()))
        return out
    def block(s, A, b, ok, out):
        """conjugate gradients with the room's block and the body's block each solved exactly"""
        i = np.searchsorted(ok, s.nR); f1 = sl.cho_factor(A[:i, :i], check_finite=False); f2 = sl.cho_factor(A[i:, i:], check_finite=False)
        M = lambda r: np.r_[sl.cho_solve(f1, r[:i]), sl.cho_solve(f2, r[i:])]; o = []
        for q in range(len(s.L)):
            r = -b[:, q]; z = M(r); p = z.copy(); rz = r@z; r0 = rz; n = 0
            while rz > 1e-16*r0 and n < 3000: Ap = A@p; al = rz/(p@Ap); r = r-al*Ap; z = M(r); r1 = r@z; p = z+r1/rz*p; rz = r1; n += 1
            o.append(n)
        out['block steps (1e-8)'] = o
    def cgrun(s, A, b, KL, out):
        x = np.zeros(s.nu); r = -b[:, 0]; p = r.copy(); rr = r@r; r0 = rr; h = []; ref = None
        for it in range(20000):
            Ap = A@p; al = rr/(p@Ap); x += al*p; r -= al*Ap; r1 = r@r; p = r+r1/rr*p; rr = r1
            if it % 50 == 49: h.append((it+1, float((rr/r0)**.5), float(KL[0, 0]+b[:, 0]@x)))
            if rr < 1e-20*r0: break
        out['cg'] = h[::max(1, len(h)//12)]+h[-1:]
def exact_line(s, sol, ex):
    """percent errors: energy reading, second reading"""
    n = {'U': 6*np.pi, 'O': 8*np.pi}; r = []
    S, S2 = np.array(sol['S']), np.array(sol['S2']); E = s.outer() if not s.wall and not s.a else 0*np.arange(len(s.L))
    for i, (t, d) in enumerate(s.L):
        e = ex[t+'xyz'[d]]; f, g = (S[i, i]+E[i])/n[t], (S2[i, i]+E[i])/n[t]; r.append(f'{t}{"xyz"[d]} {f:.6f} ({100*(f/e-1):+.3f} %) second {g:.6f} ({100*(g/e-1):+.3f} %)')
    return ' | '.join(r)
def ex(delta):
    if delta is None: return dict(Ux=1, Uy=1, Uz=1, Ox=1, Oy=1, Oz=1)
    import exact; N = int(20+14/np.sqrt(delta)); z = exact.solve(delta, N, 'z')[0]; x = exact.solve(delta, N, 'x'); r = exact.solve(delta, N, 'r')
    return dict(Ux=x[0], Uy=x[0], Uz=z, Ox=r[1], Oy=r[1], Oz=1., cross=x[1])
def run(name='', **kw):
    s = Form(**kw); s.build(); o = s.solve(); e = ex(s.delta) if not s.a else dict(Uz={(.1, 1280.): 248.57738, (.01, 1280.): 373.55647, (.1, 12800.): 2088.4825, (.01, 12800.): 2502.751}.get((s.delta, s.a), 1+s.a**.5+s.a/9), Ux=1, Oy=1)
    import resource
    print(f'== {name} {json.dumps({k: (v if not isinstance(v, np.ndarray) else v.round(4).tolist()) for k, v in kw.items()})}\n   unknowns {s.nu} of {s.N} (room {s.nR}, patches {s.nP}, phi {s.nF}, const {s.nC}) points {s.npt} ({s.npb} from the body) functions/point {s.nfun} build {s.tb:.0f} s all {time.time()-s.t0:.0f} s mem {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20:.2f} GiB')
    for k, v in o.items():
        if isinstance(v, dict) and 'S' in v:
            print(f'   tau {k}: {exact_line(s, v, e)} cmax {v["cmax"]:.1e}')
            if len(s.L) > 3: S = np.array(v['S']); print('     share', ' '.join(f'{S[i, i]/(6*np.pi if i < 3 else 8*np.pi):.6f}' for i in range(6)), 'cross', f'{S[0, 4]/(8*np.pi):.6f} {-S[1, 3]/(8*np.pi):.6f}')
            elif len(s.L) > 1: print('     matrix', np.array2string(np.array(v['S'])/(6*np.pi), precision=5, suppress_small=True).replace('\n', '\n     '))
        else: print('  ', k, v)
    sys.stdout.flush(); return s, o
if __name__ == '__main__':
    # python sph3.py common=.. -- a=.. b=.. -- c=..   (one run for each group after a --)
    g = [[]]
    for a in sys.argv[1:]: g[-1].append(a) if a != '--' else g.append([])
    for q in g[1:] or [[]]:
        kw = dict(a.split('=', 1) for a in g[0]+q); run(**{k: (v if k in ('mot', 'name') else eval(v)) for k, v in kw.items()})
