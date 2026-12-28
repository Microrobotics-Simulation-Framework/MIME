"""Plane test of a body that wears its own spline grid ("coat"). Stream function = (1-c)*room splines + body splines on a rest-shape grid carried by the map x(X, Y).
Rest shape: a box [-a/2, a/2] x [-b/2, b/2]. Coat: depth w0. Near another surface (here a floor y = 0) the share c is made from squared ways, c = z/(z+q) x (1-q): 1 on the body, 0 with slope 0 on the floor; then c x cubic holds the film's exact profile."""
import math, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla
from scipy.interpolate import BSpline
from scipy.spatial import cKDTree
def smooth(t):                                    # 0 -> 1, two flat derivatives, with two slopes
    s = np.clip(t, 0, 1); i = (t > 0) & (t < 1); return s**3*(10-15*s+6*s*s), np.where(i, 30*s*s*(1-s)**2, 0.), np.where(i, 60*s*(1-s)*(1-2*s), 0.)
def herm(e):                                       # 1 -> 0 with flat ends, two slopes
    i = (e <= 1) & (e >= 0); o = e < 0; return np.where(o, 1., np.where(i, (1-e)**2*(1+2*e), 0.)), np.where(i, -6*e*(1-e), 0.), np.where(i, -6+12*e, 0.)
def times(H, B): H = [q[:, None] for q in H]; return np.stack([H[0]*B[0], H[1]*B[0]+H[0]*B[1], H[2]*B[0]+2*H[1]*B[1]+H[0]*B[2]])
def jm(a, b):                                      # product of jets in (X, Y): f, X, Y, XX, XY, YY
    return np.stack([a[0]*b[0], a[1]*b[0]+a[0]*b[1], a[2]*b[0]+a[0]*b[2], a[3]*b[0]+2*a[1]*b[1]+a[0]*b[3], a[4]*b[0]+a[1]*b[2]+a[2]*b[1]+a[0]*b[4], a[5]*b[0]+2*a[2]*b[2]+a[0]*b[5]])
def jinv(a): i = 1/a[0]; return np.stack([i, -a[1]*i*i, -a[2]*i*i, 2*a[1]**2*i**3-a[3]*i*i, 2*a[1]*a[2]*i**3-a[4]*i*i, 2*a[2]**2*i**3-a[5]*i*i])
def basis(kn, p, x):                              # (3, points, functions)
    n = len(kn)-p-1; x = np.clip(x, kn[p]+1e-14, kn[n]-1e-14); C = np.eye(n); return np.stack([BSpline(kn, C, p)(x, nu=k) for k in range(3)])
def gauss(edges, n):
    x, w = np.polynomial.legendre.leggauss(n); e = np.asarray(edges, float); d = np.diff(e)[:, None]; return (e[:-1, None]+d*(x+1)/2).ravel(), (d*w/2).ravel()
class Arc:                                        # bent box: curvature k, then turned by th and put at c
    def __init__(s, c, th=0., k=0.): s.c, s.th, s.k = np.array(c, float), th, k
    def __call__(s, X, Y):
        k = s.k; o, z = np.ones_like(X), np.zeros_like(X); C, S = np.cos(k*X), np.sin(k*X)
        if abs(k) < 1e-9: P = np.stack([X, Y], 1); J = np.stack([np.stack([o, z], 1), np.stack([z, o], 1)], 1); M = np.zeros((len(X), 2, 2, 2))
        else:
            r = 1/k-Y; P = np.stack([r*S, 1/k-r*C], 1); J = np.stack([np.stack([r*k*C, -S], 1), np.stack([r*k*S, C], 1)], 1); M = np.zeros((len(X), 2, 2, 2))
            M[:, 0, 0, 0] = -r*k*k*S; M[:, 0, 0, 1] = M[:, 0, 1, 0] = -k*C; M[:, 1, 0, 0] = r*k*k*C; M[:, 1, 0, 1] = M[:, 1, 1, 0] = -k*S
        c, q = math.cos(s.th), math.sin(s.th); R = np.array([[c, -q], [q, c]]); return P@R.T+s.c, np.einsum('ab,nbk->nak', R, J), np.einsum('ab,nbkl->nakl', R, M)
    def inverse(s, x, X0):
        X = X0.copy()
        for _ in range(12): P, J, _m = s(X[:, 0], X[:, 1]); X += np.clip(np.einsum('nab,nb->na', np.linalg.inv(J), x-P), -.3, .3)
        return X, np.hypot(*(s(X[:, 0], X[:, 1])[0]-x).T) < 1e-9
class Coat:
    def __init__(s, a, b, mp, mu=1., room=(8., 6.), h=1., off=(.37, .21), hb=.5, px=3, py=3, w0=1., cs=(.15, .45, 1.), tip=(), nin=1, floor=False, ng=5, nr=6, ar=0., k=0., old=None, wo=1.6):
        s.wo = wo
        s.a, s.b, s.mp, s.w0, s.floor, s.px, s.py, s.room, s.h = a, b, mp, w0, floor, px, py, room, h; s.ng, s.nr = ng, nr; m = max(2, round(a/hb))
        c = np.array(cs)*w0; bx = np.linspace(-a/2, a/2, m+1); tp = [t for t in tip if t < a/m*.99]; bx = np.unique(np.r_[bx, [-a/2+t for t in tp], [a/2-t for t in tp]]); s.ex = np.r_[-a/2-c[::-1], bx, a/2+c]; nc = len(c)
        s.kx = s.knots(s.ex, [nc, nc+len(bx)-1], px); s.ey = np.linspace(-b/2, b/2, nin+1); s.ey = np.unique(np.r_[s.ey, [-b/2+t for t in tip if t < b/nin*.9 and t < b/2], [b/2-t for t in tip if t < b/nin*.9 and t < b/2]]); s.kyi = np.r_[[-b/2]*py, s.ey, [b/2]*py]; s.kc = np.r_[[0.]*(py+1), cs[:-1], [1.]*(py+1)]
        s.nX = len(s.kx)-px-1; ni = len(s.kyi)-py-1; nk = len(s.kc)-py-1; s.ni, s.nk = ni, nk; s.nY = (nk-2)*2+ni; s.np = s.nX*s.nY
        s.lat = []                                # room lattice: spacing h, shifted, ends clamped, value and slope 0 on the walls
        for L, o in zip(room, off): g = np.arange(o*h, L-1e-9, h); g = g[(g > .35*h) & (g < L-.35*h)]; s.lat.append(np.r_[[0.]*4, g, [L]*4])
        s.nl = [len(q)-8 for q in s.lat]; s.N = s.np+s.nl[0]*s.nl[1]; s.mu, s.ar, s.k = mu, ar, k; s.points(); s.old = old
    def knots(s, e, dbl, p):
        k = [e[0]]*(p+1)
        for i in range(1, len(e)-1): k += [e[i]]*(p-1 if i in dbl else 1)
        return np.array(k+[e[-1]]*(p+1))
    def gap(s, X):
        if not s.floor: return np.full(len(X), 99.)
        c, q = math.cos(s.mp.th), math.sin(s.mp.th); return (s.mp.c[1]+q*X-c*s.b/2)/c
    def T(s, X): o = np.ones_like(X); return s.w0*o, 0*o, 0*o
    def side(s, t, T, T1, T2):
        """coat functions at true depth t: value, slope (against t), rest. returns f, f_t, f_tt, f_X, f_tX, f_XX (points, nk-2)"""
        e = t/T; b, b1, b2 = basis(s.kc, s.py, e)*(e <= 1)[None, :, None]; k1 = s.kc[s.py+1]/s.py; E = e[:, None]; Ti = 1/T[:, None]; T1, T2, T_ = T1[:, None], T2[:, None], T[:, None]
        f_T = -b1*E*Ti; f_TT = (b2*E*E+2*b1*E)*Ti**2; f_tT = -(b1+E*b2)*Ti**2; f = [b, b1*Ti, b2*Ti**2, f_T*T1, f_tT*T1, f_TT*T1**2+f_T*T2]
        out = []
        for i, q in enumerate(f): out.append(np.concatenate([q[:, :1]+q[:, 1:2], 0*q[:, :1], q[:, 2:]], 1))
        g, gt, gtt = k1*b[:, 1], k1*b1[:, 1]/T, k1*b2[:, 1]/T**2; gT, gTT, gtT = k1*f_T[:, 1], k1*f_TT[:, 1], k1*f_tT[:, 1]; T, T1, T2 = T, T1[:, 0], T2[:, 0]
        out[0][:, 1] = T*g; out[1][:, 1] = T*gt; out[2][:, 1] = T*gtt; out[3][:, 1] = T1*(g+T*gT); out[4][:, 1] = T1*(gt+T*gtT); out[5][:, 1] = T2*(g+T*gT)+T1**2*(2*gT+T*gTT); return out
    def across(s, X, Y):
        """functions of the thickness direction: lower coat's own | value, slope low | inside | slope, value high | upper coat's own. (6, points, nY): f, f_Y, f_YY, f_X, f_XY, f_XX"""
        b = s.b; F = np.zeros((6, len(X), s.nY)); nk, ni, p = s.nk, s.ni, s.py; o = nk-2; lo, hi = Y < -b/2, Y > b/2; mi = ~(lo | hi); k1 = (s.kyi[p+1]-s.kyi[p])/p; iL, iH = o, o+ni-1
        if mi.any():
            B = basis(s.kyi, p, Y[mi]); C = B.copy(); C[..., 0] = B[..., 0]+B[..., 1]; C[..., 1] = k1*B[..., 1]; C[..., -1] = B[..., -1]+B[..., -2]; C[..., -2] = -k1*B[..., -2]; q = np.flatnonzero(mi)
            for d in range(3): F[d][np.ix_(q, range(o, o+ni))] = C[d]
        for m, sg, v, sl, own in ((lo, -1, iL, iL+1, np.arange(o)), (hi, 1, iH, iH-1, o+ni+np.arange(o))):
            if not m.any(): continue
            q = np.flatnonzero(m); t = np.abs(Y[q])-b/2; T = s.T(X[q]) if sg < 0 else (np.full(len(q), s.w0), np.zeros(len(q)), np.zeros(len(q))); f = s.side(t, *T); col = np.r_[v, sl, own]
            for d, g in zip((0, 1, 2, 3, 4, 5), f): g = g*(sg if d in (1, 4) else 1.); g[:, 1] *= sg; F[d][np.ix_(q, col)] = g
        return F
    def fades(s, X, Y):
        """c (functions) and the share of the body's points; c with its slopes in rest coordinates (6): c, X, Y, XX, XY, YY"""
        dx = np.abs(X)-s.a/2; dy = np.abs(Y)-s.b/2; sx, sy = np.sign(X), np.sign(Y); T, T1, T2 = s.T(X); hi = Y > 0; T = np.where(hi, s.w0, T); T1 = np.where(hi, 0, T1); T2 = np.where(hi, 0, T2)
        A, A1, A2 = herm(dx/s.w0); A1, A2 = A1*sx/s.w0, A2/s.w0**2; e = np.maximum(dy, 0)/T; B, b1, b2 = herm(e); b2 = np.where(dy > 0, b2, 0); BY = b1*sy/T; BYY = b2/T**2; BX = -b1*e*T1/T; BXX = b2*(e*T1/T)**2+b1*(2*e*T1**2/T**2-e*T2/T); BXY = -sy*(b2*e*T1+b1*T1)/T**2
        A2 = np.where(dx > 0, A2, 0); W = lambda d: 1-smooth((d/s.w0-1)/(s.wo-1))[0]
        c = np.stack([A*B, A1*B+A*BX, A*BY, A2*B+2*A1*BX+A*BXX, A1*BY+A*BXY, A*BYY]); q = -c; q[0] += 1; z = np.zeros_like(c); z[0] = 1
        if s.floor:
            P, J, M = s.mp(X, Y); f, f1, f2 = herm(np.maximum(P[:, 1], 0)/s.w0); f1, f2 = -f1/s.w0, -f2/s.w0**2; Jx, Jy = J[:, 1, 0], J[:, 1, 1]; z = np.stack([1-f, f1*Jx, f1*Jy, f2*Jx*Jx+f1*M[:, 1, 0, 0], f2*Jx*Jy+f1*M[:, 1, 0, 1], f2*Jy*Jy+f1*M[:, 1, 1, 1]])
        return jm(c, jm(z, jinv(z+q))), W(dx)*W(dy)
    def points(s):
        X, wx = gauss(np.r_[s.ex[0]-(s.wo-1)*s.w0, s.ex, s.ex[-1]+(s.wo-1)*s.w0], s.ng); nx = len(X); g = s.gap(X); kc = np.r_[0, s.kc[s.py+1:-s.py], s.wo]*s.w0
        def cols(e): u, w = np.polynomial.legendre.leggauss(s.ng); d = np.diff(e, axis=1); return (e[:, :-1, None]+d[..., None]*(u+1)/2).reshape(nx, -1), (d[..., None]*w/2).reshape(nx, -1)   # columns of points that end on the floor
        lo = cols(np.minimum(kc[None], np.maximum(g, 0)[:, None])); mi = cols(np.maximum(s.ey[None], (-s.b/2-np.minimum(g, 0))[:, None])); hi = cols(np.tile(kc, (nx, 1)))
        Xs = [np.repeat(X, q[0].shape[1]) for q in (mi, lo, hi)]; Ys = [mi[0].ravel(), (-s.b/2-lo[0]).ravel(), (s.b/2+hi[0]).ravel()]; Ws = [(wx[:, None]*q[1]).ravel() for q in (mi, lo, hi)]
        s.X, s.Y = X, Y = np.concatenate(Xs), np.concatenate(Ys); w = np.concatenate(Ws); s.xb, s.Jb, s.Mb = s.mp(X, Y); s.cb, om = s.fades(X, Y); s.wb = w*np.linalg.det(s.Jb)*om; s.inb = (abs(X) < s.a/2) & (abs(Y) < s.b/2)
        g = [gauss(np.unique(k), s.nr) for k in s.lat]; x = np.stack([np.repeat(g[0][0], len(g[1][0])), np.tile(g[1][0], len(g[0][0]))], 1); w = np.outer(g[0][1], g[1][1]).ravel()
        d, i = cKDTree(s.xb).query(x); near = np.flatnonzero(d < .5*s.w0); Z, ok = s.mp.inverse(x[near], np.stack([X[i[near]], Y[i[near]]], 1)); om = s.fades(Z[:, 0], Z[:, 1])[1]; w[near] *= 1-np.where(ok, om, 0); keep = w > 0; s.x0, s.w0r = x[keep], w[keep]
    def own(s, X, Y, J, M):                       # body splines and slopes in x: list psi_x, psi_y, psi_xx, psi_xy, psi_yy (points, np)
        A = basis(s.kx, s.px, X); F = s.across(X, Y); t = lambda a, f: (a[:, :, None]*f[:, None, :]).reshape(len(X), -1)
        c = s.fades(X, Y)[0][:, :, None]; q = jm(c, [t(A[0], F[0]), t(A[1], F[0]), t(A[0], F[1]), t(A[2], F[0]), t(A[1], F[1]), t(A[0], F[2])]); return s.push(J, M, *q[1:]), q[0]
    def push(s, J, M, gX, gY, XX, XY, YY):
        I = np.linalg.inv(J)[:, :, :, None]; gx = I[:, 0, 0]*gX+I[:, 1, 0]*gY; gy = I[:, 0, 1]*gX+I[:, 1, 1]*gY; m = M[..., None]; h = [q-gx*m[:, 0, i, j]-gy*m[:, 1, i, j] for q, i, j in ((XX, 0, 0), (XY, 0, 1), (YY, 1, 1))]
        f = lambda a, b: I[:, 0, a]*(h[0]*I[:, 0, b]+h[1]*I[:, 1, b])+I[:, 1, a]*(h[1]*I[:, 0, b]+h[2]*I[:, 1, b]); return [gx, gy, f(0, 0), f(0, 1), f(1, 1)]
    def roomf(s, x, c=None):                      # room splines, faded by 1-c, sparse
        B = [basis(k, 3, x[:, d])[:, :, 2:-2] for d, k in enumerate(s.lat)]; t = lambda i, j: (B[0][i][:, :, None]*B[1][j][:, None, :]).reshape(len(x), -1); g, gx, gy, xx, xy, yy = t(0, 0), t(1, 0), t(0, 1), t(2, 0), t(1, 1), t(0, 2)
        if c is not None:
            q, qx, qy, qxx, qxy, qyy = [v[:, None] for v in c]; q = 1-q; gx, gy, xx, xy, yy = q*gx-qx*g, q*gy-qy*g, q*xx-2*qx*gx-qxx*g, q*xy-qx*gy-qy*gx-qxy*g, q*yy-2*qy*gy-qyy*g; g = q*g
        return [gx, gy, xx, xy, yy], g
    def cx(s, J, M, c): v = [c[i][:, None] for i in range(1, 6)]; return [c[0]]+[q[:, 0] for q in s.push(J, M, v[0], v[1], v[2], v[3], v[4])]
    def rows(s):
        """yield (points, weights, mu, mass, list of five sparse blocks)"""
        n = len(s.X); 
        def blk(own, rm, m): z = [None]*5; return [sp.hstack([sp.csr_matrix(own[i]) if own is not None else sp.csr_matrix((m, s.np)), sp.csr_matrix(rm[i])]).tocsr() for i in range(5)]
        for q in np.array_split(np.arange(n), max(1, n//3000)):
            J, M = s.Jb[q], s.Mb[q]; o = s.own(s.X[q], s.Y[q], J, M)[0]; r = s.roomf(s.xb[q], s.cx(J, M, s.cb[:, q]))[0]; i = s.inb[q]; yield s.xb[q], s.wb[q], np.where(i, s.mu, 1.), s.ar+np.where(i, s.k, 0.), i, blk(o, r, len(q))
        for q in np.array_split(np.arange(len(s.x0)), max(1, len(s.x0)//3000)):
            if len(q): yield s.x0[q], s.w0r[q], np.ones(len(q)), np.full(len(q), s.ar), np.zeros(len(q), bool), blk(None, s.roomf(s.x0[q])[0], len(q))
    def solve(s, loads, force):
        K = 0; F = np.zeros((s.N, len(loads))); s.npt = 0
        for x, w, mu, m, i, (gx, gy, xx, xy, yy) in s.rows():
            s.npt += len(x); A = sp.vstack([sp.diags(2*np.sqrt(w*mu))@xy, sp.diags(np.sqrt(w*mu))@(yy-xx), sp.diags(np.sqrt(w*m))@gx, sp.diags(np.sqrt(w*m))@gy]).tocsr(); K = K+A.T@A
            for j, l in enumerate(loads):
                f = force(l, x)*(w*(i if l['body'] >= 0 else ~i))[:, None]; F[:, j] += gy.T@f[:, 0]-gx.T@f[:, 1]
            if s.old is not None: f = s.old(x)*(w*s.ar)[:, None]; F[:, -1] += gy.T@f[:, 0]-gx.T@f[:, 1]
        dg = K.diagonal(); z0 = dg <= 1e-28*dg.max(); K = K+sp.diags(z0*1.); dg = K.diagonal(); d = 1/np.sqrt(dg); F[z0] = 0; s.K = K = (sp.diags(d)@K@sp.diags(d)).tocsc(); lu = sla.splu(K+1e-13*sp.eye(s.N, format='csc'), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0., options=dict(SymmetricMode=True)); b = d[:, None]*F; z = lu.solve(b)
        for _ in range(6): z += lu.solve(b-K@z)
        s.res = abs(b-K@z).max()/abs(b).max(); s.d, s.c, s.c_, s.b_, s.F = d, d[:, None]*z, z, b, F; s.P = F.T@s.c; return s
    def surface(s, X, Y):                         # flow (functions c: x, y) at rest points
        P, J, M = s.mp(X, Y); o = s.own(X, Y, J, M)[0]; r = s.roomf(P, s.cx(J, M, s.fades(X, Y)[0]))[0]; g = [np.hstack([o[i], r[i]])@s.c for i in (0, 1)]; return np.stack([g[1], -g[0]], 1)
    def psi(s, X, Y): P, J, M = s.mp(X, Y); return np.hstack([s.own(X, Y, J, M)[1], s.roomf(P, s.cx(J, M, s.fades(X, Y)[0]))[1]])@s.c
def worst(P, Q):                                   # range of (power / true power - 1) over all mixtures of the loads
    import scipy.linalg as la; e = la.eigh((P+P.T)/2, (Q+Q.T)/2, eigvals_only=True)-1; return e.min(), e.max()
