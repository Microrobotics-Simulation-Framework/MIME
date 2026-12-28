"""R7ASH: my own code for the hand-over (rule B; H as control) and the sums. Plane. psi = (1 - sum c) room + sum over places (c S + q T [+ layer functions]).
A jet is (6, n): f, x, y, xx, xy, yy. A body gives a list of PLACES: (way d, rest X, rest Y, mask), jets in room coordinates."""
import sys, os, math, numpy as np, scipy.sparse as sp, scipy.linalg as la
from scipy.interpolate import BSpline
from scipy.spatial import cKDTree
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'truthlib'))
def mul(a, b):
    if a.ndim == 2 and b.ndim == 3: a = a[..., None]
    return np.stack([a[0]*b[0], a[1]*b[0]+a[0]*b[1], a[2]*b[0]+a[0]*b[2], a[3]*b[0]+2*a[1]*b[1]+a[0]*b[3], a[4]*b[0]+a[1]*b[2]+a[2]*b[1]+a[0]*b[4], a[5]*b[0]+2*a[2]*b[2]+a[0]*b[5]])
def comp(a, f, g, h): return np.stack([f, g*a[1], g*a[2], h*a[1]**2+g*a[3], h*a[1]*a[2]+g*a[4], h*a[2]**2+g*a[5]])
def con(n, v=1.): z = np.zeros((6, n)); z[0] = v; return z
def comp2(X, Y, F):                                  # F(X, Y): jets in rest coordinates (6, n, m)
    X, Y = X[..., None], Y[..., None]; f, a, b, aa, ab, bb = F; s = lambda i, j, k: aa*X[i]*X[j]+ab*(X[i]*Y[j]+X[j]*Y[i])+bb*Y[i]*Y[j]+a*X[k]+b*Y[k]
    return np.stack([f, a*X[1]+b*Y[1], a*X[2]+b*Y[2], s(1, 1, 3), s(1, 2, 4), s(2, 2, 5)])
class Line:                                          # one direction of a spline grid, any degree
    def __init__(s, t, p): s.t, s.p, s.n = np.asarray(t, float), p, len(t)-p-1; s.B = [BSpline(s.t, np.eye(s.n), p)]; s.B += [s.B[0].derivative(1), s.B[0].derivative(2)]
    def __call__(s, x): i = np.clip(np.searchsorted(s.t, x, 'right')-1, s.p, s.n-1)-s.p; I = i[:, None]+np.arange(s.p+1); return I, [np.take_along_axis(b(x), I, 1) for b in s.B]
def grid(lx, ly, x, y):
    I, A = lx(x); J, B = ly(y); m = lambda a, b: (A[a][:, :, None]*B[b][:, None]).reshape(len(x), -1); return (I[:, :, None]*ly.n+J[:, None]).reshape(len(x), -1), np.stack([m(0, 0), m(1, 0), m(0, 1), m(2, 0), m(1, 1), m(0, 2)])
def opened(e, p, dbl=()):
    k = [e[0]]*(p+1)
    for v in e[1:-1]: k += [v]*(max(p-1, 1) if any(abs(v-d) < 1e-9 for d in dbl) else 1)
    return k+[e[-1]]*(p+1)
def wayjet(d, nx, ny, K): return np.stack([d, nx, ny, K*ny*ny, -K*nx*ny, K*nx*nx])   # K = curvature of the level line
def frame(x, c, th):                                 # rest coordinates of a rigid body
    a, b = math.cos(th), math.sin(th); r = x-np.array(c); z = np.zeros(len(x)); return np.stack([a*r[:, 0]+b*r[:, 1], z+a, z+b, z, z, z]), np.stack([-b*r[:, 0]+a*r[:, 1], z-b, z+a, z, z, z])
class Body:
    """kind: box (a, b), disc (R,), ell (a, b), hair (R, t, gap: a bar bent round so that its two ends face each other)"""
    def __init__(s, kind, dims, c, th=0., mu=1e6, hb=.5, w=1., rhob=0., near=(.15, .05), layers=(), p=3, rig=0):
        s.kind, s.dims, s.c, s.th, s.mu, s.w, s.rhob, s.layers, s.rig = kind, dims, np.array(c, float), th, mu, w, rhob, layers, rig; s.fit = kind in ('box', 'hair')
        if kind == 'box': h = np.array(dims)/2
        if kind == 'disc': h = np.array([dims[0]]*2)
        if kind == 'ell': h = np.array(dims)
        if kind == 'hair': R, t, g = dims; s.tm = math.pi-math.asin(g/2/R); h = np.array([R*s.tm, t/2])
        s.h = h; s.ln = []; s.ext = h+w*np.array([2.5 if kind == 'hair' else 1., 1.])
        for k in (0, 1):
            L = 2*h[k]
            if s.fit:
                m = max(2 if k == 0 else 1, math.ceil(L/hb/(1 if k == 0 else 1.2)-1e-9)); e = np.linspace(-h[k], h[k], m+1); nn = [v for v in near if v < .99*L/m]; o = np.array(sorted({*near, .45*w, w}|({1.7*w, 2.5*w} if kind == 'hair' and k == 0 else set())));   # (behind the bent bar's ends the rest place runs up to 2.5 depths)
                e = np.unique(np.r_[-h[k]-o, e, [v-h[k] for v in nn], [h[k]-v for v in nn], h[k]+o].round(12)); s.ln.append(Line(opened(e, p, (-h[k], h[k])), p))
            else: e = np.linspace(-h[k]-w, h[k]+w, max(1, round((L+2*w)/hb))+1); s.ln.append(Line(opened(e, p), p))
        s.nt = s.ln[0].n*s.ln[1].n; s.ns = s.nt*(1 if s.fit else 2)*(4 if rig else 1)      # own motion; smooth outlines: + way^2 x splines outside
    def poly(s, N=720):
        t = np.arange(N)*2*np.pi/N; a, b = s.h
        if s.kind == 'box': P = np.array([[-a, -b], [a, -b], [a, b], [-a, b]])
        elif s.kind == 'hair': R, tt, g = s.dims; u = np.linspace(-s.tm, s.tm, 361); ri = (R-tt/2)/math.cos((u[1]-u[0])/2); P = np.r_[np.c_[(R+tt/2)*np.cos(u), (R+tt/2)*np.sin(u)], np.c_[ri*np.cos(u[::-1]), ri*np.sin(u[::-1])]]
        else: P = np.c_[a*np.cos(t), b*np.sin(t)]
        q, r = math.cos(s.th), math.sin(s.th); return P@np.array([[q, r], [-r, q]])+s.c
    def places(s, x):
        X, Y = frame(x, s.c, s.th); u, v = X[0], Y[0]; n = len(x); a, b = s.h
        def toroom(d, nx, ny, K): q, r = math.cos(s.th), math.sin(s.th); return wayjet(d, q*nx-r*ny, r*nx+q*ny, K)
        if s.kind == 'box':
            p, q = np.abs(u)-a, np.abs(v)-b; su, sv = np.where(u > 0, 1., -1.), np.where(v > 0, 1., -1.); co = (p > 0) & (q > 0); r = np.where(co, np.hypot(p, q), 1.); fx = ~co & (p >= q); d = np.where(co, r, np.maximum(p, q)); return [(toroom(d, np.where(co, su*p/r, su*fx), np.where(co, sv*q/r, sv*~fx), np.where(co, 1/r, 0.)), X, Y, np.ones(len(x), bool))]
        if s.kind == 'disc': r = np.maximum(np.hypot(u, v), 1e-9); return [(toroom(r-a, u/r, v/r, 1/r), X, Y, np.ones(len(x), bool))]
        if s.kind == 'ell':                          # foot by Newton on the angle, start from a fine table
            tt = np.arange(2000)*2*np.pi/2000; t = tt[cKDTree(np.c_[a*np.cos(tt), b*np.sin(tt)]).query(np.c_[u, v])[1]]
            for _ in range(8): C, S = np.cos(t), np.sin(t); f = (u-a*C)*(-a*S)+(v-b*S)*(b*C); g = -(a*a*S*S+b*b*C*C)+(u-a*C)*(-a*C)+(v-b*S)*(-b*S); t = t-np.where(np.abs(g) > 1e-9, f/np.where(g == 0, 1, g), 0)
            C, S = np.cos(t), np.sin(t); nx, ny = b*C, a*S; m = np.hypot(nx, ny); nx, ny = nx/m, ny/m; d = (u-a*C)*nx+(v-b*S)*ny; k = a*b/m**3; k = k/np.maximum(1+k*d, .05); return [(toroom(d, nx, ny, k), X, Y, np.ones(len(x), bool))]
        R, tt, g = s.dims; o = []; ph = np.arctan2(v, u); r = np.maximum(np.hypot(u, v), 1e-9); z = np.zeros(n)
        jr = wayjet(r, u/r, v/r, 1/r); jp = np.stack([z, -v/r**2, u/r**2, 2*u*v/r**4, (v*v-u*u)/r**4, -2*u*v/r**4])
        for e in (1, -1, 0):                         # the two ends past which one can go, and the plain place beside the bar
            if e == 0: th = ph; m = np.abs(ph) <= s.tm; sg = np.where(r > R, 1., -1.); d = np.abs(r-R)-tt/2; D = wayjet(d, sg*u/r, sg*v/r, sg/r); inner = -((s.tm-np.abs(ph))*r); D = np.where(d > 0, D, D)
            else:                                    # frame of the end: A along the bar outward, B across
                tm = e*s.tm; T = np.array([-math.sin(tm), math.cos(tm)])*e; E = np.array([math.cos(tm), math.sin(tm)]); A = u*T[0]+v*T[1]; B = u*E[0]+v*E[1]-R; th = np.where(e*ph > 0, ph, ph+e*2*np.pi); m = (A > 0) & (B > -R); q = np.abs(B)-tt/2; sg = np.where(B > 0, 1., -1.); co = q > 0; rr = np.where(co, np.hypot(A, q), 1.); d = np.where(co, rr, A); N = np.where(co, A/rr, 1.)*T[:, None]+np.where(co, sg*q/rr, 0.)*E[:, None]; D = wayjet(d, N[0], N[1], np.where(co, 1/rr, 0.))
            X_ = R*jp; X_ = X_.copy(); X_[0] = R*th; Y_ = jr.copy(); Y_[0] = r-R; o.append((D, X_, Y_, m))
        return o
    def S(s, X, Y, D, x=None):
        I, F = s.S0(X, Y, D)
        if not s.rig: return I, F                    # rig: own splines x the motions that cost nothing in the present pose: 1, x, y, |x|^2 (r7shr section 5)
        z = np.zeros(len(x)); u, v = (x-s.c).T; o = z+1; n = s.ns//4; m = [np.stack([o, z, z, z, z, z]), np.stack([u, o, z, z, z, z]), np.stack([v, z, o, z, z, z]), np.stack([u*u+v*v, 2*u, 2*v, 2*o, z, 2*o])]
        return np.concatenate([I+n*k for k in range(4)], 1), np.concatenate([mul(q, F) for q in m], 2)
    def S0(s, X, Y, D):
        a, b = s.ext; m = (np.abs(X[0]) <= a) & (np.abs(Y[0]) <= b); I, F = grid(*s.ln, np.clip(X[0], -a, a), np.clip(Y[0], -b, b)); F = comp2(X, Y, F)*m[None, :, None]
        if s.fit: return I, F
        t = np.maximum(D[0], 0); return np.c_[I, I+s.nt], np.concatenate([F, mul(comp(D, t*t, 2*t, 2.*(D[0] > 0)), F)], 2)
class Scene:
    def __init__(s, bodies, room=(8., 6.), h=1., rule='B', rho=0., pw=4., off=(.37, .21), foot=None):
        s.b, s.room, s.h, s.rule, s.rho, s.pw = bodies, room, h, rule[0], rho, pw; s.exact = rule[1:] == '1'; s.ln = [Line(np.r_[[0.]*4, [v for v in np.arange(o*h, L, h) if .35*h < v < L-.35*h], [L]*4], 3) for L, o in zip(room, off)]
        s.nr = s.ln[0].n*s.ln[1].n; i, j = np.divmod(np.arange(s.nr), s.ln[1].n); s.dead = (i < 2) | (i > s.ln[0].n-3) | (j < 2) | (j > s.ln[1].n-3)
        s.sets = [1+(rule[0] == 'B')+len(b.layers) for b in bodies]; s.o = np.cumsum([s.nr]+[b.ns*k for b, k in zip(bodies, s.sets)]); s.N = int(s.o[-1])
    def shares(s, x):
        n = len(x); W = []
        for k in (0, 1):
            for sg, L in ((1., 0.), (-1., s.room[k])): j = np.zeros((6, n)); j[0] = sg*(x[:, k]-L); j[1+k] = sg; W.append((j, np.ones(n, bool)))
        P = [(i, *pl) for i, b in enumerate(s.b) for pl in b.places(x)]; al = [(p[1], p[4]) for p in P]+W; ins = np.zeros(n, bool); own = np.zeros((len(P), n), bool)
        for k, p in enumerate(P): own[k] = (p[1][0] <= 0) & p[4]; ins |= own[k]
        out = []
        for k, (i, D, X, Y, m) in enumerate(P):
            c = np.zeros((6, n)); q = np.zeros((6, n)); c[0, own[k]] = 1; I = np.flatnonzero(m & ~ins & (D[0] < s.b[i].w)); d = D[:, I]; pw = s.pw; Z = con(len(I), s.b[i].w**-pw)
            dp = comp(d, d[0]**pw, pw*d[0]**(pw-1), pw*(pw-1)*d[0]**(pw-2))
            for l, (e, me) in enumerate(al):
                if l == k: continue
                t = d+e[:, I]; g = me[I]*1.; a = np.where(me[I], np.maximum(t[0], 1e-60), 1.); z = comp(t, g*a**-pw, -pw*g*a**(-pw-1), pw*(pw+1)*g*a**(-pw-2)); z = mul(s.fade(e[:, I]), z) if l < len(P) and s.b[P[l][0]].kind == 'hair' else z
                Z = Z+z-mul(dp, mul(Z, z)) if s.exact else Z+z       # exact (rule B1, MY repair): s^p = 1 - product of (1 - share^p): s is 1 ON every other surface, not a sliver before it
            a = Z[0]; r = 1/pw; e = mul(d, comp(Z, a**r, r*a**(r-1), r*(r-1)*a**(r-2))); t = e[0]; v = t < 1; c[:, I] = comp(e, v*(1-t)**2*(1+2*t), -6*v*t*(1-t), v*(12*t-6)); q[:, I] = mul(d, comp(e, v*t*(1-t)**2, v*(1-t)*(1-3*t), v*(6*t-4))); out.append((i, D, X, Y, c, q))
        return out
    def fade(s, e, W=1.4): t = np.clip(e[0]/W, 0, 1); return comp(e, (1-t*t)**2, -4*t*(1-t*t)/W, (12*t*t-4)/W**2*(t < 1)*(e[0] > 0))   # a second place of one bent bar must be let go smoothly: it stops existing far off
    def rows(s, x):
        P = s.shares(x); n = len(x); r = con(n)-sum([p[4] for p in P]); R, C, V = [], [], []
        def put(m, I, F): R.append(np.repeat(m, I.shape[1])); C.append(I.ravel()); V.append(F.reshape(6, -1))
        m = np.flatnonzero(np.abs(r).max(0) > 0)
        if len(m): I, F = grid(*s.ln, x[m, 0], x[m, 1]); put(m, I, mul(r[:, m], F))
        for i, D, X, Y, c, q in P:
            m = np.flatnonzero(np.abs(c).max(0) > 0); b = s.b[i]
            if not len(m): continue
            D, X, Y = D[:, m], X[:, m], Y[:, m]
            I, F = b.S(X, Y, D, x[m]); put(m, I+s.o[i], mul(c[:, m], F)); k = 1
            if s.rule == 'B': put(m, I+s.o[i]+b.ns, mul(q[:, m], F)); k = 2
            for L in b.layers: d = np.maximum(D[0], 0); e = np.exp(-d/L); put(m, I+s.o[i]+k*b.ns, mul(mul(c[:, m], comp(D, d+L*np.expm1(-d/L), 1-e, e/L*(D[0] > 0))), F)); k += 1
        R, C, V = np.concatenate(R), np.concatenate(C), np.concatenate(V, 1); return [sp.csr_matrix((v, (R, C)), (n, s.N)) for v in V]
    def assemble(s, pts, loads, chunk=5000, uold=None):
        x, w, lab = pts; K = 0; s.M = 0; F = np.zeros((s.N, len(loads)))
        for q in np.array_split(np.arange(len(x)), max(1, len(x)//chunk)):
            _, gx, gy, xx, xy, yy = s.rows(x[q]); l = lab[q]; mu = np.r_[1., [b.mu for b in s.b]][l]; m = np.r_[s.rho, [s.rho+b.rhob for b in s.b]][l]; a = np.sqrt(w[q]*mu); A = [sp.diags(2*a)@xy, sp.diags(a)@(yy-xx)]
            if m.any(): a = np.sqrt(w[q]*m); g = sp.vstack([sp.diags(a)@gx, sp.diags(a)@gy]).tocsr(); s.M = s.M+g.T@g; A += [g]
            A = sp.vstack(A).tocsr(); K = K+A.T@A
            for j, (i, f) in enumerate(loads):
                t = l == i+1
                if t.any(): v = f(x[q][t])*w[q][t][:, None]; F[:, j] += gy[t].T@v[:, 0]-gx[t].T@v[:, 1]
        s.K, s.F = K.tocsr(), F; return s
    def solveqr(s, pts, loads, tol=1e-12, chunk=6000):   # the same minimum without forming the matrix of squares: R of the weighted rows, chunk by chunk
        g = s.K.diagonal(); ok = g > 1e-26*g.max(); ok[:s.nr] &= ~s.dead; i = np.flatnonzero(ok); d = 1/np.sqrt(g[i]); x, w, lab = pts; R = np.zeros((0, len(i)))
        for q in np.array_split(np.arange(len(x)), max(1, len(x)//chunk)):
            _, gx, gy, xx, xy, yy = s.rows(x[q]); l = lab[q]; a = np.sqrt(w[q]*np.r_[1., [b.mu for b in s.b]][l]); A = sp.vstack([sp.diags(2*a)@xy, sp.diags(a)@(yy-xx)]).tocsr()[:, i]@sp.diags(d); A = A[np.abs(A).sum(1).A1 > 0 if hasattr(np.abs(A).sum(1), 'A1') else np.asarray(np.abs(A).sum(1)).ravel() > 0]; R = la.qr(np.vstack([R, A.toarray()]), mode='r', overwrite_a=True, check_finite=False)[0][:len(i)]
        U, S, V = la.svd(R); k = S > tol*S[0]; z = V[k].T@((V[k]@(d[:, None]*s.F[i]))/S[k][:, None]**2); s.x = np.zeros_like(s.F); s.x[i] = d[:, None]*z; s.P = s.F.T@s.x; s.res = 0; s.sv = S; return s
    def march(s, f, n, reg=1e-13):                   # n steps under the constant loads (columns of F named in f), fixed pose, from rest: work rate of each load
        K = s.K.toarray(); g = np.diag(K).copy(); ok = g > 1e-26*g.max(); ok[:s.nr] &= ~s.dead; i = np.flatnonzero(ok); d = 1/np.sqrt(g[i]); A = K[np.ix_(i, i)]*d*d[:, None]; L = la.cho_factor(A+reg*np.eye(len(i)), lower=True); c = np.zeros((s.N, len(f))); o = []
        for _ in range(n):
            b = d[:, None]*(s.F[:, f]+s.M@c)[i]; z = la.cho_solve(L, b)
            for _ in range(4): z += la.cho_solve(L, b-A@z)
            c = np.zeros_like(c); c[i] = d[:, None]*z; o.append((s.F[:, f]*c).sum(0))
        return np.array(o)
    def solve(s, reg=1e-13, it=8):
        K = s.K.toarray(); g = np.diag(K).copy(); ok = g > 1e-26*g.max(); ok[:s.nr] &= ~s.dead; i = np.flatnonzero(ok); d = 1/np.sqrt(g[i]); A = K[np.ix_(i, i)]*d*d[:, None]; b = d[:, None]*s.F[i]; L = la.cho_factor(A+reg*np.eye(len(i)), lower=True); z = la.cho_solve(L, b)
        for _ in range(it): z += la.cho_solve(L, b-A@z)
        s.res = float(abs(b-A@z).max()/abs(b).max()); s.x = np.zeros_like(s.F); s.x[i] = d[:, None]*z; s.P = s.F.T@s.x; s.n = len(i); return s
# ------------------------------------------------ the sums: my own size rule and point rule on fitted triangles
def duffy(n): a, w = np.polynomial.legendre.leggauss(n); a, w = (a+1)/2, w/2; u, v = np.meshgrid(a, a); return np.c_[u.ravel(), (v*(1-u)).ravel()], (np.outer(w, w)*(1-u)).ravel()
def corners(p): a, b = p-np.roll(p, 1, 0), np.roll(p, -1, 0)-p; t = np.abs(np.arctan2(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0], (a*b).sum(1))); return p[t > .3]
def points(polys, room=(8., 6.), ts=1., n=6, lay=0., slit=None):
    import triangle as tr
    n4 = 4; V = [np.array([[0, 0], [room[0], 0], [room[0], room[1]], [0, room[1]]], float)]; S = [np.array([[0, 1], [1, 2], [2, 3], [3, 0]])]; reg = [[1e-3, 1e-3, 1, 0]]
    for i, p in enumerate(polys): m = len(p); S.append(np.c_[np.arange(m), (np.arange(m)+1) % m]+n4); V.append(p); n4 += m; reg.append([*inner(p), i+2, 0])
    dense = []; cor = []
    for p in polys:
        q = np.roll(p, -1, 0); o = [a+(b-a)*np.linspace(0, 1, max(2, int(np.hypot(*(b-a))/.004)+1))[:-1, None] for a, b in zip(p, q)]; dense.append(cKDTree(np.concatenate(o))); cor.append(corners(p))
    cor = np.concatenate(cor); ct = cKDTree(cor) if len(cor) else None
    def size(x):
        d = np.array([t.query(x)[0] for t in dense]+[x[:, 0], room[0]-x[:, 0], x[:, 1], room[1]-x[:, 1]]); d.sort(0); z = np.minimum(.35, .1+.4*d[0]); z = np.minimum(z, np.maximum(.5*(d[0]+d[1]), .004))
        if slit is not None: z = np.minimum(z, np.maximum(slit(x), .004))
        if ct is not None: z = np.minimum(z, .006+.4*ct.query(x)[0])
        if lay: z = np.minimum(z, lay+.4*d[0])
        return ts*z
    t = tr.triangulate(dict(vertices=np.concatenate(V), segments=np.concatenate(S), regions=np.array(reg, float)), 'pq30Aa.05')
    for _ in range(16):
        p, e = t['vertices'], t['triangles']; q = p[e]; a, b = q[:, 1]-q[:, 0], q[:, 2]-q[:, 0]; ar = abs(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0])/2; want = .45*size(q.mean(1))**2; bad = ar > want
        if not bad.any(): break
        t = tr.triangulate(dict(vertices=p, triangles=e, segments=t['segments'], triangle_attributes=t['triangle_attributes'], triangle_max_area=np.where(bad, want, -1.)[:, None]), 'rpq30Aa')
    p, e = t['vertices'], t['triangles']; lab = np.round(t['triangle_attributes'][:, 0]).astype(int)-1; r, w = duffy(n); A, a, b = p[e[:, 0]], p[e[:, 1]]-p[e[:, 0]], p[e[:, 2]]-p[e[:, 0]]; J = abs(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0]); x = A[:, None]+r[:, :1]*a[:, None]+r[:, 1:]*b[:, None]; return x.reshape(-1, 2), (J[:, None]*w).ravel(), np.repeat(lab, len(w))
def within(p, q): a, b = p, np.roll(p, -1, 0); m = (a[:, 1] > q[1]) != (b[:, 1] > q[1]); a, b = a[m], b[m]; return (q[0] < a[:, 0]+(q[1]-a[:, 1])*(b[:, 0]-a[:, 0])/(b[:, 1]-a[:, 1])).sum() % 2 == 1
def inner(p):
    L = np.hypot(*(np.roll(p, -1, 0)-p).T); j = int(L.argmax()); a, b = p[j], p[(j+1) % len(p)]; t = (b-a)/L[j]
    for e in (1e-2, 1e-3, 1e-4, 1e-5):
        for s in (1, -1):
            q = (a+b)/2+s*e*np.array([-t[1], t[0]])
            if within(p, q): return q
def misfit(P, R): e = 100*(np.diag(P)/np.diag(R)-1); d = 1/np.sqrt(np.diag(R)); v = la.eigvalsh(P*d*d[:, None], R*d*d[:, None]); return e, 100*(v[0]-1), 100*(v[-1]-1)
