"""Second code for a carried spline grid ("coat") in the plane, written from the design page only. Stream function = (1 - sum c_i) * room splines + sum c_i * S_i,
S_i = splines on a grid in body i's rest shape (+ optional one-sided ramps^2 x splines), carried by a map. Truth: Taylor-Hood triangles (quadratic speed, linear pressure, broken at surfaces).
Jets are arrays (6, n) or (6, n, m): f, x, y, xx, xy, yy."""
import math, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, scipy.linalg as la
# ---------------------------------------------------------------- jets
def jmul(a, b):
    if a.ndim < b.ndim: a = a[:, :, None]
    if b.ndim < a.ndim: b = b[:, :, None]
    f, x, y, xx, xy, yy = a; g, u, v, uu, uv, vv = b
    return np.stack([f*g, x*g+f*u, y*g+f*v, xx*g+2*x*u+f*uu, xy*g+x*v+y*u+f*uv, yy*g+2*y*v+f*vv])
def jone(n, v=1.): z = np.zeros((6, n)); z[0] = v; return z
def jfun(a, f, f1, f2):                            # f(a) for a jet a, slopes given at a[0]
    return np.stack([f, f1*a[1], f1*a[2], f2*a[1]**2+f1*a[3], f2*a[1]*a[2]+f1*a[4], f2*a[2]**2+f1*a[5]])
def jdiv(a, b): i = 1/b[0]; return jmul(a, jfun(b, i, -i*i, 2*i**3))
def jplus2(a): p = a[0] > 0; t = np.where(p, a[0], 0.); return jfun(a, t*t, 2*t, 2.*p)   # one-sided ramp squared
def jq(d, w):                                      # way (jet) -> 0 on the body, 1 beyond w; quadratic start
    e = d[0]/w; m = (e > 0) & (e < 1); return jfun(d, np.where(e <= 0, 0., np.where(e >= 1, 1., e*e*(3-2*e))), np.where(m, 6*e*(1-e)/w, 0.), np.where(m, (6-12*e)/w**2, 0.))
def jpush(X, F):                                   # F jet in rest coordinates, X = (jet of X1, jet of X2) in x
    a, b = X
    if F.ndim == 3: a, b = a[:, :, None], b[:, :, None]
    f, x, y, xx, xy, yy = F; h = lambda i, j, k: xx*a[i]*a[j]+xy*(a[i]*b[j]+a[j]*b[i])+yy*b[i]*b[j]+x*a[k]+y*b[k]
    return np.stack([f, x*a[1]+y*b[1], x*a[2]+y*b[2], h(1, 1, 3), h(1, 2, 4), h(2, 2, 5)])
# ---------------------------------------------------------------- splines
def spl(kn, p, x):                                 # first index, (3, n, p+1) nonzero splines with two slopes
    kn = np.asarray(kn, float); n = len(kn)-p-1; i = np.clip(np.searchsorted(kn, x, 'right')-1, p, n-1); N = [np.ones((len(x), 1))]
    for q in range(1, p+1):
        o = np.zeros((len(x), q+1)); P = N[-1]
        for r in range(q): a, b = kn[i-q+1+r], kn[i+1+r]; t = P[:, r]/(b-a); o[:, r] += (b-x)*t; o[:, r+1] += (x-a)*t
        N.append(o)
    def der(P, q):                                 # slopes of degree-q combination from degree q-1 values/slopes
        o = np.zeros((len(x), q+1))
        for r in range(q): t = q*P[:, r]/(kn[i+1+r]-kn[i-q+1+r]); o[:, r] -= t; o[:, r+1] += t
        return o
    return i-p, np.stack([N[p], der(N[p-1], p), der(der(N[p-2], p-1), p)])
def tens(ks, ps, x, y):                            # (n, m) column numbers, (6, n, m) jets
    i, A = spl(ks[0], ps[0], x); j, B = spl(ks[1], ps[1], y); n2 = len(ks[1])-ps[1]-1; m = lambda a, b: (A[a][:, :, None]*B[b][:, None, :]).reshape(len(x), -1)
    I = ((i[:, None]+np.arange(ps[0]+1))[:, :, None]*n2+(j[:, None]+np.arange(ps[1]+1))[:, None, :]).reshape(len(x), -1)
    return I, np.stack([m(0, 0), m(1, 0), m(0, 1), m(2, 0), m(1, 1), m(0, 2)])
def knots(e, p, dbl=()):                           # e: breakpoints; dbl: those where the second slope may jump
    k = [e[0]]*(p+1)
    for v in e[1:-1]: k += [v]*(p-1 if any(abs(v-d) < 1e-9 for d in dbl) else 1)
    return np.array(k+[e[-1]]*(p+1), float)
# ---------------------------------------------------------------- maps: x -> rest jets
class Rigid:
    def __init__(s, c, th=0.): s.c, s.th = np.array(c, float), th
    def fwd(s, X): c, q = math.cos(s.th), math.sin(s.th); return X@np.array([[c, q], [-q, c]])+s.c
    def inv(s, x):
        c, q = math.cos(s.th), math.sin(s.th); d = x-s.c; o = np.ones(len(x)); z = 0*o
        return np.stack([c*d[:, 0]+q*d[:, 1], c*o, q*o, z, z, z]), np.stack([-q*d[:, 0]+c*d[:, 1], -q*o, c*o, z, z, z])
class Bend(Rigid):                                 # curvature k: centre line an arc, cross lines stay straight; X = angle/k, Y = way from the line
    def __init__(s, c, th, k): super().__init__(c, th); s.k = k
    def fwd(s, X): k = s.k; r = 1/k-X[:, 1]; return super().fwd(np.stack([r*np.sin(k*X[:, 0]), 1/k-r*np.cos(k*X[:, 0])], 1))
    def inv(s, x):
        a, b = super().inv(x); k = s.k; b = -b; b[0] += 1/k; r2 = a[0]**2+b[0]**2; r = np.sqrt(r2); X = np.arctan2(a[0], b[0])/k; Y = 1/k-r; A, B = a[0], b[0]; z = np.stack
        F = z([X, B/r2/k, -A/r2/k, -2*A*B/r2**2/k, (A*A-B*B)/r2**2/k, 2*A*B/r2**2/k]); G = z([Y, -A/r, -B/r, -B*B/r**3, A*B/r**3, -A*A/r**3]); return jpush((a, b), F), jpush((a, b), G)
# ---------------------------------------------------------------- shapes in the rest frame: outline (dense polygon), jets of way out, ramps
def cap(P, m):                                     # polygon -> points at most m apart
    o = []
    for a, b in zip(P, np.roll(P, -1, 0)): n = max(1, math.ceil(np.hypot(*(b-a))/m-1e-9)); o += [a+(b-a)*i/n for i in range(n)]
    return np.array(o)
def jlin(X, Y, n, o): z = 0*X; return np.stack([(X-o[0])*n[0]+(Y-o[1])*n[1], z+n[0], z+n[1], z, z, z])
def jrad(X, Y, o, R): x, y = X-o[0], Y-o[1]; r = np.maximum(np.hypot(x, y), 1e-9); return np.stack([r-R, x/r, y/r, y*y/r**3, -x*y/r**3, x*x/r**3])
def segway(X, Y, a, b, side=0):                    # way to a segment as a jet (true distance), always >= 0
    a, b = np.array(a, float), np.array(b, float); L = np.hypot(*(b-a)); t = (b-a)/L; s = (X-a[0])*t[0]+(Y-a[1])*t[1]; n = np.array([t[1], -t[0]]); q = jlin(X, Y, n, a); q = q*np.where(q[0] < 0, -1., 1.)
    A, B = jrad(X, Y, a, 0.), jrad(X, Y, b, 0.); return np.where(s < 0, A, np.where(s > L, B, q))
class Shape:
    """out(X, Y): jet of the way out of the shape (<= 0 inside); ramps(X, Y): list of jets r (used as r+^2 x splines)"""
    def __init__(s, poly, box=None, ramps=None, way=None, curved=False, R=None, isbox=False): s.poly = np.array(poly, float); s.box = np.array(box if box is not None else [s.poly.min(0), s.poly.max(0)], float); s.ramps = ramps or (lambda X, Y: []); s.way = way; s.curved = curved; s.R = R; s.isbox = isbox
    def inside(s, X, Y):
        P = s.poly; Q = np.roll(P, -1, 0); r = np.zeros(len(X), bool)
        for (ax, ay), (bx, by) in zip(P, Q):
            if ay != by: m = (ay > Y) != (by > Y); r ^= m & (X < (bx-ax)*(Y-ay)/(by-ay)+ax)
        return r
    def foot(s, X, Y):                             # nearest surface point, jets in rest coordinates; inside points return themselves
        jx, jy = jlin(X, Y, (1, 0), (0, 0)), jlin(X, Y, (0, 1), (0, 0)); ins = s.out(X, Y)[0] <= 0
        if s.R: r = np.maximum(np.hypot(X, Y), 1e-9); q = jrad(X, Y, (0, 0), 0.); q = jfun(q, s.R/q[0], -s.R/q[0]**2, 2*s.R/q[0]**3); P, Q = jmul(jx, q), jmul(jy, q)
        elif s.isbox:                              # way vector (a^2, b^2)/sqrt(a^2 + b^2), a, b >= 0 the ways out of the two pairs of faces: = nearest-point vector beside a face, slopes continuous round a corner
            h = s.box[1]; sx, sy = np.where(X > 0, 1., -1.), np.where(Y > 0, 1., -1.); a, b = jx*sx, jy*sy; a[0] -= h[0]; b[0] -= h[1]; a = np.where(a[0] > 0, a, 0*a); b = np.where(b[0] > 0, b, 0*b); a2, b2 = jmul(a, a), jmul(b, b); r = a2+b2; e = np.maximum(r[0], 1e-28); r = jfun(r, e**-.5, -.5*e**-1.5, .75*e**-2.5); P, Q = jx-sx*jmul(a2, r), jy-sy*jmul(b2, r)
        else:
            best = np.full(len(X), np.inf); P, Q = np.zeros((6, len(X))), np.zeros((6, len(X)))
            for a, b in zip(s.poly, np.roll(s.poly, -1, 0)):
                L = np.hypot(*(b-a)); t = (b-a)/L; u = jlin(X, Y, t, a); i, o = u[0] <= 0, u[0] >= L; u = np.where(i, 0*u, np.where(o, jone(len(X), L), u)); p, q = t[0]*u, t[1]*u; p[0] += a[0]; q[0] += a[1]; d = np.hypot(X-p[0], Y-q[0]); k = d < best; best = np.where(k, d, best); P = np.where(k, p, P); Q = np.where(k, q, Q)
        return np.where(ins, jx, P), np.where(ins, jy, Q)
    def out(s, X, Y):
        if s.way: return s.way(X, Y)
        P, Q = s.poly, np.roll(s.poly, -1, 0); best = segway(X, Y, P[0], Q[0])
        for a, b in zip(P[1:], Q[1:]): w = segway(X, Y, a, b); best = np.where(w[0] < best[0], w, best)
        return best*np.where(s.inside(X, Y), -1., 1.)
def boxshape(a, b): h = np.array([a, b])/2; return Shape([[-h[0], -h[1]], [h[0], -h[1]], [h[0], h[1]], [-h[0], h[1]]], isbox=True)
def disc(R, n=240): t = np.arange(n)*2*np.pi/n; R_ = R; return Shape(np.stack([R_*np.cos(t), R_*np.sin(t)], 1), ramps=lambda X, Y: [jrad(X, Y, (0, 0), R)], way=lambda X, Y: jrad(X, Y, (0, 0), R), curved=True, R=R)
def runion(a, b):                                  # smooth-except-at-the-corner union of two outward ways (R-function): a + b - sqrt(a^2 + b^2)
    q = jmul(a, a)+jmul(b, b); r = np.maximum(q[0], 1e-28); return a+b-jfun(q, r**.5, .5*r**-.5, -.25*r**-1.5)
def rinter(a, b): return -runion(-a, -b)
# ---------------------------------------------------------------- body = shape + map + grid
class Body:
    def __init__(s, shape, mp, mu, hb=.5, p=(3, 3), w=1., fit=True, near=(.15, .05), rho=0., out=1, share='way', cs=None, reach=None):
        """fit: knots on the box's own faces with jumps allowed (boxes only); else a plain grid + the shape's ramps. near: closer knots beside faces (fit only)."""
        s.sh, s.mp, s.mu, s.w, s.p, s.rho, s.share, s.fit = shape, mp, mu, w, p, rho, share, fit; s.ks = []; s.br = []
        for d in range(2):
            lo, hi = shape.box[0][d], shape.box[1][d]; L = hi-lo
            if fit:
                m = max(1, math.ceil(L/hb-1e-9)) if d == 0 else max(1, math.ceil(L/(1.2*hb)-1e-9)); m = max(m, 2) if d == 0 else m; e = np.linspace(lo, hi, m+1); tn = [t for t in near if t < .99*L/m]; e = np.unique(np.round(np.r_[e, [lo+t for t in tn], [hi-t for t in tn]], 12)); c = np.array(sorted(set(tuple(near)+(cs or (.45*w, w))))); c = c[c <= w+1e-12]; e = np.r_[lo-c[::-1], e, hi+c]; s.ks.append(knots(e, p[d], (lo, hi)))
            else: n = max(1, round((L+2*w)/hb)); e = np.linspace(lo-w, hi+w, n+1); s.ks.append(knots(e, p[d]))
            s.br.append(e)
        s.nt = (len(s.ks[0])-p[0]-1)*(len(s.ks[1])-p[1]-1); z = np.zeros(1); s.nr = 0 if fit else len(shape.ramps(z, z)); s.n = s.nt*(1+s.nr); s.ref = shape.poly.mean(0) if not shape.curved else np.zeros(2)
    def world(s, m=None): return s.mp.fwd(cap(s.sh.poly, m) if m else s.sh.poly)
    def ingrid(s, X, Y): return (X > s.br[0][0]) & (X < s.br[0][-1]) & (Y > s.br[1][0]) & (Y < s.br[1][-1])
    def q(s, X, Y):                                # 0 on the body, 1 beyond the coat, jet in rest coordinates
        if s.share == 'way': return jq(s.sh.out(X, Y), s.w)
        (a, b), (c, d) = s.sh.box; mx, my = (a+c)/2, (b+d)/2; sx, sy = np.where(X > mx, 1., -1.), np.where(Y > my, 1., -1.); A = 1.*0+jq(jlin(X, Y, (1, 0), (mx, 0))*sx-np.r_[(c-a)/2, np.zeros(5)][:, None], s.w); B = jq(jlin(X, Y, (0, 1), (0, my))*sy-np.r_[(d-b)/2, np.zeros(5)][:, None], s.w)
        A, B = -A, -B; A[0] += 1; B[0] += 1; r = -jmul(A, B); r[0] += 1; return r
    def funcs(s, X, Y):
        I, T = tens(s.ks, s.p, X, Y); Is, Ts = [I], [T]
        if s.nr:
            for k, r in enumerate(s.sh.ramps(X, Y)): Is.append(I+s.nt*(k+1)); Ts.append(jmul(r[1] if isinstance(r, tuple) else jplus2(r), T))
        return np.concatenate(Is, 1), np.concatenate(Ts, 2)
class Scene:
    def __init__(s, bodies, room=(8., 6.), h=1., off=(.37, .21), mu=1., rho=0., walls=True, wz=1., rule='p'):
        """rho: density / time step of the fluid; a body's own rho is added inside it. walls: the share knows the four walls"""
        s.b, s.room, s.h, s.mu, s.rho, s.walls, s.wz, s.rule = bodies, room, h, mu, rho, walls, wz, rule; s.kr = []
        for L, o in zip(room, off): g = np.arange((o % 1)*h, L-1e-9, h); g = g[(g > .35*h) & (g < L-.35*h)]; s.kr.append(np.r_[[0.]*4, g, [L]*4])
        s.nr = np.array([len(k)-4 for k in s.kr]); s.nroom = int(np.prod(s.nr)); s.o = np.cumsum([s.nroom]+[b.n for b in bodies]); s.N = int(s.o[-1])
        a, b = np.divmod(np.arange(s.nroom), s.nr[1]); s.dead = (a < 2) | (a >= s.nr[0]-2) | (b < 2) | (b >= s.nr[1]-2)
    def shares(s, x):
        n = len(x); R = [b.mp.inv(x) for b in s.b]; ok = [b.ingrid(r[0][0], r[1][0]) for b, r in zip(s.b, R)]; qs = []
        for b, r, o in zip(s.b, R, ok):
            q = jone(n)
            if o.any(): q[:, o] = jpush((r[0][:, o], r[1][:, o]), b.q(r[0][0][o], r[1][0][o]))
            qs.append(q)
        if s.rule in 'HF': return s.sharesH(x, R, ok)
        it = list(qs)
        if s.walls:
            zs = []
            for d in (0, 1):
                for sg, L in ((1., 0.), (-1., s.room[d])):
                    w = np.zeros((6, n)); w[0] = np.maximum(sg*(x[:, d]-L), 0); w[1+d] = sg; z = jq(w, s.wz)
                    if (z[0] < 1).any(): zs.append(z)
            if s.rule == 'prod' and zs:
                z = zs[0]
                for y in zs[1:]: z = jmul(z, y)
                zs = [z]
            it += zs
        P = []                                     # c_i = p_i/(1 + sum p over bodies and walls), p = 1/q - 1, multiplied out
        for i in range(len(it)):
            t = -it[i]; t[0] += 1
            for j in range(len(it)):
                if j != i: t = jmul(t, it[j])
            P.append(t)
        D = jone(n)
        for q in it: D = jmul(D, q)
        D = D+sum(P) if P else D; return [jdiv(p, D) for p in P[:len(qs)]], R, ok
    def ways(s, x, R):                             # true ways out of every body and off every wall, jets in x
        D = [jpush(r, b.sh.out(r[0][0], r[1][0])) for b, r in zip(s.b, R)]
        for d in (0, 1):
            for sg, L in ((1., 0.), (-1., s.room[d])): w = np.zeros((6, len(x))); w[0] = sg*(x[:, d]-L); w[1+d] = sg; D.append(w)
        return D
    def sharesH(s, x, R, ok):
        """seat R7ACO's own rule: c_i = H(s_i), H = (1-s)^2(1+2s), s_i = d_i (w^-4 + sum_j (d_i+d_j)^-4)^(1/4): the film's own profile, so a squeezed film needs only the body's rigid motion"""
        n = len(x); D = s.ways(x, R); C = []; s.sj = []
        for i, b in enumerate(s.b):
            c = np.zeros((6, n)); c[0, D[i][0] <= 0] = 1; m = (D[i][0] > 0) & (D[i][0] < b.w) & ok[i]
            for j in range(len(D)):
                if j != i: m &= D[j][0] > 0
            m = np.flatnonzero(m); di = D[i][:, m]; S = jone(len(m), b.w**-4.)
            for j in range(len(D)):
                if j != i: q = di+D[j][:, m]; a = q[0]; S = S+jfun(q, a**-4, -4*a**-5, 20*a**-6)
            a = S[0]; v = jmul(di, jfun(S, a**.25, .25*a**-.75, -.1875*a**-1.75)); e = v[0]; k = e < 1; c[:, m] = jfun(v, np.where(k, (1-e)**2*(1+2*e), 0), np.where(k, -6*e*(1-e), 0), np.where(k, 12*e-6, 0)); C.append(c); f = np.zeros((6, n)); a = 1+2*e; f[:, m] = jfun(v, 2*e/a, 2/a**2, -8/a**3); s.sj.append(f)
        return C, R, ok
    def rows(s, x, want=None):
        """five sparse blocks (psi_x, psi_y, psi_xx, psi_xy, psi_yy) and psi at points x"""
        n = len(x); c, R, ok = s.shares(x); r = -sum(c) if c else jone(n, 0.); r[0] += 1; rr, cc, vv = [], [], []
        def put(p, I, T): rr.append(np.repeat(p, I.shape[1])); cc.append(I.ravel()); vv.append(T.reshape(6, -1))
        m = np.flatnonzero(np.abs(r).max(0) > 0)
        if len(m): I, T = tens(s.kr, (3, 3), x[m, 0], x[m, 1]); put(m, I, jmul(r[:, m], T))
        for i, b in enumerate(s.b):
            m = np.flatnonzero(ok[i] & (np.abs(c[i]).max(0) > 0))
            if len(m): X, Y = R[i][0][:, m], R[i][1][:, m]
            if len(m) and s.rule == 'F':           # read the body's splines at way d/(1+2s) in place of d: then a rigid motion gives the film's exact profile, squeeze and slide
                P, Q = b.sh.foot(X[0], Y[0]); P, Q = jpush((X, Y), P), jpush((X, Y), Q); f = s.sj[i][:, m]; X, Y = X-jmul(X-P, f), Y-jmul(Y-Q, f)
            if len(m): I, T = b.funcs(X[0], Y[0]); put(m, I+s.o[i], jmul(c[i][:, m], jpush((X, Y), T)))
        rr, cc, vv = np.concatenate(rr), np.concatenate(cc), np.concatenate(vv, 1); g = lambda k: sp.csr_matrix((vv[k], (rr, cc)), (n, s.N)); return [g(k) for k in (1, 2, 3, 4, 5, 0)]
    def assemble(s, x, w, lab, loads, uold=None, chunk=6000, el=None):
        K = 0; F = np.zeros((s.N, len(loads)+(uold is not None)))
        for q in np.array_split(np.arange(len(x)), max(1, len(x)//chunk)):
            gx, gy, xx, xy, yy, _ = s.rows(x[q]); mu = np.full(len(q), s.mu); m = np.full(len(q), s.rho)
            for i, b in enumerate(s.b): t = lab[q] == i+1; mu[t] = b.mu; m[t] += b.rho
            a = np.sqrt(w[q]*mu); A = sp.vstack([sp.diags(2*a)@xy, sp.diags(a)@(yy-xx)]+([sp.diags(np.sqrt(w[q]*m))@gx, sp.diags(np.sqrt(w[q]*m))@gy] if m.any() else [])).tocsr(); K = K+A.T@A
            if el is not None:                     # el: F at points (n, 2, 2) where lab > 0, G, Gdt
                t = np.flatnonzero(lab[q] > 0)
                if len(t):
                    f_ = el['F'][q[t]]; a_ = np.sqrt(w[q[t]]*el['Gdt']); dg = lambda v: sp.diags(v); X, Y, Z = xx[t], xy[t], yy[t]; E = [dg(f_[:, 0, k])@Y+dg(f_[:, 1, k])@Z for k in (0, 1)]+[-(dg(f_[:, 0, k])@X+dg(f_[:, 1, k])@Y) for k in (0, 1)]; A = sp.vstack([dg(a_)@v for v in E]).tocsr(); K = K+A.T@A
                    B_ = np.einsum('nab,ncb->nac', f_, f_); g_ = -el['G']*w[q[t]]; F[:, -1] += Y.T@(g_*(B_[:, 0, 0]-B_[:, 1, 1]))+Z.T@(g_*B_[:, 0, 1])-X.T@(g_*B_[:, 0, 1])
            for j, (i, f) in enumerate(loads):
                t = lab[q] == i+1
                if t.any(): v = f(x[q][t])*w[q][t][:, None]; F[:, j] += gy[t].T@v[:, 0]-gx[t].T@v[:, 1]
            if uold is not None: v = uold(q)*(w[q]*m)[:, None]; F[:, -1] += gy.T@v[:, 0]-gx.T@v[:, 1]
        s.K, s.F = K.tocsr(), F; return s
    def solve(s, reg=1e-13, it=6):
        K, F = s.K.toarray(), s.F.copy(); dg = np.diag(K).copy(); live = dg > 1e-26*dg.max(); live[:s.nroom] &= ~s.dead; i = np.flatnonzero(live); d = 1/np.sqrt(dg[i]); A = K[np.ix_(i, i)]*d[:, None]*d[None]; b = d[:, None]*F[i]; s.live, s.d, s.A, s.B = i, d, A, b
        L = la.cho_factor(A+reg*np.eye(len(i)), lower=True, check_finite=False); z = la.cho_solve(L, b)
        for _ in range(it): z += la.cho_solve(L, b-A@z)
        s.res = float(abs(b-A@z).max()/abs(b).max()); s.c = np.zeros_like(F); s.c[i] = d[:, None]*z; s.P = F.T@s.c; s.nlive = len(i); return s
    def vel(s, x):                                 # (n, 2, loads)
        g = s.rows(x); return np.stack([g[1]@s.c, -(g[0]@s.c)], 1)
# ---------------------------------------------------------------- loads: on body i, about its centre
def loads(b, i, soft=True):
    c = b.mp.fwd(np.zeros((1, 2)))[0]; L = (b.sh.box[1]-b.sh.box[0]).max(); P = b.sh.poly; Q = np.roll(P, -1, 0); A = abs((P[:, 0]*Q[:, 1]-P[:, 1]*Q[:, 0]).sum())/2; f = [(i, lambda x: np.stack([0*x[:, 0]+1/A, 0*x[:, 0]], 1)), (i, lambda x: np.stack([0*x[:, 0], 0*x[:, 0]+1/A], 1)), (i, lambda x: np.stack([-(x[:, 1]-c[1]), x[:, 0]-c[0]], 1)/A)]
    if soft:
        def bend(x): X, Y = b.mp.inv(x); v = 6*(X[0]/L)**2-.5; n = np.stack([Y[1], Y[2]], 1); return n*v[:, None]/A
        f += [(i, lambda x: np.stack([x[:, 0]-c[0], -(x[:, 1]-c[1])], 1)/A), (i, bend)]
    return f
# ---------------------------------------------------------------- fitted triangles: exact-sums points and the truth
GP = None
def trirule(n):                                    # collapsed Gauss rule on the unit triangle, exact to degree 2n-2
    a, w = np.polynomial.legendre.leggauss(n); a, w = (a+1)/2, w/2; u, v = np.meshgrid(a, a, indexing='ij'); W = np.outer(w, w)*(1-u); return np.stack([u.ravel(), (v*(1-u)).ravel()], 1), W.ravel()
def mesh(polys, room, size, hs=.25, extra=None):
    """polys: outlines in the room; size(x) -> target edge length"""
    import triangle as tr
    V = [np.array([[0, 0], [room[0], 0], [room[0], room[1]], [0, room[1]]], float)]; S = [np.array([[0, 1], [1, 2], [2, 3], [3, 0]])]; H = []; n = 4
    for P in polys: m = len(P); V.append(P); S.append(np.stack([np.arange(m), (np.arange(m)+1) % m], 1)+n); n += m
    d = dict(vertices=np.concatenate(V), segments=np.concatenate(S)); R = [[1e-3, 1e-3, 1, 0]]
    for i, P in enumerate(polys): R.append([*_inpoint(P), i+2, 0])
    d['regions'] = np.array(R, float); t = tr.triangulate(d, 'pq30Aa%g' % (hs**2))
    for _ in range(14):
        p, e = t['vertices'], t['triangles']; q = p[e]; ar = abs((q[:, 1, 0]-q[:, 0, 0])*(q[:, 2, 1]-q[:, 0, 1])-(q[:, 1, 1]-q[:, 0, 1])*(q[:, 2, 0]-q[:, 0, 0]))/2; want = .45*size(q.mean(1))**2; bad = ar > want
        if not bad.any(): break
        t = dict(vertices=p, triangles=e, segments=t['segments'], triangle_attributes=t['triangle_attributes'], triangle_max_area=np.where(bad, want, -1.)[:, None]); t = tr.triangulate(t, 'rpq30Aa')
    return t['vertices'], t['triangles'], np.round(t['triangle_attributes'][:, 0]).astype(int)-1
def _inpoint(P):
    s = Shape(P); L = np.hypot(*(np.roll(P, -1, 0)-P).T); j = int(L.argmax()); a, b = P[j], P[(j+1) % len(P)]; m = (a+b)/2; t = (b-a)/L[j]; n = np.array([t[1], -t[0]])
    for e in 10.**-np.arange(2, 9):
        for g in (e, -e):
            q = m+g*n
            if s.inside(q[:1], q[1:])[0]: return q
def mpts(M, n):
    V, T, lab = M; r, w = trirule(n); a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]; J = abs((b-a)[:, 0]*(c-a)[:, 1]-(b-a)[:, 1]*(c-a)[:, 0]); x = a[:, None]+r[None, :, :1]*(b-a)[:, None]+r[None, :, 1:]*(c-a)[:, None]; return x.reshape(-1, 2), (J[:, None]*w).ravel(), np.repeat(lab, len(w))
class FEM:
    def __init__(s, sc, M, loads, uold=None, el=None):
        V, T, lab = M; s.V, s.T, s.lab, nv = V, T, lab, len(V); E = np.sort(np.concatenate([T[:, [1, 2]], T[:, [2, 0]], T[:, [0, 1]]]), 1); u, ie = np.unique(E, axis=0, return_inverse=True); ie = ie.reshape(3, -1).T; s.G = G = np.c_[T, ie+nv]; N = nv+len(u); xy = np.r_[V, V[u].mean(1)]; s.xy = xy
        key = T.astype(np.int64)*(len(sc.b)+1)+lab[:, None]; up, ip = np.unique(key, return_inverse=True); ip = ip.reshape(T.shape); NP = len(up)
        a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]; det = (b-a)[:, 0]*(c-a)[:, 1]-(b-a)[:, 1]*(c-a)[:, 0]; iJ = np.stack([np.stack([(c-a)[:, 1], -(c-a)[:, 0]], 1), np.stack([-(b-a)[:, 1], (b-a)[:, 0]], 1)], 1)/det[:, None, None]; r, w = trirule(4); B, dB, L = s.p2(r); g = np.einsum('qia,tab->tqib', dB, iJ); W = abs(det)[:, None]*w; mu = np.full(len(T), sc.mu); m = np.full(len(T), sc.rho)
        for i, bd in enumerate(sc.b): t = lab == i+1; mu[t] = bd.mu; m[t] += bd.rho
        Mm = np.einsum('tq,qi,qj->tij', W*m[:, None], B, B); X = np.einsum('tq,tqia,tqjb->tijab', W*mu[:, None], g, g); d = X[..., 0, 0]+X[..., 1, 1]; Kb = {(p, q): (d+Mm)*(p == q)+X[..., q, p] for p in (0, 1) for q in (0, 1)}; Bp = -np.einsum('tq,ql,tqia->tlia', W, L, g)
        gd = getattr(sc, 'gd', 0.)                 # consistent extra term gd x stiffness x (div u)^2 (seat R7CON): keeps trapped water from leaking
        if gd:
            for (p, q) in Kb: Kb[p, q] = Kb[p, q]+gd*np.einsum('tq,tqi,tqj->tij', W*mu[:, None], g[..., p], g[..., q])
        if el is not None:                         # stretch stored at the quadrature points of the triangles el['t']: G/2 |(1 + dt grad u) F|^2
            t = el['t']; z = np.einsum('tq,tqia,tqab,tqjb->tij', W[t]*el['Gdt'], g[t], el['B'], g[t]); Kb[0, 0][t] += z; Kb[1, 1][t] += z
            if 'Fm' in el:                         # rubber less G(det F - 1): no pull at rest (seat R7ATE)
                Dk = np.einsum('tqib,tqbk->tqik', g[t], el['Fm']); z = np.einsum('tq,tqi,tqj->tij', W[t]*el['Gdt'], Dk[..., 0], Dk[..., 1]); z = z.transpose(0, 2, 1)-z; Kb[0, 1][t] += z; Kb[1, 0][t] += z.transpose(0, 2, 1)
        s.g, s.W, s.B = g, W, B
        I = np.repeat(G[:, :, None], 6, 2); J = np.repeat(G[:, None], 6, 1); R, C, D = [], [], []
        for (p, q), k in Kb.items(): R.append((I+p*N).ravel()); C.append((J+q*N).ravel()); D.append(k.ravel())
        P = np.repeat(ip[:, :, None], 6, 2)+2*N; Q = np.repeat(G[:, None], 3, 1)
        for p in (0, 1): R += [P.ravel(), (Q+p*N).ravel()]; C += [(Q+p*N).ravel(), P.ravel()]; D += [Bp[..., p].ravel()]*2
        n = 2*N+NP; A = sp.csc_matrix((np.concatenate(D), (np.concatenate(R), np.concatenate(C))), (n, n)); F = np.zeros((n, len(loads)+(uold is not None))); xq = np.einsum('ql,tla->tqa', L, V[T])
        for j, (i, f) in enumerate(loads):
            t = np.flatnonzero(lab == i+1); v = f(xq[t].reshape(-1, 2)).reshape(len(t), -1, 2)
            for p in (0, 1): np.add.at(F[:, j], (G[t]+p*N).ravel(), np.einsum('tq,qi,tq->ti', W[t], B, v[..., p]).ravel())
        if uold is not None:
            v = uold(xq.reshape(-1, 2), np.repeat(lab, len(w))).reshape(len(T), -1, 2)
            for p in (0, 1): np.add.at(F[:, -1], (G+p*N).ravel(), np.einsum('tq,qi,tq->ti', W*m[:, None], B, v[..., p]).ravel())
        if el is not None and 'Fm' in el:
            F0 = el['F0']; pq = (F0[..., 0, 0]-F0[..., 1, 1], F0[..., 0, 1]+F0[..., 1, 0]); w_ = W[el['t']]
            for p, (a_, b_) in enumerate(((Dk[..., 0], Dk[..., 1]), (-Dk[..., 1], Dk[..., 0]))): np.add.at(F[:, -1], (G[el['t']]+p*N).ravel(), -el['G']*(np.einsum('tq,tqi->ti', w_*pq[0], a_)+np.einsum('tq,tqi->ti', w_*pq[1], b_)).ravel())
        elif el is not None:
            for p in (0, 1): np.add.at(F[:, -1], (G[el['t']]+p*N).ravel(), -el['G']*np.einsum('tq,tqa,tqia->ti', W[el['t']], el.get('S', el['B'])[:, :, p], g[el['t']]).ravel())
        o = (np.abs(xy[:, 0]) < 1e-9) | (np.abs(xy[:, 0]-sc.room[0]) < 1e-9) | (np.abs(xy[:, 1]) < 1e-9) | (np.abs(xy[:, 1]-sc.room[1]) < 1e-9); fr = np.flatnonzero(np.r_[~o, ~o, np.ones(NP, bool)]); fr = fr[fr != 2*N]; s.N = N; A = A[fr][:, fr]; z = np.zeros((n, F.shape[1])); lu = sla.splu(A, permc_spec='COLAMD'); y = lu.solve(F[fr]); y += lu.solve(F[fr]-A@y); z[fr] = y; s.z = z; s.P = F.T@z; s.n = n
    @staticmethod
    def p2(r):
        x, y = r.T; l = np.stack([1-x-y, x, y], 1); d = np.array([[-1., -1], [1, 0], [0, 1]]); B = np.c_[l*(2*l-1), 4*l[:, 1]*l[:, 2], 4*l[:, 2]*l[:, 0], 4*l[:, 0]*l[:, 1]]; D = np.concatenate([(4*l-1)[:, :, None]*d[None], np.stack([4*(l[:, i, None]*d[j]+l[:, j, None]*d[i]) for i, j in ((1, 2), (2, 0), (0, 1))], 1)], 1); return B, D, l
def pct(P, Q):
    P, Q = (P+P.T)/2, (Q+Q.T)/2; e = 100*np.diag(P)/np.diag(Q)-100; d = 1/np.sqrt(np.diag(Q)); w = 100*(la.eigh(P*d*d[:, None], Q*d*d[:, None], eigvals_only=True)-1); return e, w.min(), w.max()
