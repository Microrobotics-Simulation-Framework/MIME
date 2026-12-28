"""R7SE2: second code of "the body is read, not continued", from the words of r7co2's IDEA.md only. Plane, potential psi, u = (psi_y, -psi_x).
jet = array (6, ...): value, x, y, xx, xy, yy."""
import numpy as np, math
def jm(a, b): return np.stack([a[0]*b[0], a[1]*b[0]+a[0]*b[1], a[2]*b[0]+a[0]*b[2], a[3]*b[0]+2*a[1]*b[1]+a[0]*b[3], a[4]*b[0]+a[1]*b[2]+a[2]*b[1]+a[0]*b[4], a[5]*b[0]+2*a[2]*b[2]+a[0]*b[5]])
def jf(a, f, g, h): return np.stack([f, g*a[1], g*a[2], g*a[3]+h*a[1]**2, g*a[4]+h*a[1]*a[2], g*a[5]+h*a[2]**2])
def jpow(a, p): v = a[0]; return jf(a, v**p, p*v**(p-1), p*(p-1)*v**(p-2))
def jinv(a): return jpow(a, -1.)
def jc(v, n): z = np.zeros((6, n)); z[0] = v; return z
def jxy(x): a = jc(x[:, 0], len(x)); a[1] = 1; b = jc(x[:, 1], len(x)); b[2] = 1; return a, b
def chain(S, X, Y):                                # S (6, n, k) in rest coordinates; X, Y jets
    e = lambda q: q[:, None]; a, b, c, d = map(e, (X[1], X[2], Y[1], Y[2])); v, s1, s2, s11, s12, s22 = S
    return np.stack([v, s1*a+s2*c, s1*b+s2*d, s11*a*a+2*s12*a*c+s22*c*c+s1*e(X[3])+s2*e(Y[3]), s11*a*b+s12*(a*d+b*c)+s22*c*d+s1*e(X[4])+s2*e(Y[4]), s11*b*b+2*s12*b*d+s22*d*d+s1*e(X[5])+s2*e(Y[5])])
# ---- maps rest -> room
class Aff:
    aff = True
    def __init__(s, c, th=0.): s.c = np.array(c, float); s.R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    def fwd(s, X): return X@s.R.T+s.c
    def inv(s, x, y):                              # jets in, jets out
        x, y = x.copy(), y.copy(); x[0] = x[0]-s.c[0]; y[0] = y[0]-s.c[1]; return s.R[0, 0]*x+s.R[1, 0]*y, s.R[0, 1]*x+s.R[1, 1]*y
class Bent(Aff):                                   # middle line along rest axis 1 bent to radius 1/k
    aff = False
    def __init__(s, c, th, k): super().__init__(c, th); s.k = k
    def fwd(s, X): r = 1/s.k-X[:, 1]; a = s.k*X[:, 0]; return super().fwd(np.stack([r*np.sin(a), 1/s.k-r*np.cos(a)], 1))
    def inv(s, x, y):
        k = abs(s.k); g = np.sign(s.k); x, y = super().inv(x, y); y = g*y; y = y.copy(); y[0] = y[0]-1/k; y = -y      # now (r sin a, r cos a)
        r2 = jm(x, x)+jm(y, y); r = jpow(r2, .5); v = np.arctan2(x[0], y[0]); q = r2[0]; fx, fy = y[0]/q, -x[0]/q; fxx = -2*x[0]*y[0]/q**2; fxy = (x[0]**2-y[0]**2)/q**2
        A = np.stack([v, fx*x[1]+fy*y[1], fx*x[2]+fy*y[2], fxx*x[1]**2+2*fxy*x[1]*y[1]-fxx*y[1]**2+fx*x[3]+fy*y[3], fxx*x[1]*x[2]+fxy*(x[1]*y[2]+x[2]*y[1])-fxx*y[1]*y[2]+fx*x[4]+fy*y[4], fxx*x[2]**2+2*fxy*x[2]*y[2]-fxx*y[2]**2+fx*x[5]+fy*y[5]])
        X2 = -r; X2[0] = 1/k+X2[0]; return A/k, g*X2
class Hair(Aff):                                   # middle line: arm, half circle of radius r, arm
    aff = False
    def __init__(s, c, th, r): super().__init__(c, th); s.r = r; s.arc = Bent((0, 0), 0., 1/r)
    def fwd(s, X):
        r, q = s.r, math.pi*s.r/2; a = X[:, 0]/r; o = np.stack([(r-X[:, 1])*np.cos(a), (r-X[:, 1])*np.sin(a)], 1); k = X[:, 0] < -q; o[k] = np.stack([X[k, 0]+q, X[k, 1]-r], 1); k = X[:, 0] > q; o[k] = np.stack([q-X[k, 0], r-X[k, 1]], 1); return super().fwd(o)
    def inv(s, x, y):
        x, y = super().inv(x, y); q = math.pi*s.r/2; n = x.shape[1]; c = lambda v: jc(v, n); A, B = s.arc.inv(y, c(s.r)-x); k = x[0] < 0; lo = k & (y[0] < 0); up = k & ~lo      # arc: Bent has (r sin a, R - r cos a)
        return np.where(lo, x-c(q), np.where(up, c(q)-x, A)), np.where(lo, y+c(s.r), np.where(up, c(s.r)-y, B))
# ---- averages over an outline, weight 1/r^3
GX, GW = np.polynomial.legendre.leggauss(6); GX = (GX+1)/2; GW = GW/2
class Surf:
    """closed or open run of straight pieces a -> b with fields given as cubics along each piece: 1, y1, y2 [, X1, X2, J11, J12, J21, J22, (J y)1, (J y)2]"""
    def __init__(s, a, b, mp):
        s.a, s.b, s.l = a, b, np.hypot(*(b-a).T); s.t = (b-a)/s.l[:, None]; s.aff = mp.aff; q = np.array([0, 1/3, 2/3, 1.]); m = len(a); y = a[:, None]+(b-a)[:, None]*q[None, :, None]; Y = y.reshape(-1, 2); f = [np.ones(len(Y)), Y[:, 0], Y[:, 1]]
        if not s.aff: X1, X2 = mp.inv(*jxy(Y)); f += [X1[0], X2[0], X1[1], X1[2], X2[1], X2[2], X1[1]*Y[:, 0]+X1[2]*Y[:, 1], X2[1]*Y[:, 0]+X2[2]*Y[:, 1]]
        f = np.array(f).reshape(len(f), m, 4); s.co = f@np.linalg.inv(np.vander(q, 4, increasing=True)).T      # in sigma/l
        s.gp = (a[:, None]+(b-a)[:, None]*GX[None, :, None]).reshape(-1, 2); s.gf = np.einsum('fmk,qk->fmq', s.co, np.vander(GX, 4, increasing=True)).reshape(len(f), -1)*(s.l[:, None]*GW).ravel(); s.mid = (a+b)/2; s.nf = len(f)
    def sums(s, x):                                # (nf, 6, n)
        n = len(x); o = np.zeros((s.nf, 6, n)); q = len(GX)
        for i in range(0, n, 1500):
            z = x[i:i+1500]; r = z[:, None]-s.mid[None]; near = (r*r).sum(2) < (3.5*s.l)**2; dx = z[:, 0, None]-s.gp[:, 0]; dy = z[:, 1, None]-s.gp[:, 1]; r2 = dx*dx+dy*dy; r2[np.repeat(near, q, 1)] = np.inf; k3 = r2**-1.5; k5 = -3*k3/r2; k7 = -5*k5/r2; dx[np.isinf(r2)] = 0; dy[np.isinf(r2)] = 0
            for c, K in enumerate((k3, k5*dx, k5*dy, k5+k7*dx*dx, k7*dx*dy, k5+k7*dy*dy)): o[:, c, i:i+1500] += s.gf@K.T
            p, m = np.nonzero(near)
            if len(p):
                x_ = z[p]; t = s.t[m]; l = s.l[m]; w = x_-s.a[m]; N = len(p)
                sg = np.zeros((6, N)); sg[0] = (w*t).sum(1)/l; sg[1], sg[2] = t[:, 0]/l, t[:, 1]/l
                h = np.zeros((6, N)); h[0] = (w[:, 0]*-t[:, 1]+w[:, 1]*t[:, 0])/l; h[1], h[2] = -t[:, 1]/l, t[:, 0]/l; h2 = jm(h, h)      # all in units of l
                t1 = -sg; t2 = -sg; t2 = t2.copy(); t2[0] += 1; r1 = jpow(jm(t1, t1)+h2, .5); r2_ = jpow(jm(t2, t2)+h2, .5); i1, i2 = jinv(r1), jinv(r2_)
                q1, q2 = jm(t1, i1), jm(t2, i2); M1 = i1-i2; op = (t1[0] < 0) & (t2[0] > 0); M0 = np.empty((6, N)); Lg = np.empty((6, N))
                if op.any(): k = op; M0[:, k] = jm(q2[:, k]-q1[:, k], jinv(h2[:, k])); u = jm(jm(t2[:, k]+r2_[:, k], r1[:, k]-t1[:, k]), jinv(h2[:, k])); Lg[:, k] = jf(u, np.log(u[0]), 1/u[0], -1/u[0]**2)
                k = ~op
                if k.any():
                    g = np.where(t1[0, k] >= 0, 1., -1.); A, B, ra, rb = np.where(g > 0, t1[:, k], -t2[:, k]), np.where(g > 0, t2[:, k], -t1[:, k]), np.where(g > 0, r1[:, k], r2_[:, k]), np.where(g > 0, r2_[:, k], r1[:, k])
                    M0[:, k] = jm(jm(B, B)-jm(A, A), jinv(jm(jm(ra, rb), jm(B, ra)+jm(A, rb)))); u = jm(B+rb, jinv(A+ra)); Lg[:, k] = jf(u, np.log(u[0]), 1/u[0], -1/u[0]**2)
                M2 = Lg-(q2-q1); M3 = r2_-r1+jm(h2, i2-i1); s2 = jm(sg, sg)
                m0 = M0; m1 = M1+jm(sg, M0); m2 = M2+2*jm(sg, M1)+jm(s2, M0); m3 = M3+3*jm(sg, M2)+3*jm(s2, M1)+jm(jm(s2, sg), M0); mm = np.stack([m0, m1, m2, m3])/l**2      # integral d sigma / r^3 = l^-2
                v = np.einsum('fpk,kcp->fcp', s.co[:, m], mm)
                for f in range(s.nf):
                    for c in range(6): o[f, c, i:i+1500] += np.bincount(p, v[f, c], len(z))
        return o
def bs(kn0, h, n, x):                              # uniform cubic splines on a grid starting at kn0 with n elements: (3, len x, n+3) dense
    u = (x-kn0)/h; e = np.clip(np.floor(u).astype(int), 0, n-1); t = u-e; o = np.zeros((3, len(x), n+3)); r = np.arange(len(x))
    B = [(1-t)**3/6, (3*t**3-6*t*t+4)/6, (-3*t**3+3*t*t+3*t+1)/6, t**3/6]; D = [-(1-t)**2/2, (3*t*t-4*t)/2, (-3*t*t+2*t+1)/2, t*t/2]; E = [1-t, 3*t-2, 1-3*t, t]
    for i in range(4): o[0, r, e+i] = B[i]; o[1, r, e+i] = D[i]/h; o[2, r, e+i] = E[i]/h/h
    return o
def ten(a, b): n = a.shape[1]; f = lambda i, j: (a[i][:, :, None]*b[j][:, None]).reshape(n, -1); return np.stack([f(0, 0), f(1, 0), f(0, 1), f(2, 0), f(1, 1), f(0, 2)])
class Body:
    """rest outline (closed polygon, fine enough where curved), map, stiffness. parts: list of index arrays of the outline's pieces, in a chain; None = whole outline"""
    def __init__(s, P, mp, mu, hb=.5, nfine=3, cor=None, parts=None, other=True, seg=.08, rf=1.6, name=''):
        from tri import cut, corners
        s.P0 = np.asarray(P, float); s.mp, s.mu = mp, mu; s.R = cut(P, seg); s.poly = mp.fwd(s.R); s.other = other
        a, b = s.poly, np.roll(s.poly, -1, 0); mid = (s.R+np.roll(s.R, -1, 0))/2; ps = parts(mid) if parts else [np.arange(len(a))]; s.parts = [Surf(a[i], b[i], mp) for i in ps]
        lo, hi = s.R.min(0), s.R.max(0); c = (lo+hi)/2; s.set = []; cor = corners(s.P0) if cor is None else np.asarray(cor, float).reshape(-1, 2)
        ne = np.ceil((hi-lo)/hb+1).astype(int); s.set.append((c-ne*hb/2, hb, ne, None))
        for j in range(1, nfine+1):
            if not len(cor): break
            h = hb/2**j; ne = np.ceil((hi-lo)/h+4).astype(int); o = c-ne*h/2; ij = np.stack(np.meshgrid(np.arange(ne[0]+3), np.arange(ne[1]+3), indexing='ij'), -1).reshape(-1, 2); q = o+(ij-1)*h; k = np.sqrt(((q[:, None]-cor[None])**2).sum(2)).min(1) < rf*h; s.set.append((o, h, ne, np.flatnonzero(k)))
        s.c = s.poly.mean(0)
    def basis(s, X, Y, x, y, ext):                 # jets of the rest place and the room place; ext: jets of L exp(-d/L) of other surfaces at the room place
        o = []; n = X.shape[1]
        for i, (g, h, ne, k) in enumerate(s.set):
            B = ten(bs(g[0], h, ne[0], X[0]), bs(g[1], h, ne[1], Y[0])); B = B if k is None else B[..., k]; B = chain(B, X, Y); o.append(B)
            if i == 0:
                for e in ext: o.append(jm(B, e[:, :, None]))
        x, y = x.copy(), y.copy(); x[0] -= s.c[0]; y[0] -= s.c[1]; o.append(np.stack([jc(1., n), x, y, jm(x, x), jm(x, y), jm(y, y)], 2)); return np.concatenate(o, 2)
class Form:
    def __init__(s, bodies, room=(8., 6.), h=1., rho=0., rhob=None, near=(.1, .5), missed=True, rule=4., wn=False, sp=0, ww=2, prod=False, open_=True):
        s.open = open_; s.prod = prod; s.wn, s.sp, s.ww = wn, sp, ww
        s.b, s.room, s.h, s.rho, s.rhob, s.missed, s.rule = bodies, room, h, rho, rhob, missed, rule; s.near = tuple(near)+((rho**-.5/h,) if rho and rho**-.5 < min(near)*h else ());      # dense: one more length, the layer's own
        s.nr = [int(round(r/h)) for r in room]; s.off = 0
        s.pt = [(i, j) for i, b in enumerate(bodies) for j in range(len(b.parts))]
    def rooms(s, x, free=False):                   # room splines, value and slope 0 at the walls; free: all of them, for factors that are still on the walls by themselves
        if free: return ten(bs(0., s.room[0]/s.nr[0], s.nr[0], x[:, 0]), bs(0., s.room[1]/s.nr[1], s.nr[1], x[:, 1]))
        def one(L, n, x):                          # drop first two and last two, put back the one free combination a end
            B = bs(0., L/n, n, x); m = n+3; T = np.zeros((m, n-1)); T[np.arange(3, m-3), np.arange(1, n-2)] = 1; T[2, 0] = 1; T[1, 0] = -.5; T[0, 0] = 1.; T[m-3, -1] = 1; T[m-2, -1] = -.5; T[m-1, -1] = 1.; return B@T
        return ten(one(s.room[0], s.nr[0], x[:, 0]), one(s.room[1], s.nr[1], x[:, 1]))
    def dist(s, i, x):                             # smooth way to body i: jet
        I = sum(p.sums(x)[0] for p in s.b[i].parts); return jpow(I/2, -.5)
    def walls(s, x): a, b = jxy(x); one = jc(1., len(x)); return [a, s.room[0]*one-a, b, s.room[1]*one-b]
    def ext(s, i, x):                              # functions of other surfaces inside body i
        if not s.b[i].other: return []
        o = []
        D = [s.dist(j, x) for j in range(len(s.b)) if j != i]+[w for w in s.walls(x)]
        for d in D:
            for L in s.near: L = L*s.h; e = L*np.exp(-np.minimum(d[0]/L, 600)); o.append(jf(d, e, -e/L, e/L**2))
        return o
    def compose(s, E, x, y):                       # jets E taken at place (x, y) in their own variables -> in the point's variables
        return [chain(e[:, :, None], x, y)[..., 0] for e in E]
    def water(s, x):
        n = len(x); x1, x2 = jxy(x); S = [s.b[i].parts[j].sums(x) for i, j in s.pt]; W = s.walls(x); d = [jpow(q[0]/2, -.5) for q in S]; w = 1.*s.h; R = []; out = []; phi = [np.zeros((6, n)), np.zeros((6, n))]; U = jc(1., n); fn = []
        for a, (i, j) in enumerate(s.pt):
            nb = [b for b, (k, l) in enumerate(s.pt) if k == i and (abs(l-j) <= 1 or (getattr(s.b[i], 'ring', False) and abs(l-j) == len(s.b[i].parts)-1))]; I = sum(S[b][0] for b in nb); D = jpow(I/2, -.5); m = s.rule; q = jc(w**-m, n)
            for dd in [d[b] for b in range(len(s.pt)) if b not in nb]+W: q = q+jpow(D+dd, -m)
            sg = jm(D, jpow(q, 1/m))
            if s.prod:                             # control: the frozen code's own words for s (head of its foot.py)
                on_ = D[0] < w; v = np.minimum(D[0]/w, 1); one = jc(1., n); z = one-jf(D, v**4, np.where(on_, 4*v**3/w, 0), np.where(on_, 12*v*v/w/w, 0))
                for dd in [d[b] for b in range(len(s.pt)) if b not in nb]+W: r_ = jm(D, jinv(D+dd)); z = jm(z, one-jf(r_, r_[0]**4, 4*r_[0]**3, 12*r_[0]**2))
                z = one-z; sg = jf(z, z[0]**.25, .25*z[0]**-.75, -.1875*z[0]**-1.75)
            sv = np.minimum(sg[0], 1.); on = sg[0] < 1; H = jf(sg, (1-sv)**2*(1+2*sv), -6*sv*(1-sv), np.where(on, -6+12*sv, 0.))
            if len(nb) > 1: H = jm(H, jm(S[a][0], jinv(I)))
            HP = H
            if s.sp == 0: v_ = jinv(D); tt = v_+sum(jinv(z_) for z_ in [d[b] for b in range(len(s.pt)) if b not in nb]+W); HP = jm(v_, jinv(tt)); HP = jm(HP, jm(HP, HP))      # control: share = (1/way)/(sum of 1/way), cubed, as in the frozen code
            for _ in range(s.sp-1): HP = jm(HP, H)
            den = jinv(jc(1., n)+2*sg); w0 = jinv(S[a][0]); av = [jm(f, w0) for f in S[a][1:]]
            rd = lambda ft, ct: ft+jm(ct-ft, den)
            p1, p2 = rd(av[0], x1), rd(av[1], x2)
            if s.b[i].mp.aff: X, Y = s.b[i].mp.inv(p1, p2)
            else: X = rd(av[2], av[2]+jm(av[4], x1)+jm(av[5], x2)-av[8]); Y = rd(av[3], av[3]+jm(av[6], x1)+jm(av[7], x2)-av[9])
            k = np.flatnonzero(on); R.append((i, k, H[:, k], X[:, k], Y[:, k], p1[:, k], p2[:, k])); U = U-H; phi[0] += jm(H, x1-p1); phi[1] += jm(H, x2-p2)
            for L in s.near: L = L*s.h; e = np.exp(-np.minimum(D[0]/L, 600)); fn.append(jm(HP, jf(D, D[0]-L*(1-e), 1-e, e/L)))
        for a, D in enumerate(W if s.wn or s.ww else []):      # control: the same functions near each wall, times the wall's own share
            q = jc(w**-m, n)
            for dd in d+W[:a]+W[a+1:]: q = q+jpow(D+dd, -m)
            sg = jm(D, jpow(q, 1/m)); sv = np.minimum(sg[0], 1.); H = jf(sg, (1-sv)**2*(1+2*sv), -6*sv*(1-sv), np.where(sg[0] < 1, -6+12*sv, 0.))
            if s.ww:                               # control: walls counted in the open share and in the missed place; a wall point is read at foot + way/(1+2s)
                p = [x1, x2]; b = a//2; ft = jc([0., s.room[0], 0., s.room[1]][a], n); p[b] = ft+jm(p[b]-ft, jinv(jc(1., n)+2*sg)); U = U-(H if s.ww == 1 else 0); phi[0] += jm(H, x1-p[0]); phi[1] += jm(H, x2-p[1])
            if s.wn:
                for L in s.near: L = L*s.h; e = np.exp(-np.minimum(D[0]/L, 600)); fn.append(jm(H, jf(D, D[0]-L*(1-e), 1-e, e/L)))
        return R, U, phi, fn
    def rows(s, x, lab):                           # jets (6, n, N)
        nb = []; 
        for i, b in enumerate(s.b): z = np.zeros((0, 2)); nb.append(sum(len(k) if k is not None else np.prod(ne+3) for _, _, ne, k in b.set)+np.prod(b.set[0][2]+3)*(len(s.near)*(len(s.b)+3) if b.other else 0)+6)
        nR = (s.nr[0]-1)*(s.nr[1]-1); nF = (s.nr[0]+3)*(s.nr[1]+3) if s.open else nR; nf = 2*s.missed+len(s.near)*(len(s.pt)+4*s.wn); of = nR+nF*nf+np.concatenate([[0], np.cumsum(nb)]).astype(int); s.N = int(of[-1]); A = np.zeros((6, len(x), s.N)); s.of = of
        k = np.flatnonzero(lab < 0)
        if len(k):
            z = x[k]; R, U, phi, fn = s.water(z); B = s.rooms(z); F = [U]+(phi if s.missed else [])+fn
            A[:, k, :nR] = jm(B, U[:, :, None]); B = s.rooms(z, True) if s.open else B
            for a, f in enumerate(F[1:]): A[:, k, nR+a*nF:nR+(a+1)*nF] = jm(B, f[:, :, None])
            for i, q, H, X, Y, p1, p2 in R:
                if len(q): E = s.compose(s.ext(i, np.stack([p1[0], p2[0]], 1)), p1, p2); T = s.b[i].basis(X, Y, p1, p2, E); A[:, k[q], of[i]:of[i+1]] += jm(T, H[:, :, None])
        for i, b in enumerate(s.b):
            k = np.flatnonzero(lab == i)
            if len(k): z = x[k]; x1, x2 = jxy(z); X, Y = b.mp.inv(x1, x2); A[:, k, of[i]:of[i+1]] = b.basis(X, Y, x1, x2, s.ext(i, z))
        return A
    def solve(s, pts, loads, uold=None, cut=1e-10, chunk=2500):
        x, w, lab = pts; T = None; F = 0; o = np.argsort(lab, kind='stable'); x, w, lab = x[o], w[o], lab[o]; mu = np.array([1.]+[b.mu for b in s.b]); rh = np.array([s.rho]+list(s.rhob or [s.rho]*len(s.b))); buf = []; nb = 0
        for i in range(0, len(x), chunk):
            z, v, l = x[i:i+chunk], w[i:i+chunk], lab[i:i+chunk]; A = s.rows(z, l); m = np.sqrt(v*mu[l+1])[:, None]; r = np.sqrt(v*rh[l+1])[:, None]; f = np.zeros((s.N, len(loads)+(uold is not None)))
            for j, (b, g) in enumerate(loads):
                k = l == b
                if k.any(): q = g(z[k])*v[k, None]; f[:, j] = A[2][k].T@q[:, 0]-A[1][k].T@q[:, 1]
            if uold is not None: q = uold(z)*(v*rh[l+1])[:, None]; f[:, -1] = A[2].T@q[:, 0]-A[1].T@q[:, 1]
            F = F+f; Rr = [2*m*A[4], m*(A[5]-A[3])]+([r*A[1], r*A[2]] if (r > 0).any() else []); buf += Rr; nb += sum(map(len, Rr))
            if nb > 12*s.N or i+chunk >= len(x):
                M = np.concatenate(buf+([T] if T is not None else [])); T = np.linalg.qr(M, 'r'); buf = []; nb = 0
        sc = np.sqrt((T*T).sum(0)); sc[sc < 1e-14*sc.max()] = np.inf; s.far(sc); u, sv, vt = np.linalg.svd(T/sc, full_matrices=False); k = sv > cut*sv[0]; G = (vt[k]@(F/sc[:, None]))/sv[k, None]; s.rank = int(k.sum()); s.c = (vt[k].T@(G/sv[k, None]))/sc[:, None]; return G.T@G
    def far(s, sc):                                # functions of a surface so far away that they are under 1e-4 of the spline they multiply: left out
        for i, b in enumerate(s.b):
            m = int(np.prod(b.set[0][2]+3)); k = len(s.near)*(len(s.b)+3) if b.other else 0; o = s.of[i]
            for j in range(k): L = s.near[j % len(s.near)]*s.h; q = sc[o+m*(j+1):o+m*(j+2)]; r = sc[o:o+m]; q[q < 1e-4*L*np.where(np.isinf(r), 0, r)] = np.inf
    def vel(s, x, lab): A = s.rows(x, lab); return np.stack([A[2]@s.c, -(A[1]@s.c)], 1)
def loads(P, i, rest=None, L=None):                # force x, y, turn; soft: also a bend, and a shear (along the body, one way above the middle and the other below)
    Q = np.roll(P, -1, 0); k = P[:, 0]*Q[:, 1]-P[:, 1]*Q[:, 0]; A = k.sum()/2; c = ((P+Q)*k[:, None]).sum(0)/(6*A); A = abs(A); o = [(i, lambda x: np.stack([0*x[:, 0]+1/A, 0*x[:, 0]], 1)), (i, lambda x: np.stack([0*x[:, 0], 0*x[:, 0]+1/A], 1)), (i, lambda x: np.stack([-(x[:, 1]-c[1]), x[:, 0]-c[0]], 1)/A)]
    if rest is not None:
        def nrm(x): X, Y = rest.inv(*jxy(x)); n = np.stack([Y[1], Y[2]], 1); return X[0], Y[0], n/np.hypot(*n.T)[:, None]
        o += [(i, lambda x: (lambda X, Y, n: n*(6*(X/L[0])**2-.5)[:, None]/A)(*nrm(x))), (i, lambda x: (lambda X, Y, n: np.stack([n[:, 1], -n[:, 0]], 1)*(Y/L[1])[:, None]/A)(*nrm(x)))]
    return o
def compare(P, Q):                                 # % errors of single loads; worst mixture (softer, stiffer)
    import scipy.linalg as sl; e = 100*(np.diag(P)/np.diag(Q)-1); d = np.sqrt(np.diag(Q)); g = 100*(sl.eigvalsh(P/np.outer(d, d), Q/np.outer(d, d))-1); return e, g
