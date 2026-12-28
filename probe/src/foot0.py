"""Form "foot" (R7CO2). Plane. Built on seats/r7aco/pub/core.py (jets, splines, truth, loads).
Inside body i: psi = S_i, a set of splines on its rest grid + the six quadratics of the room's axes (+ if soft: fine functions of every OTHER surface).
In the fluid the body's own functions are not continued; they are READ at a place that is an average over the outline, weight 1/r^3, in the present pose:
   place read = foot + (x - foot)/(1 + 2 s);  psi = H(s) S_i(place), H = (1-s)^2 (1+2s), s = way / gap (alone: way / w).
Added: room splines x factors that are still (value and slope 0) on every surface: U = 1 - sum H, and for each length L: share^3 (d - L(1 - e^{-d/L})) cut(d), times 1, n1, n2."""
from core import *
import dist
class Foot:
    """body: shape + map, rest grid without knots at faces"""
    def __init__(s, shape, mp, mu, hb=.5, p=3, w=1., rho=0., seg=9., rigid=None, reach=.5, fine=4, rf=3., loc=1., pf=3, fre=1, cor=(), cR=1., cang=2):
        # cor: lengths; round every corner of the rest shape (r, angle): (r - L(1 - e^{-r/L})) cut(r/cR) x (1, cos, sin, cos 2, sin 2)
        # loc: > 0: own splines of degree 2, spacing loc, times the six quadratics of the room's axes (r7shr section 5): a bent stiff body turns piece by piece
        # fine: extra sets of smaller splines (each half as big) round the corners of the REST shape, centres within rf spacings; fixed for ever
        s.sh, s.mp, s.mu, s.w, s.rho, s.p = shape, mp, mu, w, rho, p; s.rigid = mu > 1e11 if rigid is None else rigid; lo, hi = shape.box[0]-reach, shape.box[1]+reach; s.ks = []
        for d in range(2): m = max(1, round((hi[d]-lo[d])/hb)); s.ks.append(knots(np.linspace(lo[d], hi[d], m+1), p))
        s.nt = 0 if s.rigid else (len(s.ks[0])-p-1)*(len(s.ks[1])-p-1); s.lo, s.hi = lo, hi; s.pf = pf; s.cor, s.cR, s.cang = ([] if s.rigid else list(cor)), cR, cang; P = shape.poly; a, b = P-np.roll(P, 1, 0), np.roll(P, -1, 0)-P; t = np.arctan2(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0], (a*b).sum(1)); s.cn = P[t < -.3] if len(s.cor) else P[:0]; s.fine = []; s.nt0 = s.nt; s.kl = None if s.rigid or not loc else [knots(np.linspace(a, b, max(1, round((b-a)/loc))+1), 2) for a, b in zip(lo, hi)]; s.nq = 6*(1 if s.kl is None else (len(s.kl[0])-3)*(len(s.kl[1])-3))
        if fine and not s.rigid:
            P = shape.poly; a, b = P-np.roll(P, 1, 0), np.roll(P, -1, 0)-P; tt = np.arctan2(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0], (a*b).sum(1)); t = abs(tt); cn = P[tt < -.3] if fre else P[t > .3]
            for l in range(1, fine+1):
                ks = [knots(np.linspace(k[0], k[-1], (len(k)-2*p-1)*2**l+1), pf) for k in s.ks]; g = [np.array([k[j+1:j+pf+1].mean() for j in range(len(k)-pf-1)]) for k in ks]; X, Y = np.meshgrid(*g, indexing='ij'); h = (ks[0][-1]-ks[0][0])/(len(ks[0])-2*pf-1); on = np.zeros(X.shape, bool)
                for c in cn: on |= np.maximum(abs(X-c[0]), abs(Y-c[1])) < rf*h
                idx = np.full(on.size, -1); q = np.flatnonzero(on.ravel()); idx[q] = s.nt+np.arange(len(q)); s.nt += len(q); s.fine.append((ks, idx))
        s.out = cap(shape.poly, seg); s.P = mp.fwd(s.out); s.seg = np.c_[s.P, np.roll(s.P, -1, 0)]; s.ref = s.P.mean(0)
        def f(y):                                  # rest place X; X - Finv y; Finv; present place
            if s.rigid: return y
            a, b = mp.inv(y); Fi = np.stack([a[1], a[2], b[1], b[2]], 1); X = np.stack([a[0], b[0]], 1); q = X-np.stack([Fi[:, 0]*y[:, 0]+Fi[:, 1]*y[:, 1], Fi[:, 2]*y[:, 0]+Fi[:, 3]*y[:, 1]], 1); return np.c_[y, X, q, Fi]
        s.C = dist.cubic(f, s.seg)
    def world(s, m=None): return s.P
def jx(x, k): j = np.zeros((6, len(x))); j[0] = x[:, k]; j[1+k] = 1; return j
def jconst(n, c): return c*jone(n)
class FScene(Scene):
    def __init__(s, bodies, room=(8., 6.), h=1., off=(.37, .21), mu=1., rho=0., p=3, Ls=None, nkU=1, nkZ=1, D=2., pose=(.0125, .05, .2), DP=2., phi=1, b1=1, wall=1, wD=1.):
        s.phi, s.b1, s.wall, s.wD = phi, b1, wall, wD*h
        if Ls is None:                             # half a cell, then by fifths until under the step's own layer
            Ls = [.5, .1]
            while rho and Ls[-1]*h > 1.5*rho**-.5: Ls.append(Ls[-1]/5)
        s.b, s.room, s.h, s.mu, s.rho, s.pr, s.Ls, s.nkU, s.nkZ, s.D, s.DP = bodies, room, h, mu, rho, p, [l*h for l in Ls], nkU, nkZ, D*h, DP*h; s.kr = []
        for L, o in zip(room, off): g = np.arange((o % 1)*h, L-1e-9, h); g = g[(g > .35*h) & (g < L-.35*h)]; s.kr.append(np.r_[[0.]*(p+1), g, [L]*(p+1)])
        s.nn = np.array([len(k)-p-1 for k in s.kr]); s.nroom = int(np.prod(s.nn)); a, b = np.divmod(np.arange(s.nroom), s.nn[1]); s.dead1 = (a < 2) | (a >= s.nn[0]-2) | (b < 2) | (b >= s.nn[1]-2)
        s.pose = [l*h for l in pose]; o = s.nroom; s.oU, s.oZ, s.oS, s.oQ, s.oP, s.oC = [], [], [], [], [], []
        for b in bodies:
            s.oU.append(o); o += (nkU-1)*s.nroom; s.oZ.append(o); o += nkZ*len(s.Ls)*s.nroom; s.oS.append(o); o += b.nt; s.oQ.append(o); o += b.nq; s.oC.append(o); o += len(b.cn)*len(b.cor)*(2*b.cang+1); s.oP.append({})
            for j in range(len(bodies)):
                if bodies[j] is not b and not b.rigid and s.pose: s.oP[-1][j] = o; o += len(s.pose)*s.nroom
        s.oF = o; o += 2*s.nroom*phi; s.oW = o; o += s.nroom*(wall > 1)*4*len(s.Ls); s.N = o; dead = np.zeros(o, bool); dead[s.oF:s.oW] = np.tile(s.dead1, 2*phi) & (not wall); dead[:s.nroom] = s.dead1
        for a_, b_, in [(u, z+nkZ*len(s.Ls)*s.nroom) for u, z in zip(s.oU, s.oZ)]: dead[a_:b_] = np.tile(s.dead1, (b_-a_)//s.nroom)
        for i, b in enumerate(bodies):
            if b.rigid: dead[s.oQ[i]+np.array([3, 4])] = True                      # keeps 1, x, y and (x^2+y^2): columns 0 1 2 5
        s.dead_ = dead
    def lev(s, d, L, D):                           # (d - L(1 - e^{-d/L})) x cut
        e = d[0]; y = e/L; x = np.exp(-y); r = jfun(d, e+L*np.expm1(-y), -np.expm1(-y), x/L); q = np.clip(1-(e/D)**2, 0, None); return jmul(r, jfun(d, q**3, -6*e/D**2*q*q, -6/D**2*q*q+24*e*e/D**4*q))
    def Sfun(s, i, x, X, Y, xy, put, fac=None):
        """the functions that body i owns, at rest place (jets X, Y in x) and present place xy (jets), times fac"""
        b = s.b[i]; n = len(X[0]) if X is not None else len(xy[0][0]); fm = (lambda T: T) if fac is None else (lambda T: jmul(fac, T))
        if not b.rigid: I, T = tens(b.ks, (b.p, b.p), np.clip(X[0], b.lo[0]+1e-9, b.hi[0]-1e-9), np.clip(Y[0], b.lo[1]+1e-9, b.hi[1]-1e-9)); put(I+s.oS[i], fm(jpush((X, Y), T)))
        if not b.rigid and b.fine:
            for ks, idx in b.fine:
                I, T = tens(ks, (b.pf, b.pf), np.clip(X[0], b.lo[0]+1e-9, b.hi[0]-1e-9), np.clip(Y[0], b.lo[1]+1e-9, b.hi[1]-1e-9)); J = idx[I]; m = np.flatnonzero((J >= 0).any(1))
                if len(m): T = np.where(J[m] >= 0, T[:, m], 0.); J = np.maximum(J[m], 0); put(J+s.oS[i], (lambda T: T if fac is None else jmul(fac[:, m], T))(jpush((X[:, m], Y[:, m]), T)), m)
        if len(b.cn):
            o = s.oC[i]
            for c in b.cn:
                a_, b_ = X.copy(), Y.copy(); a_[0] -= c[0]; b_[0] -= c[1]; m = np.flatnonzero(np.hypot(a_[0], b_[0]) < b.cR); a_, b_ = a_[:, m], b_[:, m]; r2 = jmul(a_, a_)+jmul(b_, b_); e = np.maximum(r2[0], 1e-28); r = jfun(r2, e**.5, .5*e**-.5, -.25*e**-1.5); ir = jfun(r, 1/r[0], -1/r[0]**2, 2/r[0]**3); cs, sn = jmul(a_, ir), jmul(b_, ir); g = [jone(len(m)), cs, sn]+([jmul(cs, cs)-jmul(sn, sn), 2*jmul(cs, sn)] if b.cang > 1 else []); T = []
                for L in b.cor: z = s.lev(r, L, b.cR); T += [jmul(z, k) for k in g]
                T = np.stack(T, 2); k = T.shape[2]
                if len(m): put(np.broadcast_to(o+np.arange(k), (len(m), k)), T if fac is None else jmul(fac[:, m], T), m)
                o += k
        u, v = xy[0].copy(), xy[1].copy(); u[0] -= b.ref[0]; v[0] -= b.ref[1]; uu, vv = jmul(u, u), jmul(v, v); Q = np.stack([jone(n), u, v, uu-vv, 2*jmul(u, v), uu+vv], 2); 
        if b.kl is None: put(np.broadcast_to(s.oQ[i]+np.arange(6), (n, 6)), fm(Q))
        else:
            I, T = tens(b.kl, (2, 2), np.clip(X[0], b.lo[0]+1e-9, b.hi[0]-1e-9), np.clip(Y[0], b.lo[1]+1e-9, b.hi[1]-1e-9)); T = jpush((X, Y), T); T = np.stack([jmul(Q[:, :, k], T) for k in range(6)], 3).reshape(6, n, -1); put((I[:, :, None]*6+np.arange(6)+s.oQ[i]).reshape(n, -1), fm(T))
        for j, o in s.oP[i].items():
            y = np.stack([xy[0][0], xy[1][0]], 1); d = s.d10(j, y)[0]; m = np.flatnonzero(d[0] < s.DP)
            if not len(m): continue
            I, T = tens(s.kr, (s.pr, s.pr), y[m, 0], y[m, 1]); px = (xy[0][:, m], xy[1][:, m])
            for k, L in enumerate(s.pose): put(I+o+k*s.nroom, (lambda T: T if fac is None else jmul(fac[:, m], T))(jpush(px, jmul(s.lev(d[:, m], L, s.DP), T))), m)
    def d10(s, j, x):                              # way to outline j: jet, and the jets of its slope
        D = dist.avg(x, s.b[j].seg, np.zeros((len(s.b[j].seg), 0, 4)))[0].T; return D[:6], D[[1, 3, 4, 6, 7, 8]], D[[2, 4, 5, 7, 8, 9]]
    def walls(s, x):
        o = []
        for d in (0, 1):
            for sg, L in ((1., 0.), (-1., s.room[d])): w = np.zeros((6, len(x))); w[0] = sg*(x[:, d]-L); w[1+d] = sg; o.append(w)
        return o
    def gapshare(s, d, others, w):                 # s^4 = 1 - product (1 - share^4) over every other surface and the depth w: 1 exactly on every other face
        S = jone(d.shape[1], w**-4.); d4 = jfun(d, d[0]**4, 4*d[0]**3, 12*d[0]**2)                 # S = s^4/d^4, built without loss of digits
        for o in others: q = d+o; a = q[0]; q = jfun(q, a**-4, -4*a**-5, 20*a**-6); S = S+q-(jmul(d4, jmul(S, q)) if s.b1 else 0)
        a = S[0]; return jmul(d, jfun(S, a**.25, .25*a**-.75, -.1875*a**-1.75))
    def rows(s, x, lab):
        rr, cc, vv = [], [], []; n = len(x)
        def put(p):
            def f(I, T, m=None): q = p if m is None else p[m]; rr.append(np.repeat(q, I.shape[1])); cc.append(I.ravel()); vv.append(T.reshape(6, -1))
            return f
        for i, b in enumerate(s.b):
            m = np.flatnonzero(lab == i+1)
            if len(m): X, Y = b.mp.inv(x[m]) if not b.rigid else (None, None); s.Sfun(i, x[m], X, Y, (jx(x[m], 0), jx(x[m], 1)), put(m))
        m = np.flatnonzero(lab == 0)
        if len(m): s.fluid(x[m], put(m))
        rr, cc, vv = np.concatenate(rr), np.concatenate(cc), np.concatenate(vv, 1); g = lambda k: sp.csr_matrix((vv[k], (rr, cc)), (n, s.N)); return [g(k) for k in (1, 2, 3, 4, 5, 0)]
    def fluid(s, x, put):
        n = len(x); xj, yj = jx(x, 0), jx(x, 1); B = []; W = s.walls(x)
        for b in s.b: D, A = dist.avg(x, b.seg, b.C); D = D.T; B.append((D[:6], (D[[1, 3, 4, 6, 7, 8]], D[[2, 4, 5, 7, 8, 9]]), A.transpose(1, 2, 0)))
        ds = [q[0] for q in B]+W; inv = [jfun(d, 1/d[0], -1/d[0]**2, 2/d[0]**3) for d in ds]; T_ = sum(inv); U = jone(n); V = [np.zeros((6, n)), np.zeros((6, n))]
        I, T = tens(s.kr, (s.pr, s.pr), x[:, 0], x[:, 1])
        for i, b in enumerate(s.b):
            d = ds[i]; w = b.w; m = np.flatnonzero(d[0] < w); dm = d[:, m]
            v = s.gapshare(dm, [ds[j][:, m] for j in range(len(ds)) if j != i], w)
            k = v[0] < 1; m = m[k]; v = v[:, k]; e = v[0]; H = jfun(v, (1-e)**2*(1+2*e), -6*e*(1-e), 12*e-6); U[:, m] -= H; a = 1+2*e; g = jfun(v, 1/a, -2/a**2, 8/a**3); A = B[i][2][:, :, m]; X_ = (xj[:, m], yj[:, m])
            xy = [A[k]+jmul(X_[k]-A[k], g) for k in (0, 1)]; X = Y = None
            for k in (0, 1): V[k][:, m] += jmul(H, X_[k]-xy[k])
            if not b.rigid: X, Y = [A[2+k]+jmul(A[4+k]+jmul(A[6+2*k], X_[0])+jmul(A[7+2*k], X_[1])-A[2+k], g) for k in (0, 1)]
            if len(m): s.Sfun(i, x[m], X, Y, xy, lambda I_, T__, q=None, m=m: put(I_, T__, m if q is None else m[q]), H)
        put(I, jmul(U, T)); m = U[0] < 1
        if s.wall: fade, near = s.wallparts(x, ds, V); m |= near
        m = np.flatnonzero(m)
        if s.phi:                                  # what a common motion misses: x - U x - sum H (place read), walls counted: two still functions of place
            for k in (0, 1): put(I[m]+s.oF+k*s.nroom, jmul(V[k][:, m], T[:, m]), m)
        if s.wall > 1:
            for k in range(4):
                i = len(s.b)+k; m = np.flatnonzero(near & (ds[i][0] < s.wD))
                if len(m):
                    sh = jdiv(inv[i][:, m], T_[:, m]); sh = jmul(jmul(sh, jmul(sh, sh)), fade[:, m])
                    for l, L in enumerate(s.Ls): put(I[m]+s.oW+(k*len(s.Ls)+l)*s.nroom, jmul(jmul(sh, s.lev(ds[i][:, m], L, s.wD)), T[:, m]), m)
        for i, b in enumerate(s.b):
            d = ds[i]; m = np.flatnonzero(d[0] < s.D); d = d[:, m]; e = d[0]; D = s.D; q = 1-(e/D)**2; cu = jfun(d, q**3, -6*e/D**2*q*q, -6/D**2*q*q+24*e*e/D**4*q); N = [None, B[i][1][0][:, m], B[i][1][1][:, m]]; Im, Tm = I[m], T[:, m]
            G = jmul(U[:, m], cu)
            for k in range(1, s.nkU): put(Im+s.oU[i]+(k-1)*s.nroom, jmul(jmul(G, N[k]), Tm), m)
            sh = jdiv(inv[i][:, m], T_[:, m]); sh = jmul(sh, jmul(sh, sh))
            for l, L in enumerate(s.Ls):
                Z = jmul(sh, s.lev(d, L, D))
                for k in range(s.nkZ): put(Im+s.oZ[i]+(l*s.nkZ+k)*s.nroom, jmul(jmul(Z, N[k]) if k else Z, Tm), m)
    def wallparts(s, x, ds, V):
        """the walls treated like any face: their own hand-over H_w (nothing to read, they stand still) is added to the missed place; all of it fades out 1.5 coats from every body"""
        n = len(x); nb = len(s.b); R = 1.5*s.wD; fade = jone(n)
        for i in range(nb): e = ds[i][0]; q = np.clip(1-(e/R)**2, 0, None); fade = jmul(fade, jone(n)-jfun(ds[i], q**3, -6*e/R**2*q*q, -6/R**2*q*q+24*e*e/R**4*q))
        fade = jone(n)-fade; near = fade[0] > 0
        for k in range(4):
            i = nb+k; d = ds[i]; m = np.flatnonzero((d[0] < s.wD) & near)
            if not len(m): continue
            v = s.gapshare(d[:, m], [ds[j][:, m] for j in range(len(ds)) if j != i], s.wD); q = v[0] < 1; m = m[q]; v = v[:, q]; e = v[0]; H = jfun(v, (1-e)**2*(1+2*e), -6*e*(1-e), 12*e-6); a = 1+2*e; g = jfun(v, 2*e/a, 2/a**2, -8/a**3); V[k//2][:, m] += jmul(fade[:, m], jmul(H, jmul(d[:, m]*(1. if k % 2 == 0 else -1.), g)))
        return fade, near
    def assemble(s, x, w, lab, loads, uold=None, chunk=6000):
        K = 0; F = np.zeros((s.N, len(loads)+(uold is not None))); s.nf = 0
        for q in np.array_split(np.arange(len(x)), max(1, len(x)//chunk)):
            gx, gy, xx, xy, yy, _ = s.rows(x[q], lab[q]); mu = np.full(len(q), s.mu); m = np.full(len(q), s.rho); s.nf = max(s.nf, int(np.diff(gx.indptr).max()))
            for i, b in enumerate(s.b): t = lab[q] == i+1; mu[t] = b.mu; m[t] += b.rho
            a = np.sqrt(w[q]*mu); A = sp.vstack([sp.diags(2*a)@xy, sp.diags(a)@(yy-xx)]+([sp.diags(np.sqrt(w[q]*m))@gx, sp.diags(np.sqrt(w[q]*m))@gy] if m.any() else [])).tocsr(); K = K+(A.T@A).toarray()
            for j, (i, f) in enumerate(loads):
                t = lab[q] == i+1
                if t.any(): v = f(x[q][t])*w[q][t][:, None]; F[:, j] += gy[t].T@v[:, 0]-gx[t].T@v[:, 1]
            if uold is not None: v = uold(q)*(w[q]*m)[:, None]; F[:, -1] += gy.T@v[:, 0]-gx.T@v[:, 1]
        s.K, s.F = K, F; return s
    def solve(s, reg=1e-13, it=8):
        K, F = s.K, s.F; dg = np.diag(K).copy(); live = ~s.dead_ & (dg > 1e-26*dg.max()); i = np.flatnonzero(live); d = 1/np.sqrt(dg[i]); A = K[np.ix_(i, i)]*d[:, None]*d[None]; b = d[:, None]*F[i]; s.live, s.d = i, d
        L = la.cho_factor(A+reg*np.eye(len(i)), lower=True, check_finite=False); z = la.cho_solve(L, b)
        for _ in range(it): z += la.cho_solve(L, b-A@z)
        s.res = float(abs(b-A@z).max()/abs(b).max()); s.c = np.zeros_like(F); s.c[i] = d[:, None]*z; s.P = F.T@s.c; s.nlive = len(i); return s
