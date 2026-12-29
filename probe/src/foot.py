"""Form "foot" (seat R7CO2). Plane. Jets, splines, truth and loads from core.py (seat R7ACO's code, copied).
Inside body i: psi = S_i = cubic splines on its rest grid + smaller ones round inner corners of the rest shape + degree-2 splines x the six quadratics of the room's axes
                    + room splines x length functions of every OTHER body's distance (they follow a presser's edge).
In the water a body is not continued, it is READ, part k of its outline at a place that is an average over that part, weight 1/r^3, in the present pose:
   place = foot + (x - foot)/(1 + 2 s);  psi = sum over parts H(s_k) S(place_k) + room part;  H = (1-s)^2 (1+2s);
   s^4 = 1 - (1 - (d/w)^4) prod over all other parts, bodies, walls (1 - (d/(d + d_other))^4).
Room part: room splines x {U = 1 - sum H;  the missed place phi = x - U x - sum H place, walls counted;  share^3 (d - L(1 - e^{-d/L})) cut(d) for each part and length L}: all still on every surface.
A part is a piece of the outline fixed in the rest shape; most bodies have one, a body that can face itself has several. All parts read the same S."""
from core import *
import dist
from pieces import Pieces
def jx(x, k): j = np.zeros((6, len(x))); j[0] = x[:, k]; j[1+k] = 1; return j
def jsm(d, D): e = d[0]; q = np.clip(1-(e/D)**2, 0, None); return jfun(d, q**3, -6*e/D**2*q*q, -6/D**2*q*q+24*e*e/D**4*q)       # 1 at 0, 0 from D on
def corners(P): a, b = P-np.roll(P, 1, 0), np.roll(P, -1, 0)-P; return np.arctan2(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0], (a*b).sum(1))
class Look:                                        # sparse list: number of a spline -> column, -1 if not in it
    def __init__(s, q, o): s.q, s.o = q, o
    def __getitem__(s, I):
        if not len(s.q): return np.full(np.shape(I), -1)
        k = np.minimum(np.searchsorted(s.q, I), len(s.q)-1); return np.where(s.q[k] == I, k+s.o, -1)
class Foot:
    """body: rest shape + map. hb: rest grid; fine: halvings round inner corners, centres within rf spacings; loc: spacing of the degree-2 set; cuts: rest places X1 where the outline is cut into parts (None: even pieces no longer than about part)"""
    def __init__(s, shape, mp, mu, hb=.5, p=3, w=1., rho=0., seg=9., rigid=False, reach=.5, fine=4, rf=3., loc=1., cuts=None, part=2., split=1, hot=(), nhot=0):
        s.sh, s.mp, s.mu, s.w, s.rho, s.p, s.rigid = shape, mp, mu, w, rho, p, rigid; lo, hi = shape.box[0]-reach, shape.box[1]+reach; s.lo, s.hi = lo, hi
        s.ks = [knots(np.linspace(a, b, max(1, round((b-a)/hb))+1), p) for a, b in zip(lo, hi)]; s.kl = [knots(np.linspace(a, b, max(1, round((b-a)/loc))+1), 2) for a, b in zip(lo, hi)]
        s.nt = 0 if rigid else (len(s.ks[0])-p-1)*(len(s.ks[1])-p-1); s.nq = 6 if rigid else 6*(len(s.kl[0])-3)*(len(s.kl[1])-3); s.fine = []; cn = shape.poly[corners(shape.poly) < -.3]
        if fine and len(cn) and not rigid:
            for l in range(1, fine+1):
                ks = [knots(np.linspace(k[0], k[-1], (len(k)-2*p-1)*2**l+1), p) for k in s.ks]; X, Y = np.meshgrid(*[np.array([k[j+1:j+p+1].mean() for j in range(len(k)-p-1)]) for k in ks], indexing='ij'); h = [(k[-1]-k[0])/(len(k)-2*p-1) for k in ks]; on = np.zeros(X.shape, bool)
                for c in cn: on |= np.maximum(abs(X-c[0])/h[0], abs(Y-c[1])/h[1]) < rf
                idx = np.full(on.size, -1); q = np.flatnonzero(on.ravel()); idx[q] = s.nt+np.arange(len(q)); s.nt += len(q); s.fine.append((ks, idx))
        for l in range(1, nhot+1 if len(hot) and not rigid else 1):   # control (seat R7CLW): smaller splines round told places of the rest shape
            ks = [knots(np.linspace(k[0], k[-1], (len(k)-2*p-1)*2**l+1), p) for k in s.ks]; h = [(k[-1]-k[0])/(len(k)-2*p-1) for k in ks]; n1 = len(ks[1])-p-1; idx = {}
            for c in hot:
                for a in range(max(0, int((c[0]-ks[0][0])/h[0])-6), int((c[0]-ks[0][0])/h[0])+12):
                    for b_ in range(max(0, int((c[1]-ks[1][0])/h[1])-6), int((c[1]-ks[1][0])/h[1])+12):
                        if a < len(ks[0])-p-1 and b_ < n1 and abs(ks[0][a+1:a+p+1].mean()-c[0]) < rf*h[0] and abs(ks[1][b_+1:b_+p+1].mean()-c[1]) < rf*h[1]: idx[a*n1+b_] = 1
            q = np.array(sorted(idx)); s.fine.append((ks, Look(q, s.nt))); s.nt += len(q)
        s.ext = []; s.nx = 0; cv = corners(shape.poly)     # copies for further pieces: (set, function, rest box, piece number, piece of each triangle, first column)
        if split and not rigid and (cv < -1e-6).any():
            s.pc = Pieces(shape.poly)
            for k, (ks, idx, p_) in enumerate([(s.ks, None, p)]+[(a, b, p) for a, b in s.fine]+[(s.kl, None, 2)]):
                ny = len(ks[1])-p_-1
                for j in range((len(ks[0])-p_-1)*ny):
                    if idx is not None and idx[j] < 0: continue
                    q = divmod(j, ny); lo_, hi_ = [np.array([ks[d][q[d]+e] for d in (0, 1)]) for e in (0, p_+1)]; g = s.pc.split(lo_, hi_)
                    if g is not None:
                        for c in range(1, g.max()+1): s.ext.append((k, j, lo_, hi_, c, g, s.nx)); s.nx += 6 if k == len(s.fine)+1 else 1
        s.out = cap(shape.poly, seg); a, b = shape.box[:, 0]
        if cuts is None: cuts = np.linspace(a, b, max(1, math.ceil((b-a)/part-.25))+1)[1:-1]
        for c in cuts:                              # corner points of the outline at the cuts
            o = []
            for a, b in zip(s.out, np.roll(s.out, -1, 0)):
                o.append(a)
                if min(a[0], b[0]) < c-1e-7 and max(a[0], b[0]) > c+1e-7: o.append(a+(b-a)*(c-a[0])/(b[0]-a[0]))
            s.out = np.array(o)
        s.P = mp.fwd(s.out); s.seg = np.c_[s.P, np.roll(s.P, -1, 0)]; s.ref = s.P.mean(0)
        def f(y):                                   # present place y; rest place X; X - Finv y; Finv = dX/dx
            if rigid: return y
            a, b = mp.inv(y); Fi = np.stack([a[1], a[2], b[1], b[2]], 1); X = np.stack([a[0], b[0]], 1); return np.c_[y, X, X-np.stack([(Fi[:, :2]*y).sum(1), (Fi[:, 2:]*y).sum(1)], 1), Fi]
        C = dist.cubic(f, s.seg); m = .5*(s.out[:, 0]+np.roll(s.out[:, 0], -1)); k = np.searchsorted(np.sort(np.array(cuts, float)), m); s.parts = [(s.seg[k == j], C[k == j]) for j in np.unique(k)]
        s.mark = []                                # the same parts cut finer, with a 1 on each copy's own piece of the outline
        if s.ext:
            for j in np.unique(k):
                r = []
                for a, b in zip(s.out[k == j], np.roll(s.out, -1, 0)[k == j]):
                    t = {0., 1.}
                    for e in s.ext: t |= {float(np.round(v, 12)) for d in (0, 1) if abs(b[d]-a[d]) > 1e-12 for v in ((e[2][d]-a[d])/(b[d]-a[d]), (e[3][d]-a[d])/(b[d]-a[d])) if 1e-6 < v < 1-1e-6}
                    t = np.array(sorted(t)); t = t[np.r_[True, np.diff(t) > 1e-6]]; t[-1] = 1.; r.append(np.c_[a+(b-a)*t[:-1, None], a+(b-a)*t[1:, None]])
                r = np.concatenate(r); mid = (r[:, :2]+r[:, 2:])/2; tr_ = s.pc.find(mid); C2 = np.zeros((len(r), len(s.ext), 4))
                for l, e in enumerate(s.ext): C2[:, l, 0] = (e[5][tr_] == e[4]) & (mid > e[2]).all(1) & (mid < e[3]).all(1)
                s.mark.append((np.c_[mp.fwd(r[:, :2]), mp.fwd(r[:, 2:])], C2))
    def world(s, m=None): return s.P
class FScene(Scene):
    """wall = 0 leaves the walls out of the missed place (control); phi = 0 leaves the missed place out (control); pose = () no functions of other bodies inside a soft body (control)"""
    def __init__(s, bodies, room=(8., 6.), h=1., off=(.37, .21), mu=1., rho=0., p=3, Ls=None, D=2., pose=(.0125, .05, .2), DP=2., phi=1, wall=1, marks=()):
        s.b, s.room, s.h, s.mu, s.rho, s.pr, s.D, s.DP, s.phi, s.wall = bodies, room, h, mu, rho, p, D*h, DP*h, phi, wall; s.kr = []
        if Ls is None:                             # half a cell, then by fifths until under the step's own layer
            Ls = [.5, .1]
            while rho and Ls[-1]*h > 1.5*rho**-.5: Ls.append(Ls[-1]/5)
        s.Ls = [l*h for l in Ls]; s.pose = [l*h for l in pose]
        for L, o in zip(room, off): g = np.arange((o % 1)*h, L-1e-9, h); g = g[(g > .35*h) & (g < L-.35*h)]; s.kr.append(np.r_[[0.]*(p+1), g, [L]*(p+1)])
        s.nn = np.array([len(k)-p-1 for k in s.kr]); n = s.nroom = int(np.prod(s.nn)); a, b = np.divmod(np.arange(n), s.nn[1]); dead1 = (a < 2) | (a >= s.nn[0]-2) | (b < 2) | (b >= s.nn[1]-2)
        s.prt = [(i, *q) for i, b in enumerate(bodies) for q in b.parts]; s.mark = [q for b in bodies for q in (b.mark or [None]*len(b.parts))]; s.oX = []; o = n; dead = [dead1]
        s.oF = o; o += 2*n*phi; dead += [dead1 & (not wall)]*(2*phi); s.oZ = o; k = len(s.prt)*len(s.Ls); o += k*n; dead += [dead1]*k; s.oS, s.oQ, s.oP = [], [], []
        for b in bodies:
            s.oS.append(o); o += b.nt; s.oQ.append(o); o += b.nq; s.oX.append(o); o += b.nx; s.oP.append({}); q = np.zeros(b.nt+b.nq+b.nx, bool); dead.append(q)
            if b.rigid: q[[3, 4]] = True           # keeps 1, x, y, x^2 + y^2
            for j in range(len(bodies)):
                if bodies[j] is not b and not b.rigid and s.pose: s.oP[-1][j] = o; o += len(s.pose)*n; dead.append(np.zeros(len(s.pose)*n, bool))
        s.oM = []; s.marks = tuple(marks); s.mk = {}   # seat R7CON: room splines x marks, see mark()
        for i, b in enumerate(bodies):
            s.oM.append(o)
            if not b.rigid and s.marks: o += len(s.marks)*n; dead.append(np.zeros(len(s.marks)*n, bool)); s.mk[i] = s.mark_(i)
        s.N = o; s.dead_ = np.concatenate(dead)
    def near_(s, i, y):                            # closeness of outline places y of body i to everything else, one number: (sum d^-4)^(-1/4)
        q = sum(np.maximum(z, 1e-12)**-4. for d in (0, 1) for z in (y[:, d], s.room[d]-y[:, d]))
        for j, b in enumerate(s.b):
            if j != i: q = q+dist.avg(y, b.seg, np.zeros((len(b.seg), 0, 4)))[0][:, 0]**-4.
        return q**-.25
    def mark_(s, i, tol=1e-4):
        """marks: f_L = 1/(1 + d/L) of the closeness d along body i's own outline, spread into the body and the water by the same average that reads places. Lengths L fixed for ever: once L is far below the gap, f_L ~ 1/d is the same function for all, so none is born as the gap closes"""
        L = np.array(s.marks); f = lambda y: 1/(1+s.near_(i, y)[:, None]/L); S = s.b[i].seg; out = []; t = np.array([0., 1/3, 2/3, 1.]); u = np.array([1/6, .5, 5/6]); V = np.linalg.inv(np.stack([t**k for k in range(4)], 1)); top = 0
        for _ in range(40):
            if not len(S): break
            a, b = S[:, :2], S[:, 2:]; y = np.stack([f(a+(b-a)*z) for z in t], 1); top = np.maximum(top, y.max((0, 1))); c = np.einsum('kt,etf->efk', V, y); e = np.stack([abs((c*z**np.arange(4)).sum(2)-f(a+(b-a)*z)) for z in u]).max(0); bad = (e > tol*top).any(1) & (np.hypot(*(b-a).T) > 1e-9); l = np.hypot(*(b-a).T); out.append((S[~bad], (c/l[:, None, None]**np.arange(4))[~bad])); m = (a+b)/2; S = np.r_[np.c_[a, m][bad], np.c_[m, b][bad]]
        return np.concatenate([z[0] for z in out]), np.concatenate([z[1] for z in out])/top[None, :, None]
    @staticmethod
    def lev(d, L): e = d[0]; y = e/L; x = np.exp(-y); return jfun(d, e+L*np.expm1(-y), -np.expm1(-y), x/L)           # d - L(1 - e^{-d/L})
    def Sfun(s, i, X, Y, xy, put, fac=None, ind=None):
        """the functions body i owns, at rest place (jets X, Y) and present place xy (jets), times fac; ind: 1 on each copy's own piece (jets, points, copies)"""
        b = s.b[i]; n = len(xy[0][0]); fm = lambda T, m=slice(None): T if fac is None else jmul(fac[:, m], T); xc = lambda m=slice(None): (np.clip(X[0][m], b.lo[0]+1e-9, b.hi[0]-1e-9), np.clip(Y[0][m], b.lo[1]+1e-9, b.hi[1]-1e-9))
        u, v = xy[0].copy(), xy[1].copy(); u[0] -= b.ref[0]; v[0] -= b.ref[1]; uu, vv = jmul(u, u), jmul(v, v); Q = np.stack([jone(n), u, v, uu-vv, 2*jmul(u, v), uu+vv], 2)
        if b.rigid: put(np.broadcast_to(s.oQ[i]+np.arange(6), (n, 6)), fm(Q)); return
        def copies(k, I, T):                       # T pushed to the room
            for l, e in enumerate(b.ext):
                if e[0] == k:
                    p, q = np.nonzero(I == e[1]); g = ind[:, p, l]; h = (g != 0).any(0); p, q, g = p[h], q[h], g[:, h]
                    if len(p): z = jmul(g, T[:, p, q])[:, :, None]; z = z if k <= len(b.fine) else jmul(z[:, :, :1], Q[:, p]); put(np.broadcast_to(s.oX[i]+e[6]+np.arange(z.shape[2]), z.shape[1:]), z if fac is None else jmul(fac[:, p], z), p)
        I, T = tens(b.ks, (b.p, b.p), *xc()); T = jpush((X, Y), T); put(I+s.oS[i], fm(T)); copies(0, I, T)
        for k, (ks, idx) in enumerate(b.fine):
            I, T = tens(ks, (b.p, b.p), *xc())
            if b.ext: copies(k+1, I, jpush((X, Y), T))
            J = idx[I]; m = np.flatnonzero((J >= 0).any(1))
            if len(m): put(np.maximum(J[m], 0)+s.oS[i], fm(jpush((X[:, m], Y[:, m]), np.where(J[m] >= 0, T[:, m], 0.)), m), m)
        I, T = tens(b.kl, (2, 2), *xc()); T = jpush((X, Y), T); copies(len(b.fine)+1, I, T); T = np.stack([jmul(Q[:, :, k], T) for k in range(6)], 3).reshape(6, n, -1); put((I[:, :, None]*6+np.arange(6)+s.oQ[i]).reshape(n, -1), fm(T))
        if i in s.mk:
            y = np.stack([xy[0][0], xy[1][0]], 1); M = dist.avg(y, *s.mk[i])[1].transpose(1, 2, 0); I, T = tens(s.kr, (s.pr, s.pr), y[:, 0], y[:, 1])
            for k in range(len(M)): put(I+s.oM[i]+k*s.nroom, fm(jpush(xy, jmul(M[k], T))))
        for j, o in s.oP[i].items():
            y = np.stack([xy[0][0], xy[1][0]], 1); d = dist.avg(y, s.b[j].seg, np.zeros((len(s.b[j].seg), 0, 4)))[0].T[:6]; m = np.flatnonzero(d[0] < s.DP)
            if not len(m): continue
            I, T = tens(s.kr, (s.pr, s.pr), y[m, 0], y[m, 1]); d = d[:, m]; c = jsm(d, s.DP)
            for k, L in enumerate(s.pose): put(I+o+k*s.nroom, fm(jpush((xy[0][:, m], xy[1][:, m]), jmul(jmul(s.lev(d, L), c), T)), m), m)
    @staticmethod
    def own(b, J): t = b.pc.find(np.stack([J[0][0], J[1][0]], 1)); o = np.zeros((6, len(t), len(b.ext))); o[0] = np.stack([e[5][t] == e[4] for e in b.ext], 1); return o
    def rows(s, x, lab, X=None):
        """X: rest places of the body points, if known (then no map is inverted)"""
        rr, cc, vv = [], [], []; n = len(x)
        def put(p):
            def f(I, T, m=None): rr.append(np.repeat(p if m is None else p[m], I.shape[1])); cc.append(I.ravel()); vv.append(T.reshape(6, -1))
            return f
        for i, b in enumerate(s.b):
            m = np.flatnonzero(lab == i+1)
            if len(m): J = (None, None) if b.rigid else b.mp.inv(x[m]) if X is None else b.mp.back(X); s.Sfun(i, *J, (jx(x[m], 0), jx(x[m], 1)), put(m), ind=s.own(b, J) if b.ext else None)
        m = np.flatnonzero(lab == 0)
        if len(m): s.fluid(x[m], put(m))
        rr, cc, vv = np.concatenate(rr), np.concatenate(cc), np.concatenate(vv, 1); g = lambda k: sp.csr_matrix((vv[k], (rr, cc)), (n, s.N)); return [g(k) for k in (1, 2, 3, 4, 5, 0)]
    def gap(s, k, ds, m, w):                       # s of surface k at points m; 1 exactly on every other surface and from w on
        d = ds[k][:, m]; S = jone(d.shape[1], w**-4.); d4 = jfun(d, d[0]**4, 4*d[0]**3, 12*d[0]**2)                   # S = s^4/d^4, built without loss of digits
        for j in range(len(ds)):
            if j != k: q = d+ds[j][:, m]; a = q[0]; q = jfun(q, a**-4, -4*a**-5, 20*a**-6); S = S+q-jmul(d4, jmul(S, q))
        a = S[0]; return jmul(d, jfun(S, a**.25, .25*a**-.75, -.1875*a**-1.75))
    def handover(s, k, ds, w):                     # points inside the coat, H, 1/(1+2s), 2s/(1+2s)
        m = np.flatnonzero(ds[k][0] < w); v = s.gap(k, ds, m, w); q = v[0] < 1; m = m[q]; v = v[:, q]; e = v[0]; a = 1+2*e; return m, jfun(v, (1-e)**2*a, -6*e*(1-e), 12*e-6), jfun(v, 1/a, -2/a**2, 8/a**3), jfun(v, 2*e/a, 2/a**2, -8/a**3)
    def fluid(s, x, put):
        n = len(x); xj = (jx(x, 0), jx(x, 1)); av = [dist.avg(x, g, C) for _, g, C in s.prt]; W = []; np_ = len(av)
        for d in (0, 1):
            for sg, L in ((1., 0.), (-1., s.room[d])): w = np.zeros((6, n)); w[0] = sg*(x[:, d]-L); w[1+d] = sg; W.append(w)
        ds = [a[0].T[:6] for a in av]+W; inv = [jfun(d, 1/d[0], -1/d[0]**2, 2/d[0]**3) for d in ds]; T_ = sum(inv); U = jone(n); V = [np.zeros((6, n)), np.zeros((6, n))]; I, T = tens(s.kr, (s.pr, s.pr), x[:, 0], x[:, 1]); W1 = max(b.w for b in s.b)
        for k, (i, _, _) in enumerate(s.prt):
            m, H, g, _ = s.handover(k, ds, s.b[i].w); U[:, m] -= H
            if not len(m): continue
            A = av[k][1].transpose(1, 2, 0)[:, :, m]; x_ = [z[:, m] for z in xj]; xy = [A[c]+jmul(x_[c]-A[c], g) for c in (0, 1)]; X = Y = None
            for c in (0, 1): V[c][:, m] += jmul(H, x_[c]-xy[c])
            if not s.b[i].rigid: X, Y = [A[2+c]+jmul(A[4+c]+jmul(A[6+2*c], x_[0])+jmul(A[7+2*c], x_[1])-A[2+c], g) for c in (0, 1)]
            s.Sfun(i, X, Y, xy, lambda I_, T2, q=None, m=m: put(I_, T2, m if q is None else m[q]), H, dist.avg(x[m], *s.mark[k])[1].transpose(2, 0, 1) if s.mark[k] else None)
        put(I, jmul(U, T)); on = U[0] < 1
        if s.wall:                                 # walls: their hand-over is added to the missed place; it fades out 1.5 coats from every body
            f = jone(n)
            for d in ds[:np_]: f = jmul(f, jone(n)-jsm(d, 1.5*W1))
            f = jone(n)-f; on |= f[0] > 0
            for c in range(4):
                m, H, _, g = s.handover(np_+c, ds, W1); q = f[0][m] > 0; m = m[q]
                if len(m): V[c//2][:, m] += jmul(f[:, m], jmul(H[:, q], jmul(ds[np_+c][:, m]*(1. if c % 2 == 0 else -1.), g[:, q])))
        m = np.flatnonzero(on)
        if s.phi:
            for c in (0, 1): put(I[m]+s.oF+c*s.nroom, jmul(V[c][:, m], T[:, m]), m)
        for k in range(np_):
            m = np.flatnonzero(ds[k][0] < s.D); d = ds[k][:, m]; z = jdiv(inv[k][:, m], T_[:, m]); z = jmul(jmul(z, jmul(z, z)), jsm(d, s.D)); Tm = jmul(z, T[:, m])
            for l, L in enumerate(s.Ls): put(I[m]+s.oZ+(k*len(s.Ls)+l)*s.nroom, jmul(s.lev(d, L), Tm), m)
    def assemble(s, x, w, lab, loads, chunk=6000):
        K = 0; F = np.zeros((s.N, len(loads))); s.nf = 0
        for q in np.array_split(np.arange(len(x)), max(1, len(x)//chunk)):
            gx, gy, xx, xy, yy, _ = s.rows(x[q], lab[q]); mu = np.full(len(q), s.mu); m = np.full(len(q), s.rho); s.nf = max(s.nf, int(np.diff(gx.indptr).max()))
            for i, b in enumerate(s.b): t = lab[q] == i+1; mu[t] = b.mu; m[t] += b.rho
            a = np.sqrt(w[q]*mu); A = sp.vstack([sp.diags(2*a)@xy, sp.diags(a)@(yy-xx)]+([sp.diags(np.sqrt(w[q]*m))@gx, sp.diags(np.sqrt(w[q]*m))@gy] if m.any() else [])).tocsr(); K = K+(A.T@A).toarray()
            for j, (i, f) in enumerate(loads):
                t = lab[q] == i+1
                if t.any(): v = f(x[q][t])*w[q][t][:, None]; F[:, j] += gy[t].T@v[:, 0]-gx[t].T@v[:, 1]
        s.K, s.F = K, F; return s
    def solve(s, reg=1e-13, it=8):
        K, F = s.K, s.F; dg = np.diag(K).copy(); i = np.flatnonzero(~s.dead_ & (dg > 1e-26*dg.max())); d = 1/np.sqrt(dg[i]); A = K[np.ix_(i, i)]*d[:, None]*d[None]; b = d[:, None]*F[i]
        L = la.cho_factor(A+reg*np.eye(len(i)), lower=True, check_finite=False); z = la.cho_solve(L, b)
        for _ in range(it): z += la.cho_solve(L, b-A@z)
        s.res = float(abs(b-A@z).max()/abs(b).max()); s.c = np.zeros_like(F); s.c[i] = d[:, None]*z; s.P = F.T@s.c; s.nlive = len(i); return s
