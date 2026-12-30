"""gv.py: plane flow round two discs in a closed room, velocity and pressure. Quadratic velocity, continuous bilinear pressure on three grids
(a ring on each disc, the room), all three faded with one set of weights that sums to 1 at every point:
wA = fA (1 - fB h(t)), wB = fB - fA fB (1 - h), wR = (1 - fA)(1 - fB), t = DA/(DA + DB).
form V: v = wA (motion A + uA) + wB (motion B + uB) + wR uR.  form C: the motions, and one flux constant a body, enter as curls of a stream function."""
import numpy as np, scipy.sparse as sp, time
from taylor import T, H3, H5
PI = np.pi
def gauss(n): x, w = np.polynomial.legendre.leggauss(n); return (x+1)/2, w/2
def bern(t): return np.stack([(1-t)**2, 2*t*(1-t), t*t], -1), np.stack([2*t-2, 2-4*t, 2*t], -1)
def hat(t): return np.stack([1-t, t], -1), np.stack([-np.ones_like(t), np.ones_like(t)], -1)
def bis(k, lev):
    for _ in range(lev): k = np.sort(np.r_[k, (k[1:]+k[:-1])/2])
    return k
class Grid:                                        # tensor grid; per: the first coordinate is an angle
    def __init__(s, a, b, per): s.a, s.b, s.per = a, b, per; s.na, s.nb = len(a)-1, len(b)-1
    def size(s, k): return (k*s.na+(0 if s.per else 1))*(k*s.nb+1)
    def table(s, p, q, k):
        i = np.clip(np.searchsorted(s.a, p, 'right')-1, 0, s.na-1); j = np.clip(np.searchsorted(s.b, q, 'right')-1, 0, s.nb-1); ha, hb = s.a[i+1]-s.a[i], s.b[j+1]-s.b[j]; f = bern if k == 2 else hat
        A, DA = f((p-s.a[i])/ha); B, DB = f((q-s.b[j])/hb); ia = k*i[:, None]+np.arange(k+1); ia = ia % (k*s.na) if s.per else ia; ib = k*j[:, None]+np.arange(k+1); m = lambda u, v: (u[:, :, None]*v[:, None, :]).reshape(len(p), -1)
        return (ia[:, :, None]*(k*s.nb+1)+ib[:, None, :]).reshape(len(p), -1), m(A, B), m(DA/ha[:, None], B), m(A, DB/hb[:, None])
class Disc:
    def __init__(s, c, R, nth, lines, ang=0., start=.1):
        s.c = np.array(c, float); s.R = R; s.ang = ang; s.lines = np.asarray(lines, float); s.D = lines[-1]; s.start = start; s.rl = R+s.lines; s.rim = s.rl[-1]; s.g = Grid(2*PI*np.arange(nth+1)/nth, s.rl, True); s.nth = nth
    def table(s, X, k):
        d = X-s.c; r = np.hypot(*d.T); th = np.mod(np.arctan2(d[:, 1], d[:, 0])-s.ang, 2*PI); I, V, a, b = s.g.table(th, r, k); e = d/r[:, None]
        return I, V, b*e[:, :1]-a*(e[:, 1:]/r[:, None]), b*e[:, 1:]+a*(e[:, :1]/r[:, None])
    def dist(s, x, y): return ((x-s.c[0])*(x-s.c[0])+(y-s.c[1])*(y-s.c[1])).sqrt()-s.R
    def fixed(s): return np.arange(s.g.size(2)) % (2*s.g.nb+1) == 0
class Room:
    def __init__(s, x, y): s.x, s.y = x, y; s.g = Grid(x, y, False)
    def table(s, X, k): return s.g.table(X[:, 0], X[:, 1], k)
    def fixed(s): m = np.zeros((2*s.g.na+1, 2*s.g.nb+1), bool); m[[0, -1]] = 1; m[:, [0, -1]] = 1; return m.ravel()
def fade(D, b): return 1-H5((D-b.start)*(1/(b.D-b.start)))
def circ(b, o, r, rho):                            # half angle at which circles of b (radius r) and o (radius rho) meet, seen from b
    l = np.hypot(*(o.c-b.c)); c = (l*l+r*r-rho**2)/(2*l*r); return np.arccos(c[abs(c) < 1])
def ring_points(b, o, room, n, drop):
    """points in b's ring, row by row, on rays from b's middle: broken at every line of the partner's ring and (in the fade) of the room. drop: radius of o inside which pieces are left out"""
    v = o.c-b.c; l = np.hypot(*v); p0 = np.arctan2(v[1], v[0]); near = b.rim+o.rim > l; full = drop == o.R; rho = o.rl if full else np.array([o.rim]); g, gw = gauss(n); Xs, Ws = [], []
    rays = o.g.a[:-1]+o.ang; er = np.stack([np.cos(rays), np.sin(rays)], 1); film = .4*np.sqrt(2*max(l-b.R-o.R, 1e-6)*b.R*o.R/(b.R+o.R))/b.R; geo = film*1.8**np.arange(12); geo = np.r_[0, geo[geo < .6]]
    gx, gy = np.meshgrid(room.x-b.c[0], room.y-b.c[1]); NR = np.hypot(gx, gy).ravel(); NT = np.arctan2(gy, gx).ravel()
    if near and full: q = o.c-b.c+(o.rl[:, None, None]*er).reshape(-1, 2); OR = np.hypot(*q.T); OT = np.arctan2(q[:, 1], q[:, 0])
    for r0, r1 in zip(b.rl[:-1], b.rl[1:]):
        inR = r1 > b.R+b.start+1e-12; br = [b.g.a+b.ang]
        if near:
            br += [p0+geo, p0-geo]
            for r in (r0, r1): a = circ(b, o, r, rho); br += [p0+a, p0-a]
            z = rho[rho < l]/l; a = np.arcsin(z); br += [p0+a, p0-a]
            if full:
                k = (OR > r0) & (OR < r1); br.append(OT[k])
                for r in (r0, r1):                 # partner's rays with this circle
                    m = er@v; q = m*m-l*l+r*r; k = q > 0
                    for sg in (-1, 1): t = -m[k]+sg*np.sqrt(q[k]); w = (t > o.R) & (t < o.rim); P = v+t[w, None]*er[k][w]; br.append(np.arctan2(P[:, 1], P[:, 0]))
        if inR:
            br.append(NT[(NR > r0) & (NR < r1)])
            for r in (r0, r1): a = np.arccos((room.x-b.c[0])[abs(room.x-b.c[0]) < r]/r); c = np.arcsin((room.y-b.c[1])[abs(room.y-b.c[1]) < r]/r); br += [a, -a, c, PI-c]
        t = np.unique(np.mod(np.concatenate(br), 2*PI)); t = np.r_[t, t[0]+2*PI]; w = np.diff(t); k = w > 1e-12; t0, w = t[:-1][k], w[k]
        th = (t0[:, None]+w[:, None]*g).ravel(); wt = (w[:, None]*gw).ravel(); e = np.stack([np.cos(th), np.sin(th)], 1); L = [np.full((len(th), 1), r0), np.full((len(th), 1), r1)]
        with np.errstate(divide='ignore', invalid='ignore'):
            if near:
                m = (e@v)[:, None]; q = m*m-l*l+rho**2; q = np.sqrt(np.where(q > 0, q, np.nan)); L += [m-q, m+q]
                if full: c = (v[0]*er[:, 1]-v[1]*er[:, 0])/(e[:, :1]*er[:, 1]-e[:, 1:]*er[:, 0]); P = c[..., None]*e[:, None]-v; L.append(np.where((P*er).sum(-1) > 0, c, np.nan))
            if inR: L += [(room.x-b.c[0])/e[:, :1], (room.y-b.c[1])/e[:, 1:]]
        L = np.concatenate(L, 1); L = np.sort(np.where((L >= r0) & (L <= r1), L, r1), 1); d = np.diff(L, axis=1); mid = L[:, :-1]+d/2; k = d > 1e-13
        if near: k &= np.hypot(mid*e[:, :1]-v[0], mid*e[:, 1:]-v[1]) > drop
        a, c = np.nonzero(k); r = L[a, c][:, None]+d[a, c][:, None]*g; W = wt[a][:, None]*d[a, c][:, None]*gw*r; Xs.append((b.c+r[..., None]*e[a][:, None]).reshape(-1, 2)); Ws.append(W.ravel())
    return np.concatenate(Xs), np.concatenate(Ws)
def room_points(room, B, n):                       # the room outside both rims: slices along x
    br = [room.y]
    for b in B:
        br += [b.c[1]+np.array([-b.rim, b.rim])]; z = room.x-b.c[0]; z = np.sqrt(b.rim**2-z[abs(z) < b.rim]**2); br += [b.c[1]+z, b.c[1]-z]
    a, b = B; v = b.c-a.c; p0 = np.arctan2(v[1], v[0]); c = circ(a, b, np.array([a.rim]), b.rim); br.append(a.c[1]+a.rim*np.sin(np.r_[p0+c, p0-c])); g, gw = gauss(n)
    t = np.unique(np.concatenate(br)); t = t[(t >= room.y[0]) & (t <= room.y[-1])]; w = np.diff(t); k = w > 1e-12; y = (t[:-1][k][:, None]+w[k][:, None]*g).ravel(); wy = (w[k][:, None]*gw).ravel(); L = [np.tile(room.x, (len(y), 1))]
    for b in B: q = np.sqrt(np.maximum(b.rim**2-(y-b.c[1])**2, 0)); L += [(b.c[0]-q)[:, None], (b.c[0]+q)[:, None]]
    L = np.sort(np.concatenate(L, 1), 1); d = np.diff(L, axis=1); mid = L[:, :-1]+d/2; k = d > 1e-13
    for b in B: k &= np.hypot(mid-b.c[0], y[:, None]-b.c[1]) > b.rim
    a, c = np.nonzero(k); x = L[a, c][:, None]+d[a, c][:, None]*g; W = wy[a][:, None]*d[a, c][:, None]*gw; return np.stack([x.ravel(), np.repeat(y[a], n)], 1), W.ravel()
class Flow:
    def __init__(s, A, B, room, form='V', h='cubic', n=5, kp=1, press='same', chunk=30000, skin=(0, 0)):
        s.press = press; s.skin = skin; s.mo = 6+(skin[0] > 0)      # skin = (k, 1 if its own curl is handed in): A's skin moves by cos(k(angle - 90 degrees)) along the normal
        s.B, s.room, s.form, s.h, s.kp = (A, B), room, form, h, kp; gs = (A.g, B.g, room.g); s.off = np.cumsum([0]+[g.size(2) for g in gs]); s.poff = np.cumsum([0]+[g.size(kp) for g in gs]); s.N, s.m = s.off[-1], s.poff[-1]; s.nl = dict(V=6, C=8, E=14)[form]+(skin[0] > 0)*(1+skin[1]); t0 = time.time()
        P = [ring_points(A, B, room, n, B.R), ring_points(B, A, room, n, A.rim), room_points(room, (A, B), max(4, n-1))]; X = np.concatenate([p[0] for p in P]); W = np.concatenate([p[1] for p in P]); s.npts = len(W)
        s.area = W.sum()-((room.x[-1]-room.x[0])*(room.y[-1]-room.y[0])-PI*(A.R**2+B.R**2)); M = 2*s.N+s.nl; s.K = s.M = s.G = s.H = s.HX = sp.csr_matrix((M, M)); s.D = sp.csr_matrix((s.m, M)); s.Q = sp.csr_matrix((s.m, s.m)); s.t = [time.time()-t0]
        for c in range(0, len(W), chunk): s.add(X[c:c+chunk], W[c:c+chunk])
        s.t.append(time.time()-t0)
    def weights(s, X):
        x, y = T.xy(X); A, B = s.B; DA, DB = A.dist(x, y), B.dist(x, y); g = DA+DB; t = DA*g.inv(); h = dict(cubic=lambda: H3(t), quintic=lambda: H5(t), linear=lambda: t, none=lambda: t*0.)[s.h](); fA, fB = fade(DA, A), fade(DB, B); wA = fA-fA*fB*h; wB = fB-fA*fB*(1-h); wR = (1-fA)*(1-fB); L = []
        if s.form != 'C':
            z = np.zeros(len(X))
            for b, w in ((A, wA.d2()), (B, wB.d2())): r = X-b.c; L += [(w[0], z, w[1], w[2], z, z), (z, w[0], z, z, w[1], w[2]), (-w[0]*r[:, 1], w[0]*r[:, 0], -w[1]*r[:, 1], -w[2]*r[:, 1]-w[0], w[1]*r[:, 0]+w[0], w[2]*r[:, 0])]       # u, v, ux, uy, vx, vy
        if s.form != 'V':
            k = fA*fB*(t*(1-t))*(t*(1-t))*g*(-2.); lf = []
            for b, D, w in ((A, DA, wA), (B, DB, wB)): X1, Y1 = x-b.c[0], y-b.c[1]; lf += [w*Y1+k*D.dy(), -w*X1-k*D.dx(), (X1*X1+Y1*Y1)*w*(-.5)-k*(X1*D.dx()+Y1*D.dy())]
            C = [(q[2], -q[1], q[4], q[5], -q[3], -q[4]) for q in [q.d2() for q in lf+[wA, wB]]]
            L += [tuple(a-b for a, b in zip(C[i], L[i])) for i in range(6)]+C[6:] if s.form == 'E' else C      # E: curl less plain motion, nought on every wall, a free function
        if s.skin[0]:
            X1, Y1 = x-A.c[0], y-A.c[1]; ri = (X1*X1+Y1*Y1).pow(-.5); C1, S1 = Y1*ri, -X1*ri; ck, sk = C1*0.+1., C1*0.      # cos, sin of (angle - 90 degrees), then of k times it
            for _ in range(s.skin[0]): ck, sk = ck*C1-sk*S1, sk*C1+ck*S1
            u, v, p = (wA*ck*X1*ri).d2(), (wA*ck*Y1*ri).d2(), (wA*sk*(A.R/s.skin[0])).d2(); pl = (u[0], v[0], u[1], u[2], v[1], v[2]); L.insert(6, pl)
            if s.skin[1]: L.append(tuple(a-b for a, b in zip((p[2], -p[1], p[4], p[5], -p[3], -p[4]), pl)))
        q = dict(same=lambda: (wA, wB), half=lambda: (fA-fA*fB*.5, fB-fA*fB*.5), ownA=lambda: (fA, fB-fA*fB), ownB=lambda: (fA-fA*fB, fB))[s.press]()
        return wA.d2(), wB.d2(), wR.d2(), np.array(L), q[0].d2(), q[1].d2()
    def add(s, X, w):
        wA, wB, wR, L, qA, qB = s.weights(X); n = len(w); U, P = [], []
        for S, k, u, g, oo in ((U, 2, wA, s.B[0], s.off[0]), (U, 2, wB, s.B[1], s.off[1]), (U, 2, wR, s.room, s.off[2]), (P, s.kp, qA, s.B[0], s.poff[0]), (P, s.kp, qB, s.B[1], s.poff[1]), (P, s.kp, wR, s.room, s.poff[2])):
            on = np.nonzero(abs(u[:3]).max(0) > 0)[0]
            if not len(on): continue
            I, V, gx, gy = g.table(X[on], k); a, ax, ay = u[:3, on, None]; S.append((np.repeat(on, I.shape[1]), (I+oo).ravel(), (a*V).ravel(), (a*gx+ax*V).ravel(), (a*gy+ay*V).ravel()))
        r, c, V, x, y = [np.concatenate(z) for z in zip(*U)]; mk = lambda z: sp.csr_matrix((z, (r, c)), shape=(n, s.N)); V, x, y = mk(V), mk(x), mk(y); r, c, p = [np.concatenate(z) for z in list(zip(*P))[:3]]; p = sp.csr_matrix((p, (r, c)), shape=(n, s.m))
        W = sp.diags(w); l = [sp.csr_matrix(L[:, i].T) for i in range(6)]; Vw, xw, yw, pw = [(W@z).T.tocsr() for z in (V, x, y, p)]; lw = [(W@z).T.tocsr() for z in l]; xx, yy, yx, vv = xw@x, yw@y, yw@x, Vw@V
        def sym(a, b, c, d, e, f): return sp.bmat([[a, b, d], [b.T, c, e], [d.T, e.T, f]], 'csr')
        s.K = s.K+sym(2*xx+yy, yx, xx+2*yy, 2*xw@l[2]+yw@(l[3]+l[4]), 2*yw@l[5]+xw@(l[3]+l[4]), 2*lw[2]@l[2]+2*lw[5]@l[5]+(lw[3]+lw[4])@(l[3]+l[4])); O = sp.csr_matrix(vv.shape)
        s.M = s.M+sym(vv, O, vv, Vw@l[0], Vw@l[1], lw[0]@l[0]+lw[1]@l[1]); s.G = s.G+sym(xx+yy, O, xx+yy, xw@l[2]+yw@l[3], xw@l[4]+yw@l[5], sum(lw[i]@l[i] for i in (2, 3, 4, 5))); s.D = s.D+sp.hstack([pw@x, pw@y, pw@(l[2]+l[5])], 'csr'); s.Q = s.Q+pw@p
        for sg, nm in ((1, 'H'), (-1, 'HX')): d = sp.hstack([x, sg*y, l[2]+sg*l[5]], 'csr'); setattr(s, nm, getattr(s, nm)+(W@d).T.tocsr()@d)      # square of the divergence at the points; HX: planted fault
    def lists(s):
        f = np.concatenate([s.B[0].fixed(), s.B[1].fixed(), s.room.fixed()]); d = s.M.diagonal(); e = s.K.diagonal(); f = ~np.r_[f, f] & (d[:2*s.N] > 1e-24) & (e[:2*s.N] > 1e-24); f = np.nonzero(f)[0]; f = np.r_[f, 2*s.N+np.arange(s.mo, s.nl)]; return f, 2*s.N+np.arange(s.mo), np.nonzero(s.Q.diagonal() > 1e-24)[0]
    def solve(s, a=0., c=0., bad=False):
        f, mo, q = s.lists(); H = s.HX if bad else s.H; K = (s.K+a*s.M+c*H).tocsr(); S = Saddle(K[f][:, f], s.D[q][:, f], s.Q[q][:, q]); u, p = S(-K[f][:, mo].toarray(), -s.D[q][:, mo].toarray()); U = np.zeros((K.shape[0], s.mo)); U[f] = u; U[mo, range(s.mo)] = 1; R = U.T@(K@U)+U.T@(s.D[q].T@p)+(U.T@(s.D[q].T@p)).T
        o = dict(R=(R+R.T)/2, nv=len(f), np=len(q), npts=s.npts, area=s.area, rounds=S.rounds, last=S.last, leak=float(abs(s.D[q]@U).max())); o['share'] = c*np.einsum('ij,ij->j', U, H@U)/np.diag(R); S.close(); s.U, s.p = U, p; return o
    def constant(s, k=5):
        import scipy.sparse.linalg as sla; f, _, q = s.lists(); S = Saddle(s.G[f][:, f], s.D[q][:, f], s.Q[q][:, q], 1e-3); b = (S.e*np.sqrt(s.Q.diagonal()[q]))[0]; m = len(q); op = sla.LinearOperator((m, m), matvec=lambda v: -S.raw(np.r_[np.zeros(S.nv), np.asarray(v).ravel()])[S.nv:], dtype=float)
        lam, V = sla.eigsh(S.Q, k=k, M=S.Q, sigma=-S.eps, OPinv=op, which='LM', tol=1e-9); o = np.argsort(lam); S.close(); s.modes = V[:, o]*S.e[:, None]; s.q = q; return np.sqrt(np.maximum(np.sort(lam), 0))/b
    def cond(s, a=0., c=0.):                             # of the scaled energy matrix alone
        import scipy.sparse.linalg as sla; f = s.lists()[0]; K = (s.K+a*s.M+c*s.H).tocsr()[f][:, f]; d = sp.diags(1/np.sqrt(K.diagonal())); K = (d@K@d).tocsc(); hi = sla.eigsh(K, k=1, return_eigenvectors=False)[0]
        lo = sla.eigsh(K, k=1, sigma=0, which='LM', return_eigenvectors=False)[0]; return hi/lo
class Saddle:                                      # [A B'; B -eps Q], rounds take eps out; scaled by the diagonals
    def __init__(s, A, B, Q, eps=1e-8):
        import pypardiso; s.sol = pypardiso.PyPardisoSolver(mtype=11); d = 1/np.sqrt(A.diagonal()); e = 1/np.sqrt(Q.diagonal()); Dd, De = sp.diags(d), sp.diags(e); s.A, s.Q = (Dd@A@Dd).tocsr(), (De@Q@De).tocsr(); b = abs(De@B@Dd).max(); s.e = e/b; s.B = (sp.diags(s.e)@B@Dd).tocsr(); s.d, s.eps, s.nv = d, eps, len(d); s.K = sp.bmat([[s.A, s.B.T], [s.B, -eps*s.Q]], 'csr'); s.K.sort_indices(); s.sol.factorize(s.K)
    def raw(s, r): return s.sol.solve(s.K, r)
    def __call__(s, f, g, tol=1e-11, most=40):
        z = np.zeros((len(s.d)+len(s.e), f.shape[1])); F, G = f*s.d[:, None], g*s.e[:, None]; h = []
        for i in range(most):
            r = np.r_[F-s.A@z[:s.nv]-s.B.T@z[s.nv:], G-s.B@z[:s.nv]]; c = s.raw(np.asfortranarray(r)); z += c; h.append((np.linalg.norm(c[:s.nv], axis=0)/np.linalg.norm(z[:s.nv], axis=0)).max())
            if h[-1] < tol or (i > 3 and h[-1] > .5*h[-2] and h[-1] < 1e-7): break
        s.rounds = i+1; s.last = h[-1]; return z[:s.nv]*s.d[:, None], z[s.nv:]*s.e[:, None]
    def close(s): s.sol.free_memory(everything=True)
KN = np.array([0, .03, .1, .22, .34])
def scene(gap, r=1., lev=1, nA=None, nB=None, hr=.25, dx=0., mirror=False, ang=(.1, .2)):
    """scene: disc of radius 1 at the origin, disc of radius r above it, room -2..2 x -1.75..3.75. lev halves every cell"""
    nA = nA or 64*2**lev; nB = nB or (nA if r > .5 else 32*2**lev); k = bis(KN, lev); ax = lambda a, b: bis(np.sort(np.r_[np.linspace(a, b, int(round((b-a)/hr))+1), a+.03, a+.1, b-.1, b-.03]), lev)
    return Disc([0, 0], 1., nA, k, ang[0]), Disc([dx, 1+gap+r], r, nB, k, -ang[0] if mirror else ang[1]), Room(ax(-2, 2), ax(-1.75, 3.75))
