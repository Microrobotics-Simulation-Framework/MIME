"""Attack copy: pieces (bent bodies), several bodies with a source flow, inertia, factor kept. Was: plane, at rest. Every wall is a closed loop with (Psi, velocity). See ../IDEA.md.
out : 'T' (1-T) W lattice | 'TP' + curl(T W^2 Phi) | 'N' whole lattice, no T.   ins : 'c' cubic alone | 'P' + curl(W^2 Phi) | 'L' + W lattice with its own rows"""
import numpy as np, time
from row import clip, area, edges, outside, quad, q2, shapes
from loops import *
RM = np.array([0., 0., 7., 4.]); OFF = np.array([.37, .21])
ROOM = np.array([[0., 0.], [7., 0.], [7., 4.], [0., 4.]])
def bspl(x): return np.stack([(1-x)**2/2, .5+x-x*x, x*x/2]), np.stack([x-1, 1-2*x, x]), np.stack([0*x+1, 0*x-2, 0*x+1])
def refine(P, C, g, out, k=.8, depth=0):
    lo, hi = P.min(0), P.max(0); L = np.hypot(*(hi-lo)); d = 1e9
    if len(C): e = np.roll(P, -1, 0)-P; t = np.clip(((C[:, None]-P[None])*e).sum(2)/(e*e).sum(1), 0, 1); d = np.hypot(*(P[None]+t[:, :, None]*e-C[:, None]).transpose(2, 0, 1)).min()
    if L <= max(k*d, g)*1.42 or depth > 30: out.append(P); return
    e = np.roll(P, -1, 0)-P; j = int(np.argmax(np.hypot(*e.T))); n = e[j]/np.hypot(*e[j]); a = P@n; c = (a.min()+a.max())/2
    for Q in (clip(P, n, c), clip(P, -n, -c)):
        if area(Q) > 1e-18: refine(Q, C, g, out, k, depth+1)
def inside(R, B, n, c):
    for k in range(len(B)): R = clip(R, -n[k], -c[k])
    return [R] if area(R) > 1e-15 else []


class Body:
    """geo: outline corners (convex, ccw) for integration; nodes: loop nodes; M: loop numbers <- free numbers; mu; core (centre, half width, angle) of a sheet's side function or None"""
    def __init__(s, geo, nodes, mu, M=None, core=None, c=None, given=None, rate=0.): s.geo, s.nodes, s.mu, s.core, s.given, s.rate = np.asarray(geo, float), np.asarray(nodes, float), mu, core, given, rate; s.M = np.eye(4*len(nodes)) if M is None else M; s.c = s.geo.mean(0) if c is None else np.asarray(c, float); s.pieces = None
    def rigid(s):
        """tied faces: rigid motion + level"""
        L = Loop(s.nodes); r = lambda k: (lambda X: np.broadcast_to(np.eye(2)[k], X.shape) if k < 2 else np.stack([-(X[:, 1]-s.c[1]), X[:, 0]-s.c[0]], 1)); lev = np.zeros(L.nd); lev[:L.m] = 1; s.M = np.stack([L.sample(r(0))[0], L.sample(r(1))[0], L.sample(r(2))[0], lev], 1); return s
def graded(x0, y0, x1, y1, d, e, q=1.6):
    """nodes of a rectangle: spacing e at the corners, growing by q up to d"""
    def f(L):
        s = [0.]; a = min(e, L/2)
        while s[-1]+a < L/2: s.append(s[-1]+a); a = min(a*q, d)
        s = np.array(s); k = (L/2)/(s[-1]+a/2) if len(s) > 1 else 1.; s = s*k; return np.unique(np.round(np.r_[s, L-s[1:]] if len(s) > 1 else np.r_[0, L/2], 12))
    a, b = f(x1-x0), f(y1-y0); return np.array([[x0+t, y0] for t in a]+[[x1, y0+t] for t in b]+[[x1-t, y1] for t in a]+[[x0, y1-t] for t in b])
def sheet(x0, y0, L, t, mu, d, core=True, e=0.): return Body([[x0, y0], [x0+L, y0], [x0+L, y0+t], [x0, y0+t]], graded(x0, y0, x0+L, y0+t, d, e) if e else rect(x0, y0, x0+L, y0+t, d), mu, core=((x0+L/2, y0+t/2), L/2-t/2, 0.) if core else None)
def smooth(Y, mu, nc):
    """smooth outline drawn with many sides Y: free numbers = periodic cubic splines in arc length for Psi and for the speed along the wall, nc knots each"""
    m = len(Y); e = np.roll(Y, -1, 0)-Y; L = np.hypot(*e.T); t = e/L[:, None]; s = np.r_[0, np.cumsum(L)[:-1]]; T = L.sum(); w = np.roll(L, 1); tn = t*w[:, None]+np.roll(t, 1, 0)*L[:, None]; tn /= np.hypot(*tn.T)[:, None]; nn = np.stack([tn[:, 1], -tn[:, 0]], 1); H = T/nc
    def B(x):
        u = (x[:, None]/H-np.arange(nc)+nc/2) % nc-nc/2; a = abs(u); v = np.where(a < 1, 2/3-a*a+a**3/2, np.where(a < 2, (2-a)**3/6, 0)); d = np.where(a < 1, -2*a+1.5*a*a, np.where(a < 2, -(2-a)**2/2, 0))*np.sign(u)/H; return v, d
    v, d = B(s); vm, _ = B(s+L/2); M = np.zeros((4*m, 2*nc)); M[:m, :nc] = v
    for k in (0, 1): M[m+k:3*m:2, :nc] = d*nn[:, k:k+1]; M[m+k:3*m:2, nc:] = v*tn[:, k:k+1]
    M[3*m:, nc:] = vm; return Body(Y, Y, mu, np.c_[M, Body(Y, Y, mu).rigid().M[:, :3]])     # splines + the body's own rigid motion, so that a stiff body does not lock
def disc(c, r, mu, nc, n=64): f = 2*np.pi*(np.arange(n)+.234)/n; r = r*np.sqrt(np.pi/(n/2*np.sin(2*np.pi/n))); return smooth(np.asarray(c)+r*np.stack([np.cos(f), np.sin(f)], 1), mu, nc)
def rbox(c, a, b, r, mu, nc, d=.12, k=7):
    P = []; A, B = a/2, b/2
    for (x, y, t0), (ex, ey, L) in zip(((A-r, -B+r, -np.pi/2), (A-r, B-r, 0), (-A+r, B-r, np.pi/2), (-A+r, -B+r, np.pi)), ((0, 1, b-2*r), (-1, 0, a-2*r), (0, -1, b-2*r), (1, 0, a-2*r))):
        P += [[x+r*np.cos(t0+np.pi/2*i/k), y+r*np.sin(t0+np.pi/2*i/k)] for i in range(k+1)]; n = int(np.ceil(L/d)); e = P[-1]; P += [[e[0]+ex*L*i/n, e[1]+ey*L*i/n] for i in range(1, n)]
    return smooth(np.asarray(c)+np.array(P), mu, nc)
def sidefun(X, core):
    (cx, cy), a_, th = core; ct, st = np.cos(th), np.sin(th); rx, ry = X[:, 0]-cx, X[:, 1]-cy; X_, Y_ = ct*rx+st*ry, -st*rx+ct*ry; e = np.where(abs(X_) > a_, X_-np.sign(X_)*a_, 0.); i_ = 1/np.hypot(e, Y_); o_ = (e != 0)*1.
    x_, y_ = -e*Y_*i_**3, e*e*i_**3; return Y_*i_, np.stack([ct*x_-st*y_, st*x_+ct*y_], 1)


class Form:
    def __init__(s, bodies, h, off=OFF, out='TP', ins='P', lo=1., hi=2., nq=8, kq=.7, shared=False, ng=5, given=None, face=False, see=False, keep=False, a=0., qr=False):
        # given = dict(rate, room): the one body gains area at `rate` a unit area; room(X) = speed of the room's walls (takes the net flux)
        off = np.asarray(off, float); s.h, s.bodies, s.out, s.ins = h, bodies, out, ins; i0 = np.floor((RM[:2]-off)/h).astype(int); n = np.ceil((RM[2:]-off)/h).astype(int)-i0; s.i0, s.n, s.off = i0, n, off; s.lo, s.hi = lo, hi; s.face = face; s.see = see; s.keep = keep; s.ng = ng; s.a = a; s.qr = qr; s.pile = []; s.pr = 0; s.R = None
        s.cores = [b.core for b in bodies if b.core] if not shared else []; nv = 2*int(np.prod(2*n+1)); npp = int(np.prod(n+2)); s.reg = [(ib, Loop(q[1], 1), q[2], q[0]) for ib, b in enumerate(bodies) for q in (b.pieces or [(b.geo, b.nodes, b.M)])]; nb = len(s.reg); s.nv, s.np = nv, npp; cs = 1+len(s.cores)
        s.wo = [nv*i for i in range(cs)]; q = nv*cs; s.po = [q+npp*i for i in range(cs)]; q += npp*cs; s.bo = []; s.io = []
        for b in bodies: s.bo.append(q); q += b.M.shape[1]
        for _ in s.reg: s.io.append(q); q += nv if ins == 'L' else npp
        s.N = q; s.room = Loop(ROOM, -1); s.loops = [Loop(b.nodes, 1) for b in bodies]; s.K = np.zeros((q, q)); nh = int(np.prod(n+1)); s.B = np.zeros((nh*(cs+nb), q)); s.all = []; s.g = np.zeros(q); s.e0 = 0.; s.gv = None; s.npt = 0; s.par = []
        if given:
            b = bodies[0]; ar = area(b.geo); qf = given['rate']*ar; cc = b.c; src = lambda X: qf/2/np.pi*(X-cc)/((X-cc)**2).sum(1)[:, None]; gro = lambda X: given['rate']/2*(X-cc); s.room = Loop(rect(*RM, h/2), -1)
            r, f1 = s.room.sample(lambda X: given['room'](X)-src(X)); dl, f2 = s.loops[0].sample(lambda X: src(X)-gro(X)); oth = [None]+[-L.sample(src)[0] for L in s.loops[1:]]; s.gv = dict(q=qf, c=cc, rate=given['rate'], room=r, dl=dl, oth=oth); s.flux = (f1, f2)
        E = [edges(q[3]) for q in s.reg]; C = []
        for b in bodies:
            t = np.roll(b.geo, -1, 0)-b.geo; t /= np.hypot(*t.T)[:, None]; u = np.roll(t, 1, 0); C.append(b.geo[abs(u[:, 0]*t[:, 1]-u[:, 1]*t[:, 0]) > .3])
        C = np.concatenate(C); s.C = C; sq = [L for b, L in zip(bodies, s.loops) if len(b.geo) <= 8]; ND = (np.concatenate([L.Y for L in sq]), min(L.L.min() for L in sq)) if sq else (np.zeros((0, 2)), 1e9); xs = [[] for _ in range(nb+1)]
        for i in range(n[0]):
            for j in range(n[1]):
                A = np.maximum(off+(np.array([i, j])+i0)*h, RM[:2]); e = np.minimum(off+(np.array([i, j])+i0+1)*h, RM[2:])
                if (e-A).min() < 1e-13: continue
                R = np.array([A, [e[0], A[1]], e, [A[0], e[1]]]); ps = [R]
                for k, q_ in enumerate(s.reg):
                    B = q_[3]; nr = (B.min(0)-h < e).all() and (B.max(0)+h > A).all()
                    if nr:
                        ps = [z for p in ps for z in outside(p, B, *E[k])] if len(ps) else []
                        for p in inside(R, B, *E[k]): s.cut(p, C, .05*h, kq, nq, xs[k+1], (i, j), ND)
                for p in ps: s.cut(p, C, .05*h, kq, nq, xs[0], (i, j), ND)
        for k, L in enumerate(xs):
            X = np.concatenate([l[0] for l in L]); w = np.concatenate([l[1] for l in L]); cid = np.concatenate([np.full(len(l[1]), l[2][0]*n[1]+l[2][1]) for l in L]); o = np.argsort(cid, kind='stable'); X, w, cid = X[o], w[o], cid[o]; s.npt += len(w)
            for a in np.array_split(np.arange(len(w)), max(1, len(w)//(600 if k else 3000))): s.add(X[a], w[a], cid[a], k)
    @staticmethod
    def cut(p, C, g, kq, nq, out, key, nodes):
        o = []; refine(p, C, g, o, kq)
        r = []
        for Q in o: refine(Q, nodes[0], .6*nodes[1], r, 1.2)                      # points must see every node of a face, not only the corners
        for Q in r: x, w = quad(Q, nq); out.append((x, w, key))
    def fun(s, X, k):
        """functions at X in region k (0 fluid, 1.. body): dof (p, f), values (p, f, 2), gradients (p, f, 2, 2), number of functions that enter rows, their side values"""
        h = s.h; c, z = q2(X, s.off, h, s.i0, s.n); N, G, ix = shapes(c, z, h, s.n); p = len(X); D, V, S = [], [], []; vix = (2*ix[:, :, None]+np.arange(2)).reshape(p, 18)
        (a, a1, a2), (b, b1, b2) = bspl(z[:, 0]), bspl(z[:, 1]); Ph = np.stack([np.stack([a[i]*b[j], a1[i]*b[j]/h, a[i]*b1[j]/h, a2[i]*b[j]/h**2, a1[i]*b1[j]/h**2, a[i]*b2[j]/h**2], 1) for i in range(3) for j in range(3)], 2); pix = ((c[:, 0, None, None]+np.arange(3)[:, None])*(s.n[1]+2)+c[:, 1, None, None]+np.arange(3)).reshape(p, 9)
        def lat(w, dw, o):
            v = np.zeros((p, 18, 2)); g = np.zeros((p, 18, 2, 2)); u = w[:, None]*N; du = dw[:, None]*N[:, :, None]+w[:, None, None]*G
            for q in (0, 1): v[:, q::2, q] = u; g[:, q::2, q] = du
            D.append(o+vix); V.append(v); S.append(g)
        def pot(P, d): v, g = curl(P); D.append(d); V.append(v); S.append(g)
        if k:
            ib, lp, Mp, _ = s.reg[k-1]; d = lp.mean(X, False, -1)[0]; w = mulJ(d, powr(d+h*np.eye(6)[0], -1.)); nr = 0
            if s.ins == 'L': lat(w[:, 0], w[:, 1:3], s.io[k-1]); nr = 18
            ch = lp.chords(X, s.ng)
            if s.gv and ib: s.V0, s.G0 = np.zeros((p, 2)), np.zeros((p, 2, 2))
            elif s.gv: v, g = curl(ch@s.gv['dl'][:, None]); s.V0 = v[:, 0]+s.gv['rate']/2*(X-s.gv['c']); s.G0 = g[:, 0]+s.gv['rate']/2*np.eye(2)
            pot(np.einsum('pqf,fg->pqg', ch, Mp), np.broadcast_to(s.bo[ib]+np.arange(Mp.shape[1]), (p, Mp.shape[1])))
            if s.ins == 'P': pot(mul(Ph, mulJ(w, w)), s.io[k-1]+pix)
            return np.concatenate(D, 1), np.concatenate(V, 1), np.concatenate(S, 1), nr
        W = [s.room.mean(X, bool(s.gv))]+[L.mean(X) for L in s.loops]; d = [w[0] for w in W]; sm = sum(powr(x, -1.) for x in d); w = powr(1*np.eye(6)[0]+h*sm, -1.); nw = len(W); pr = [(i, j) for i in range(nw) for j in range(i)]; nb = [None]+[L.nb for L in s.loops]; PW = []
        for i, j in pr:                                                        # each pair with its own view: a wall counts as far as it faces the other body
            if not s.see: PW.append((W[i], W[j]))
            else: PW.append((s.loops[i-1].mean(X, see=nb[j]) if j else W[i], s.loops[j-1].mean(X, see=nb[i]) if j else s.room.mean(X, bool(s.gv), see=nb[i])))
        wt = [powr(mulJ(a[0], b[0]), -4.) for a, b in PW]; iw = powr(sum(wt), -1.); T = 0; pr0 = np.zeros((p, 6, 1)); psi = [np.zeros((p, 6, b.M.shape[1])) for b in s.bodies]
        for (i, j), t, (Wi, Wj) in zip(pr, wt, PW):
            t = mulJ(t, iw); di, dj = Wi[0], Wj[0]; Dd = di+dj; x = (Dd/h-s.lo*np.eye(6)[0])/(s.hi-s.lo); v = np.clip(x[:, 0], 0, 1); Ti = np.eye(6)[0]-fn(x, v**3*(10-15*v+6*v*v), 30*v*v*(1-v)**2, 60*v*(1-v)*(1-2*v))
            if s.face:                                                         # a film only between walls that face each other
                na, nb_ = [([s.room]+s.loops)[y].nb for y in (i, j)]; x = np.eye(6)[0]-mulJ(na[:, :, 0], nb_[:, :, 0])-mulJ(na[:, :, 1], nb_[:, :, 1]); v = np.clip(x[:, 0], 0, 1); Ti = mulJ(Ti, fn(x, v**3*(10-15*v+6*v*v), 30*v*v*(1-v)**2, 60*v*(1-v)*(1-2*v)))
            T = T+mulJ(t, Ti)
            e = mulJ(dj, powr(Dd, -1.)); g = mulJ(e, np.eye(6)[0]-e); q = 2*mulJ(mulJ(g, g), Dd); tau = (Wj[3]-Wi[3])/2                  # from wall j to wall i
            for y, E, Y_, sn in ((i, e, Wi, 1.), (j, np.eye(6)[0]-e, Wj, -1.)):          # cubic: H of the extended Psi + q x slope across the gap; a flow common to both walls is left as it is
                qx, qy = sn*mulJ(q, tau[:, :, 0]), sn*mulJ(q, tau[:, :, 1])
                if y and s.gv and y > 1: v = E[:, 0]; H = fn(E, v*v*(3-2*v), 6*v*(1-v), 6-12*v); r_ = s.gv['oth'][y-1][:, None]; pr0 += mul(Y_[1]@r_, mulJ(H, t))+mul(Y_[2][0]@r_, mulJ(qx, t))+mul(Y_[2][1]@r_, mulJ(qy, t))
                if y: v = E[:, 0]; H = fn(E, v*v*(3-2*v), 6*v*(1-v), 6-12*v); M = s.bodies[y-1].M; psi[y-1] += mul(Y_[1]@M, mulJ(H, t))+mul(Y_[2][0]@M, mulJ(qx, t))+mul(Y_[2][1]@M, mulJ(qy, t))
                elif s.gv: v = E[:, 0]; H = fn(E, v*v*(3-2*v), 6*v*(1-v), 6-12*v); r_ = s.gv['room'][:, None]; pr0 += mul(Y_[1]@r_, mulJ(H, t))+mul(Y_[2][0]@r_, mulJ(qx, t))+mul(Y_[2][1]@r_, mulJ(qy, t))
        if s.gv: v, g = curl(pr0); r_ = X-s.gv['c']; r2 = (r_**2).sum(1); f = s.gv['q']/2/np.pi; s.V0 = v[:, 0]+f*r_/r2[:, None]; s.G0 = g[:, 0]+f*(np.eye(2)/r2[:, None, None]-2*r_[:, :, None]*r_[:, None, :]/r2[:, None, None]**2)
        if s.out == 'N': T = 0*T
        ch = mulJ(w, np.eye(6)[0]-T); be = mulJ(T, mulJ(w, w)); sg = [(np.ones(p), np.zeros((p, 2)))]+[sidefun(X, c_) for c_ in s.cores]; s.sg = [x[0] for x in sg]
        for i, (x, dx) in enumerate(sg): lat(ch[:, 0]*x, ch[:, 1:3]*x[:, None]+ch[:, :1]*dx, s.wo[i])
        nr = 18*len(sg)
        for i, b in enumerate(s.bodies): pot(psi[i], np.broadcast_to(s.bo[i]+np.arange(b.M.shape[1]), (p, b.M.shape[1])))
        if s.out == 'TP':
            v, g = curl(mul(Ph, be))
            for i, (x, dx) in enumerate(sg):                                    # side copies of Phi: curl(sg be Phi); sg's second derivatives are taken numerically below
                if i == 0: D.append(s.po[0]+pix); V.append(v); S.append(g)
                else: J6 = sidejet(X, s.cores[i-1]); pot(mul(Ph, mulJ(be, J6)), s.po[i]+pix)
        return np.concatenate(D, 1), np.concatenate(V, 1), np.concatenate(S, 1), nr
    def add(s, X, w, cid, k):
        w = np.where(w > 1e-14, w, 0.)                                            # slivers: weights of -1e-29 (root is not a number) or of 1e-19 at 1e-13 from a wall (slopes of 1e8) spoil the whole matrix
        D, V, G, nr = s.fun(X, k); mu = s.bodies[s.reg[k-1][0]].mu if k else 1.; S = (G+G.swapaxes(2, 3))*(.5*mu)**.5; n = s.n; c, z = q2(X, s.off, s.h, s.i0, n); hx, hy = np.stack([1-z[:, 0], z[:, 0]]), np.stack([1-z[:, 1], z[:, 1]]); nh = int(np.prod(n+1)); base = (len(s.cores)+k)*nh if k else 0
        dv = G[:, :nr, 0, 0]+G[:, :nr, 1, 1]; sg = [np.ones(len(X))] if k else s.sg
        if s.gv: S0 = (s.G0+s.G0.swapaxes(1, 2))*(.5*mu)**.5; s.e0 += np.einsum('pij,pij,p', S0, S0, w); np.add.at(s.g, D, np.einsum('pfij,pij,p->pf', S, S0, w))
        for q in np.unique(cid):
            m = np.flatnonzero(cid == q); d = D[m[0]]; a = (S[m]*np.sqrt(w[m])[:, None, None, None]).transpose(0, 2, 3, 1).reshape(-1, len(d)); s.K[np.ix_(d, d)] += a.T@a
            if s.qr: s.heap(a, d)
            if s.a: a = (V[m]*np.sqrt(s.a*w[m])[:, None, None]).transpose(0, 2, 1).reshape(-1, len(d)); s.K[np.ix_(d, d)] += a.T@a
            if nr:
                for t, g in enumerate(sg):
                    for i in (0, 1):
                        for j in (0, 1): s.B[base+t*nh+(c[m[0], 0]+i)*(n[1]+1)+c[m[0], 1]+j, d[:nr]] += (hx[i, m]*hy[j, m]*w[m]*g[m])@dv[m]
        if k: s.par.append((X, w, D, V, k))
        if s.keep: s.all.append((X, w, D, S))
    def heap(s, a, d, end=False):
        """root of the energy matrix by QR, never squared"""
        if a is not None: z = np.zeros((len(a), s.N)); z[:, d] = a; s.pile.append(z if len(a) <= len(d) else np.linalg.qr(z[:, d], 'r')@np.eye(s.N)[d]); s.pr += len(s.pile[-1])
        if (end or s.pr > 2*s.N) and s.pile: s.R = np.linalg.qr(np.concatenate(([s.R] if s.R is not None else [])+s.pile), 'r'); s.pile = []; s.pr = 0
    def solveqr(s, load, cuts):
        s.heap(None, None, True); F = s.F; d = (s.R**2).sum(0); act = np.flatnonzero(d > 1e-20); sc = 1/np.sqrt(d[act]); B = s.B[:, act]*sc; rn = np.linalg.norm(B, axis=1); ok = rn > 1e-11; B = B[ok]/rn[ok][:, None]; u, sv, vt = np.linalg.svd(s.R[:, act]*sc, full_matrices=False); out = []
        for c in cuts:
            k = sv**2 > c*sv[0]**2; Y = vt[k].T/sv[k]; r = Y.T@(sc[:, None]*F[act]); u_, w, v = np.linalg.svd(B@Y, full_matrices=False); m = w > 1e-9*w[0]; r = r-v[m].T@(v[m]@r); out.append((c, int((~k).sum()), int(m.sum()), F[act].T@(sc[:, None]*(Y@r))))
        s.spec = (sv/sv[0])**2; return out
    def solve(s, load, cut=1e-13, rcut=1e-9):
        """load(X) (cases, 2, p) in the bodies. Returns power matrix"""
        F = 0
        for X, w, D, V, k in s.par:
            f = load(X, s.reg[k-1][0]); z = np.zeros((s.N, len(f))); np.add.at(z, D, np.einsum('kip,pfi,p->pfk', f, V, w)); F = F+z
        if s.gv: F = np.c_[-s.g, F]                                              # column 0: the given swelling, no load
        d = np.diag(s.K); act = np.flatnonzero(d > 1e-20); sc = 1/np.sqrt(d[act]); K = s.K[np.ix_(act, act)]*sc*sc[:, None]; B = s.B[:, act]*sc; rn = np.linalg.norm(B, axis=1); ok = rn > 1e-11; B = B[ok]/rn[ok][:, None]
        l, U = np.linalg.eigh(K); k = l > cut*l[-1]; Y = U[:, k]/np.sqrt(l[k]); r = Y.T@(sc[:, None]*F[act]); s.least = l[k][0]/l[-1]; s.dropped = int((~k).sum()); s.unk = len(act); s.nrow = 0
        if len(B): u, sv, vt = np.linalg.svd(B@Y, full_matrices=False); m = sv > rcut*sv[0]; r = r-vt[m].T@(vt[m]@r); s.nrow = int(m.sum()); s.sv = sv[m][-1]/sv[0]
        s.c = np.zeros((s.N, F.shape[1])); s.c[act] = sc[:, None]*(Y@r); s.F = F; P = F.T@s.c; s.diss = s.e0-P[0, 0] if s.gv else None; return P
    def vel(s, X, k):
        D, V, _, _ = s.fun(X, k); u = np.einsum('pfi,pfk->kpi', V, s.c[D])
        if s.gv: u[0] += s.V0
        return u
def sidejet(X, core):
    (cx, cy), a_, th = core; ct, st = np.cos(th), np.sin(th); rx, ry = X[:, 0]-cx, X[:, 1]-cy; X_, Y_ = ct*rx+st*ry, -st*rx+ct*ry; e = np.where(abs(X_) > a_, X_-np.sign(X_)*a_, 0.); i_ = 1/np.hypot(e, Y_); o_ = (e != 0)*1.
    v, x, y, xx, xy, yy = Y_*i_, -e*Y_*i_**3, e*e*i_**3, o_*Y_*(3*e*e*i_**5-i_**3), o_*(-e*i_**3+3*e*Y_*Y_*i_**5), -3*e*e*Y_*i_**5
    # xy: derivative of -e Y / r^3 in Y = -e/r^3 + 3 e Y^2/r^5
    return np.stack([v, ct*x-st*y, st*x+ct*y, ct*ct*xx-2*ct*st*xy+st*st*yy, ct*st*(xx-yy)+(ct*ct-st*st)*xy, st*st*xx+2*ct*st*xy+ct*ct*yy], 1)
