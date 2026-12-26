"""Plane: u = T u_film + (1 - T)(lift + W x lattice Q2); volume rows by lattice corner (hats).
T = 1 where D = (distance to room) + (distance to body) < lo h, 0 over hi h. u_film = curl of the cubic across the gap (value and slope of both walls) + one level a film.
Distances: 1/F, F = sum of the walls' smooth measures (no nearest point). Kinds: T (this idea), O (no film), C (lattice cut quadratically at walls, as R5REQQ2)."""
import sys, json, time, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
from row import ROOM, Body, box, disc, clip, area, edges, outside, body_I, weight, q2, shapes, quad, Geo
OFF = np.array([.37, .21]); PW = 4.                                       # room's distance = (sum of 1/d^PW over its flat walls)^(-1/PW): smooth, and not shrunk by far walls


class J:                                                                       # value, gradient, second derivatives in the plane
    def __init__(s, v, x=0., y=0., xx=0., xy=0., yy=0.): s.a = (v, x, y, xx, xy, yy)
    def __add__(s, o): o = o if isinstance(o, J) else J(o); return J(*[p+q for p, q in zip(s.a, o.a)])
    __radd__ = __add__
    def __neg__(s): return J(*[-p for p in s.a])
    def __sub__(s, o): return s+(-o)
    def __rsub__(s, o): return (-s)+o
    def __mul__(s, o):
        if not isinstance(o, J): return J(*[p*o for p in s.a])
        a, x, y, xx, xy, yy = s.a; b, X, Y, XX, XY, YY = o.a
        return J(a*b, a*X+b*x, a*Y+b*y, a*XX+2*x*X+b*xx, a*XY+x*Y+y*X+b*xy, a*YY+2*y*Y+b*yy)
    __rmul__ = __mul__
    def f(s, v, d, e): a, x, y, xx, xy, yy = s.a; return J(v, d*x, d*y, d*xx+e*x*x, d*xy+e*x*y, d*yy+e*y*y)
    def inv(s): r = 1/s.a[0]; return s.f(r, -r*r, 2*r**3)
def curl(p):
    """velocity and gradient [..., i, k] = d_k u_i"""
    n = np.broadcast(*p.a).shape; v, x, y, xx, xy, yy = [np.broadcast_to(q, n) for q in p.a]
    return np.stack([y, -x], -1), np.stack([np.stack([xy, yy], -1), np.stack([-xx, -xy], -1)], -2)
def step5(t):
    v = np.clip(t.a[0], 0, 1); return t.f(v**3*(10-15*v+6*v*v), 30*v*v*(1-v)**2, 60*v*(1-v)*(1-2*v))
def cut(d, D): t = d*(1/D); v = np.clip(t.a[0], 0, 1); return t.f((1-v)**2*(1+2*v), -6*v*(1-v), np.where(v < 1, -6+12*v, 0.))
def walls(X, B):
    """1/F for the room and the body, and the gradient of the room's 1/F, as jets"""
    f = [np.zeros((4, len(X))) for _ in (0, 1)]
    for ax in (0, 1):
        for sg, p in ((1, ROOM[ax]), (-1, ROOM[ax+2])):
            d = sg*(X[:, ax]-p)
            for k, c in enumerate((1, -PW, PW*(PW+1), -PW*(PW+1)*(PW+2))): f[ax][k] += c*sg**k/d**(k+PW)
    x, y = f; F0 = J(x[0]+y[0], x[1], y[1], x[2], 0., y[2]); v = F0.a[0]; q = -1/PW; g0 = F0.f(v**q, q*v**(q-1), q*(q-1)*v**(q-2)); z = F0.f(q*v**(q-1), q*(q-1)*v**(q-2), q*(q-1)*(q-2)*v**(q-3))
    gx = J(x[1], x[2], 0., x[3])*z; gy = J(y[1], 0., y[2], 0., 0., y[3])*z
    F, G, H = body_I(X, B); return g0, J(F, G[:, 0], G[:, 1], H[:, 0, 0], H[:, 0, 1], H[:, 1, 1]).inv(), gx, gy
def film(X, B, m, pre=None):
    """potential jets of the pair flow for unit x, y, spin of the body about m, and for the unit level; also D, d0, d1"""
    d0, d1, gx, gy = walls(X, B); D = d0+d1; e = d0*D.inv(); H = e*e*(3-2*e); g = e*(1-e); q = 2*(g*g)*D; x = J(X[:, 0]-m[0], 1., 0.); y = J(X[:, 1]-m[1], 0., 1.)
    return [H*y+q*gy, -(H*x)-q*gx, -(H*(x*x+y*y)*.5)-q*(x*gx+y*gy), H], D, d0, d1


def refine(P, C, g, out, k=.8, depth=0):
    """halve a part while it is longer than k x its distance to the nearest sharp corner (or g)"""
    lo, hi = P.min(0), P.max(0); L = np.hypot(*(hi-lo)); d = 1e9
    if len(C):
        e = np.roll(P, -1, 0)-P; t = np.clip(((C[:, None]-P[None])*e).sum(2)/(e*e).sum(1), 0, 1); d = np.hypot(*(P[None]+t[:, :, None]*e-C[:, None]).transpose(2, 0, 1)).min()
    if L <= max(k*d, g)*1.42 or depth > 30: out.append(P); return
    e = np.roll(P, -1, 0)-P; j = int(np.argmax(np.hypot(*e.T))); n = e[j]/np.hypot(*e[j]); a = P@n; c = (a.min()+a.max())/2
    for Q in (clip(P, n, c), clip(P, -n, -c)):
        if area(Q) > 1e-18: refine(Q, C, g, out, k, depth+1)


class Pose:
    def __init__(s, body, q, h, off=OFF, a=0., kind='T', lo=1., hi=2., nq=10, rows="hat", kq=.6, gm=.1):
        B = body.at(q); m = body.c0+np.asarray(q[:2]); nc = edges(B); g = B[:, 1].min(); g = min(g, gm*h)
        i0 = np.floor((ROOM[:2]-off)/h).astype(int); n = np.ceil((ROOM[2:]-off)/h).astype(int)-i0; s.h, s.n, s.i0, s.off = h, n, i0, off
        t = np.roll(B, -1, 0)-B; t /= np.hypot(*t.T)[:, None]; u = np.roll(t, 1, 0); turn = abs(u[:, 0]*t[:, 1]-u[:, 1]*t[:, 0]); C = B[turn > .3]
        Xs, Ws, Cs = [], [], []
        for i in range(n[0]):
            for j in range(n[1]):
                A = np.maximum(off+(np.array([i, j])+i0)*h, ROOM[:2]); E = np.minimum(off+(np.array([i, j])+i0+1)*h, ROOM[2:]); R = np.array([A, [E[0], A[1]], E, [A[0], E[1]]])
                near = (B.min(0)-h < E).all() and (B.max(0)+h > A).all(); ps = outside(R, B, *nc) if near else [R]
                for P in ps:
                    o = []; refine(P, C, g, o, kq)
                    for Q in o: x, w = quad(Q, nq); Xs.append(x); Ws.append(w); Cs.append(np.full(len(w), i*n[1]+j))
        s.X, s.w, cid = np.concatenate(Xs), np.concatenate(Ws), np.concatenate(Cs); X = s.X; s.kind, s.m, s.B = kind, m, B; s.lo, s.hi = lo, hi
        s.nn = int(np.prod(2*n+1)); s.F, s.D, ix = s.fun(X); s.N = 2*s.nn+4; s.a = a
        s.dof = np.concatenate([(2*ix[:, :, None]+np.arange(2)).reshape(-1, 18), np.tile(2*s.nn+np.arange(4), (len(X), 1))], 1)
        o = np.argsort(cid, kind='stable'); I, K_, V, M = [], [], [], []; S = (s.D+s.D.swapaxes(2, 3))/2**.5; blk = np.split(o, np.flatnonzero(np.diff(cid[o]))+1)
        s.div = s.D[:, :, 0, 0]+s.D[:, :, 1, 1]; c, z = q2(X, off, h, i0, n); hx = np.stack([1-z[:, 0], z[:, 0]], 1); hy = np.stack([1-z[:, 1], z[:, 1]], 1); R_, C_, Y = [], [], []
        for b in blk:
            d = S[b].reshape(len(b), 22, 4); f = s.F[b]; w = s.w[b]; k = np.tensordot(d*w[:, None, None], d, ([0, 2], [0, 2])); t = s.dof[b[0]]
            if a: k = k+a*np.tensordot(f*w[:, None, None], f, ([0, 2], [0, 2]))
            I.append(np.repeat(t, 22)); K_.append(np.tile(t, 22)); V.append(k.ravel()); i, j = c[b[0]]
            if rows == 'hat': P = (hx[b][:, :, None]*hy[b][:, None, :]).reshape(-1, 4); r = np.array([(i+p)*(n[1]+1)+j+q for p in (0, 1) for q in (0, 1)])
            else: P = np.stack([np.ones(len(b)), z[b, 0]-.5, z[b, 1]-.5], 1); r = 3*(i*n[1]+j)+np.arange(3)      # rows a cell (control: they come and go with the cell's piece)
            R_.append(np.repeat(r, 22)); C_.append(np.tile(t, len(r))); Y.append(((P*w[:, None]).T@s.div[b]).ravel())
        cat = np.concatenate; s.K = sp.csr_matrix((cat(V), (cat(I), cat(K_))), (s.N, s.N)); s.Bm = sp.csr_matrix((cat(Y), (cat(R_), cat(C_))), ((n[0]+1)*(n[1]+1) if rows == 'hat' else 3*n[0]*n[1], s.N))
    def fun(s, X):
        """functions at X: 18 lattice, 3 speeds of the body, the film's level"""
        h = s.h; W, dW, ((L, dL),) = weight(X, [s.B], h, 0.); c, z = q2(X, s.off, h, s.i0, s.n); N, G, ix = shapes(c, z, h, s.n); ps, D, d0, d1 = film(X, s.B, s.m); n = len(X); one = np.ones(n)
        if s.kind == 'T': T = 1-step5((D*(1/h)-s.lo)*(1/(s.hi-s.lo))); ch = 1-T; w = W[:, 0, 0]; dw = dW[:, 0, 0]; l = L[:, 0, 0]; dl = dL[:, 0, 0]
        elif s.kind == 'O': T = J(0*one, 0*one, 0*one); ch = J(one, 0*one, 0*one); w = W[:, 0, 0]; dw = dW[:, 0, 0]; l = L[:, 0, 0]; dl = dL[:, 0, 0]
        else: T = 1-step5(D*(1/h)-1.)*(1-cut(d1, 2*h)); ch = 1-T; q = 1-cut(d0, 2*h); w, dw = q.a[0], np.stack(q.a[1:3], 1); l = 0*one; dl = np.zeros((n, 2))
        tv, tg = T.a[0]*one, np.stack([T.a[1]*one, T.a[2]*one], 1); cv, cg = ch.a[0], np.stack(ch.a[1:3], 1)
        g = cv*w; dg = cg*w[:, None]+cv[:, None]*dw; gl = cv*l; dgl = cg*l[:, None]+cv[:, None]*dl
        F = np.zeros((n, 22, 2)); Dd = np.zeros((n, 22, 2, 2)); v = g[:, None]*N; dv = dg[:, None, :]*N[:, :, None]+g[:, None, None]*G
        for k in (0, 1): F[:, k:18:2, k] = v; Dd[:, k:18:2, k, :] = dv
        r = X-s.m
        for k, p in enumerate(ps):
            u, du = curl(p); F[:, 18+k] = tv[:, None]*u; Dd[:, 18+k] = tv[:, None, None]*du+u[:, :, None]*tg[:, None, :]
            if k < 3:
                U = np.eye(3)[k]; e = U[:2]+U[2]*np.stack([-r[:, 1], r[:, 0]], 1); de = U[2]*np.array([[0., -1.], [1., 0.]])
                F[:, 18+k] += gl[:, None]*e; Dd[:, 18+k] += e[:, :, None]*dgl[:, None, :]+gl[:, None, None]*de
        return F, Dd, ix
    def solve(s, V, old=None):
        """V (3, m); old: function of points for each column or None. Least energy a/2|u - old|^2 + D:D for each column (cross terms: E matrix) and coefficients"""
        V = np.asarray(V, float).reshape(3, -1); m = V.shape[1]; q = 2*s.nn; f = np.zeros((s.N, m)); e0 = np.zeros((m, m)); U = np.zeros((m, len(s.X), 2))
        if old is not None:
            for j, o in enumerate(old):
                if o is not None: U[j] = o(s.X); np.add.at(f[:, j], s.dof, np.einsum('pni,pi,p->pn', s.F, U[j], s.w*s.a))
            e0 = s.a*np.einsum('api,bpi,p->ab', U, U, s.w)
        fr = np.r_[np.arange(q), q+3]; d = s.K.diagonal()[fr]; act = fr[d > 0]; sc = 1/np.sqrt(s.K.diagonal()[act]); Kf = s.K[act]; Kff = sp.diags(sc)@Kf[:, act]@sp.diags(sc); fx = np.arange(q, q+3)
        Bf = s.Bm[:, act]@sp.diags(sc); rn = np.sqrt(np.asarray(Bf.multiply(Bf).sum(1)).ravel()); ok = rn > 1e-13; s.nrow = int(ok.sum()); ok[np.argmax(rn)] = False       # one row follows from the others
        ri = sp.diags(1/rn[ok]); Bf = ri@Bf[ok]; Bx = ri@s.Bm[ok][:, fx]; na, nr = len(act), Bf.shape[0]; s.unk = na
        b = np.vstack([sc[:, None]*(f[act]-Kf[:, fx]@V), -(Bx@V)]); A = sp.bmat([[Kff, Bf.T], [Bf, None]], format='csr'); lu = sl.splu((A+sp.diags(np.r_[np.full(na, 1e-12), np.full(nr, -1e-11)])).tocsc()); x = np.zeros_like(b)
        for it in range(12): r = b-A@x; x += lu.solve(r)
        s.res = float(abs(b-A@x).max()/(abs(b).max()+1e-300)); c = np.zeros((s.N, m)); c[act] = sc[:, None]*x[:na]; c[fx] = V; s.c = c
        return (c.T@(s.K@c)-c.T@f-f.T@c+e0)/2                                   # K holds 2 D:D, so E = 1/2 of it is the least of D:D + a/2|u - old|^2
    def at(s, X, V):
        n, c0 = edges(s.B); i = (X@n.T-c0).max(1) <= 1e-13; out = np.zeros((s.c.shape[1], len(X), 2)); r = X-s.m
        for j in range(len(out)): out[j][i] = V[:2, j]+V[2, j]*np.stack([-r[i, 1], r[i, 0]], 1)
        if (~i).any(): F, _, ix = s.fun(X[~i]); d = np.concatenate([(2*ix[:, :, None]+np.arange(2)).reshape(-1, 18), np.tile(2*s.nn+np.arange(4), (len(F), 1))], 1); out[:, ~i] = np.einsum('pni,pnj->jpi', F, s.c[d])
        return out


def rounded(a=2.4, b=1.6, r=.3, n=6):
    P = []
    for (x, y, t0) in ((a/2-r, -b/2+r, -np.pi/2), (a/2-r, b/2-r, 0), (-a/2+r, b/2-r, np.pi/2), (-a/2+r, -b/2+r, np.pi)): P += [[x+r*np.cos(t0+np.pi/2*k/n), y+r*np.sin(t0+np.pi/2*k/n)] for k in range(n+1)]
    return np.array(P)
def scene(n, g):
    if n == 'level': return box((4.3, .8+g), 2.4, 1.6)
    if n == 'round': return Body(rounded(), (4.3, .8+g))
    if n == 'tilt': b = box((0, 0), 2.4, 1.6, .1); return Body(b.P0, (4.3, g-b.P0[:, 1].min()))
    raise ValueError(n)
