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


def bspl(x, p):
    if p == 2: return np.stack([(1-x)**2/2, .5+x-x*x, x*x/2]), np.stack([x-1, 1-2*x, x]), np.stack([0*x+1, 0*x-2, 0*x+1])
    return np.stack([(1-x)**3, 3*x**3-6*x*x+4, -3*x**3+3*x*x+3*x+1, x**3])/6, np.stack([-(1-x)**2, 3*x*x-4*x, -3*x*x+2*x+1, x*x])/2, np.stack([1-x, 3*x-2, 1-3*x, x])
class Pose:
    def __init__(s, body, q, h, off=OFF, a=0., kind='T', lo=1., hi=2., nq=10, rows="hat", kq=.6, gm=.1, c=12., pot=0, pt='T', side=0, core=None, fac=0):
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
        s.X, s.w, cid = np.concatenate(Xs), np.concatenate(Ws), np.concatenate(Cs); X = s.X; s.kind, s.m, s.B = kind, m, B; s.lo, s.hi = lo, hi; s.sp, s.pt, s.fac = pot, pt, fac; s.side, s.core = side, core; s.np1 = int(np.prod(n+pot)); s.nf = 22+(pot+1)**2*(pot > 0)*(1+(side > 0))+18*(side > 1); s.ns = s.np1*(pot > 0)*(1+(side > 0))+2*int(np.prod(2*n+1))*(side > 1)
        s.nn = int(np.prod(2*n+1)); s.F, s.D, ix = s.fun(X); s.gam = c*h*h*s.g2; s.N = 2*s.nn+4+s.ns; s.a = a
        s.dof = s.dofs(ix)
        o = np.argsort(cid, kind='stable'); I, K_, V, M = [], [], [], []; S = (s.D+s.D.swapaxes(2, 3))/2**.5; blk = np.split(o, np.flatnonzero(np.diff(cid[o]))+1)
        s.div = s.D[:, :, 0, 0]+s.D[:, :, 1, 1]; ce, z = q2(X, off, h, i0, n); hx = np.stack([1-z[:, 0], z[:, 0]], 1); hy = np.stack([1-z[:, 1], z[:, 1]], 1); R_, C_, Y = [], [], []
        for b in blk:
            d = S[b].reshape(len(b), s.nf, 4); f = s.F[b]; w = s.w[b]; k = np.tensordot(d*w[:, None, None], d, ([0, 2], [0, 2])); t = s.dof[b[0]]
            if c and kind in 'AB': z_ = s.div[b]; k = k+(z_*(w*s.gam[b])[:, None]).T@z_
            if a: k = k+a*np.tensordot(f*w[:, None, None], f, ([0, 2], [0, 2]))
            I.append(np.repeat(t, s.nf)); K_.append(np.tile(t, s.nf)); V.append(k.ravel()); i, j = ce[b[0]]
            if rows == 'hat': P = (hx[b][:, :, None]*hy[b][:, None, :]).reshape(-1, 4); r = np.array([(i+p)*(n[1]+1)+j+q for p in (0, 1) for q in (0, 1)])
            if rows == 'hat' and s.side > 1: P = np.concatenate([P, P*s.sg[b][:, None]], 1); r = np.r_[r, r+(n[0]+1)*(n[1]+1)]
            elif rows != 'hat': P = np.stack([np.ones(len(b)), z[b, 0]-.5, z[b, 1]-.5], 1); r = 3*(i*n[1]+j)+np.arange(3)      # rows a cell (control: they come and go with the cell's piece)
            R_.append(np.repeat(r, s.nf)); C_.append(np.tile(t, len(r))); Y.append(((P*w[:, None]).T@s.div[b]).ravel())
        cat = np.concatenate; s.K = sp.csr_matrix((cat(V), (cat(I), cat(K_))), (s.N, s.N)); s.Bm = sp.csr_matrix((cat(Y), (cat(R_), cat(C_))), ((n[0]+1)*(n[1]+1)*(1+(side > 1)) if rows == 'hat' else 3*n[0]*n[1], s.N))
    def dofs(s, ix): return np.concatenate([(2*ix[:, :, None]+np.arange(2)).reshape(-1, 18), np.tile(2*s.nn+np.arange(4), (len(ix), 1))]+([2*s.nn+4+s.jx] if s.sp else [])+([2*s.nn+4+s.np1+s.jx] if s.sp and s.side else [])+([2*s.nn+4+s.ns-2*s.nn+(2*ix[:, :, None]+np.arange(2)).reshape(-1, 18)] if s.side > 1 else []), 1)
    def fun(s, X):
        """functions at X: 18 lattice, 3 speeds of the body, the film's level"""
        h = s.h; W, dW, ((L, dL),) = weight(X, [s.B], h, 0.); c, z = q2(X, s.off, h, s.i0, s.n); N, G, ix = shapes(c, z, h, s.n); ps, D, d0, d1 = film(X, s.B, s.m); n = len(X); one = np.ones(n); s.g2 = 1/D.a[0]**2
        if s.kind == 'T': T = 1-step5((D*(1/h)-s.lo)*(1/(s.hi-s.lo))); ch = 1-T; w = W[:, 0, 0]; dw = dW[:, 0, 0]; l = L[:, 0, 0]; dl = dL[:, 0, 0]
        elif s.kind == 'A': T = J(one, 0*one, 0*one); ch = J(0*one, 0*one, 0*one); w = W[:, 0, 0]; dw = dW[:, 0, 0]; l = L[:, 0, 0]; dl = dL[:, 0, 0]
        elif s.kind == 'B': T = 1-step5((D*(1/h)-s.lo)*(1/(s.hi-s.lo))); ch = 1-T; w = W[:, 0, 0]; dw = dW[:, 0, 0]; l = L[:, 0, 0]; dl = dL[:, 0, 0]
        elif s.kind == 'O': T = J(0*one, 0*one, 0*one); ch = J(one, 0*one, 0*one); w = W[:, 0, 0]; dw = dW[:, 0, 0]; l = L[:, 0, 0]; dl = dL[:, 0, 0]
        else: T = 1-step5(D*(1/h)-1.)*(1-cut(d1, 2*h)); ch = 1-T; q = 1-cut(d0, 2*h); w, dw = q.a[0], np.stack(q.a[1:3], 1); l = 0*one; dl = np.zeros((n, 2))
        T0 = T
        if s.fac:                                                             # R5DB's line 3: a film only between walls whose distances' slopes do not point the same way
            a, b = d0.a, d1.a; mm = a[1]*b[1]+a[2]*b[2]; mx = a[3]*b[1]+a[1]*b[3]+a[4]*b[2]+a[2]*b[4]; my = a[4]*b[1]+a[1]*b[4]+a[5]*b[2]+a[2]*b[5]; T = T*step5(J(1-mm, -mx, -my)); ch = 1-T
        tv, tg = T.a[0]*one, np.stack([T.a[1]*one, T.a[2]*one], 1); cv, cg = ch.a[0], np.stack(ch.a[1:3], 1)
        g = cv*w; dg = cg*w[:, None]+cv[:, None]*dw; g, dg = (w, dw) if s.kind in 'AB' else (g, dg); gl = cv*l; dgl = cg*l[:, None]+cv[:, None]*dl
        F = np.zeros((n, s.nf, 2)); Dd = np.zeros((n, s.nf, 2, 2)); v = g[:, None]*N; dv = dg[:, None, :]*N[:, :, None]+g[:, None, None]*G
        for k in (0, 1): F[:, k:18:2, k] = v; Dd[:, k:18:2, k, :] = dv
        r = X-s.m
        for k, p in enumerate(ps):
            u, du = curl(p); F[:, 18+k] = tv[:, None]*u; Dd[:, 18+k] = tv[:, None, None]*du+u[:, :, None]*tg[:, None, :]
            if k < 3:
                U = np.eye(3)[k]; e = U[:2]+U[2]*np.stack([-r[:, 1], r[:, 0]], 1); de = U[2]*np.array([[0., -1.], [1., 0.]])
                F[:, 18+k] += gl[:, None]*e; Dd[:, 18+k] += e[:, :, None]*dgl[:, None, :]+gl[:, None, None]*de
        if s.sp:
            m = d0*d1*D.inv(); w = m*(m+h).inv(); be = w*w*(T0 if s.pt == 'T' else 1.); p = s.sp; (a, a1, a2), (b, b1, bb2) = [bspl(z[:, k], p) for k in (0, 1)]; k = np.arange(p+1)
            for i in k:
                for j in k: F[:, 22+i*(p+1)+j], Dd[:, 22+i*(p+1)+j] = curl(be*J(a[i]*b[j], a1[i]*b[j]/h, a[i]*b1[j]/h, a2[i]*b[j]/h**2, a1[i]*b1[j]/h**2, a[i]*bb2[j]/h**2))
            s.jx = ((c[:, 0, None, None]+k[:, None])*(s.n[1]+p)+c[:, 1, None, None]+k[None, :]).reshape(n, -1)
        if s.side:
            a_, yc = s.core; X_, Y_ = X[:, 0]-s.m[0], X[:, 1]-yc; e = np.where(abs(X_) > a_, X_-np.sign(X_)*a_, 0.); r_ = np.hypot(e, Y_); i_ = 1/r_; o_ = (e != 0)*1.
            sg = J(Y_*i_, -e*Y_*i_**3, e*e*i_**3, o_*Y_*(3*e*e*i_**5-i_**3), o_*(-e*i_**3+3*e*Y_*Y_*i_**5), -3*e*e*Y_*i_**5); q_ = 22
            if s.sp:
                b2 = be*sg; q_ = 22+(p+1)**2
                for i in k:
                    for j in k: F[:, q_+i*(p+1)+j], Dd[:, q_+i*(p+1)+j] = curl(b2*J(a[i]*b[j], a1[i]*b[j]/h, a[i]*b1[j]/h, a2[i]*b[j]/h**2, a1[i]*b1[j]/h**2, a[i]*bb2[j]/h**2))
                q_ += (p+1)**2
            s.sg = sg.a[0]
            if s.side > 1:
                gs = np.stack(sg.a[1:3], 1); F[:, q_:] = F[:, :18]*s.sg[:, None, None]; Dd[:, q_:] = Dd[:, :18]*s.sg[:, None, None, None]+F[:, :18, :, None]*gs[:, None, None, :]
        return F, Dd, ix
    def solve(s, V, old=None):
        """V (3, m); old: function of points for each column or None. Least energy a/2|u - old|^2 + D:D for each column (cross terms: E matrix) and coefficients"""
        V = np.asarray(V, float).reshape(3, -1); m = V.shape[1]; q = 2*s.nn; f = np.zeros((s.N, m)); e0 = np.zeros((m, m)); U = np.zeros((m, len(s.X), 2))
        if old is not None:
            for j, o in enumerate(old):
                if o is not None: U[j] = o(s.X); np.add.at(f[:, j], s.dof, np.einsum('pni,pi,p->pn', s.F, U[j], s.w*s.a))
            e0 = s.a*np.einsum('api,bpi,p->ab', U, U, s.w)
        fr = np.r_[np.arange(q), q+3:s.N]; d = s.K.diagonal()[fr]; act = fr[d > 0]; sc = 1/np.sqrt(s.K.diagonal()[act]); Kf = s.K[act]; Kff = sp.diags(sc)@Kf[:, act]@sp.diags(sc); fx = np.arange(q, q+3)
        B = s.Bm[:, act].toarray()*sc; rn = np.linalg.norm(B, axis=1); ok = rn > 1e-13; s.nrow = int(ok.sum()); B = B[ok]/rn[ok][:, None]; g = -(s.Bm[ok][:, fx]@V)/rn[ok][:, None]; s.unk = len(act)
        w, U = np.linalg.eigh(Kff.toarray()); k = w > 1e-14*w[-1]; s.least = float(w[0]/w[-1]); Y = U[:, k]/np.sqrt(w[k]); r = Y.T@(sc[:, None]*(f[act]-Kf[:, fx]@V)); C = B@Y; u, sv, vt = np.linalg.svd(C, full_matrices=False); m_ = sv > 1e-9*sv[0]; s.sv = float(sv[m_][-1]/sv[0])
        y = r-vt[m_].T@(vt[m_]@r)+vt[m_].T@((u[:, m_].T@g)/sv[m_][:, None]); x = Y@y; s.res = float(abs(B@x-g).max()); c = np.zeros((s.N, m)); c[act] = sc[:, None]*x; c[fx] = V; s.c = c
        return (c.T@(s.K@c)-c.T@f-f.T@c+e0)/2                                   # K holds 2 D:D, so E = 1/2 of it is the least of D:D + a/2|u - old|^2
    def at(s, X, V):
        n, c0 = edges(s.B); i = (X@n.T-c0).max(1) <= 1e-13; out = np.zeros((s.c.shape[1], len(X), 2)); r = X-s.m
        for j in range(len(out)): out[j][i] = V[:2, j]+V[2, j]*np.stack([-r[i, 1], r[i, 0]], 1)
        if (~i).any(): F, _, ix = s.fun(X[~i]); d = s.dofs(ix); out[:, ~i] = np.einsum('pni,pnj->jpi', F, s.c[d])
        return out


def rounded(a=2.4, b=1.6, r=.3, n=6):
    P = []
    for (x, y, t0) in ((a/2-r, -b/2+r, -np.pi/2), (a/2-r, b/2-r, 0), (-a/2+r, b/2-r, np.pi/2), (-a/2+r, -b/2+r, np.pi)): P += [[x+r*np.cos(t0+np.pi/2*k/n), y+r*np.sin(t0+np.pi/2*k/n)] for k in range(n+1)]
    return np.array(P)
SH = dict(tplate=box((0, 0), 2.4, .05, .1), slat=box((0, 0), 2., .2, .3), tall=box((0, 0), .3, 2.), tri=Body([[0., -.6], [1.1, .4], [-1.1, .2]], (0, 0)))
def scene(n, g):
    if n == 'disc': return disc((4.3, 1.+g), 1., 400 if g < .05 else 96)
    if n == 'level': return box((4.3, .8+g), 2.4, 1.6)
    if n == 'round': return Body(rounded(), (4.3, .8+g))
    if n == 'tilt': b = box((0, 0), 2.4, 1.6, .1); return Body(b.P0, (4.3, g-b.P0[:, 1].min()))
    if n == 'nook': return box((1.2+g, .8+g), 2.4, 1.6)
    if n in SH: P = SH[n]; return Body(P.P0, (4.3, g-P.P0[:, 1].min()))
    if n == 'plate': return box((4.3, .025+g), 2.4, .05)
    if n == 'thick': return box((4.3, .25+g), 2.4, .5)
    raise ValueError(n)
