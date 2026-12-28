"""Rigid bodies that wear their own spline grid ("coat"), plane, viscosity 1. psi = (1 - sum c_b) room splines + sum c_b (rigid motion of b + constant + b's splines that are nought inside b).
c = hand-over rule B1 (r7ash): s^4 = 1 - (1 - (d/w)^4) prod over other surfaces (1 - (d/(d+o))^4), c = (1-s)^2 (1+2s). Jets are (6, n): f, x, y, xx, xy, yy."""
import math, numpy as np, scipy.sparse as sp, scipy.linalg as la, triangle as tr
from scipy.spatial import cKDTree
from core import jmul, jone, jfun, jpush, tens, knots, trirule
def gauss(e, n): x, w = np.polynomial.legendre.leggauss(n); d = np.diff(e)[:, None]; return (e[:-1, None]+d*(x+1)/2).ravel(), (d*w/2).ravel()
def inpoly(X, P):
    r = np.zeros(len(X), bool)
    for (ax, ay), (bx, by) in zip(P, np.roll(P, -1, 0)):
        if ay != by: m = (ay > X[:, 1]) != (by > X[:, 1]); r ^= m & (X[:, 0] < (bx-ax)*(X[:, 1]-ay)/(by-ay)+ax)
    return r
class Shape:
    """a rigid box and its grid; closer knots beside the faces by thirds from .45 w down to the layer (declared by the step: sqrt(viscosity x share of the step / density))"""
    def __init__(s, lx, ly, w=1., hb=.5, lay=9., p=3, tmin=.0): 
        s.h = np.array([lx, ly])/2; s.w = w; s.p = (p, p); near = [.45*w, .15*w, .05*w]
        while near[-1] > max(lay, tmin): near.append(near[-1]/3)
        s.near = c = np.array(sorted(near+[w])); s.br = []; s.ks = []; live = []
        for d in (0, 1):
            L = 2*s.h[d]; m = max(1, math.ceil(L/hb-1e-9)); e = np.linspace(-L/2, L/2, m+1); t = np.array([v for v in near if v < .4*L/m]); e = np.unique(np.round(np.r_[-L/2-c, e, -L/2+t, L/2-t, L/2+c], 12)); s.br.append(e); k = knots(e, p, (-L/2, L/2)); s.ks.append(k); n = len(k)-p-1; live.append(np.array([k[i] < L/2-1e-9 and k[i+p+1] > -L/2+1e-9 for i in range(n)]))
        s.keep = ~(live[0][:, None] & live[1][None]).ravel(); s.nt = len(s.keep); s.poly = np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])*s.h; s.n = 4+s.nt
    def way(s, X, Y):                              # way out, rest jets
        z = 0*X; p, q = abs(X)-s.h[0], abs(Y)-s.h[1]; a, b = np.where(X > 0, 1., -1.), np.where(Y > 0, 1., -1.); co = (p > 0) & (q > 0); r = np.where(co, np.hypot(p, q), 1.); fx = ~co & (p >= q); d = np.where(co, r, np.maximum(p, q)); nx, ny = np.where(co, a*p/r, a*fx), np.where(co, b*q/r, b*~fx); K = np.where(co, 1/r, 0.); return np.stack([d, nx, ny, K*ny*ny, -K*nx*ny, K*nx*nx])
def rot(t): c, s = math.cos(t), math.sin(t); return np.array([[c, -s], [s, c]])
def rest(q, x):
    R = rot(q[2]); d = (x-q[:2])@R; o = np.ones(len(x)); z = 0*o; return np.stack([d[:, 0], R[0, 0]*o, R[1, 0]*o, z, z, z]), np.stack([d[:, 1], R[0, 1]*o, R[1, 1]*o, z, z, z])
def rigj(q, x):                                    # four jets: potential of unit speed x, y, turn, constant (speed = (psi_y, -psi_x))
    X, Y = x[:, 0]-q[0], x[:, 1]-q[1]; o = np.ones(len(x)); z = 0*o; return np.stack([np.stack([Y, z, o, z, z, z]), np.stack([-X, -o, z, z, z, z]), np.stack([-.5*(X*X+Y*Y), -X, -Y, -o, z, -o]), np.stack([o, z, z, z, z, z])], 2)
class Scene:
    def __init__(s, shapes, q, room, h=1., off=(.37, .21), A=0., w=None, nq=6, kap=1., build=True):
        """A = density / time weight; w(x) = old speed. room = (Lx, Ly)"""
        s.sh, s.q, s.room, s.h, s.A = shapes, np.array(q, float), np.array(room, float), h, A; s.kr = []; s.nb = len(shapes)
        for L, o in zip(s.room, off): g = np.arange((o % 1)*h, L-1e-9, h); g = g[(g > .35*h) & (g < L-.35*h)]; s.kr.append(np.r_[[0.]*4, g, [L]*4])
        nr = [len(k)-4 for k in s.kr]; s.nroom = nr[0]*nr[1]; a, b = np.divmod(np.arange(s.nroom), nr[1]); ok = ~((a < 2) | (a >= nr[0]-2) | (b < 2) | (b >= nr[1]-2)); s.o = np.cumsum([s.nroom]+[b.n for b in shapes]); s.N = int(s.o[-1]); s.free = np.concatenate([ok]+[np.r_[[False]*3, True, b.keep] for b in shapes]); s.rig = np.concatenate([s.o[b]+np.arange(3) for b in range(s.nb)])
        if build: s.nq, s.kap = nq, kap; s.points(); s.assemble(w)
    def at(s, q): o = Scene.__new__(Scene); o.__dict__ = dict(s.__dict__); o.q = np.array(q, float); return o      # the same numbers with the bodies moved on
    def poly(s, b, t=0.): h = s.sh[b].h+t; return (np.array([[-1, -1], [1, -1], [1, 1], [-1, 1]])*h)@rot(s.q[b, 2]).T+s.q[b, :2]
    def shares(s, x, only=False):
        n = len(x); R = [rest(q, x) for q in s.q]; D = [jpush(r, b.way(r[0][0], r[1][0])) for r, b in zip(R, s.sh)]; O = []
        for d in (0, 1):
            for sg, L in ((1., 0.), (-1., s.room[d])): j = np.zeros((6, n)); j[0] = np.maximum(sg*(x[:, d]-L), 0); j[1+d] = sg; O.append(j)
        C = []; free = np.ones(n, bool)
        for d in D: free &= d[0] > 0
        for b, d in enumerate(D):
            w = s.sh[b].w; c = np.zeros((6, n)); c[0, d[0] <= 0] = 1.; m = np.flatnonzero(free & (d[0] < w)); C.append(c)
            if not len(m): continue
            dm = d[:, m]; p4 = lambda j: jfun(j, j[0]**4, 4*j[0]**3, 12*j[0]**2); E = p4(dm/w)
            for j in range(s.nb+4):
                if j == b: continue
                o = D[j][:, m] if j < s.nb else O[j-s.nb][:, m]; t = dm+o; a = p4(jmul(dm, jfun(t, 1/t[0], -1/t[0]**2, 2/t[0]**3))); E = E+a-jmul(E, a)
            e = E[0]; v = jfun(E, e**.25, .25*e**-.75, -.1875*e**-1.75); e = np.minimum(v[0], 1.); c[:, m] = jfun(v, (1-e)**2*(1+2*e), -6*e*(1-e), 12*e-6)
        return C, R, D
    def own(s, b, X, Y):                           # b's splines inside its grid
        sh = s.sh[b]; I, T = tens(sh.ks, sh.p, np.clip(X[0], sh.br[0][0], sh.br[0][-1]), np.clip(Y[0], sh.br[1][0], sh.br[1][-1])); return I, T
    def rows(s, x):
        n = len(x); C, R, D = s.shares(x); r = -sum(C); r[0] += 1; rr, cc, vv = [], [], []
        def put(p, I, T): rr.append(np.repeat(p, I.shape[1])); cc.append(I.ravel()); vv.append(T.reshape(6, -1))
        m = np.flatnonzero(abs(r).max(0) > 0)
        if len(m): I, T = tens(s.kr, (3, 3), x[m, 0], x[m, 1]); put(m, I, jmul(r[:, m], T))
        for b in range(s.nb):
            m = np.flatnonzero(abs(C[b]).max(0) > 0)
            if len(m): X, Y = R[b][0][:, m], R[b][1][:, m]; I, T = s.own(b, X, Y); put(m, np.c_[np.tile(s.o[b]+np.arange(4), (len(m), 1)), I+s.o[b]+4], jmul(C[b][:, m], np.concatenate([rigj(s.q[b], x[m]), jpush((X, Y), T)], 2)))
        rr, cc, vv = np.concatenate(rr), np.concatenate(cc), np.concatenate(vv, 1); return [sp.csr_matrix((vv[k], (rr, cc)), (n, s.N)) for k in (1, 2, 3, 4, 5)]
    def jet(s, x, c, sha=None):                    # potential with two slopes of the numbers c at x
        C, R, D = sha or s.shares(x); r = -sum(C); r[0] += 1; I, T = tens(s.kr, (3, 3), np.clip(x[:, 0], 0, s.room[0]), np.clip(x[:, 1], 0, s.room[1])); o = jmul(r, np.einsum('knm,nm->kn', T, c[I]))
        for b in range(s.nb):
            m = np.flatnonzero(abs(C[b]).max(0) > 0)
            if len(m): X, Y = R[b][0][:, m], R[b][1][:, m]; I, T = s.own(b, X, Y); k = c[s.o[b]:s.o[b+1]]; o[:, m] += jmul(C[b][:, m], jpush((X, Y), np.einsum('knm,nm->kn', T, k[4:][I]))+rigj(s.q[b], x[m])@k[:4])
        return o
    def vel(s, x, c):
        i = ((x > 0) & (x < s.room)).all(1); o = np.zeros((len(x), 2)); j = s.jet(x[i], c); o[i, 0] = j[2]; o[i, 1] = -j[1]; return o
    def points(s):
        """ring beside each body: products in the rest grid, as deep as .4 of the least gap; outside it fitted triangles, sizes by the two nearest ways"""
        P = [s.poly(b) for b in range(s.nb)]; walls = lambda x: np.min(np.c_[x, s.room-x], 1); xs, ws = [], []; T = []
        for b in range(s.nb):
            g = walls(P[b]).min()
            for j in range(s.nb):
                if j != b: R = rest(s.q[j], cap(P[b], .02)); g = min(g, s.sh[j].way(R[0][0], R[1][0])[0].min()); R = rest(s.q[b], cap(P[j], .02)); g = min(g, s.sh[b].way(R[0][0], R[1][0])[0].min())
            if g <= 0: raise ValueError('bodies touch')
            t = min(.15*s.sh[b].w, .4*g); T.append(t); h = s.sh[b].h; e = []
            for d in (0, 1): k = s.sh[b].br[d]; k = np.unique(np.round(np.r_[k[abs(k) < h[d]+t], -h[d]-t, h[d]+t], 12)); k = k[np.r_[True, np.diff(k) > 1e-9]]; e.append(gauss(k, s.nq))
            X = np.stack(np.meshgrid(e[0][0], e[1][0], indexing='ij'), -1).reshape(-1, 2); w = np.outer(e[0][1], e[1][1]).ravel(); i = (abs(X) > h).any(1); xs.append(X[i]@rot(s.q[b, 2]).T+s.q[b, :2]); ws.append(w[i])
        Q = [s.poly(b, T[b]) for b in range(s.nb)]; hm = .45*s.h*s.kap
        def size(x):
            d = np.stack([s.sh[b].way(*[r[0] for r in rest(s.q[b], x)])[0] for b in range(s.nb)]+[x[:, 0], s.room[0]-x[:, 0], x[:, 1], s.room[1]-x[:, 1]]); d = np.sort(np.maximum(d, 0), 0); o = np.minimum(hm, .5*s.kap*(d[0]+d[1]))
            for b in range(s.nb): o = np.minimum(o, .7*T[b]*s.kap+.35*np.hypot(*(x[:, None]-Q[b][None]).transpose(2, 0, 1)).min(1)); r = rest(s.q[b], x); o = np.minimum(o, s.kap*(.1*s.sh[b].w+.35*np.maximum(s.sh[b].way(r[0][0], r[1][0])[0], 0)))
            return o
        c = np.array([[0, 0], [1, 0], [1, 1], [0, 1]])*s.room; V = [c]; S = [np.array([[0, 1], [1, 2], [2, 3], [3, 0]])]; n = 4
        for p in Q: V.append(p); S.append(S[0]+n); n += 4
        hl = np.array([q.mean(0) for q in Q]); t = tr.triangulate(dict(vertices=np.concatenate(V), segments=np.concatenate(S), holes=hl), 'pq30a%g' % (.45*hm**2))
        for _ in range(16):
            p, e = t['vertices'], t['triangles']; k = p[e]; ar = abs((k[:, 1, 0]-k[:, 0, 0])*(k[:, 2, 1]-k[:, 0, 1])-(k[:, 1, 1]-k[:, 0, 1])*(k[:, 2, 0]-k[:, 0, 0]))/2; want = .45*size(k.mean(1))**2; bad = ar > want
            if not bad.any(): break
            t = tr.triangulate(dict(vertices=p, triangles=e, segments=t['segments'], holes=hl, triangle_max_area=np.where(bad, want, -1.)[:, None]), 'rpq30a')
        V, e = t['vertices'], t['triangles']; r, w = trirule(s.nq); a, b, c = V[e[:, 0]], V[e[:, 1]], V[e[:, 2]]; J = abs((b-a)[:, 0]*(c-a)[:, 1]-(b-a)[:, 1]*(c-a)[:, 0]); xs.append((a[:, None]+r[None, :, :1]*(b-a)[:, None]+r[None, :, 1:]*(c-a)[:, None]).reshape(-1, 2)); ws.append((J[:, None]*w).ravel()); s.ntri = len(e); s.x, s.wt = np.concatenate(xs), np.concatenate(ws); s.npt = len(s.x)
    def assemble(s, w):
        K = 0; M = 0; r = np.zeros(s.N); s.c0 = 0.
        for q in np.array_split(np.arange(s.npt), max(1, s.npt//8000)):
            gx, gy, xx, xy, yy = s.rows(s.x[q]); a = sp.diags(np.sqrt(s.wt[q])); B = sp.vstack([2*a@xy, a@(yy-xx)]).tocsr(); K = K+(B.T@B)
            if s.A:
                B = sp.vstack([a@gx, a@gy]).tocsr(); M = M+s.A*(B.T@B)
                if w is not None: v = w(s.x[q])*(s.wt[q]*s.A)[:, None]; r += gy.T@v[:, 0]-gx.T@v[:, 1]; s.c0 += .5*float((v*w_(v, s.wt[q], s.A)).sum())
        s.K = K.tocsr(); s.M = M.tocsr() if s.A else None; s.r = r; A = (s.K+s.M if s.A else s.K).toarray(); s.Af = A; dg = np.diag(A); i = np.flatnonzero(s.free & (dg > 1e-26*dg.max())); s.i = i; s.d = 1/np.sqrt(dg[i]); s.An = A[np.ix_(i, i)]*s.d[:, None]*s.d; s.n = len(i); s.L = la.cho_factor(s.An+1e-13*np.eye(s.n), lower=True, check_finite=False)
    def solve(s, U, old=0.):
        """rigid speeds U (3 nb, m) told, load old x r -> numbers (N, m), force on the FLUID (3 nb, m)"""
        c = np.zeros((s.N, U.shape[1])); c[s.rig] = U; b = s.d[:, None]*(old*s.r[:, None]-s.Af@c)[s.i]; z = la.cho_solve(s.L, b)
        for _ in range(5): z += la.cho_solve(s.L, b-s.An@z)
        s.res = float(abs(b-s.An@z).max()/max(abs(b).max(), 1e-300)); c[s.i] = s.d[:, None]*z; return c, (s.Af[s.rig]@c)-old*s.r[s.rig][:, None]
def w_(v, w, A): return v/(w*A)[:, None]
def cap(P, m):
    o = []
    for a, b in zip(P, np.roll(P, -1, 0)): n = max(1, math.ceil(np.hypot(*(b-a))/m)); o += [a+(b-a)*i/n for i in range(n)]
    return np.array(o)
def ride(S, c, V):
    """carrying flow A: the numbers ride with their grids; only the rigid part is told anew"""
    d = c.copy(); d[S.rig] = np.ravel(V); return lambda x, p: S.at(p).vel(x, d)
def pull(S, c):
    """carrying flow B: rigid part at the new place + the rest of the old potential read at M(x) = x + sum c_b(x) (where that bit of body b was - x)"""
    d = c.copy(); k = [c[S.o[b]+3] for b in range(S.nb)]; d[np.concatenate([S.o[b]+np.arange(4) for b in range(S.nb)])] = 0
    def f(x, p, V):
        V = np.reshape(V, (-1, 3)); o = np.zeros((len(x), 2)); i = np.flatnonzero(((x > 0) & (x < S.room)).all(1)); y = x[i]; T = S.at(p); C = T.shares(y)[0]; M = y.copy(); J = np.zeros((len(y), 2, 2)); J[:, 0, 0] = J[:, 1, 1] = 1; u = np.zeros((len(y), 2))
        for b in range(S.nb): h = C[b]; Q = rot(S.q[b, 2]-T.q[b, 2]); e = (y-T.q[b, :2])@Q.T+S.q[b, :2]-y; M += h[0, :, None]*e; J += e[:, :, None]*h[1:3].T[:, None]+h[0, :, None, None]*(Q-np.eye(2)); g = jmul(h, rigj(T.q[b], y)@np.r_[V[b], k[b]]); u += np.stack([g[2], -g[1]], 1)
        j = S.jet(np.clip(M, 0, S.room), d); u[:, 0] += j[1]*J[:, 0, 1]+j[2]*J[:, 1, 1]; u[:, 1] -= j[1]*J[:, 0, 0]+j[2]*J[:, 1, 0]; o[i] = u; return o
    return f
