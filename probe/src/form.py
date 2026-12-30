"""Plane flow as the curl of a potential. psi = (1 - sum c_b) room splines + sum over bodies [c_b (rigid motions or plain splines) + R_b plain splines].
Every body has one straight cubic lattice that rides with its best rigid motion; its outline enters only through a smooth distance d.
One measure s: 0 on the own face, 1 at the coat's end, a wall or another body. Share c = (1-s)^2 (1+2s), ramp R = d s (1-s)^2.  Jets are (6, n): f, x, y, xx, xy, yy."""
import math, time,  numba as nb, numpy as np, scipy.sparse as sp, scipy.linalg as la, triangle as tr
from scipy.spatial import cKDTree
from seen import bend, fade as efade
def jmul(a, b):
    if a.ndim < b.ndim: a = a[:, :, None]
    if b.ndim < a.ndim: b = b[:, :, None]
    f, x, y, xx, xy, yy = a; g, u, v, uu, uv, vv = b; return np.stack([f*g, x*g+f*u, y*g+f*v, xx*g+2*x*u+f*uu, xy*g+x*v+y*u+f*uv, yy*g+2*y*v+f*vv])
def jfun(a, f, f1, f2): return np.stack([f, f1*a[1], f1*a[2], f2*a[1]**2+f1*a[3], f2*a[1]*a[2]+f1*a[4], f2*a[2]**2+f1*a[5]])
@nb.njit(cache=True)
def way_(X, P, I):
    n = len(P)
    for k in range(n):
        ax, ay = P[k]; bx, by = P[(k+1) % n]; L = math.hypot(bx-ax, by-ay); t0, t1 = (bx-ax)/L, (by-ay)/L; m0, m1 = -t1, t0
        for i in range(len(X)):
            y0, y1 = X[i, 0]-ax, X[i, 1]-ay; q = y0*m0+y1*m1; v1 = -(y0*t0+y1*t1); v2 = v1+L
            if abs(q) < 1e-14*L: q = 1e-14*L
            r1, r2 = math.sqrt(v1*v1+q*q), math.sqrt(v2*v2+q*q); a3, b3 = r1**-3, r2**-3; a5, b5 = a3/(r1*r1), b3/(r2*r2); same = v1*v2 > 0; lo = min(abs(v1), abs(v2))
            if same and abs(q) < 1e-3*lo:          # beyond the end of the side, nearly in line with it
                sg = 1. if v1 > 0 else -1.; A = sg*(v1**-2-v2**-2)/2; B = sg*(v1**-4-v2**-4)/4; G, Gn, Gnn = A-1.5*q*q*B, -3*q*B, -3*B
            else:
                G = (v2*v2-v1*v1)/(r1*r1*r2*r2*(v1/r1+v2/r2)) if same else (v2/r2-v1/r1)/(q*q); Gn = -(2*G+v2*b3-v1*a3)/q; Gnn = -(3*Gn-3*q*(v2*b5-v1*a5))/q
            Gt, Gtt, Gtn = a3-b3, 3*v1*a5-3*v2*b5, -3*q*(a5-b5)
            I[0, i] += G; I[1, i] += Gt*t0+Gn*m0; I[2, i] += Gt*t1+Gn*m1; I[3, i] += Gtt*t0*t0+2*Gtn*t0*m0+Gnn*m0*m0; I[4, i] += Gtt*t0*t1+Gtn*(t0*m1+t1*m0)+Gnn*m0*m1; I[5, i] += Gtt*t1*t1+2*Gtn*t1*m1+Gnn*m1*m1
def way(X, P):
    """smooth distance to the outline P: (1/2 integral ds / r^3)^(-1/2), jets"""
    I = np.zeros((6, len(X))); way_(np.ascontiguousarray(X), np.ascontiguousarray(P), I); k = 2**.5; return jfun(I, k*I[0]**-.5, -.5*k*I[0]**-1.5, .75*k*I[0]**-2.5)
@nb.njit(cache=True)
def inpoly_(X, P, r):
    n = len(P)
    for k in range(n):
        ax, ay = P[k]; bx, by = P[(k+1) % n]
        if ay == by: continue
        for i in range(len(X)):
            if (ay > X[i, 1]) != (by > X[i, 1]) and X[i, 0] < (bx-ax)*(X[i, 1]-ay)/(by-ay)+ax: r[i] = not r[i]
def inpoly(X, P): r = np.zeros(len(X), np.bool_); inpoly_(np.ascontiguousarray(X), np.ascontiguousarray(P), r); return r
@nb.njit(cache=True)
def segd_(X, P, o):
    n = len(P)
    for k in range(n):
        ax, ay = P[k]; ex, ey = P[(k+1) % n][0]-ax, P[(k+1) % n][1]-ay; q = 1/(ex*ex+ey*ey)
        for i in range(len(X)): u, v = X[i, 0]-ax, X[i, 1]-ay; t = min(max((u*ex+v*ey)*q, 0.), 1.); d = (u-t*ex)**2+(v-t*ey)**2; o[i] = min(o[i], d)
def segd(X, P): o = np.full(len(X), 1e18); segd_(np.ascontiguousarray(X), np.ascontiguousarray(P), o); return np.sqrt(o)
def bsp(u):                                        # uniform cubic: values, slopes, second slopes of the 4 splines on a cell, u in [0, 1]
    v = 1-u; return np.stack([np.stack([v**3, 3*u**3-6*u*u+4, 3*v**3-6*v*v+4, u**3], 1)/6, np.stack([-v*v, 3*u*u-4*u, -3*v*v+4*v, u*u], 1)/2, np.stack([v, 3*u-2, 3*v-2, u], 1)])
class Lattice:
    """plain splines of spacing h, halved again and again where want(cell centres, spacing) says so; a function stays while one of its cells is not halved further (nested levels, no function said twice)"""
    def __init__(s, inside, lo, hi, h, want=None, depth=0):
        s.h, s.lev, s.n = h, [], 0; o = np.floor(np.array(lo)/h).astype(int)-1; N = np.ceil(np.array(hi)/h).astype(int)+1-o; old = None
        for l in range(depth+1):
            H = h/2**l; c = np.stack(np.meshgrid(*[(o[d]+np.arange(N[d])+.5)*H for d in (0, 1)], indexing='ij'), -1); dom = inside(c.reshape(-1, 2), H).reshape(N); on = dom
            if old is not None: p, f = old; i, j = [(np.arange(o[d], o[d]+N[d])//2)-p[d] for d in (0, 1)]; g = (i >= 0) & (i < f.shape[0]); k = (j >= 0) & (j < f.shape[1]); on = dom & g[:, None] & k & f[np.clip(i, 0, f.shape[0]-1)][:, np.clip(j, 0, f.shape[1]-1)]
            fin = np.zeros(N, bool)
            if l < depth and want is not None:
                q = np.argwhere(on); w = want(c[on], H)
                for a in (-1, 0, 1):
                    for b in (-1, 0, 1): k = np.clip(q[w]+[a, b], 0, N-1); fin[k[:, 0], k[:, 1]] = True
                fin &= on
            Q = np.pad(dom, 3); A = np.pad(on, 3); B = np.pad(fin, 3); W = lambda Z: np.lib.stride_tricks.sliding_window_view(Z, (4, 4)); some = W(A).any((2, 3)); act = some & (W(A) | ~W(Q)).all((2, 3)) & ~(W(B) | ~W(Q)).all((2, 3))
            no = np.full(act.shape, -1); no[act] = s.n+np.arange(act.sum()); s.n += int(act.sum()); s.lev.append((H, o, N, no))
            if not fin.any(): break
            i = np.argwhere(fin); old = (o, fin); lo_, hi_ = i.min(0), i.max(0)+1; o, N = 2*(o+lo_)-4, 2*(hi_-lo_)+8   # the next level only where it is wanted
    def at(s, X):                                  # level by level: points, columns, jets
        for H, o, N, no in s.lev:
            u = X/H; i = np.floor(u).astype(int); f = u-i; i -= o; ok = ((i >= 0) & (i < N)).all(1); q = np.flatnonzero(ok); i = i[q]
            I = no[i[:, 0, None, None]+np.arange(4)[None, :, None], i[:, 1, None, None]+np.arange(4)[None, None, :]].reshape(len(q), 16); k = (I >= 0).any(1); q, I = q[k], I[k]
            if not len(q): continue
            A, B = bsp(f[q, 0]), bsp(f[q, 1]); m = lambda a, b, e: (A[a][:, :, None]*B[b][:, None, :]).reshape(len(q), 16)/H**e; g = I >= 0; yield H, q, np.maximum(I, 0), np.stack([m(0, 0, 0), m(1, 0, 1), m(0, 1, 1), m(2, 0, 2), m(1, 1, 2), m(0, 2, 2)])*g
    def cell(s, X):                                # size of the local cell
        o = np.full(len(X), s.h)
        for (H, o_, N, no) in s.lev[1:]: i = np.floor(X/H).astype(int)-o_; ok = ((i >= 0) & (i < N)).all(1); q = np.flatnonzero(ok); i = i[q]; k = (no[i[:, 0, None, None]+np.arange(4)[None, :, None], i[:, 1, None, None]+np.arange(4)[None, None, :]] >= 0).any((1, 2)); o[q[k]] = H
        return o
def trirule(n): x, w = np.polynomial.legendre.leggauss(n); x = (x+1)/2; w = w/2; a = np.repeat(x, n); return np.stack([a*(1-np.tile(x, n)), a*np.tile(x, n)], 1), np.repeat(w, n)*np.tile(w, n)*a
def clamped(L, h, o, most=1e9, depth=0):           # `most`: longest cell allowed at a wall
    g = np.arange((o % 1)*h, L-1e-9, h); g = np.r_[0., g[(g > .35*h) & (g < L-.35*h)], L]
    for l in range(depth):
        d = np.diff(g); k = np.zeros(len(d), bool); k[:2] = d[0] > most; k[-2:] |= d[-1] > most
        if not k.any(): break
        g = np.sort(np.r_[g, (g[:-1]+d/2)[k]])
    return np.r_[[0.]*3, g, [L]*3]
class Room:                                        # cubic splines, value and slope 0 on the walls
    def __init__(s, room, h, off, most=1e9, depth=0): s.k = [clamped(L, h, o, most, depth) for L, o in zip(room, off)]; s.m = [len(k)-8 for k in s.k]; s.n = s.m[0]*s.m[1]
    def cell(s, x): return np.min([np.diff(k)[np.clip(np.searchsorted(k, x[:, d], 'right')-1, 3, len(k)-5)] for d, k in enumerate(s.k)], 0)
    def at(s, x):
        J = [];
        for d in (0, 1):
            kn = s.k[d]; n = len(kn)-4; i = np.clip(np.searchsorted(kn, x[:, d], 'right')-1, 3, n-1); N = [np.ones((len(x), 1))]
            for q in range(1, 4):
                o = np.zeros((len(x), q+1)); P = N[-1]
                for r in range(q): a, b = kn[i-q+1+r], kn[i+1+r]; t = P[:, r]/(b-a); o[:, r] += (b-x[:, d])*t; o[:, r+1] += (x[:, d]-a)*t
                N.append(o)
            def der(P, q):
                o = np.zeros((len(x), q+1))
                for r in range(q): t = q*P[:, r]/(kn[i+1+r]-kn[i-q+1+r]); o[:, r] -= t; o[:, r+1] += t
                return o
            J.append((i-3-2, [N[3], der(N[2], 3), der(der(N[1], 2), 3)]))
        (i, A), (j, B) = J; I = i[:, None]+np.arange(4); K = j[:, None]+np.arange(4); g = ((I >= 0) & (I < s.m[0]))[:, :, None] & ((K >= 0) & (K < s.m[1]))[:, None, :]; g = g.reshape(len(x), 16); m = lambda a, b: (A[a][:, :, None]*B[b][:, None, :]).reshape(len(x), 16)
        return np.where(g, (I[:, :, None]*s.m[1]+K[:, None, :]).reshape(len(x), 16), 0), np.stack([m(0, 0), m(1, 0), m(0, 1), m(2, 0), m(1, 1), m(0, 2)])*g
def join(Ps):
    """outline of touching polygons taken together: sides split where corners of the others lie, shared bits cancel"""
    V = np.concatenate(Ps); E = {}
    key = lambda p: (round(float(p[0]), 9), round(float(p[1]), 9))
    for P in Ps:
        for a, b in zip(P, np.roll(P, -1, 0)):
            d = b-a; L = np.hypot(*d); y = V-a; t = y@d/L; o = V[(abs(y[:, 0]*d[1]-y[:, 1]*d[0])/L < 1e-9) & (t > 1e-9) & (t < L-1e-9)]; o = o[np.argsort((o-a)@d)]; c = [key(p) for p in [a, *o, b]]
            for p, q in zip(c[:-1], c[1:]):
                if p == q: continue
                if (q, p) in E: del E[(q, p)]
                else: E[(p, q)] = 1
    n = dict(E.keys()); p = next(iter(n)); o = [p]
    while n[o[-1]] != p: o.append(n[o[-1]])
    return np.array(o)
def ccw(P): q = np.roll(P, -1, 0); z = P[:, 0]*q[:, 1]-P[:, 1]*q[:, 0]; return (P, ((P+q)*z[:, None]).sum(0)/(3*z.sum())) if z.sum() > 0 else ccw(P[::-1])
class Form:
    """bodies: list of dicts poly, mu (None: rigid), rho (density / step), th (angle of the lattice), K (None: constant volume). welds: pairs that share a face. rho0: density / step of the water.
    h room cell; hb lattice cell / h; w coat / h; depth: how often a cell may be halved; turn: rad of outline a cell may hold; near: radius of that look in half cells; slot: cells across an own gap; lay: cells at a face or a wall may be that many layers long; vary: factor by which the gap to the next surface may change in a cell"""
    def __init__(s, bodies, room, rho0=0., h=1., hb=1., w=2., off=(.37, .21), loff=(.5, .5), depth=10, turn=1., near=1., slot=4., lay=0., vary=2., wall=1., cap=3, fine=0, face=.8, edge=0, plain=1, K=-1, lt=0., nq=6, kap=.45, lift=1e-13, welds=()):
        s.__dict__.update(edge=int(edge), plain=int(plain), rho0=rho0, h=h, w=w*h, nq=nq, kap=kap, lift=lift, near=near, turn=turn, slot=slot/h if fine else slot, lay=lay, vary=vary, depth=depth, cap=cap, face=face, short=False, ws=[w*h/2**k for k in range(cap+1+max(0, math.ceil(math.log2(w*h/2**cap/(3.*rho0**-.5))) if rho0 else 0))], L=np.array(room, float)); s.t0 = time.time(); s.G = []; s.R = Room(room, h, off, (lay or 3.)*rho0**-.5 if wall and rho0 else 1e9, depth); at = s.R.n
        s.M = [dict(b, poly=ccw(np.array(b['poly'], float))[0], rigid=b.get('mu') is None) for b in bodies]; g = list(range(len(bodies)))
        for a, b in welds: g = [g[a] if q == g[b] else q for q in g]
        if K >= 0: s.ws = [w*h/2**k for k in range(int(K)+1)]   # R8EDG: the number of short lengths set from outside
        for k in sorted(set(g)):                   # a group: bodies that share faces; one outline, one lattice, one coat
            m = [i for i, q in enumerate(g) if q == k]; P = s.M[k]['poly'] if len(m) == 1 else join([s.M[i]['poly'] for i in m]); P, mid = ccw(P); t = s.M[k].get('th', 0.)+lt; T = np.array([[math.cos(t), -math.sin(t)], [math.sin(t), math.cos(t)]]); hl = hb*h; mv = np.array(loff)*hl; f = lambda P: (P-mid)@T+mv; Z = f(P)
            ins = lambda X, H: inpoly(X, Z) | (segd(X, Z) < s.w+.71*H); hard = [i for i in m if s.M[i]['rigid']]; soft = len(hard) < len(m); ask = ([f(s.M[i]['poly']) for i in m], Z, lambda y: (y-mv)@T.T+mid, m); G = dict(ask=ask, w=s.w, m=m, poly=P, T=T, mid=mid, mv=mv, hard=hard, soft=soft, S=Lattice(ins, Z.min(0)-s.w-hl, Z.max(0)+s.w+hl, hl, (lambda X, H: s.want(X, H, *ask)) if depth else None, depth)); n = G['S'].n
            G['oh'] = at; at += 4 if hard else 0; G['os'] = at; at += n if soft else 0; G['or'] = {}
            Kk = len(s.ws)-1; ne = {0: 0, 1: Kk, 2: 2*Kk, 3: Kk*(Kk+1)//2, 4: Kk*(Kk+1)//2+Kk}[s.edge]; G['oe'] = {}
            for i in m: G['or'][i] = [at+n*k for k in range(len(s.ws))]; at += n*len(s.ws); G['oe'][i] = [at+n*k for k in range(ne)]; at += n*ne   # the ramp, the same again at half its length, and the edge copies of those
            Q = [s.M[i]['poly'] for i in m if s.M[i].get('K') is not None]; G['soak'] = []
            for P_ in ([join(Q)] if len(Q) > 1 else [])+Q: G['soak'].append((P_, at)); at += 2*n   # all together, and each member by itself: squeezing may jump at a shared face
            s.G.append(G)
        s.N = at; s.points()
        for G in s.G:                              # said aloud: a gap that still asks for finer cells than the last halving gives
            H, o, N, no = G['S'].lev[-1]
            if s.depth and len(G['S'].lev) > s.depth: q = np.argwhere(np.lib.stride_tricks.sliding_window_view(np.pad(no >= 0, 1), (2, 2)).any((2, 3))); s.short |= bool(s.want((o+q-2+.5)*H, H, *G['ask'], gaps=True).any())
    def want(s, X, H, Zs, U, back, mine, gaps=False):
        """halve a cell if the outline turns by more than `turn` in it, if two bits of outline face each other across the water in it, or if it lies at a face and is longer than `lay` layers"""
        o = np.zeros(len(X), bool)
        if s.turn and not gaps and H > 1.01*s.h/2**s.cap:
            for Z in Zs: u, v = Z-np.roll(Z, 1, 0), np.roll(Z, -1, 0)-Z; k = np.abs(np.arctan2(u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0], (u*v).sum(1))); d = np.hypot(X[:, None, 0]-Z[None, :, 0], X[:, None, 1]-Z[None, :, 1]) < .71*H*s.near; o |= (d*k).sum(1) > s.turn
        if s.slot:                                 # two bits of outline that face each other across the water, closer than `slot` cells: the cells between them
            p, n = [], []
            for a, e in zip(U, np.roll(U, -1, 0)-U): L = np.hypot(*e); m = max(1, math.ceil(L/(.35*H))); p.append(a+(np.arange(m)[:, None]+.5)/m*e); n.append(np.tile([e[1]/L, -e[0]/L], (m, 1)))
            p, n = np.concatenate(p), np.concatenate(n); q = cKDTree(p).query_pairs(s.slot*H, output_type='ndarray'); D = p[q[:, 1]]-p[q[:, 0]]; L = s.face*np.hypot(*D.T); q = q[((D*n[q[:, 0]]).sum(1) > L) & (-(D*n[q[:, 1]]).sum(1) > L)]
            if len(q): z = np.concatenate([p[q[:, 0]]*(1-t)+p[q[:, 1]]*t for t in (0, .25, .5, .75, 1)]); key = lambda v: (np.floor(v[:, 0]/H).astype(np.int64) << 32)+np.floor(v[:, 1]/H).astype(np.int64); o |= np.isin(key(X), np.unique(key(z)))
        if s.vary:                                 # the gap to the next surface changes by more than this factor along the face in the cell, and is short
            p = np.concatenate([a+(np.arange(k)[:, None]+.5)/k*(b-a) for a, b in zip(U, np.roll(U, -1, 0)) for k in [max(1, math.ceil(np.hypot(*(b-a))/(.25*H)))]]); x = back(p); g = np.min([x[:, 0], s.L[0]-x[:, 0], x[:, 1], s.L[1]-x[:, 1]]+[segd(x, M['poly']) for i, M in enumerate(s.M) if i not in mine], 0); k = np.flatnonzero(g < 8*H)
            if len(k):
                lo = np.full(len(X), 1e9); hi = np.zeros(len(X)); near = cKDTree(X).query_ball_point(p[k], .71*H)
                for i, c in zip(k, near): lo[c] = np.minimum(lo[c], g[i]); hi[c] = np.maximum(hi[c], g[i])
                o |= (hi > s.vary*lo) & (lo < s.slot*H)
        if not gaps and s.lay and s.rho0 and H > s.lay*s.rho0**-.5: o |= segd(X, U) < .71*H
        return o
    def shares(s, x):
        """per group: share c, ramps of its members, both jets"""
        n = len(x); I = [inpoly(x, G['poly']) for G in s.G]; O = []
        for d in (0, 1):
            for sg, L in ((1., 0.), (-1., s.L[d])): j = np.zeros((6, n)); j[0] = np.maximum(sg*(x[:, d]-L), 1e-300); j[1+d] = sg; O.append(j)
        D = [way(x, G['poly']) for G in s.G]; p4 = lambda j: jfun(j, j[0]**4, 4*j[0]**3, 12*j[0]**2); C, Q = [], []; free = ~np.any(I, 0) if I else np.ones(n, bool)
        def measure(dm, k, g, w):                     # s, from 0 on the face that dm counts from, to 1 at the coat's end, a wall or another group
            E = p4(dm/w)
            for j, o in enumerate(D+O):
                if j == g: continue
                t = dm+o[:, k]; a = p4(jmul(dm, jfun(t, 1/t[0], -1/t[0]**2, 2/t[0]**3))); E = E+a-jmul(E, a)
            e = E[0]; v = jfun(E, e**.25, .25*e**-.75, -.1875*e**-1.75); v[0] = np.minimum(v[0], 1.); return v
        for g, (G, d) in enumerate(zip(s.G, D)):
            c = np.zeros((6, n)); c[0, I[g]] = 1.; k = np.flatnonzero(free & (d[0] < s.G[g]['w'])); v = measure(d[:, k], k, g, s.w); e = v[0]; c[:, k] = jfun(v, (1-e)**2*(1+2*e), -6*e*(1-e), 12*e-6); C.append(c); R = {}
            for i in G['m']:
                P = s.M[i]['poly']; one = len(G['m']) == 1; r = np.zeros((6, n)); q = k if one else np.flatnonzero((free | I[g]) & ~inpoly(x, P) & (d[0] < s.G[g]['w'])); dm = d[:, q] if one else way(x[q], P); u = dm[0] < s.G[g]['w']; q, dm = q[u], dm[:, u]
                R[i] = []
                for w in s.ws:
                    u = np.flatnonzero(dm[0] < w); r = np.zeros((6, n)); v = measure(dm[:, u], q[u], g, w); e = v[0]; r[:, q[u]] = jmul(dm[:, u], jfun(v, e*(1-e)**2, (1-e)*(1-3*e), 6*e-4)); R[i].append(r)
                E = [[], []]
                if s.edge and len(s.ws) > 1:      # R8EDG edge copies: each short ramp x fade(log2(its length / seen-bend length)) (E1), and that x (d'/d - 1) (E2)
                    u = q[dm[0] < s.ws[1]]; d3, d2, z = bend(x[u], P); t = jmul(d2, jfun(d3, 1/d3[0], -1/d3[0]**2, 2/d3[0]**3)); t[0] -= 1
                    for kk, (w, r) in enumerate(zip(s.ws[1:], R[i][1:])):
                        zq = z.copy(); zq[0] += math.log2(w); F = efade(zq); a = np.zeros((6, n)); a[:, u] = jmul(r[:, u], F); E[0].append(a); b = np.zeros((6, n)); b[:, u] = jmul(a[:, u], t); E[1].append(b)
                        if s.edge > 2:            # the edge's length and the ramp's length apart: every shorter ramp x this fade
                            for r2 in R[i][kk+2:]: a = np.zeros((6, n)); a[:, u] = jmul(r2[:, u], F); E[0].append(a)
                    if not s.plain: R[i] = R[i][:1]+[0*r for r in R[i][1:]]
                R[i] = (R[i], E[0]+E[1] if s.edge in (2, 4) else E[0])
            m = None
            if G['hard'] and G['soft']:            # everything soft in a group that has a rigid member: times a factor that is 0 with slope 0 on it
                P = s.M[G['hard'][0]]['poly']; m = np.zeros((6, n)); q = np.flatnonzero(~inpoly(x, P)); a = way(x[q], P)/s.G[g]['w']; b = jmul(a, a); t = b.copy(); t[0] += 1; m[:, q] = jmul(b, jfun(t, 1/t[0], -1/t[0]**2, 2/t[0]**3))
            Q.append((R, m))
        return C, Q
    def rows(s, x):
        """u, v, u_x, u_y, v_x, v_y at x, a column per unknown"""
        n = len(x); C, Q = s.shares(x); rr, cc, vv = [], [], []; f = -sum(C) if C else np.zeros((6, n)); f[0] += 1; w = [[], [], [], []]
        def put(p, I, T): rr.append(np.repeat(p, I.shape[1])); cc.append(I.ravel()); vv.append(T.reshape(6, -1))
        m = np.flatnonzero(abs(f).max(0) > 0)
        if len(m): I, T = s.R.at(x[m]); put(m, I, jmul(f[:, m], T))
        for G, c, (R, hm) in zip(s.G, C, Q):
            m = np.flatnonzero(abs(c).max(0) > 0); y = x[m]-G['mid']; X = y@G['T']+G['mv']; a, b = G['T']
            if G['hard']: o = np.ones(len(m)); z = 0*o; put(m, np.tile(G['oh']+np.arange(4), (len(m), 1)), jmul(c[:, m], np.stack([np.stack([y[:, 1], z, o, z, z, z]), np.stack([-y[:, 0], -o, z, z, z, z]), np.stack([-.5*(y**2).sum(1), -y[:, 0], -y[:, 1], -o, z, -o]), np.stack([o, z, z, z, z, z])], 2)))
            soak = []
            for P, at in G['soak']: K = np.flatnonzero(inpoly(x[m], P)); dk = np.zeros((6, len(m))); dk[:, K] = way(x[m][K], P); soak.append((dk, at, G['S'].n))
            for H, i, I, T in G['S'].at(X):
                g, gx, gy, xx, xy, yy = T; T = np.stack([g, a[0]*gx+a[1]*gy, b[0]*gx+b[1]*gy, a[0]**2*xx+2*a[0]*a[1]*xy+a[1]**2*yy, a[0]*b[0]*xx+(a[0]*b[1]+a[1]*b[0])*xy+a[1]*b[1]*yy, b[0]**2*xx+2*b[0]*b[1]*xy+b[1]**2*yy]); j = m[i]; T0 = T
                if hm is not None: T = jmul(hm[:, j], T)
                if G['soft']: put(j, I+G['os'], jmul(c[:, j], T))
                for l, r, at in [(l, r, at) for l in R for w, r, at in list(zip(s.ws, R[l][0], G['or'][l]))+list(zip([0.]*len(R[l][1]), R[l][1], G['oe'][l])) if w == s.w or H > .99*s.h/2**s.cap]:
                    k = np.flatnonzero(abs(r[:, j]).max(0) > 0); TT = T0 if l in G['hard'] else T
                    if len(k): put(j[k], I[k]+at, jmul(r[:, j[k]], TT[:, k]))
                for dk, at, nk in soak:
                    k = np.flatnonzero(dk[0, i] > 0); z = jmul(dk[:, i[k]], T0[:, k]); w[0].append(np.repeat(j[k], I.shape[1])); w[1].append((I[k]+at).ravel()); w[3].append(np.full(I[k].size, nk)); w[2].append(z[:3].reshape(3, -1))
        rr, cc, vv = np.concatenate(rr), np.concatenate(cc), np.concatenate(vv, 1); M = lambda v: sp.csr_matrix((v, (rr, cc)), (n, s.N)); xy = M(vv[4]); o = [M(vv[2]), M(-vv[1]), xy, M(vv[5]), M(-vv[3]), -xy]
        if w[0]:
            a, b, v = np.concatenate(w[0]), np.concatenate(w[1]), np.concatenate(w[2], 1)
            k = np.concatenate(w[3]); W = lambda v, e: sp.csr_matrix((v, (a, b+e*k)), (n, s.N)); o = [o[0]+W(v[0], 0), o[1]+W(v[0], 1), o[2]+W(v[1], 0), o[3]+W(v[2], 0), o[4]+W(v[1], 1), o[5]+W(v[2], 1)]
        return o
    def points(s):
        """triangles fitted to every outline; size: kap x (local cell, sum of the two nearest ways)"""
        U = [G['poly'] for G in s.G]; key = {}; V, S = [], set()
        def node(p):
            k = (round(float(p[0]), 9), round(float(p[1]), 9))
            if k not in key: key[k] = len(V); V.append(p)
            return key[k]
        A = np.concatenate([m['poly'] for m in s.M]); P = [np.array([[0, 0], [1, 0], [1, 1], [0, 1]])*s.L]+[m['poly'] for m in s.M]; joined = any(len(G['m']) > 1 for G in s.G)
        for p in P:
            for a, b in zip(p, np.roll(p, -1, 0)):
                o = []
                if joined: d = b-a; L = np.hypot(*d); y = A-a; t = y@d/L; o = A[(abs(y[:, 0]*d[1]-y[:, 1]*d[0])/L < 1e-9) & (t > 1e-9) & (t < L-1e-9)]; o = o[np.argsort((o-a)@d)]
                c = [node(q) for q in [a, *o, b]]; S |= {(min(e), max(e)) for e in zip(c[:-1], c[1:]) if e[0] != e[1]}
        V = np.array(V); S = np.array(sorted(S)); hm = s.kap*s.h
        def size(x):
            d = np.sort(np.stack([segd(x, p) for p in U]+[x[:, 0], s.L[0]-x[:, 0], x[:, 1], s.L[1]-x[:, 1]]), 0); o = np.minimum(hm, s.kap*(d[0]+d[1])) if U else np.full(len(x), hm)
            o = np.minimum(o, s.kap*1.5*s.R.cell(x))
            for G, p in zip(s.G, U): q = np.flatnonzero((segd(x, p) < G['w']) | inpoly(x, p)); o[q] = np.minimum(o[q], s.kap*1.5*G['S'].cell((x[q]-G['mid'])@G['T']+G['mv']))
            if len(s.ws) > 1: b = np.min([segd(x, m['poly']) for m in s.M], 0); o = np.minimum(o, s.kap*np.maximum(b, s.ws[-1]/2))
            return o
        t = tr.triangulate(dict(vertices=V, segments=S), 'pq30a%g' % (.45*hm**2))
        for _ in range(24):
            p, e = t['vertices'], t['triangles']; k = p[e]; A = abs((k[:, 1, 0]-k[:, 0, 0])*(k[:, 2, 1]-k[:, 0, 1])-(k[:, 1, 1]-k[:, 0, 1])*(k[:, 2, 0]-k[:, 0, 0]))/2; w = .45*size(k.mean(1))**2
            if not (A > w).any(): break
            t['triangle_max_area'] = np.maximum(w, A/8)[:, None]; t = tr.triangulate(t, 'rpq30a')
        V, e = t['vertices'], t['triangles']; r, w = trirule(s.nq); a, b, c = V[e[:, 0]], V[e[:, 1]], V[e[:, 2]]; J = abs((b-a)[:, 0]*(c-a)[:, 1]-(b-a)[:, 1]*(c-a)[:, 0]); s.x = (a[:, None]+r[None, :, :1]*(b-a)[:, None]+r[None, :, 1:]*(c-a)[:, None]).reshape(-1, 2); s.wt = (J[:, None]*w).ravel()
        g = V[e].mean(1); tag = np.full(len(e), -1)
        for b, m in enumerate(s.M): tag[inpoly(g, m['poly'])] = b
        s.tag = np.repeat(tag, len(w)); s.npt = len(s.x)
    def solve(s, nl, force, laws=()):
        """nl loads, force(j, x, lab) per area; laws: objects with body, on ('body' or 'face') and rows"""
        K = 0; F = np.zeros((s.N, nl)); mu = np.array([0. if m['rigid'] else m['mu'] for m in s.M]+[1.]); rho = np.array([m.get('rho', 0.) for m in s.M]+[s.rho0]); bulk = np.array([m.get('K') or 0. for m in s.M]+[0.])
        for q in np.array_split(np.arange(s.npt), max(1, s.npt//8000)):
            x, w, g = s.x[q], s.wt[q], s.tag[q]; r = s.rows(x); D = lambda v: sp.diags(np.sqrt(w*v)); A = [D(2*mu[g])@r[2], D(2*mu[g])@r[5], D(mu[g])@(r[3]+r[4])]
            if rho[g].any(): A += [D(rho[g])@r[0], D(rho[g])@r[1]]
            if bulk[g].any(): A += [D(bulk[g])@(r[2]+r[5])]
            for l in laws:
                if l.on == 'body': k = g == l.body; L = np.zeros((len(x), 6)); L[k] = l.rows(x[k]) if k.any() else 0; A += [sp.diags(np.sqrt(w))@sum(sp.diags(L[:, i])@r[i] for i in range(6))]
            A = sp.vstack(A).tocsr(); K = K+A.T@A
            for j in range(nl): v = force(j, x, g)*w[:, None]; F[:, j] += r[0].T@v[:, 0]+r[1].T@v[:, 1]
        for l in laws:
            if l.on == 'face':
                P = s.M[l.body]['poly']; t = np.roll(P, -1, 0)-P; L = np.hypot(*t.T); t = t/L[:, None]; u, w = np.polynomial.legendre.leggauss(s.nq); X, W, Q = [], [], []
                for a, d, e in zip(P, t, L): m = max(1, math.ceil(e/(.1*s.h))); z = ((np.arange(m)[:, None]+(u+1)/2)/m*e).ravel(); X.append(a+z[:, None]*d+1e-9*np.array([-d[1], d[0]])); W.append(np.tile(w/2*e/m, m)); Q.append(np.tile(d, (len(z), 1)))
                X, W, Q = map(np.concatenate, (X, W, Q)); r = s.rows(X); B = l.rows(X, Q); A = sp.diags(np.sqrt(W))@sum(sp.diags(B[:, i])@r[i] for i in range(6)); K = K+A.T@A
        s.setup = time.time()-s.t0; t1 = time.time(); K = K.toarray(); dg = np.diag(K); i = np.flatnonzero(dg > 1e-26*dg.max()); d = 1/np.sqrt(dg[i]); A = K[np.ix_(i, i)]*d[:, None]*d; b = d[:, None]*F[i]; M = A.copy(); lift = s.lift; I = np.diag_indices(len(i))
        while True:
            M[I] = A[I]+lift
            try: L = la.cho_factor(M, lower=True, check_finite=False); break
            except la.LinAlgError: lift *= 10
        s.up = lift/s.lift; z = la.cho_solve(L, b)
        for _ in range(6): z += la.cho_solve(L, b-A@z)
        s.res = float(abs(b-A@z).max()/abs(b).max()); s.c = np.zeros_like(F); s.c[i] = d[:, None]*z; s.P = F.T@s.c; s.n = len(i); s.tsol = time.time()-t1; s.sec = time.time()-s.t0; return s
    def vel(s, x): r = s.rows(x); return np.stack([r[0]@s.c, r[1]@s.c], 1)
def solve(S, cell=1., own=1., lift=1., **o):
    """entry for the common judge"""
    o = {k: v if isinstance(v, (int, float)) else float(v) for k, v in o.items()}; o.update({k: int(o[k]) for k in ('depth', 'nq', 'cap', 'edge', 'plain', 'K') if k in o}); hb = o.pop('hb', 1.)*own; cell = o.pop('h', cell); B = [dict(poly=b.outline, mu=None if b.rigid else b.stiff, rho=b.rho, th=b.pose.th, K=b.K) for b in S.bodies]
    f = Form(B, S.room, S.rho0, h=cell, hb=hb, lift=1e-13*lift, welds=[tuple(w[:2]) for w in (S.welds or [])], **o).solve(len(S.names), S.force, S.laws); w = [] if f.res < 1e-6 else ['solver rest %.1g' % f.res]; w += ['helper term raised %g times' % f.up] if f.up > 1.5 else []; w += ['a gap or slot holds fewer cells than the rule asks for'] if f.short else []
    return dict(P=f.P, n=f.n, pts=f.npt, steps=None, stored=f.n**2//2, t_setup=f.setup, t_solve=f.tsol, warn=w, at=f.vel)
