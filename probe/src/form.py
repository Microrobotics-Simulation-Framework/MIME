"""The joined form, plane. One potential psi, speed u = (psi_y, -psi_x), plus speed functions in matter that changes volume.
Every surface k (a part of a body's outline, or a wall) has a smooth way d_k (average of 1/r^3 over it). In the water
    psi = sum over surfaces H(s_k) S(place_k) + functions that are 0 with slope 0 on every surface;  H = (1-s)^2 (1+2s)
    s_k: 0 on surface k, 1 on every other surface and from the coat's end w on;  place_k = foot + (x - foot)/(1 + 2 s_k), foot = average of the surface's places.
S(place) is the body READ at an average place: its rigid motions, and if it is soft its own splines. A wall is a surface at rest.
Still functions = splines of the room x {U = 1 - sum H;  the missed place V = sum H (x - place), 2 parts;  near each surface share^3 (d - L(1 - e^(-d/L))), lengths L}.
Splines of the room and of a soft body stand on halved lattices: size h where the surface's surroundings change by more than tau over h (see places)."""
import math, numpy as np, scipy.linalg as la, scipy.sparse as sp, dist
from core import jmul, jone, jfun, jdiv, jpush, Shape
from pieces import Pieces
SET = dict(tau=.2, reach=4.5, deep=6, w=1., D=2., ratio=5., lift=1e-6, part=2., coarse=.35, grow=.2, piece=.7, across=1.5, wl=1, mis=1, thin=1, lay=1, inner=0, near=1, old_head=0, ng=6, lad=1, wlad=1, copies=1, llad=1)
def jx(x, k): j = np.zeros((6, len(x))); j[0] = x[:, k]; j[1+k] = 1; return j
# ---------------------------------------------------------------- lattices of splines, one kind for room and bodies
M_ = 1 << 40; O_ = 1 << 20
class Lat:
    """cubic splines of spacing h, centres lo + c h, for the listed c (n, 2); col: first number. wall = (n0, n1): value and slope are 0 on the box lo .. lo + n h (the one spline next to a wall takes in the two that would not be)"""
    def __init__(s, lo, h, c, col=0, wall=None):
        s.wall = wall
        if wall is not None: c = c[((c > 0) & (c < np.array(wall))).all(1)]
        k = np.sort((c[:, 0]+O_)*M_+c[:, 1]+O_) if len(c) else np.zeros(0, np.int64); s.lo, s.h, s.k, s.o, s.n = np.asarray(lo, float), h, k.astype(np.int64), col, len(k); s.sig = hash(s.k.tobytes())
    def centres(s): return s.lo+np.stack([s.k//M_-O_, s.k % M_-O_], 1)*s.h
    def tens(s, x, y):                             # number inside the lattice or -1, jets
        A, I = [], []
        for z, d in ((x, 0), (y, 1)):
            h = s.h; u = (z-s.lo[d])/h; i = np.floor(u); t = u-i; v = 1-t; I.append((i.astype(np.int64)-1)[:, None]+np.arange(4))
            A.append((np.stack([v**3, 3*t**3-6*t*t+4, 3*v**3-6*v*v+4, t**3], 1)/6, np.stack([-v*v, 3*t*t-4*t, -(3*v*v-4*v), t*t], 1)/2/h, np.stack([v, 3*t-2, 3*v-2, t], 1)/h/h))
        if s.wall is not None:
            for d in (0, 1):
                for e, sg in ((0, 1), (s.wall[d], -1)): f = np.where(I[d] == e, -.5, 1.); A[d] = [z*f for z in A[d]]; I[d] = np.where((I[d] == e) | (I[d] == e-sg), e+sg, I[d])
        a, b = A; m = lambda p, q: (a[p][:, :, None]*b[q][:, None, :]).reshape(len(x), -1); K = ((I[0]+O_)[:, :, None]*M_+(I[1]+O_)[:, None, :]).reshape(len(x), -1)
        if s.n: q = np.minimum(np.searchsorted(s.k, K), s.n-1); K = np.where(s.k[q] == K, q, -1)
        else: K = np.full(K.shape, -1)
        return K, np.stack([m(0, 0), m(1, 0), m(0, 1), m(2, 0), m(1, 1), m(0, 2)])
def cover(lo, hi, h): n = np.ceil((hi-lo)/h-1e-9).astype(int); a, b = np.meshgrid(np.arange(-1, n[0]+2), np.arange(-1, n[1]+2), indexing='ij'); return np.stack([a.ravel(), b.ravel()], 1)
def touches(P, C, R):                              # do the boxes C +- R meet the polygon P?
    ins = np.zeros(len(C), bool); hit = ins.copy(); x, y = C.T
    for a, b in zip(P, np.roll(P, -1, 0)):
        if a[1] != b[1]: ins ^= ((a[1] > y) != (b[1] > y)) & (x < (b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0])
        t0, t1 = np.zeros(len(C)), np.ones(len(C)); ok = np.ones(len(C), bool)
        for d in (0, 1):
            e = b[d]-a[d]; l, h = C[:, d]-R-a[d], C[:, d]+R-a[d]
            if abs(e) < 1e-15: ok &= (l < 0) & (h > 0)
            else: u, v = l/e, h/e; t0 = np.maximum(t0, np.minimum(u, v)); t1 = np.minimum(t1, np.maximum(u, v))
        hit |= ok & (t1 > t0)
    return ins | hit
# ---------------------------------------------------------------- where the surroundings of a surface change
def closeness(y, n, seg):
    """1/c^2 = half the integral over all sides of max(0, n.(y' - y))/|y' - y|^4: what the outward side of a face at y (normal n) has before it"""
    a, b = seg[:, :2], seg[:, 2:]; Lg = np.hypot(*(b-a).T); t = (b-a)/Lg[:, None]; da = a[None]-y[:, None]; al = (da*n[:, None]).sum(2); be = (t[None]*n[:, None]).sum(2)
    p = -(da*t[None]).sum(2); h = np.abs(da[:, :, 0]*t[None, :, 1]-da[:, :, 1]*t[None, :, 0]); s0 = np.zeros_like(al); s1 = np.broadcast_to(Lg, al.shape).copy()
    with np.errstate(all='ignore'):
        z = -al/be; up, dn = be > 1e-9, be < -1e-9; s0 = np.where(up, np.clip(z, 0, s1), s0); s1 = np.where(dn, np.clip(z, 0, s1), s1); s1 = np.where(~up & ~dn & (al <= 1e-13), s0, s1)
        u0, u1 = s0-p, s1-p; A = al+be*p; r0, r1 = u0*u0+h*h, u1*u1+h*h; I = -be/2*(1/r1-1/r0)
        thin = h < 1e-7*np.maximum(np.minimum(abs(u0), abs(u1)), 1e-300); J = np.where(thin, -A/3*(u1**-3.-u0**-3.), A/(2*h*h)*(u1/r1-u0/r0)+A/(2*h**3)*np.arctan2(h*(u1-u0), h*h+u0*u1)); q = np.where(s1 > s0+1e-14, I+J, 0.)
    return .5*np.nan_to_num(q, nan=0., posinf=1e300).sum(1).clip(0)
def places(P, seg, h0, tau, deep):
    """The one rule for sizes. P: present outline, seg: every side in the scene. Size h = h0/2^l (h0: the room's cell; a body's own plain lattice is l = 1) is needed at a place of the outline if, within h/2 of it along the face,
    the face turns by more than tau or its closeness (told apart up to h0) changes by more than the share tau. -> list by level of places"""
    e = np.roll(P, -1, 0)-P; L = np.hypot(*e.T); S = np.r_[0, np.cumsum(L)]; T = S[-1]; t = e/L[:, None]; a = np.roll(t, 1, 0); tu = np.arctan2(a[:, 0]*t[:, 1]-a[:, 1]*t[:, 0], (a*t).sum(1)); th = np.cumsum(tu); out = []; act = None
    for l in range(1, deep+1):
        h = h0/2**l; m = max(8, int(math.ceil(4*T/h))); q = T/m; j = np.arange(m) if act is None else np.unique((np.concatenate([np.arange(int(math.floor(u/q)), int(math.ceil(v/q))+1) for u, v in act]) if act else np.zeros(0, int)) % m)
        if not len(j): break
        k = max(1, int(round(h/2/q))); need = np.unique((j[:, None]+np.arange(-k, k+1)) % m); s = (need+.37)*q % T; i = np.clip(np.searchsorted(S, s, 'right')-1, 0, len(P)-1); y = P[i]+t[i]*(s-S[i])[:, None]; n = np.stack([t[i][:, 1], -t[i][:, 0]], 1)
        lc = .5*np.log(np.concatenate([closeness(y[z:z+500], n[z:z+500], seg) for z in range(0, len(y), 500)])+h0**-2.); w = np.searchsorted(need, (j[:, None]+np.arange(-k, k+1)) % m); mid = np.searchsorted(need, j); tt = th[i]; dt = (tt[w]-tt[mid][:, None]+np.pi) % (2*np.pi)-np.pi
        on = (abs(lc[w]-lc[mid][:, None]).max(1) > tau) | (abs(dt).max(1) > tau); out.append(y[mid][on]); sj = s[mid][on]; act = [(u-h, u+h) for u in sj]
        if act:                                    # merge
            act.sort(); z = [list(act[0])]
            for u, v in act[1:]:
                if u <= z[-1][1]: z[-1][1] = max(v, z[-1][1])
                else: z.append([u, v])
            act = z
    return out
def halved(lo, h0, pl, r):                         # pl[l]: places that need size h0/2^l (l = 0: the plain lattice, not here) -> splines of that size within r spacings of them
    out = {}
    for l, X in enumerate(pl):
        if not l or not len(X): continue
        h = h0/2**l; u = np.unique(np.round((X-lo)/h*4)/4, axis=0); k = np.arange(-int(r)-1, int(r)+2); g = np.stack(np.meshgrid(k, k, indexing='ij'), 2).reshape(-1, 2); C = np.floor(u)[:, None]+g; C = C[abs(C-u[:, None]).max(2) < r]; out[l] = np.unique(C.astype(int), axis=0)
    return out
def thinned(sets, wall=None):                      # wall: the room's cells; what lies outside counts as there
    ls = sorted(sets)
    for l in ls:
        if l+1 not in sets: continue
        f = set(map(tuple, sets[l+1])); c = sets[l]; n = None if wall is None else np.array(wall)*2**(l+1); has = lambda i, j: (i, j) in f or (n is not None and (i < 0 or j < 0 or i > n[0] or j > n[1])); sets[l] = c[[not all(has(2*a+p, 2*b+q) for p in range(-2, 3) for q in range(-2, 3)) for a, b in c]]
    return sets
# ---------------------------------------------------------------- a body
class Body:
    """rest outline, map (fwd, inv, back), matters: [(label, rest outline, law)]. law.rigid: moves by the rigid motions only; law.volume: the body also gets speed functions, 0 on its face"""
    def __init__(s, poly, mp, matters):
        s.P, s.mp, s.mat = np.asarray(poly, float), mp, matters; s.W = mp.fwd(s.P); s.ref = s.W.mean(0); r = [m for m in matters if getattr(m[2], 'rigid', False)]; s.rigid = len(r) == len(matters); s.head = [np.ascontiguousarray(np.c_[Q, np.roll(Q, -1, 0)]) for _, Q, _ in r] if r and not s.rigid else []; s.mu = max(m[2].mu for m in matters if m[2].mu < np.inf) if not s.rigid else 1.
    def build(s, segs, f, own=1.):
        o = SET; s.hb = f/2*own; s.f = f; lo, hi = s.P.min(0), s.P.max(0); s.lat, s.ext = [], []; s.n = 4; s.pl = [np.zeros((0, 2))]+places(s.W, segs, f, o['tau'], o['deep'])
        if not s.rigid:
            pl = [np.stack([j[0] for j in s.mp.inv(X)], 1) if len(X) else X for X in s.pl[1:]] if o['lad'] else []; sets = {0: cover(lo, hi, s.hb), **halved(lo, s.hb, pl, o['reach'])}; sets = thinned(sets) if o['thin'] else sets
            for l, c in sorted(sets.items()):
                h = s.hb/2**l; c = c[touches(s.P, lo+c*h, 2*h*(1-1e-9))] if l else c; s.lat.append(Lat(lo, h, c, s.n)); s.n += len(c)
            if o['copies']:                        # a spline that meets the body in several separate pieces (arms of a slot) becomes one for each
                s.pc = Pieces(s.P)
                for k, L in enumerate(s.lat):
                    for j, c in enumerate(L.centres()):
                        g = s.pc.split(c-2*L.h, c+2*L.h)
                        if g is not None:
                            for q in range(1, g.max()+1): s.ext.append((k, j, c-2*L.h, c+2*L.h, q, g, s.n)); s.n += 1
        s.vol = None
        if any(getattr(m[2], 'volume', False) for m in s.mat):
            s.vol = []                             # the body, and each of its matters if there are several: speed functions 0 on its own face
            for l, Q, m in [(None, s.P, None)]+(s.mat if o['inner'] and len(s.mat) > 1 else []):
                if m is None or m.volume: R = s.mp.fwd(Q); g = np.ascontiguousarray(np.c_[R, np.roll(R, -1, 0)]); s.vol += [(l, g, Lat(lo, L.h, np.stack([L.k//M_-O_, L.k % M_-O_], 1), 0)) for L in s.lat]
        s.cut(o['part'])
    def cut(s, part):
        """the outline in parts: a new one after every inner corner and each `part` cells of its rest length"""
        P = s.P; lo, hi = P.min(0), P.max(0); x0, x1 = lo[0], hi[0]; cuts = np.linspace(x0, x1, max(1, math.ceil((x1-x0)/part-.25))+1)[1:-1]; o = []
        for a, b in zip(P, np.roll(P, -1, 0)):
            t = sorted((c-a[0])/(b[0]-a[0]) for c in cuts if min(a[0], b[0]) < c-1e-7 and max(a[0], b[0]) > c+1e-7); o += [a]+[a+(b-a)*z for z in t]
        o = np.array(o); m = .5*(o[:, 0]+np.roll(o[:, 0], -1)); k = np.searchsorted(cuts, m); a, b = o-np.roll(o, 1, 0), np.roll(o, -1, 0)-o; kc = np.cumsum(np.arctan2(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0], (a*b).sum(1)) < -.3); k = k*(kc.max()+1)+kc; Q = np.roll(o, -1, 0); R = s.mp.fwd(o); seg = np.c_[R, np.roll(R, -1, 0)]
        def f(y):
            if s.rigid: return y
            a, b = s.mp.inv(y); Fi = np.stack([a[1], a[2], b[1], b[2]], 1); X = np.stack([a[0], b[0]], 1); return np.c_[y, X, X-np.stack([(Fi[:, :2]*y).sum(1), (Fi[:, 2:]*y).sum(1)], 1), Fi]
        C = dist.cubic(f, seg); s.parts = []
        for j in np.unique(k):
            mk = None
            if s.ext:                              # the part cut finer: 1 on each copy's own piece
                r = []
                for a, b in zip(o[k == j], Q[k == j]):
                    t = {0., 1.}
                    for e in s.ext: t |= {float(np.round(v, 12)) for d in (0, 1) if abs(b[d]-a[d]) > 1e-12 for v in ((e[2][d]-a[d])/(b[d]-a[d]), (e[3][d]-a[d])/(b[d]-a[d])) if 1e-6 < v < 1-1e-6}
                    t = np.array(sorted(t)); t = t[np.r_[True, np.diff(t) > 1e-6]]; t[-1] = 1.; r.append(np.c_[a+(b-a)*t[:-1, None], a+(b-a)*t[1:, None]])
                r = np.concatenate(r); mid = (r[:, :2]+r[:, 2:])/2; tr_ = s.pc.find(mid); I = np.zeros((len(r), len(s.ext)))
                for l, e in enumerate(s.ext): I[:, l] = (e[5][tr_] == e[4]) & (mid > e[2]).all(1) & (mid < e[3]).all(1)
                mk = (np.ascontiguousarray(np.c_[s.mp.fwd(r[:, :2]), s.mp.fwd(r[:, 2:])]), I)
            s.parts.append((np.ascontiguousarray(seg[k == j]), np.ascontiguousarray(C[k == j]), mk))
    def funcs(s, X, Y, xy, put, fac=None, ind=None):
        """the body's functions at rest place X, Y (jets) and place xy (jets), times fac"""
        n = len(xy[0][0]); fm = lambda T, m=slice(None): T if fac is None else jmul(fac[:, m], T); u, v = xy[0].copy(), xy[1].copy(); u[0] -= s.ref[0]; v[0] -= s.ref[1]
        put(np.broadcast_to(np.arange(4), (n, 4)), fm(np.stack([jone(n), u, v, jmul(u, u)+jmul(v, v)], 2)))
        if s.rigid: return
        q_ = None                                  # beside a rigid piece of the same body the soft functions start still, as the room's do beside a body
        for g in s.head:
            y = np.ascontiguousarray(np.stack([X[0], Y[0]], 1)); d = dist.avg(y, g, np.zeros((len(g), 0, 4)))[0].T[:6]; e = d[0]/SET['w']/s.f; a = 1+2*e; k = 1/SET['w']/s.f; h = jfun(d, np.where(e < 1, e*e*(3-2*e), 1.), np.where(e < 1, 6*e*(1-e)*k, 0.), np.where(e < 1, (6-12*e)*k*k, 0.)); P = np.c_[g[:, :2]]; h[:, Shape(P).inside(y[:, 0], y[:, 1])] *= SET['old_head'] if fac is not None else 0; q_ = h if q_ is None else jmul(q_, h)
        for k, L in enumerate(s.lat):
            I, T = L.tens(X[0], Y[0]); m = np.flatnonzero((I >= 0).any(1))
            if not len(m): continue
            T = T[:, m] if q_ is None else jmul(q_[:, m], T[:, m]); T = jpush((X[:, m], Y[:, m]), T); J = I[m]; put(np.where(J >= 0, J+L.o, -1), fm(T, m), m)
            for l, e in enumerate(s.ext):
                if e[0] != k: continue
                p, q = np.nonzero(J == e[1])
                if not len(p): continue
                g = ind[:, m[p], l]; h = (g != 0).any(0); p, q, g = p[h], q[h], g[:, h]
                if len(p): z = jmul(g, T[:, p, q])[:, :, None]; put(np.full((len(p), 1), e[6]), z if fac is None else jmul(fac[:, m[p]], z), m[p])
    def own(s, X): t = s.pc.find(X); o = np.zeros((6, len(t), len(s.ext))); o[0] = np.stack([e[5][t] == e[4] for e in s.ext], 1); return o
# ---------------------------------------------------------------- the scene
class Form:
    def __init__(s, bodies, water, room=(8., 6.), h=1., short=None, own=1.):
        """water: the law of what fills the room. short: the shortest length the step gives the water (its layer), if any"""
        o = SET; s.b, s.wat, s.room, s.h = bodies, water, np.array(room, float), h; s.law = {0: water, **{l: m for b in bodies for l, _, m in b.mat}}; s.who = {l: i for i, b in enumerate(bodies) for l, _, _ in b.mat}; B = np.array([[0, 0], [room[0], 0], room, [0, room[1]]], float); segs = np.concatenate([np.c_[W, np.roll(W, -1, 0)] for W in [b.W for b in bodies]]+[np.c_[B, np.roll(B, -1, 0)][:, [2, 3, 0, 1]]]); s.box = B
        for b in bodies: b.build(segs, h, own)
        s.surf = [(i, *q) for i, b in enumerate(bodies) for q in b.parts]; ns = len(s.surf); s.Ls = [.5*h]
        while s.Ls[-1] > .11*h or (short and s.Ls[-1] > 1.5*short): s.Ls.append(s.Ls[-1]/o['ratio'])
        cells = np.round(s.room/h).astype(int); assert abs(cells*h-s.room).max() < 1e-9; lo = np.zeros(2); pl = [np.concatenate([b.pl[l] for b in bodies if l < len(b.pl)]+[np.zeros((0, 2))]) for l in range(max([len(b.pl) for b in bodies]+[0]))] if o['wlad'] else []
        full = cover(lo, s.room, h); fine = halved(lo, h, pl, o['reach']); s.N = 0; s.fam = []
        def fam(n, sc): a = s.N; s.N += n; s.fam.append((a, s.N, sc)); return a
        s.U = []; s.V = None; s.Z = []
        for l, c in sorted((thinned({0: full, **fine}, cells) if o['thin'] else {0: full, **fine}).items()): L = Lat(lo, h/2**l, c, 0, cells*2**l); L.o = fam(L.n, water.mu/(h/2**l)**2); s.U.append(L)
        s.V = [Lat(lo, h, full, fam(len(full), water.mu)) for c in (0, 1)]
        for k in range(ns+4*o['wl']):               # every surface, the room's four walls too
            sd = np.ascontiguousarray(s.surf[k][1] if k < ns else np.array([[(0, 0, 0, room[1]), (room[0], 0, room[0], room[1])], [(0, 0, room[0], 0), (0, room[1], room[0], room[1])]][(k-ns)//2][(k-ns) % 2], float)[None])
            for L in s.Ls if o['lay'] else ():
                for l, c in sorted(thinned({0: full, **{l: c for l, c in fine.items() if o['llad'] and L < h/2**l}}).items()):
                    e = h/2**l; c = c[near(lo+c*e, sd) < o['D']*h*1.05+2.83*e] if o['near'] and len(c) else c  # those that meet the reach of this surface
                    if len(c): s.Z.append((k, L, Lat(lo, h/2**l, c, fam(len(c), water.mu/min(L, h/2**l)**2))))
        s.oB = [fam(b.n, None) for b in bodies]; s.oW = []
        for (a, z, _), b in list(zip(s.fam[-len(bodies):], bodies)): s.fam.remove((a, z, None)); m = b.mu; s.fam.append((a, a+4, water.mu)); s.fam += [(a+L.o, a+L.o+L.n, m/L.h**2) for L in b.lat]; b.ext and s.fam.append((a+b.ext[0][6], z, m/b.hb**2))
        for b in bodies:
            s.oW.append(None)
            if b.vol:
                s.oW[-1] = s.N
                for _, _, L in b.vol: L.o = s.N; fam(2*L.n, b.mu)
    @staticmethod
    def layer(d, L): e = d[0]; y = e/L; x = np.exp(-y); return jfun(d, e+L*np.expm1(-y), -np.expm1(-y), x/L)
    def rows(s, x, lab, X=None):
        """x: places in the room; lab: 0 water, else the label of the matter. -> sparse u, v, ux, uy, vx, vy (points, numbers)"""
        n = len(x); rr, cc, vv = [], [], []; W = []
        def put(p, o=0):
            def f(I, T, m=None):
                r = np.repeat(p if m is None else p[m], I.shape[1]); c = I.ravel(); k = c >= 0; rr.append(r[k]); cc.append(c[k]+o); vv.append(np.ascontiguousarray(T).reshape(6, -1)[:, k])
            return f
        for i, b in enumerate(s.b):
            m = np.flatnonzero(np.isin(lab, [l for l, _, _ in b.mat]))
            if not len(m): continue
            J = (None, None) if b.rigid else b.mp.inv(x[m]) if X is None else b.mp.back(X); b.funcs(*J, (jx(x[m], 0), jx(x[m], 1)), put(m, s.oB[i]), ind=b.own(np.stack([J[0][0], J[1][0]], 1)) if b.ext else None)
            if b.vol:                              # speed functions of matter that changes volume: way to the own face x own splines, one for each direction
                for l, g, L in b.vol:
                    q = np.arange(len(m)) if l is None else np.flatnonzero(lab[m] == l)
                    if not len(q): continue
                    d = dist.avg(np.ascontiguousarray(x[m[q]]), g, np.zeros((len(g), 0, 4)))[0].T[:6]; Jq = (J[0][:, q], J[1][:, q]); I, T = L.tens(Jq[0][0], Jq[1][0]); W.append((m[q], L, I, jmul(d, jpush(Jq, T))))
        m = np.flatnonzero(lab == 0)
        if len(m): s.water(x[m], put(m))
        rr, cc, vv = np.concatenate(rr), np.concatenate(cc), np.concatenate(vv, 1); g = lambda v: sp.csr_matrix((v, (rr, cc)), (n, s.N)); A = [g(vv[2]), g(-vv[1]), g(vv[4]), g(vv[5]), g(-vv[3]), g(-vv[4])]
        for m, L, I, T in W:
            r = np.repeat(m, I.shape[1]); c = I.ravel(); k = c >= 0; h = lambda q, o: sp.csr_matrix((T[q].ravel()[k], (r[k], c[k]+L.o+o)), (n, s.N)); A = [A[0]+h(0, 0), A[1]+h(0, L.n), A[2]+h(1, 0), A[3]+h(2, 0), A[4]+h(1, L.n), A[5]+h(2, L.n)]
        return A
    def reach(s, k, ds, m, w):                     # s of surface k at points m
        d = ds[k][:, m]; S = jone(d.shape[1], w**-4.); d4 = jfun(d, d[0]**4, 4*d[0]**3, 12*d[0]**2)
        for j in range(len(ds)):
            if j != k: q = d+ds[j][:, m]; a = q[0]; q = jfun(q, a**-4, -4*a**-5, 20*a**-6); S = S+q-jmul(d4, jmul(S, q))
        a = S[0]; return jmul(d, jfun(S, a**.25, .25*a**-.75, -.1875*a**-1.75))
    def water(s, x, put):
        n = len(x); xj = (jx(x, 0), jx(x, 1)); w = SET['w']*s.h; D = SET['D']*s.h; av = [dist.avg(x, g, C) for _, g, C, _ in s.surf]; ds = [a[0].T[:6] for a in av]
        for d in (0, 1):
            for sg, L in ((1., 0.), (-1., s.room[d])): z = np.zeros((6, n)); z[0] = sg*(x[:, d]-L); z[1+d] = sg; ds.append(z)
        U = jone(n); V = [np.zeros((6, n)), np.zeros((6, n))]
        for k in range(len(s.surf)):
            m = np.flatnonzero(ds[k][0] < w)
            if not len(m): continue
            v = s.reach(k, ds, m, w); q = v[0] < 1; m, v = m[q], v[:, q]; e = v[0]; a = 1+2*e; H = jfun(v, (1-e)**2*a, -6*e*(1-e), 12*e-6); g = jfun(v, 1/a, -2/a**2, 8/a**3)
            if not len(m): continue
            U[:, m] -= H; i, _, _, mk = s.surf[k]; b = s.b[i]; A = av[k][1].transpose(1, 2, 0)[:, :, m]; x_ = [z[:, m] for z in xj]; xy = [A[c]+jmul(x_[c]-A[c], g) for c in (0, 1)]; X = Y = None
            for c in (0, 1): V[c][:, m] += jmul(H, x_[c]-xy[c])
            if not b.rigid: X, Y = [A[2+c]+jmul(A[4+c]+jmul(A[6+2*c], x_[0])+jmul(A[7+2*c], x_[1])-A[2+c], g) for c in (0, 1)]
            f = put; o = s.oB[i]; b.funcs(X, Y, xy, lambda I, T, q=None, m=m, o=o: f(np.where(I >= 0, I+o, -1), T, m if q is None else m[q]), H, dist.avgind(x[m], *mk).transpose(2, 0, 1) if mk else None)
        cache = {}
        def T(L): 
            if (k := (L.h, L.wall is None, L.sig)) not in cache: I, t = L.tens(x[:, 0], x[:, 1]); cache[k] = I, t, np.flatnonzero((I >= 0).any(1))
            return cache[k]
        def times(L, F, m0=None):
            I, t, m = T(L); m = m if m0 is None else np.intersect1d(m, m0, assume_unique=True)
            if len(m): put(np.where(I[m] >= 0, I[m]+L.o, -1), jmul(F[:, m], t[:, m]), m)
        for L in s.U: times(L, U, np.flatnonzero(abs(U).max(0) > 0))
        for c in (0, 1) if SET['mis'] else (): times(s.V[c], V[c], np.flatnonzero(abs(V[c]).max(0) > 0))
        inv = [jfun(d, 1/d[0], -1/d[0]**2, 2/d[0]**3) for d in ds]; al = sum(inv); F = {}
        for k, L, G in s.Z:
            if (k, L) not in F:
                m = np.flatnonzero(ds[k][0] < D); d = ds[k][:, m]; z = jdiv(inv[k][:, m], al[:, m]); e = d[0]; q = np.clip(1-(e/D)**2, 0, None); fade = jfun(d, q**3, -6*e/D**2*q*q, -6/D**2*q*q+24*e*e/D**4*q); f_ = np.zeros((6, n)); f_[:, m] = jmul(jmul(jmul(z, jmul(z, z)), fade), s.layer(d, L)); F[k, L] = f_, m
            times(G, *F[k, L])
# ---------------------------------------------------------------- calculation points: one rule for body, water, films and layers
from numba import njit
@njit(cache=True)
def near(x, S):                                    # least way to any of the sides S
    o = np.empty(len(x))
    for i in range(len(x)):
        b = 1e300
        for k in range(len(S)):
            ax, ay, ex, ey = S[k, 0], S[k, 1], S[k, 2]-S[k, 0], S[k, 3]-S[k, 1]; px, py = x[i, 0]-ax, x[i, 1]-ay; t = min(1., max(0., (px*ex+py*ey)/(ex*ex+ey*ey))); b = min(b, (px-t*ex)**2+(py-t*ey)**2)
        o[i] = math.sqrt(b)
    return o
@njit(cache=True)
def sizes(x, Y, H, base, a, g):
    o = np.empty(len(x))
    for i in range(len(x)):
        b = base
        for k in range(len(Y)): b = min(b, a*H[k]+g*math.sqrt((x[i, 0]-Y[k, 0])**2+(x[i, 1]-Y[k, 1])**2))
        o[i] = b
    return o
def points(sc, ng=None, fine=1.):
    """Triangles on the outlines and the room's box; a piece is halved across its worst edge while the edge is longer than the smallest function there, or the way to the nearest surface changes along it by more than the shortest length present."""
    import triangle as tr
    o = SET; ng = ng or o['ng']; h = sc.h; Y = np.concatenate([p for b in sc.b for p in b.pl]+[np.zeros((0, 2))]); H = np.concatenate([np.full(len(p), h/2**l) for b in sc.b for l, p in enumerate(b.pl)]+[np.zeros(0)]);
    keep = np.zeros(0, int)
    for v in np.unique(H): m = np.flatnonzero(H == v); keep = np.r_[keep, m[np.unique(np.round(Y[m]/v*4), axis=0, return_index=True)[1]]]
    Y, H = np.ascontiguousarray(Y[keep]), H[keep]; size = lambda x: sizes(np.ascontiguousarray(x), Y, H, o['coarse']*h*fine, o['piece']*fine, o['grow']*fine); V, S, n = [], [], 0
    for P in [sc.box]+[b.W for b in sc.b]+[b.mp.fwd(Q) for b in sc.b if len(b.mat) > 1 for _, Q, _ in b.mat]:
        r = []
        for a, b in zip(P, np.roll(P, -1, 0)):     # nodes along each side by the size there
            L = np.hypot(*(b-a)); t = np.array([0., 1.])
            while True:
                m = (t[1:]+t[:-1])/2; bad = np.diff(t)*L > 1.2*size(a+(b-a)*m[:, None])
                if not bad.any(): break
                t = np.sort(np.r_[t, m[bad]])
            r.append(a+(b-a)*t[:-1, None])
        r = np.concatenate(r); V.append(r); S.append(np.stack([np.arange(len(r)), (np.arange(len(r))+1) % len(r)], 1)+n); n += len(r)
    V, ix = np.unique(np.round(np.concatenate(V), 12), axis=0, return_inverse=True); S = np.unique(np.sort(ix.ravel()[np.concatenate(S)], 1), axis=0); d = tr.triangulate(dict(vertices=V, segments=S), 'pYYa%g' % (.3*h*h)); T = d['vertices'][d['triangles']]; sides = np.ascontiguousarray(np.concatenate([np.c_[P, np.roll(P, -1, 0)] for P in [b.W for b in sc.b]+[sc.box]*o['wl']])); out = []; lab = np.zeros(len(T), int); mid = T.mean(1)
    for b in sc.b:
        for l, Q, _ in b.mat: lab[Shape(b.mp.fwd(Q)).inside(mid[:, 0], mid[:, 1])] = l
    Lm = np.where(lab == 0, min(sc.Ls), h)*1.; Lb = [lab]; out, olab = [], []
    while len(T):
        A, B = T, np.roll(T, -1, 1); m = (A+B)/2; L = np.hypot(*(B-A).transpose(2, 0, 1)); bad = L/(1.5*size(m.reshape(-1, 2)).reshape(L.shape)); w = lab == 0
        if w.any(): da = near(np.ascontiguousarray(T[w].reshape(-1, 2)), sides).reshape(-1, 3); dm = near(np.ascontiguousarray(m[w].reshape(-1, 2)), sides).reshape(-1, 3); db = np.roll(da, -1, 1); bad[w] = np.maximum(bad[w], np.maximum(abs(da-dm), abs(db-dm))*2/(o['across']*fine*(min(sc.Ls)+np.minimum(np.minimum(da, db), dm))))
        k = bad.argmax(1); go = bad.max(1) > 1; out.append(T[~go]); olab.append(lab[~go]); T, lab, k = T[go], lab[go], k[go]; j = np.arange(len(T)); a, b, c = T[j, k], T[j, (k+1) % 3], T[j, (k+2) % 3]; e = (a+b)/2; T = np.concatenate([np.stack([a, e, c], 1), np.stack([e, b, c], 1)]); lab = np.r_[lab, lab]
    T, lab = np.concatenate(out), np.concatenate(olab); g, u = np.polynomial.legendre.leggauss(ng); g, u = (g+1)/2, u/2; p, q = np.meshgrid(g, g, indexing='ij'); r = np.stack([p.ravel(), (q*(1-p)).ravel()], 1); w = (np.outer(u, u)*(1-p)).ravel(); a, e, f = T[:, 0], T[:, 1]-T[:, 0], T[:, 2]-T[:, 0]; J = abs(e[:, 0]*f[:, 1]-e[:, 1]*f[:, 0]); x = a[:, None]+r[None, :, :1]*e[:, None]+r[None, :, 1:]*f[:, None]; return x.reshape(-1, 2), (J[:, None]*w).ravel(), np.repeat(lab, len(w))
# ---------------------------------------------------------------- one solve: rows of the declared laws, factored without squaring them
def order(x): q = (x*6).astype(int); return np.lexsort((x[:, 1], q[:, 1], q[:, 0]))
def blocks(sc, x, w, lab, loads, parts, X=None):
    """rows sqrt(w) a.z of every law, z = (u, v, ux, uy, vx, vy); loads: f(x, lab) force per area. lab: matter + 1000 k at the points of the k-th law that lives on a face"""
    n = sc.N; R = np.zeros((int(1.4*n)+3000, n)); top = 0; F = np.zeros((n, len(loads))); nf = 0
    for q in parts:
        G = sc.rows(x[q], lab[q] % 1000); D = []
        for i in np.unique(lab[q]):
            t = np.flatnonzero(lab[q] == i); law = sc.law[i] if i < 1000 else sc.face[i//1000-1]; Z = [g[t] for g in G]; sw = np.sqrt(w[q][t])
            for a in law.rows(x[q][t]): a = np.broadcast_to(a, (len(t), 6)); D.append(sum(sp.diags(sw*a[:, k])@Z[k] for k in range(6) if np.any(a[:, k])))
        k = np.flatnonzero(lab[q] < 1000)
        for j, f in enumerate(loads): v = f(x[q][k], lab[q][k])*w[q][k][:, None]; F[:, j] += G[0][k].T@v[:, 0]+G[1][k].T@v[:, 1]
        if not D: continue
        D = sp.vstack(D).tocsc(); c = np.flatnonzero(np.diff(D.indptr)); D = D[:, c].toarray(); nf = max(nf, len(c))
        if len(D) > len(c): D = la.qr(D, mode='r', overwrite_a=True, check_finite=False)[0][:len(c)]
        if top+len(D) > len(R): z = la.qr(R[:top], mode='r', check_finite=False)[0][:n]; R[:] = 0; R[:len(z)] = z; top = len(z)
        if top+len(D) > len(R): R = np.r_[R, np.zeros((len(D), n))]
        R[np.ix_(np.arange(top, top+len(D)), c)] = D; top += len(D)
    return la.qr(R[:top], mode='r', overwrite_a=True, check_finite=False)[0][:n], F, nf
def _job(a): r = blocks(*JOB[0], JOB[1][a::JOB[2]]); f = 'part%d_%d.npy' % (__import__('os').getpid(), a); np.save(f, r[0]); return f, r[1], r[2]
def factor(sc, x, w, lab, loads, cores=1, chunk=3000):
    global JOB
    import multiprocessing as mp, os
    cores = max(1, min(cores, int(9.*2**30/(2.6*8*max(sc.N, 1)**2))-1))   # workers that fit in 9 GiB
    o = order(x); x, w, lab = x[o], w[o], lab[o]; parts = np.array_split(np.arange(len(x)), max(1, len(x)//chunk))
    if cores == 1: sc.R, sc.F, sc.nf = blocks(sc, x, w, lab, loads, parts); return sc
    JOB = (sc, x, w, lab, loads), parts, cores; R = None; F = 0; sc.nf = 0
    with mp.get_context('fork').Pool(cores) as p:
        for f, F_, nf in p.imap_unordered(_job, range(cores)): z = np.load(f); os.remove(f); F = F+F_; sc.nf = max(sc.nf, nf); R = z if R is None else la.qr(np.r_[R, z], mode='r', overwrite_a=True, check_finite=False)[0][:sc.N]
    sc.R, sc.F = R, F; return sc
def solve(sc, lift=1.):
    """each number's lift: (share lift)^2 of the rubbing its own function would do in the open, by family; it holds numbers no point sees"""
    top = np.zeros(sc.N)
    for a, z, m in sc.fam: top[a:z] = math.sqrt(m)
    R = sc.R; dg = np.sqrt((R**2).sum(0)); i = np.flatnonzero(dg > 0); d = 1/np.maximum(dg[i], SET['lift']*top[i]); U = la.qr(np.r_[R[:, i]*d, np.diag(lift*SET['lift']*top[i]*d)], mode='r', overwrite_a=True, check_finite=False)[0][:len(i)]; b = d[:, None]*sc.F[i]; y = la.solve_triangular(U, b, trans='T'); z = la.solve_triangular(U, y); sc.c = np.zeros_like(sc.F); sc.c[i] = d[:, None]*z; sc.P = y.T@y; sc.live = len(i); return sc
# ---------------------------------------------------------------- laws: what a point of a matter adds to the energy: sum of (a.z)^2, z = (u, v, ux, uy, vx, vy)
class Matter:
    """mu rubbing (infinite: rigid), m = density / step, K: pressure = -K div u, more: further laws, each rows(x) -> list of a"""
    def __init__(s, mu=1., m=0., K=None, more=()): s.rigid = mu == np.inf; s.volume = K is not None; s.mu, s.m, s.K, s.more = mu, m, K, more
    def rows(s, x):
        r = []
        if not s.rigid: a = math.sqrt(s.mu); r += [(0, 0, a, 0, 0, -a), (0, 0, 0, a, a, 0)]
        if s.m: b = math.sqrt(s.m); r += [(b, 0, 0, 0, 0, 0), (0, b, 0, 0, 0, 0)]
        if s.volume: k = math.sqrt(s.K+s.mu); r.append((0, 0, k, 0, 0, k))
        return r+[a for l in s.more for a in l.rows(x)]
