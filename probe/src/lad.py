"""The ladder law as a probe. A body's own small functions: cubic splines on halved lattices of the rest shape, size h present where a feature is nearer than r h, down to the first h <= k x length told by the feature.
Features are found by geometry alone (feats): sharp corners of the outline (length = least way to any side not touching the corner, own or other, at most own cell); places facing another corner (length = way to it); nearest approach of round faces
(length = way along the face in which the closeness doubles); tight round bends (length = radius)."""
import numpy as np
from core import cap
SET = {}                                           # k, r, drop (levels left out), inner (own corners over 180 degrees only), most (deepest level), whole (1: functions along the whole film, reading B)
M_ = 1 << 40
class Lattice:                                     # uniform cubic splines of spacing h from corner lo; key = a M + b
    def __init__(s, lo, h, keys, o): s.lo, s.h, s.k, s.o = lo, h, np.array(sorted(keys), np.int64), o
    def tens(s, x, y):
        A = []; I = []
        for z, l in ((x, s.lo[0]), (y, s.lo[1])):
            u = (z-l)/s.h; i = np.floor(u); t = u-i; v = 1-t; I.append(i.astype(np.int64)); h = s.h
            A.append((np.stack([v**3, 3*t**3-6*t*t+4, 3*v**3-6*v*v+4, t**3], 1)/6, np.stack([-v*v, 3*t*t-4*t, -(3*v*v-4*v), t*t], 1)/2/h, np.stack([v, 3*t-2, 3*v-2, t], 1)/h/h))
        a, b = A; m = lambda p, q: (a[p][:, :, None]*b[q][:, None, :]).reshape(len(x), -1); K = ((I[0][:, None]+np.arange(4))[:, :, None]*M_+(I[1][:, None]+np.arange(4))[:, None, :]).reshape(len(x), -1)
        return K, np.stack([m(0, 0), m(1, 0), m(0, 1), m(2, 0), m(1, 1), m(0, 2)])
    def look(s, K):                                # column inside the body, -1 if not in the list
        if not len(s.k): return np.full(K.shape, -1)
        q = np.minimum(np.searchsorted(s.k, K), len(s.k)-1); return np.where(s.k[q] == K, q+s.o, -1)
    def box(s, k): a, b = divmod(int(k), M_); c = np.array([a, b], float); return s.lo+(c-3)*s.h, s.lo+(c+1)*s.h      # function (a, b): support from a-3 to a+1
def meets(P, C, R):                                # do the boxes C +- R touch the polygon P?
    A, B = P, np.roll(P, -1, 0); x, y = C.T; ins = np.zeros(len(C), bool); hit = np.zeros(len(C), bool)
    for a, b in zip(A, B):
        if a[1] != b[1]: ins ^= ((a[1] > y) != (b[1] > y)) & (x < (b[0]-a[0])*(y-a[1])/(b[1]-a[1])+a[0])
        t0, t1 = np.zeros(len(C)), np.ones(len(C)); ok = np.ones(len(C), bool)
        for d in (0, 1):
            e = b[d]-a[d]; lo, hi = C[:, d]-R-a[d], C[:, d]+R-a[d]
            if abs(e) < 1e-15: ok &= (lo < 0) & (hi > 0)
            else: u, v = lo/e, hi/e; t0 = np.maximum(t0, np.minimum(u, v)); t1 = np.minimum(t1, np.maximum(u, v))
        hit |= ok & (t1 > t0)
    return ins | hit
def ladder(P, lo, hb, F, o0):
    """P rest outline; F list of (X, Y, length); -> lattices, count"""
    k, r, drop, most = float(SET['k']), float(SET.get('r', 5)), SET.get('drop', ()), int(SET.get('most', 30)); D = {}
    for X, Y, l in F:
        n = min(most, max(0, int(np.ceil(np.log2(hb/(k*l))-1e-9))))
        for j in range(1, n+1):
            if j in drop: continue
            h = hb/2**j; u = (np.array([X, Y])-lo)/h; i = [np.arange(int(np.ceil(z-r+1e-9)), int(np.floor(z+r-1e-9))+1) for z in u]; a, b = [z.ravel() for z in np.meshgrid(*i, indexing='ij')]; D.setdefault(j, []).append(np.stack([a, b], 1))   # centres
    out = {}
    for j, z in D.items(): c = np.unique(np.concatenate(z), axis=0); C, h = lo+c*hb/2**j, hb/2**j; ok = meets(P, C, float(SET.get('gz', 2))*h); out[j] = (c, ok, ok | ~meets(P, C, 2*h))
    if int(SET.get('prune', 1)):                   # a spline all of whose 25 halves are in the list adds nothing
        for j in sorted(out):
            if j+1 not in out: continue
            c, ok, _ = out[j]; f = set(map(tuple, out[j+1][0][out[j+1][2]])); ok &= \
                ~np.array([all((2*a+p, 2*b+q) in f for p in range(-2, 3) for q in range(-2, 3)) for a, b in c])
    L = []; o = o0
    for j in sorted(out): c, ok, _ = out[j]; c = c[ok]; L.append(Lattice(lo, hb/2**j, (c[:, 0]+1)*M_+c[:, 1]+1, o)); o += len(c)
    return L, o-o0
# ---------------------------------------------------------------- features
def turn(P): a, b = P-np.roll(P, 1, 0), np.roll(P, -1, 0)-P; return np.arctan2(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0], (a*b).sum(1))
def way(x, A, B):                                  # least ways from points to segments, nearest places
    e = B-A; t = np.clip(((x[:, None]-A)*e).sum(2)/(e*e).sum(1), 0, 1); y = A+t[..., None]*e; return np.hypot(*(x[:, None]-y).transpose(2, 0, 1)), y
def feats(W, room, hb, thr=.3):
    """W: present outlines (counter-clockwise). -> per body list of (place in the room, length)"""
    box = np.array([[0, 0], [room[0], 0], room, [0, room[1]]], float); inn = int(SET.get('inner', 0)); out = []; T = [turn(P) for P in W]; S = [(P, np.roll(P, -1, 0)) for P in W]; wl = (box, np.roll(box, -1, 0))
    for i, P in enumerate(W):
        n = len(P); F = []; oth = [S[j] for j in range(len(W)) if j != i]+[wl]; OA, OB = [np.concatenate([z[q] for z in oth]) for q in (0, 1)]; sh = np.flatnonzero(abs(T[i]) > thr)
        for v in sh:
            m = (np.arange(n) != v) & (np.arange(n) != (v-1) % n); near = min(way(P[v:v+1], S[i][0][m], S[i][1][m])[0].min(), way(P[v:v+1], OA, OB)[0].min(), hb)
            if not inn or T[i][v] < 0 or way(P[v:v+1], OA, OB)[0].min() < hb: F.append((P[v], near))
        C = np.concatenate([W[j][abs(T[j]) > thr] for j in range(len(W)) if j != i]+[np.zeros((0, 2))])
        if len(C): d, y = way(C, *S[i]); q = d.argmin(1); F += [(y[a, q[a]], d[a, q[a]]) for a in range(len(C)) if d[a, q[a]] < hb]
        for v in np.flatnonzero((abs(T[i]) > 1e-6) & (abs(T[i]) <= thr)):
            R = (np.hypot(*(P[v]-P[v-1]))+np.hypot(*(P[(v+1) % n]-P[v])))/2/abs(T[i][v]); R < .99*hb and F.append((P[v], R))
        x = np.unique(np.concatenate([cap(P, .01), P]), axis=0) if len(P) < 60 else P; s = np.arange(len(x))                     # round approaches: places of least closeness to another body or wall
        x = cap(P, .01); d = way(x, OA, OB)[0].min(1); lo_ = np.flatnonzero((d < hb/2) & (d <= np.roll(d, 1)) & (d <= np.roll(d, -1)))
        for v in lo_:
            f = lambda u: way(u[None], OA, OB)[0].min(); w_ = []
            for sg in (1, -1):
                a = 0.; j = v
                while d[j] < 2*d[v] and a < hb: j2 = (j+sg) % len(x); a += np.hypot(*(x[j2]-x[j])); j = j2
                if a >= hb: w_.append(hb); continue
                p, q = x[(j-sg) % len(x)], x[j]; u, z = 0., 1.
                for _ in range(40): m = (u+z)/2; u, z = (m, z) if f(p+(q-p)*m) < 2*d[v] else (u, m)
                w_.append(a-np.hypot(*(q-p))*(1-u))
            l = min(w_)
            if l >= hb*(1-1e-9): continue
            def on(a, sg):                         # place a way a along the outline
                j = v
                while True:
                    j2 = (j+sg) % len(x); e = np.hypot(*(x[j2]-x[j]))
                    if a <= e: return x[j]+(x[j2]-x[j])*a/e
                    a -= e; j = j2
            if min(f(on(l/4, 1)), f(on(l/4, -1))) > 1.03*d[v]: F.append((x[v], l))        # inside a flat film nothing changes: no feature
        if float(SET.get('mid', 0)):                # reading B of the law: places all along a film count as features, with this length
            m_ = float(SET['mid']); j = np.flatnonzero(d < .1); F += [(x[v], m_) for v in j[::max(1, int(m_/.02))]]
        G = []
        for p, l in sorted(F, key=lambda z: z[1]):
            if l > 1e-12 and not any(np.hypot(*(p-q)) < .3*min(l, m) for q, m in G): G.append((p, float(l)))
        out.append(G)
    return out
