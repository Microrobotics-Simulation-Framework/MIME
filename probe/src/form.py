"""form.py: the field psi = sum over bodies of w_b Psi_b (+ slope term), its curl the flow, and every matrix of it at given places.
A body = an outline, a grid laid once, a law; body 0 is the room. Which functions a body has is settled where it is made (`Body`); nothing below asks what it is."""
import os, numpy as np, scipy.sparse as sp
from concurrent.futures import ThreadPoolExecutor
from numba import njit
import table as tb, way as wy, cut as ct, bend as bd
EP = wy.EPSI
POOL = ThreadPoolExecutor(int(os.environ.get('FORM_THREADS', '1')))

@njit(cache=True, inline='always')
def _shape(px, py, tags, C, L, tab, dof, zd, cs, WT, WS, ip, nc, ids, out, mono):
    """all functions that live at one point: their numbers `ids` and Taylor coefficients out[f, :nc]. tab[i]: the body whose grid table i lies on; WT, WS: the weights of the tables and of the bodies' own potentials."""
    k = 0; last = -1
    for i in range(len(tab)):
        b = tab[i]; t = tags[b]
        if t < 0: continue
        w = WT[i]; zero = True
        for q in range(nc):
            if w[q, ip] != 0: zero = False
        if zero: continue
        if t != last:
            c, s, ox, oy = cs[b, 0], cs[b, 1], cs[b, 2], cs[b, 3]; X, Y = px-ox, py-oy; last = t
            Lt = L[t]; bx, by = c*X+s*Y-Lt[3, 0], c*Y-s*X-Lt[3, 1]
            lv = (1+Lt[0, 0]*bx+Lt[0, 1]*by, Lt[1, 0]*bx+Lt[1, 1]*by, Lt[2, 0]*bx+Lt[2, 1]*by)
            gx = (c*Lt[0, 0]-s*Lt[0, 1], c*Lt[1, 0]-s*Lt[1, 1], c*Lt[2, 0]-s*Lt[2, 1]); gy = (s*Lt[0, 0]+c*Lt[0, 1], s*Lt[1, 0]+c*Lt[1, 1], s*Lt[2, 0]+c*Lt[2, 1])
            for m in range(10): _mono(lv, gx, gy, m, nc, mono)
        Ct = C[t]
        for f in range(12):
            g = dof[i, t//3, f]
            if g < 0: continue
            v0 = v1 = v2 = v3 = v4 = v5 = 0*px
            if nc > 3:
                for m in range(10): z = Ct[m, f]; v0 += z*mono[m, 0]; v1 += z*mono[m, 1]; v2 += z*mono[m, 2]; v3 += z*mono[m, 3]; v4 += z*mono[m, 4]; v5 += z*mono[m, 5]
            else:
                for m in range(10): z = Ct[m, f]; v0 += z*mono[m, 0]; v1 += z*mono[m, 1]; v2 += z*mono[m, 2]
            _times(w, ip, nc, v0, v1, v2, v3, v4, v5, out, k); ids[k] = g; k += 1
    o = 0*px; I = o+1
    for b in range(len(zd)):                        # the body's four potentials: 1, y, -x, -(x^2 + y^2)/2 about its middle
        if zd[b, 0] < 0 or tags[b] < 0: continue
        w = WS[b]; X, Y = px-cs[b, 2], py-cs[b, 3]
        _times(w, ip, nc, I, o, o, o, o, o, out, k); _times(w, ip, nc, Y, o, I, o, o, o, out, k+1); _times(w, ip, nc, -X, -I, o, o, o, o, out, k+2); _times(w, ip, nc, -(X*X+Y*Y)/2, -X, -Y, -I/2, o, -I/2, out, k+3)
        for m in range(4): ids[k+m] = zd[b, m]
        k += 4
    return k
@njit(cache=True, inline='always')
def _mono(lv, gx, gy, m, nc, o):
    i, j, r = tb.MONO[m, 0], tb.MONO[m, 1], tb.MONO[m, 2]; a, ax, ay, d, dx, dy, e, ex, ey = lv[i], gx[i], gy[i], lv[j], gx[j], gy[j], lv[r], gx[r], gy[r]
    ab, bc, ac = a*d, d*e, a*e; o[m, 0] = ab*e; o[m, 1] = ax*bc+dx*ac+ex*ab; o[m, 2] = ay*bc+dy*ac+ey*ab
    if nc > 3: o[m, 3] = ax*dx*e+ax*ex*d+dx*ex*a; o[m, 4] = (ax*dy+ay*dx)*e+(ax*ey+ay*ex)*d+(dx*ey+dy*ex)*a; o[m, 5] = ay*dy*e+ay*ey*d+dy*ey*a
@njit(cache=True, inline='always')
def _times(w, ip, nc, v0, v1, v2, v3, v4, v5, out, k):
    a, b, c = w[0, ip], w[1, ip], w[2, ip]; out[k, 0] = a*v0; out[k, 1] = a*v1+b*v0; out[k, 2] = a*v2+c*v0
    if nc > 3: d, e, f = w[3, ip], w[4, ip], w[5, ip]; out[k, 3] = a*v3+b*v1+d*v0; out[k, 4] = a*v4+b*v2+c*v1+e*v0; out[k, 5] = a*v5+c*v2+f*v0

@njit(cache=True, nogil=True)
def _field(X, own, tags, C, L, tab, dof, zd, cs, WT, WS, nc, a):
    n = len(X); mx = 12*len(tab)+4*len(zd); u = np.zeros((nc, n), X.dtype); ids = np.empty(mx, np.int64); out = np.empty((mx, 6), X.dtype); mono = np.empty((10, 6), X.dtype)
    for p in range(n):
        k = _shape(X[p, 0], X[p, 1], tags[own[p]], C, L, tab, dof, zd, cs, WT, WS, p, nc, ids, out, mono)
        for f in range(k):
            for q in range(nc): u[q, p] += a[ids[f]]*out[f, q]
    return u
@njit(cache=True, nogil=True)
def _mats(X, wt, own, tags, grp, C, L, tab, dof, zd, cs, WT, WS, nc, rho, mu, kind):
    """for each group of points grp[g]..grp[g+1] (same functions): the local mass matrix and, kind 0: the loss; kind 1: N = rho u_m . (rate of u_n), read from the imaginary parts. -> rows, columns, two values."""
    ng = len(grp)-1; mx = 12*len(tab)+4*len(zd); I, J, V = np.empty(ng*400+mx*mx, np.int32), np.empty(ng*400+mx*mx, np.int32), np.empty(ng*400+mx*mx, np.complex128); c = 0; ids, idg = np.empty(mx, np.int64), np.empty(mx, np.int64); out = np.empty((mx, 6), X.dtype); mono = np.empty((10, 6), X.dtype)
    for g in range(ng):
        n0, n1 = grp[g], grp[g+1]; m = n1-n0; nf = 0; A1, A2 = np.zeros((mx, 2*m)), np.zeros((mx, 2*m))
        for p in range(n0, n1):
            t = own[p]; k = _shape(X[p, 0], X[p, 1], tags[t], C, L, tab, dof, zd, cs, WT, WS, p, nc, ids, out, mono); r = np.sqrt(wt[p]*rho[t]); e = np.sqrt(wt[p]*mu[t]); q = 2*(p-n0)
            for f in range(k):
                z = -1
                if f < nf and idg[f] == ids[f]: z = f
                else:
                    for y in range(nf):
                        if idg[y] == ids[f]: z = y; break
                    if z < 0: z = nf; idg[nf] = ids[f]; nf += 1
                A1[z, q] = r*out[f, 1].real; A1[z, q+1] = r*out[f, 2].real
                if kind: A2[z, q] = r*out[f, 1].imag/EP; A2[z, q+1] = r*out[f, 2].imag/EP
                else: A2[z, q] = 2*e*(out[f, 3]-out[f, 5]).real; A2[z, q+1] = 2*e*out[f, 4].real
        B1, B2 = A1[:nf], A2[:nf]; M = B1@B1.T; K = B1@B2.T if kind else B2@B2.T
        if c+nf*nf > len(I): z = 2*len(I)+nf*nf; I2, J2, V2 = np.empty(z, np.int32), np.empty(z, np.int32), np.empty(z, np.complex128); I2[:c] = I[:c]; J2[:c] = J[:c]; V2[:c] = V[:c]; I, J, V = I2, J2, V2
        for i in range(nf):
            for j in range(nf): I[c] = idg[i]; J[c] = idg[j]; V[c] = complex(M[i, j], K[i, j]); c += 1
    return I[:c].copy(), J[:c].copy(), V[:c].copy()
@njit(cache=True, nogil=True)
def _fade(X, own, tag, F, L, cs, one, nc):          # the fade's jet at the points; exactly 1 where the laid fade is 1
    n = len(X); o = np.zeros((nc, n), X.dtype); mono = np.empty((10, 6), X.dtype); c, s = cs[0], cs[1]
    for p in range(n):
        t = tag[own[p]]
        if one[t]: o[0, p] = 1; continue
        Lt = L[t]; bx, by = c*(X[p, 0]-cs[2])+s*(X[p, 1]-cs[3])-Lt[3, 0], c*(X[p, 1]-cs[3])-s*(X[p, 0]-cs[2])-Lt[3, 1]
        l = (1+Lt[0, 0]*bx+Lt[0, 1]*by, Lt[1, 0]*bx+Lt[1, 1]*by, Lt[2, 0]*bx+Lt[2, 1]*by); gx = (c*Lt[0, 0]-s*Lt[0, 1], c*Lt[1, 0]-s*Lt[1, 1], c*Lt[2, 0]-s*Lt[2, 1]); gy = (s*Lt[0, 0]+c*Lt[0, 1], s*Lt[1, 0]+c*Lt[1, 1], s*Lt[2, 0]+c*Lt[2, 1])
        for m in range(10):
            _mono(l, gx, gy, m, nc, mono)
            for q in range(nc): o[q, p] += F[t, m]*mono[m, q]
    return o

class Straight:                                     # a skin of straight sides: way by the integral, tables free but nought on the skin
    curved = False
    def __init__(s, P): s.P = np.array(P, float); o = s.P; x = np.roll(o, -1, 0); c = o[:, 0]*x[:, 1]-o[:, 1]*x[:, 0]; s.area = abs(c.sum()/2); s.inertia = abs((c*((o*o).sum(1)+(o*x).sum(1)+(x*x).sum(1))).sum()/12)
    def sides(s, cs): c, q, x, y = cs; P = np.stack([c*s.P[:, 0]-q*s.P[:, 1]+x, q*s.P[:, 0]+c*s.P[:, 1]+y], 1); return np.stack([P, np.roll(P, -1, 0)], 1)
    def depth(s, X): return tb.plain_distance(X, s.P)
class Round:                                        # a full circle: way = plain distance, tables weighted by its square
    curved = True
    def __init__(s, R): s.R = R; s.area, s.inertia = np.pi*R*R, np.pi*R**4/2
    def way(s, x, cs, m): X, Y = wy.linear(m, x[:, 0]-cs[2], 1, 0), wy.linear(m, x[:, 1]-cs[3], 0, 1); r = wy.power(wy.mul(X, X)+wy.mul(Y, Y), .5); r[0] -= s.R; return r
    def way0(s, x, cs): return np.maximum(np.hypot(x[:, 0]-cs[2], x[:, 1]-cs[3])-s.R, 0)
    def depth(s, X): r = np.hypot(*X.T); return r-s.R, X/r[:, None]

class Body:
    """a skin, a grid G, fade amounts, a law. Rigid law: S = the four potentials, one table (weight g). Soft law: S = a table through inside and coat (weight w); if its skin is curved a second table on the coat (weight g). `tabs`: (weight, own numbers of its amounts) of each table: the only place where the law's kind is asked."""
    def __init__(s, skin, G, L, B, rho=0., shear=None, wall=False):
        s.skin, s.G, s.L, s.B, s.rho, s.shear, s.wall = skin, G, L, B, rho, shear, wall; n = len(G.X); s.live = ~np.repeat(getattr(G, 'inside', np.zeros(len(G.T), bool)), 3); s.m = 0; s.tabs = []
        skinned = np.zeros(G.n, bool); [skinned.__setitem__(3*G.skin+k, True) for k in range(3)]; skinned[3*n+G.skin_side] = True; coat = np.zeros(G.n, bool); coat[G.dof[s.live[::3]]] = True
        s.rim_cells = np.repeat(np.isin(G.T, G.skin).any(1), 3) if skin.curved and shear is not None else np.zeros(3*len(G.T), bool)       # cells a bent skin may cross
        rigid = shear is None; s.bends = skin.curved and not rigid; s.E = rigid and not wall; s.dense = s.E                      # E: has the four potentials; dense: its inside is in closed form
        if wall: s._table('w', ~skinned)
        elif rigid: s._table('g', np.ones(G.n, bool) if skin.curved else ~skinned)
        else:
            s._table('w', np.ones(G.n, bool))
            if skin.curved: s._table('g', coat)
        d, g = G.depth if hasattr(G, 'depth') else skin.depth(G.X); t = np.clip((d-(L-B))/B, 0, 1); f = 1-t*t*(3-2*t); f[t == 0] = 1; a = G.sample(f, (-6*t*(1-t)/B)[:, None]*g)
        for v in G.rim: a[3*v:3*v+3] = 0
        a[3*n+G.rim_side] = 0; s.fade = a; s.settle()
    def fades(s, x, C):                             # the laid values ride with the corners; slopes turn by the mean of the triangles' maps from the laid grid
        T = s.G.T; n = len(x); E = np.stack([s.G.X[T[:, 1]]-s.G.X[T[:, 0]], s.G.X[T[:, 2]]-s.G.X[T[:, 0]]], 2); e = np.stack([x[T[:, 1]]-x[T[:, 0]], x[T[:, 2]]-x[T[:, 0]]], 2); m = e@np.linalg.inv(E); A = np.zeros((n, 2, 2), x.dtype); [np.add.at(A, T[:, i], m) for i in range(3)]; A /= np.bincount(T.ravel(), minlength=n)[:, None, None]
        d = np.linalg.solve(np.swapaxes(A, 1, 2), np.stack([s.fade[1:3*n:3], s.fade[2:3*n:3]], 1)[..., None])[..., 0]; t = x[s.G.E[:, 1]]-x[s.G.E[:, 0]]; N = np.stack([-t[:, 1], t[:, 0]], 1)/np.sqrt((t*t).sum(1))[:, None]; f = s.fade.astype(x.dtype); f[1:3*n:3], f[2:3*n:3] = d[:, 0], d[:, 1]; f[3*n:] = ((d[s.G.E[:, 0]]+d[s.G.E[:, 1]])/2*N).sum(1); f[3*n+s.G.rim_side] = 0; return np.einsum('kmf,kf->km', C, f[np.repeat(s.G.dof, 3, 0)])
    def _table(s, weight, free): k = np.full(s.G.n, -1); k[free] = s.m+np.arange(free.sum()); s.m += int(free.sum()); s.tabs.append((weight, k))
    def settle(s): F = np.einsum('kmf,kf->km', s.G.C, s.fade[np.repeat(s.G.dof, 3, 0)]); s.F = F; s.one = (abs(F/tb._MULT-1) < 1e-13).all(1); s.nil = (abs(F) < 1e-13).all(1)

class Form:
    def __init__(s, bodies, mu, rho, eps, theta=1., tenth=.1, rule=None):
        s.b, s.mu, s.rho, s.eps, s.theta, s.tenth = bodies, mu, rho, eps, theta, tenth; s.nb = len(bodies); s.rule(rule); s.first = np.cumsum([0]+[3*len(b.G.T) for b in bodies]); s.tab, s.kind, D = [], [], []; k = 0; nt = s.first[-1]//3
        for i, b in enumerate(bodies):
            for w, own in b.tabs: s.tab.append(i); s.kind.append(w); d = np.full((nt, 12), -1); q = own[b.G.dof]; d[s.first[i]//3:s.first[i+1]//3] = np.where(q >= 0, q+k, -1); D.append(d)
            k += b.m
        s.zd = np.full((s.nb, 4), -1); s.ext = k
        for i, b in enumerate(bodies):
            if b.E: s.zd[i] = np.arange(k, k+4); k += 4
        s.n = k; s.dof = np.stack(D); s.tab = np.array(s.tab); s.load(); s.off = np.cumsum([0]+[b.m for b in bodies]); s.W = np.ptp(bodies[0].skin.P[:, 0]), np.ptp(bodies[0].skin.P[:, 1]); s.own = [s._own(i) if b.shear is None else None for i, b in enumerate(bodies)]
    def load(s):
        cat = lambda f: np.concatenate([f(b) for b in s.b]); s.C, s.L, s.F, s.one, s.nil = cat(lambda b: b.G.C), cat(lambda b: b.G.L), cat(lambda b: b.F), cat(lambda b: b.one), cat(lambda b: b.nil); s.Cc, s.Lc = s.C.astype(complex), s.L.astype(complex)
    def rule(s, r=None): s.tri, s.strip = (tb.gauss10(), 6) if r is None else r
    # ---- places: one vector v = (x, y, angle) of every body but the room, then the corners of every grid that bends
    def split(s, v): k = 3*(s.nb-1); q = v[:k].reshape(-1, 3); X = {}; [X.__setitem__(i, v[(k := k+2*len(b.G.X))-2*len(b.G.X):k].reshape(-1, 2)) for i, b in enumerate(s.b) if b.shear is not None]; return q, X
    def join(s, q, X={}): return np.concatenate([np.ravel(q)]+[np.ravel(X[i]) for i in sorted(X)])
    def geo(s, v, V=None):
        """frames, tables, fades and skins at the places v; with speeds V: moved by i EP V, so that imaginary parts are rates"""
        v = np.asarray(v, float); v = v if V is None else v+1j*EP*np.asarray(V, float); q, X = s.split(v); q = np.r_[np.zeros((1, 3)), q]; g = dict(cs=np.stack([np.cos(q[:, 2]), np.sin(q[:, 2]), q[:, 0], q[:, 1]], 1), C=s.C if V is None else s.Cc, L=s.L if V is None else s.Lc, F=s.F, X=X)
        if X:
            g['C'], g['L'], g['F'] = g['C'].copy(), g['L'].copy(), g['F'].astype(v.dtype)
            for i, x in X.items(): k = slice(s.first[i], s.first[i+1]); g['cs'][i] = 1, 0, 0, 0; g['C'][k], g['L'][k] = tb.tables(x, s.b[i].G.T, s.b[i].G.sgn); g['F'][k] = s.b[i].fades(x, g['C'][k])
        return g
    def sides(s, g, i): b = s.b[i]; return b.skin.sides(g['cs'][i]) if i not in g['X'] else np.stack([g['X'][i][b.G.loop], np.roll(g['X'][i][b.G.loop], -1, 0)], 1)
    def way(s, g, i, x, m): b = s.b[i]; return bd.way(x, g['X'][i][b.G.loop], m) if b.bends else wy.way(x, s.sides(g, i), m) if not b.skin.curved else b.skin.way(x, g['cs'][i], m)
    # ---- places of the sums
    def _put(s, T, tags):                           # points and weights on straight triangles
        pt, pw = s.tri; X = T[:, None, 0]+pt[None, :, :1]*(T[:, None, 1]-T[:, None, 0])+pt[None, :, 1:]*(T[:, None, 2]-T[:, None, 0]); w = abs(tb.cr(T[:, 1]-T[:, 0], T[:, 2]-T[:, 0]))[:, None]/2*pw; return X.reshape(-1, 2), w.ravel(), np.repeat(np.arange(len(T)), len(pw))
    def _sums(s, T, tags, g, mat=None):
        """points on the part of the triangles T outside every curved skin (or, where mat names a body, inside its skin) -> X, w, number of the triangle, in order"""
        near = np.full(len(T), -1); cs = g['cs']; mat = np.zeros(len(T), int) if mat is None else mat
        for i, b in enumerate(s.b):
            if b.bends: near[(tags[:, i] >= 0)&b.rim_cells[np.maximum(tags[:, i]-s.first[i], 0)%len(b.rim_cells)]] = i
            elif b.skin.curved: near[ct.reaches(T, cs[i, 2:], b.skin.R)&(mat == 0)] = i
        k = np.flatnonzero(near < 0); X, w, o = s._put(T[k], tags); O = [(X, w, k[o])]
        for i in np.unique(near[near >= 0]):
            for m in ((0, i) if s.b[i].bends else (0,)):
                k = np.flatnonzero((near == i)&(mat == m)); X, w, o = bd.strips(T[k], g['X'][i][s.b[i].G.loop], m > 0, s.strip) if s.b[i].bends else ct.strips(T[k], cs[i, 2:], s.b[i].skin.R, s.strip); O.append((X, w, k[o]))
        X, w, o = (np.concatenate(z) for z in zip(*O)); r = np.argsort(o, kind='stable'); return X[r], w[r], o[r]
    def pieces(s, v):
        g = s.geo(v); cs = g['cs']; o = []; put = lambda X, c: np.stack([c[0]*X[..., 0]-c[1]*X[..., 1]+c[2], c[1]*X[..., 0]+c[0]*X[..., 1]+c[3]], -1)
        for i in range(1, s.nb):
            b = s.b[i]; x = g['X'].get(i)
            if x is None: o.append((put(b.G.small(), cs[i]), s.first[i], b.live.astype(int), put(b.G.hull, cs[i])))
            else: hull, air = ct.apron(x[b.G.rim_loop]); o.append((np.concatenate([b.G.small(x), air]), s.first[i], np.r_[(b.live|b.rim_cells).astype(int), np.full(len(air), 2)], hull))
        P, N, G = ct.cut(s.b[0].G.small(), o, s.nb); T, K = ct.fan(P, N); G = G[K]; mat = np.zeros(len(T), int)
        for i, x in g['X'].items(): k = np.flatnonzero(~s.b[i].live|s.b[i].rim_cells); mat = np.r_[mat, np.full(len(k), i)]; T = np.concatenate([T, s.b[i].G.small(x)[k]]); t = np.full((len(k), s.nb), -1); t[:, i] = k+s.first[i]; G = np.concatenate([G, t])
        act = (G >= 0)&~s.nil[np.maximum(G, 0)]; act[mat > 0] = np.arange(s.nb) == mat[mat > 0][:, None]; K = np.arange(len(T)); rounds = [(cs[i, 2:], b.skin.R) for i, b in enumerate(s.b) if b.skin.curved and not b.bends]
        T, K = ct.refine(T, K, act, [(lambda x, i=i, b=b: np.maximum(bd.way(x, g['X'][i][b.G.loop], 1, False)[0], 0)) if b.bends else (lambda x, i=i, b=b: b.skin.way0(x, cs[i])) if b.skin.curved else (lambda x, i=i: wy.way0(x, s.sides(g, i))) for i, b in enumerate(s.b)], [np.zeros((0, 2)) if b.skin.curved else s.sides(g, i)[:, 0] for i, b in enumerate(s.b)], s.theta, s.tenth, rounds); G, act, mat = G[K], act[K], mat[K]
        code = (act*2**np.arange(s.nb)).sum(1)+2**s.nb*mat; key = np.c_[code, np.where(G >= 0, G//3, -1)]; r = np.lexsort(key.T[::-1]); T, G, act, key, code, mat = T[r], G[r], act[r], key[r], code[r], mat[r]
        X, w, own = s._sums(T, G, g, mat); area = w.sum(); want = s.W[0]*s.W[1]-sum(b.skin.area for b in s.b if b.dense); s.lost = area-want
        if not abs(s.lost) < 1e-9*s.W[0]*s.W[1]: raise SystemExit('STOP pieces: area %.12g, room less bodies %.12g' % (area, want))
        k = key[own]; new = np.r_[True, (k[1:] != k[:-1]).any(1)]; return dict(X=X, w=w, own=own, tags=G, act=act, grp=np.r_[np.flatnonzero(new), len(own)], code=code[own], mat=mat, g=g, v=np.array(v, float))
    # ---- weights as jets
    def weights(s, X, own, tags, act, g, nc, inside=0):
        """-> weights of the tables, weights of the bodies' own potentials, in one chunk where the same bodies act"""
        A = [b for b in np.flatnonzero(act)]; n = len(X); O = [b for b in A if b > 0]; one = np.zeros((nc, n), X.dtype); one[0] = 1; f = {b: _fade(X, own, tags[:, b], g['F'], g['L'], g['cs'][b], s.one, nc) for b in (A if not inside else [])}; W = np.zeros((s.nb, nc, n), X.dtype); W[0] = one; WT = np.zeros((len(s.tab), nc, n), X.dtype)
        if inside: W[0] = 0; W[inside] = one; [WT.__setitem__(i, one) for i, k in enumerate(s.kind) if k == 'w' and s.tab[i] == inside]; return WT, W        # in matter its own first table alone, plain
        G = [i for i, k in enumerate(s.kind) if k == 'g' and s.tab[i] in O]; D = {b: s.way(g, b, X, nc) for b in (range(s.nb) if G else A if len(A) > 1 else [])}; t = {}
        for b in O:
            w = f[b]
            for c in A:
                if c != b: t[b, c] = wy.mul(D[b], wy.inv(D[b]+D[c])); w = wy.mul(w, wy.one_minus(wy.mul(f[c], wy.h(t[b, c]))))
            W[b] = w; W[0] -= w
        for i, k in enumerate(s.kind):
            if k == 'w': WT[i] = W[s.tab[i]]
        for i in G:
            b = s.tab[i]; w = wy.mul(sum(wy.inv(D[b]+D[c]) for c in range(s.nb) if c != b), W[b])
            if s.b[b].skin.curved: w = wy.mul(w, wy.mul(D[b], D[b]))
            for c in range(s.nb):
                if c != b: v = wy.mul(D[b], wy.inv(D[b]+D[c]))*2; v[0] += 1; w = wy.mul(w, wy.inv(v))
            WT[i] = w
        if len(O) == 1 and len(A) == 1: q = s.one[tags[own, O[0]]]; W[0][:, q] = 0; WT[0][:, q] = 0     # one coat at full strength: the room's weight is exactly nought
        return WT, W
    # ---- matrices
    def _chunks(s, p, size=12000):
        g, c = p['grp'], p['code']; i = 0
        while i < len(g)-1:
            j = i+1
            while j < len(g)-1 and g[j+1]-g[i] <= size and c[g[j]] == c[g[i]]: j += 1
            yield g[i], g[j], g[i:j+1]-g[i]; i = j
    def _law(s, p): m = p['mat']; return np.array([s.rho]+[b.rho for b in s.b[1:]])[m], np.where(m > 0, 0., s.mu)       # the law of every piece: water, or the matter it lies in
    def mats(s, p, V=None, c=None, only=None):
        """V, c None: M and K at the pieces p. Else: M and N, places moving at V, the water carried by the amounts c. only: a body, whose inside alone is summed."""
        tags, own = p['tags'], p['own']; r, m = s._law(p); g = p['g']; gz = None if c is None else s.geo(p['v'], V); fix = (s.tab, s.dof, s.zd); chunks = s._chunks(p)
        if only is not None: r = np.where(p['mat'] == only, r, 0.); chunks = [k for k in chunks if r[own[k[0]:k[1]]].any()]
        def one(k):
            a, b, grp = k; X, w, o, act = p['X'][a:b], p['w'][a:b], own[a:b], p['act'][own[a]]; inn = p['mat'][own[a]]; WT, WS = s.weights(X, o, tags, act, g, 3 if c is not None else 6, inn)
            if c is None: return _mats(X, w, o, tags, grp, g['C'], g['L'], *fix, g['cs'], WT, WS, 6, r, m, 0)
            u = _field(X, o, tags, g['C'], g['L'], *fix, g['cs'], WT, WS, 3, c); X = X+1j*EP*np.stack([u[2], -u[1]], 1); WT, WS = s.weights(X, o, tags, act, gz, 3, inn); return _mats(X, w, o, tags, grp, gz['C'], gz['L'], *fix, gz['cs'], WT, WS, 3, r, m, 1)
        return s._sum(POOL.map(one, chunks))
    def _sum(s, o):
        I, J, S = (np.concatenate(z) for z in zip(*o)); A = sp.coo_matrix((S, (I, J)), shape=(s.n, s.n)).tocsr(); part = lambda d: sp.csr_matrix((d, A.indices, A.indptr), shape=A.shape); return part(A.data.real), part(A.data.imag)
    def loss(s, p, x):                              # the loss of the flow x summed point by point: for the alarm
        o = 0.
        for a, b, grp in s._chunks(p): X, w, own = p['X'][a:b], p['w'][a:b], p['own'][a:b]; WT, WS = s.weights(X, own, p['tags'], p['act'][own[0]], p['g'], 6, p['mat'][own[0]]); u = _field(X, own, p['tags'], p['g']['C'], p['g']['L'], s.tab, s.dof, s.zd, p['g']['cs'], WT, WS, 6, x); o += 4*(s._law(p)[1][own]*w*((u[3]-u[5])**2+u[4]**2)).sum()
        return o
    def flow(s, v, x, P):                           # the flow of the amounts x at the points P (n, 2), bodies and matter included: for looking, nothing in the step asks it
        g = s.geo(v); cs = g['cs']; P = np.asarray(P, float).reshape(-1, 2); out = np.full(P.shape, np.nan); S = []
        for i, b in enumerate(s.b): t = b.G.small(g['X'][i]) if i in g['X'] else b.G.small(); S.append(t if i in g['X'] or i == 0 else np.stack([cs[i, 0]*t[..., 0]-cs[i, 1]*t[..., 1]+cs[i, 2], cs[i, 1]*t[..., 0]+cs[i, 0]*t[..., 1]+cs[i, 3]], -1))
        for n, q in enumerate(P):
            tags = np.full((1, s.nb), -1); inn = 0; done = False
            for i, b in enumerate(s.b):
                T = S[i]; l = np.stack([tb.cr(T[:, (k+1) % 3]-q, T[:, (k+2) % 3]-q) for k in range(3)], 1)/tb.cr(T[:, 1]-T[:, 0], T[:, 2]-T[:, 0])[:, None]; m = l.min(1); k = int(m.argmax()); hit = m[k] > -1e-9
                if i and b.dense:
                    e = s.sides(g, i) if not b.skin.curved else None; deep = np.hypot(*(q-cs[i, 2:])) <= b.skin.R if b.skin.curved else (tb.cr(e[:, 1]-e[:, 0], q-e[:, 0]) >= 0).all()
                    if deep: a = x[s.zd[i, 1:]]; r = q-cs[i, 2:]; out[n] = a[0]-a[2]*r[1], a[1]+a[2]*r[0]; done = True; break
                elif i and hit and (bd.way(q[None], g['X'][i][b.G.loop], 1, False)[0, 0] < 0 if b.bends else not b.live[k]): inn = i; tags[:] = -1; tags[0, i] = k+s.first[i]; break
                if hit and b.live[k]: tags[0, i] = k+s.first[i]
            if done or tags.max() < 0: continue
            act = (tags[0] >= 0)&~s.nil[np.maximum(tags[0], 0)]; act = np.arange(s.nb) == inn if inn else act; o = np.zeros(1, int); WT, WS = s.weights(q[None], o, tags, act, g, 3, inn); u = _field(q[None], o, tags, g['C'], g['L'], s.tab, s.dof, s.zd, cs, WT, WS, 3, x); out[n] = u[2, 0], -u[1, 0]
        return out
    def _own(s, i, g=None):
        """mass and loss of body i's own functions over its whole grid in its own frame (density 1, viscosity 1): potentials and first tables plain; a second table, or the table of a round body, times (D / L)^2 and in the water only"""
        b = s.b[i]; T = b.G.small(None if g is None else g['X'][i]); m = np.zeros(len(T), int)
        if b.bends: k = np.flatnonzero(~b.live|b.rim_cells); T = np.concatenate([T[b.live|b.rim_cells], T[k]]); q = np.r_[np.flatnonzero(b.live|b.rim_cells), k]; m = np.r_[np.zeros(len(T)-len(k), int), np.full(len(k), i)]
        else: q = np.arange(len(T))
        tags = np.full((len(T), s.nb), -1); tags[:, i] = q+s.first[i]
        if g is None: cs = np.tile([1., 0, 1e9, 1e9], (s.nb, 1)); cs[i, 2:] = 0; g = dict(cs=cs, C=s.C, L=s.L, X={})
        X, w, own = s._sums(T, tags, g, m); n = len(X); W = np.zeros((s.nb, 6, n)); W[i, 0] = 1; WT = np.zeros((len(s.tab), 6, n)); wet = m[own] == 0
        for k in np.flatnonzero(s.tab == i):
            if s.kind[k] == 'g' and b.skin.curved: d = s.way(g, i, X[wet], 6)/b.L; WT[k][:, wet] = wy.mul(d, d)
            else: WT[k] = W[i]
        k = own//3; grp = np.r_[np.flatnonzero(np.r_[True, k[1:] != k[:-1]]), n]; one = np.ones(len(T)); I, J, S = _mats(X, w, own, tags, grp, g['C'], g['L'], s.tab, s.dof, s.zd, g['cs'], WT, W, 6, one, one, 0); return sp.coo_matrix((S, (I, J)), shape=(s.n, s.n)).tocsr()
    def weak(s, v):                                 # the weak law at the places v: the two speeds of a body turn with it; a grid that bends is summed again
        g = s.geo(v) if any(b.shear is not None for b in s.b) else None; q = s.split(np.asarray(v, float))[0]; A = s.own[0]
        for i in range(1, s.nb):
            z = s.zd[i]
            if z[0] < 0: A = A+s._own(i, g); continue
            c, d = np.cos(q[i-1, 2]), np.sin(q[i-1, 2]); k = np.delete(np.arange(s.n), z[1:3]); R = sp.csr_matrix((np.r_[np.ones(s.n-2), c, d, -d, c], (np.r_[k, z[1], z[1], z[2], z[2]], np.r_[k, z[1], z[2], z[1], z[2]])), shape=(s.n, s.n)); A = A+R.T@s.own[i]@R
        return s.eps*s.rho*A.real, s.eps*s.mu*A.imag
    def inert(s):                                   # the matter's own mass where it has no grid inside
        d = np.zeros(s.n)
        for i, b in enumerate(s.b):
            if b.dense: d[s.zd[i, 1:]] = b.rho*np.array([b.skin.area, b.skin.area, b.skin.inertia])
        return sp.diags(d, format='csr')

def room(W, H, s_w, g, h_, L0, B):
    G = tb.lattice(tb.lines(W, s_w, g, h_), tb.lines(H, s_w, g, h_)); X = G.X; e = G.X[G.E].mean(1); wall = lambda x: np.minimum.reduce([x[:, 0], W-x[:, 0], x[:, 1], H-x[:, 1]]) < 1e-12
    G.skin, G.skin_side, G.rim, G.rim_side = np.flatnonzero(wall(X)), np.flatnonzero(wall(e)), np.zeros(0, int), np.zeros(0, int); a = np.stack([X[:, 0], W-X[:, 0], X[:, 1], H-X[:, 1]]); k = a.argmin(0); G.depth = a.min(0), np.array([[1, 0], [-1, 0], [0, 1], [0, -1.]])[k]; return Body(Straight([[0, 0], [W, 0], [W, H], [0, H]]), G, L0, B, wall=True)
def straight(outline, H, rho=0., shear=None, s_c=None, g=.6, L=1.):
    f = H/.25; B = .5; soft = shear is not None; L = .5+B if soft else L; return Body(Straight(outline), tb.layout(outline, L, (.03 if soft else .004)*f if s_c is None else s_c, g, .5*H, soft), L, B, rho, shear)
def disc(R, H, rho=0., n=None, s_n=None, g=.6, L=None, B=None):
    f = H/.25; small = R < .2; n = n or int(round((16 if small else 32)/f)); s_n = s_n or (.005 if small else .05)*f; L = L or (.75 if small else 1.); B = B or .5; return Body(Round(R), tb.rings(R, n, s_n, g, H, L), L, B, rho)
def softdisc(R, H, rho, shear, n=None):              # rings outside, triangles inside, all amounts shared at the skin
    f = H/.25; B = .5; L = .5+B; G = tb.filled(tb.rings(R, n or int(round(32/f)), .05*f, .6, H, L), R, H); return Body(Round(R), G, L, B, rho, shear)
box = lambda w, h: np.array([[-w, -h], [w, -h], [w, h], [-w, h]])/2.
