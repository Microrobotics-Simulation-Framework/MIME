"""Mean velocity of unit squares by exact cut-cell integration, refined piece by piece until it stops moving; flow through narrow gaps.
A square is cut at every corner, side crossing and disc end into upright strips; between two outlines in a strip a product Gauss rule is used, so the fluid area is exact."""
import numpy as np
from iface import placed, pose, influid, segd, sides, inpoly, solid_at
GX, GW = np.polynomial.legendre.leggauss(4)


def squares(sc, S, org=None, n=16):
    """n x n midpoints a unit square, those in the fluid, square of each; squares start at org (default: the lowest corner of the hull)"""
    H = np.array(sc['wall']['hull'], float); a, b = H.min(0), H.max(0)
    if org is None: o = a; m = np.ceil(b-a-1e-9).astype(int)
    else: org = np.array(org, float); o = org+np.floor(a-org); m = np.ceil(b-o).astype(int)
    x = [o[d]+(np.arange(m[d]*n)+.5)/n for d in (0, 1)]; X = np.stack(np.meshgrid(*x, indexing='ij'), -1).reshape(-1, 2); I = np.stack(np.meshgrid(*[np.arange(m[d]*n)//n for d in (0, 1)], indexing='ij'), -1).reshape(-1, 2); f = influid(sc, S, X)
    return o, m, X[f], (I[:, 0]*m[1]+I[:, 1])[f]


def lines(sc, S):
    A, B = [np.zeros((0, 2))], [np.zeros((0, 2))]
    for r in list(sc['wall']['rooms'])+[p for s in S for p in s['rim']]: p = np.array(r, float); A.append(p); B.append(np.roll(p, -1, 0))
    return np.concatenate(A), np.concatenate(B), [s['disc'] for s in S if s['disc']]


def pieces(sc, S, o, m):
    """list of (square, x0, x1, lower, upper); a curve is (0, y at x0, y at x1) or (sign, cx, cy, r)"""
    A, B, D = lines(sc, S); out = []; mid = []; T = 1e-12
    for i in range(m[0]):
        for j in range(m[1]):
            x0, y0 = o[0]+i, o[1]+j; x1, y1 = x0+1, y0+1; lo, hi = np.minimum(A, B), np.maximum(A, B); k = (hi[:, 0] > x0) & (lo[:, 0] < x1) & (hi[:, 1] > y0) & (lo[:, 1] < y1); a, b = A[k], B[k]; ev = [x0, x1]
            for p, q in zip(a, b):
                ev += [p[0], q[0]]
                for y in (y0, y1):
                    if (p[1]-y)*(q[1]-y) < 0: ev.append(p[0]+(y-p[1])*(q[0]-p[0])/(q[1]-p[1]))
            C = [c for c in D if c[0]-c[2] < x1 and c[0]+c[2] > x0 and c[1]-c[2] < y1 and c[1]+c[2] > y0]
            for cx, cy, r in C:
                ev += [cx-r, cx+r, cx]+[cx+s*r*(1-4.**-z) for s in (-1, 1) for z in range(1, 8)]
                for y in (y0, y1):
                    if abs(y-cy) < r: w = (r*r-(y-cy)**2)**.5; ev += [cx-w, cx+w]
            ev = np.unique(np.clip(ev, x0, x1)); ev = ev[np.r_[True, np.diff(ev) > T]]
            for u, v in zip(ev[:-1], ev[1:]):
                w = .5*(u+v); L = [(y0, (0, y0, y0)), (y1, (0, y1, y1))]
                for p, q in zip(a, b):
                    if (p[0]-w)*(q[0]-w) < 0:
                        f = lambda x: p[1]+(x-p[0])*(q[1]-p[1])/(q[0]-p[0]); y = f(w)
                        if y0 < y < y1: L.append((y, (0, f(u), f(v))))
                for cx, cy, r in C:
                    if abs(w-cx) < r:
                        for s in (-1, 1):
                            y = cy+s*(r*r-(w-cx)**2)**.5
                            if y0 < y < y1: L.append((y, (s, cx, cy, r)))
                L.sort(key=lambda z: z[0])
                for g, h in zip(L[:-1], L[1:]):
                    if h[0]-g[0] > T: out.append((i*m[1]+j, u, v, g[1], h[1])); mid.append((w, .5*(g[0]+h[0])))
    f = influid(sc, S, np.array(mid)); return [p for p, z in zip(out, f) if z]


def curve(c, x, u, v): return c[1]+(x-u)*(c[2]-c[1])/(v-u) if c[0] == 0 else c[2]+c[0]*np.sqrt(np.maximum(c[3]**2-(x-c[1])**2, 0))
def rule(p, d):
    """Gauss points and weights of one piece, panels no longer than d either way"""
    _, u, v, lo, up = p; n = max(1, int(np.ceil((v-u)/d-1e-9))); e = np.linspace(u, v, n+1); h = (v-u)/n/2; x = (e[:-1, None]+h*(1+GX)).ravel(); wx = np.tile(h*GW, n); a, b = curve(lo, x, u, v), curve(up, x, u, v); H = np.maximum(b-a, 0)
    k = max(1, int(np.ceil(H.max()/d-1e-9))); s = ((np.arange(k)[:, None]+.5*(1+GX))/k).ravel(); ws = np.tile(GW/2/k, k); return np.stack([np.repeat(x, len(s)), (a[:, None]+H[:, None]*s).ravel()], 1), (wx[:, None]*H[:, None]*ws).ravel()


def ev(f, X, lot=60000): return np.concatenate([f(X[i:i+lot]) for i in range(0, len(X), lot)], 1)
def means(sc, S, o, m, f, scale, tol=5e-4, top=6, cap=3000000):
    """f(points) -> (columns, points, 2). scale: a speed a column. A piece is refined while its share of the mean still moves by over tol/10 of the scale.
    Returns squares, fluid areas, means (columns, squares, 2), how much each square moved at its last refinement (sum over its pieces, over the scale), finest level, points used"""
    P = pieces(sc, S, o, m); q = np.array([p[0] for p in P]); K, ix = np.unique(q, return_inverse=True); nc = len(scale); V = np.zeros((nc, len(P), 2)); ar = np.zeros(len(P)); mv = np.full(len(P), np.inf); lev = np.zeros(len(P), int); act = np.arange(len(P)); used = 0; sc_ = np.asarray(scale)[:, None]
    for l in range(top+1):
        R = [rule(P[i], 2.**-l/3) for i in act]; n = np.array([len(r[1]) for r in R]); used += n.sum(); u = ev(f, np.concatenate([r[0] for r in R])); w = np.concatenate([r[1] for r in R]); s = np.repeat(np.arange(len(act)), n)
        N = np.stack([np.stack([np.bincount(s, w*c[:, d], len(act)) for d in (0, 1)], 1) for c in u]); a = np.bincount(s, w, len(act)); ar[act] = a
        if l: mv[act] = (np.hypot(*np.moveaxis(N-V[:, act], -1, 0))/sc_).max(0)
        V[:, act] = N; lev[act] = l; A = np.bincount(ix, ar, len(K))
        if l < 1: continue
        z = mv[act] > .1*tol*np.maximum(A[ix[act]], 1e-3)
        if l < 2: cut = np.array([P[i][2]-P[i][1] < 1-1e-9 or P[i][3][0] != 0 or P[i][4][0] != 0 or abs(P[i][4][1]-P[i][3][1]) < 1-1e-9 for i in act]); z |= cut
        act = act[z]
        if not len(act) or used > cap: break
    return K, A, np.stack([np.stack([np.bincount(ix, v[:, d], len(K)) for d in (0, 1)], 1) for v in V])/A[None, :, None], np.bincount(ix, mv, len(K))/A, np.array([lev[ix == i].max() for i in range(len(K))]), int(used)


def sections(sc, S, wide=.1, most=30, along=0):
    """straight cuts across narrow gaps between two different solids or a solid and the wall, where the two sides face each other: (from, to)"""
    T = [(sides(sc['wall']['rooms']), -9)]+[(None, i) for i in range(len(S))]; o = []; ring = lambda s: np.array(s['disc'][:2])+s['disc'][2]*np.stack([np.cos(np.arange(2880)*np.pi/1440), np.sin(np.arange(2880)*np.pi/1440)], 1)
    side = lambda s: (ring(s), np.roll(ring(s), -1, 0)) if s['disc'] else sides(s['rim'])
    for i, s in enumerate(S):
        if s['disc']: a = ring(s)[::4]; n = (a-np.array(s['disc'][:2]))/s['disc'][2]
        else: p, q = sides(s['rim']); t = (q-p)/np.hypot(*(q-p).T)[:, None]; g = np.linspace(0, 1, 41)[1:-1]; a = (p[:, None]+g[None, :, None]*(q-p)[:, None]).reshape(-1, 2); n = np.repeat(np.stack([t[:, 1], -t[:, 0]], 1), len(g), 0)
        for E, l in T:
            if l == i: continue
            U, W = E if l == -9 else side(S[l]); D = segd(a, U, W); e = D.argmin(1); d = D[np.arange(len(a)), e]; u, v = U[e], W[e]; b = u+np.clip(((a-u)*(v-u)).sum(1)/np.maximum(((v-u)**2).sum(1), 1e-300), 0, 1)[:, None]*(v-u)
            k = np.flatnonzero((d < wide) & (((b-a)*n).sum(1) > .98*d))
            if not len(k) or (l >= 0 and l > i): continue
            k = k[d[k] < 2.5*d[k].min()]
            if along: o += [(a[z], b[z], i, l) for z in k[np.unique(np.linspace(0, len(k)-1, along).astype(int))]]; continue
            for z in dict.fromkeys([int(k[d[k].argmin()])]+[int(k[int(f*(len(k)-1))]) for f in (.2, .5, .8)]): o.append((a[z], b[z]))
    if along: c = np.array([np.r_[q[0], q[1], q[2], q[3]] for q in o]).reshape(-1, 6); g = influid(sc, S, (c[:, None, :2]+np.linspace(.02, .98, 25)[None, :, None]*(c[:, None, 2:4]-c[:, None, :2])).reshape(-1, 2)).reshape(-1, 25).all(1) if len(c) else np.zeros(0, bool); return c[g]
    o = [c for c in o if influid(sc, S, c[0]+np.linspace(.02, .98, 25)[:, None]*(c[1]-c[0])).all()]; return np.array(o[:most]).reshape(-1, 2, 2)


def flux(C, f, nc):
    """volume a time across each section (columns, sections), and its length"""
    if not len(C): return np.zeros((nc, 0)), np.zeros(0)
    s = ((np.arange(4)[:, None]+.5*(1+GX))/4).ravel(); w = np.tile(GW/8, 4); d = C[:, 1]-C[:, 0]; X = (C[:, None, 0]+s[None, :, None]*d[:, None]).reshape(-1, 2); u = ev(f, X).reshape(nc, len(C), len(s), 2); return ((u[..., 0]*d[:, None, 1]-u[..., 1]*d[:, None, 0])*w).sum(-1), np.hypot(*d.T)
