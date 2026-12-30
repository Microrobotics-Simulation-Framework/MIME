"""v2.py: plane flow on two grids, velocity form. Quadratic velocity, continuous bilinear pressure, on the room's square cells and on a grid that rides with the body; both faded with one weight w:
v = w (body functions + rigid motions) + (1 - w) room functions;  p = w p_body + (1 - w) p_room.
Sums: row by row of the body's grid; in a row the rays (disc: angle; box: x of the box) are broken wherever a room line or node meets the row, and each ray at every room line: Gauss points on every piece."""
import math, numpy as np, scipy.sparse as sp
PI = math.pi
def gauss(n): x, w = np.polynomial.legendre.leggauss(n); return (x+1)/2, w/2
def bern(t, k):                                    # Bernstein of degree k on [0, 1]: values, slopes (last axis)
    if k == 2: return np.stack([(1-t)**2, 2*t*(1-t), t*t], -1), np.stack([2*t-2, 2-4*t, 2*t], -1)
    return np.stack([1-t, t], -1), np.stack([-np.ones_like(t), np.ones_like(t)], -1)
def step01(t, kind):                               # 1 at t <= 0, 0 at t >= 1: value, slope
    z = np.clip(t, 0, 1); i = (t > 0) & (t < 1)
    if kind == 'lin': return 1-z, -1.*i
    if kind == 'cub': return 1-z*z*(3-2*z), -6*z*(1-z)*i
    return 1-z**3*(10-15*z+6*z*z), -30*z*z*(1-z)**2*i
def grade(L, h1, g, hmax):                         # lines from 0 to L: first cell h1, growing by g up to hmax
    h = [h1]
    while sum(h) < L-1e-12: h.append(min(h[-1]*g, hmax))
    h = np.array(h); return np.r_[0, np.cumsum(h)]*L/h.sum()
class Room:
    def __init__(s, x0, y0, nx, ny, H): s.x0, s.y0, s.nx, s.ny, s.H = x0, y0, nx, ny, H; s.xl = x0+H*np.arange(nx+1); s.yl = y0+H*np.arange(ny+1)
    def ids(s, ix, iy, k): return ((k*ix)[:, None]+np.repeat(np.arange(k+1), k+1))*(k*s.ny+1)+(k*iy)[:, None]+np.tile(np.arange(k+1), k+1)
    def size(s, k): return (k*s.nx+1)*(k*s.ny+1)
    def wall(s): m = np.zeros((2*s.nx+1, 2*s.ny+1), bool); m[[0, -1]] = 1; m[:, [0, -1]] = 1; return m.ravel()
class Body:
    """sl: lines of the ray coordinate, rl: lines along the ray; the fade lies in the cells flagged `fade`; `there`: cells that exist"""
    def ids(s, i, j, k): a = (k*i)[:, None]+np.repeat(np.arange(k+1), k+1); a = a % (k*s.ns) if s.ring else a; return a*(k*s.nr+1)+(k*j)[:, None]+np.tile(np.arange(k+1), k+1)
    def size(s, k): return (k*s.ns+(0 if s.ring else 1))*(k*s.nr+1)
class Disc(Body):
    ring = True
    def __init__(s, R, H, first=(.05, .15, .4), inner=1., band=2., kind='quin', rat=1.):
        s.R, s.kind = R, kind; m = max(int(round(band/rat)), 1); s.rl = R+H*np.r_[0, np.asarray(first)*1., inner+band*np.arange(m+1)/m]; s.rl = np.unique(np.round(s.rl, 14)); s.D = R+(inner+band)*H; s.B = band*H
        s.ns = int(math.ceil(2*PI*(s.D-s.B)/(H*rat))); s.sl = 2*PI*np.arange(s.ns+1)/s.ns; s.nr = len(s.rl)-1; s.there = np.ones((s.ns, s.nr), bool); s.fade = np.zeros_like(s.there); s.fade[:, -m:] = 1
        f = np.zeros((2*s.ns, 2*s.nr+1), bool); f[:, 0] = 1; s.surf = f.ravel(); s.gone = np.zeros_like(s.surf); s.area = PI*R*R; s.J = PI*R**4/2
    def rows(s, e): return [(s.rl[j], s.rl[j+1], j) for j in range(s.nr) if s.fade[0, j]]+[(s.D, s.D+e, -1)]
    def srange(s, e): return s.sl
    def cell(s, S): return np.minimum((S/(2*PI)*s.ns).astype(int), s.ns-1)
    def lines(s, S, dx, dy, th):                   # places along the ray where it meets x = dx and y = dy (from the centre)
        a = S[..., None]+th; c, n = np.cos(a), np.sin(a); big = 1e9
        with np.errstate(divide='ignore', invalid='ignore'): p = np.where(c*dx > 1e-14, dx/c, big); q = np.where(n*dy > 1e-14, dy/n, big)
        return np.concatenate([p, q], -1)
    def cross(s, r, dx, dy, th):                   # rays through the meetings of the room's lines with the row edge r
        a = np.arccos(dx[abs(dx) <= r]/r); b = np.arcsin(dy[abs(dy) <= r]/r); return np.r_[a, -a, b, PI-b]-th
    def back(s, X, Y): return np.arctan2(Y, X), np.hypot(X, Y)
    def wrap(s, S): return np.mod(S, 2*PI)
    def xy(s, S, r): c, n = np.cos(S), np.sin(S); return r*c, r*n
    def jac(s, S, r): return r
    def toxy(s, S, r, ds, dr): c, n = np.cos(S)[..., None], np.sin(S)[..., None]; d = ds/r[..., None]; return c*dr-n*d, n*dr+c*d
    def weight(s, S, r): w, d = step01((r-(s.D-s.B))/s.B, s.kind); d = d/s.B; return w, d*np.cos(S), d*np.sin(S)
    def outside(s, X, Y): return np.hypot(X, Y) > s.D-s.B/2
    def holds(s, S, r): return r < s.D
    def depth(s, X, Y): return np.hypot(X, Y)-(s.D-s.B)
    def inzone(s, S, r): return np.ones(len(np.atleast_1d(S)), bool)
class Box(Body):
    ring = False
    def __init__(s, A, Hh, H, first=.005, grow=2., inner=1., band=2., kind='quin', rat=1.):
        s.a, s.b, s.kind, s.B = A/2, Hh/2, kind, band*H; s.Lx, s.Ly = s.a+(inner+band)*H, s.b+(inner+band)*H; m = max(int(round(band/rat)), 1)
        def ln(a): i = a-grade(a, first, grow, H*rat); o = a+grade(inner*H, first, grow, H*rat); u = o[-1]+s.B*np.arange(1, m+1)/m; p = np.r_[i[::-1][:-1], o, u]; i0 = np.r_[i[::-1][1:-1], o, u]; return np.r_[-i0[::-1], 0, i0]
        s.sl, s.rl = ln(s.a), ln(s.b); s.ns, s.nr = len(s.sl)-1, len(s.rl)-1; xm, ym = (s.sl[1:]+s.sl[:-1])/2, (s.rl[1:]+s.rl[:-1])/2
        s.there = ~((abs(xm) < s.a)[:, None] & (abs(ym) < s.b)[None]); s.fade = (abs(xm) > s.Lx-s.B)[:, None] | (abs(ym) > s.Ly-s.B)[None]
        n = lambda l: np.sort(np.r_[l, (l[1:]+l[:-1])/2]); X, Y = n(s.sl), n(s.rl); e = 1e-12; inn = (abs(X) < s.a+e)[:, None] & (abs(Y) < s.b+e)[None]; core = (abs(X) < s.a-e)[:, None] & (abs(Y) < s.b-e)[None]; s.surf = (inn & ~core).ravel(); s.gone = core.ravel()
        s.area = A*Hh; s.J = s.area*(A*A+Hh*Hh)/12
    def rows(s, e): return [(-s.Ly-e, -s.Ly, -1)]+[(s.rl[j], s.rl[j+1], j) for j in range(s.nr)]+[(s.Ly, s.Ly+e, -1)]
    def srange(s, e): return np.r_[-s.Lx-e, s.sl, s.Lx+e]
    def cell(s, S): i = np.searchsorted(s.sl, S)-1; i[(S < -s.Lx) | (S > s.Lx)] = -1; return i
    def lines(s, S, dx, dy, th):
        c, n = math.cos(th), math.sin(th); X = S[..., None]; p = (c*X-dx)/n if abs(n) > 1e-13 else np.full(X.shape[:-1]+(len(dx),), 1e9); q = (dy-n*X)/c if abs(c) > 1e-13 else np.full(X.shape[:-1]+(len(dy),), 1e9); return np.concatenate([p, q], -1)
    def cross(s, r, dx, dy, th): c, n = math.cos(th), math.sin(th); return np.r_[(dx+n*r)/c if abs(c) > 1e-13 else [], (dy-c*r)/n if abs(n) > 1e-13 else []]
    def back(s, X, Y): return X, Y
    def wrap(s, S): return S
    def xy(s, S, r): return S, r
    def jac(s, S, r): return np.ones_like(r)
    def toxy(s, S, r, ds, dr): return ds, dr
    def weight(s, S, r):
        u, du = step01((abs(S)-(s.Lx-s.B))/s.B, s.kind); v, dv = step01((abs(r)-(s.Ly-s.B))/s.B, s.kind); return u*v, du*v*np.sign(S)/s.B, u*dv*np.sign(r)/s.B
    def holds(s, X, Y): return (abs(X) < s.Lx) & (abs(Y) < s.Ly)
    def depth(s, X, Y): return np.maximum(abs(X)-(s.Lx-s.B), abs(Y)-(s.Ly-s.B))
    def outside(s, X, Y): return (abs(X) > s.Lx-s.B/2) | (abs(Y) > s.Ly-s.B/2)
    def inzone(s, S, r): e = 1e-9; return (abs(S) > s.Lx-s.B-e) | (abs(r) > s.Ly-s.B-e)
class Star(Body):
    """any outline of straight sides seen whole from its middle: rays from the outline to a circle of radius D; the map is continuous, its slopes jump on the rays. Ray coordinate: column number + place in it; along the ray t = 0 (outline) to 1"""
    ring = True
    def __init__(s, P, H, first=.005, grow=2., deep=.4, band=1.5, kind='quin', rat=1.):
        P = np.asarray(P, float); Q = np.roll(P, -1, 0); k = P[:, 0]*Q[:, 1]-P[:, 1]*Q[:, 0]; s.area = k.sum()/2; P = P-((P+Q)*k[:, None]).sum(0)/(6*s.area); Q = np.roll(P, -1, 0); far = np.hypot(*P.T).max(); s.D = far+deep+band*H; s.kind = kind; L = []
        for a, b in zip(P, Q): l = np.hypot(*(b-a)); z = grade(l/2, first, grow, H*rat*far/s.D)/l; z = np.r_[z, 1-z[::-1][1:]]; L.append(a+(b-a)*z[:-1, None])
        s.V = np.concatenate(L); s.n = s.ns = len(s.V); s.sl = np.arange(s.ns+1.); s.k = s.D/np.hypot(*s.V.T)-1; s.W = np.roll(s.V, -1, 0); s.kw = np.roll(s.k, -1); lo = np.hypot(*s.V.T).min(); s.tf = 1-band*H/(s.D-far); m = max(int(math.ceil((1-s.tf)*(s.D-lo)/(H*rat)-.35)), 1)
        s.rl = np.r_[grade(s.tf, first/(s.D-lo), grow, H*rat/(s.D-lo)), s.tf+(1-s.tf)*np.arange(1, m+1)/m]; s.nr = len(s.rl)-1; s.there = np.ones((s.ns, s.nr), bool); s.fade = np.zeros_like(s.there); s.fade[:, -m:] = 1; f = np.zeros((2*s.ns, 2*s.nr+1), bool); f[:, 0] = 1; s.surf = f.ravel(); s.gone = np.zeros_like(s.surf); s.far = far; s.ang = np.unwrap(np.arctan2(s.V[:, 1], s.V[:, 0])); s.H = H
        q = np.roll(P, -1, 0); s.J = float(((P*P).sum(1)+(P*q).sum(1)+(q*q).sum(1))@(P[:, 0]*q[:, 1]-P[:, 1]*q[:, 0]))/12
    def rows(s, e): return [(s.rl[j], s.rl[j+1], j) for j in range(s.nr) if s.fade[0, j]]+[(1., 1+1.6*e/(s.D-s.far), -1)]
    def srange(s, e): return s.sl
    def cell(s, S): return np.clip(np.floor(S).astype(int), 0, s.ns-1)
    def wrap(s, S): return np.mod(S, s.ns)
    def parts(s, S): i = s.cell(S); z = (S-i)[..., None]; a, b = s.V[i], s.W[i]; ka, kb = s.k[i][..., None], s.kw[i][..., None]; return a+z*(b-a), a*ka*(1-z)+b*kb*z, b-a, b*kb-a*ka       # foot, way out, and their slopes along the outline
    def xy(s, S, r): p, d, _, _ = s.parts(S); X = p+r[..., None]*d; return X[..., 0], X[..., 1]
    def _J(s, S, r): p, d, dp, dd = s.parts(S); return dp+r[..., None]*dd, d
    def jac(s, S, r): a, d = s._J(S, r); return abs(a[..., 0]*d[..., 1]-a[..., 1]*d[..., 0])
    def toxy(s, S, r, ds, dr): a, d = s._J(S, r); q = (a[..., 0]*d[..., 1]-a[..., 1]*d[..., 0])[..., None]; return (d[..., 1:]*ds-a[..., 1:]*dr)/q, (a[..., :1]*dr-d[..., :1]*ds)/q
    def lines(s, S, dx, dy, th):
        p, d, _, _ = s.parts(S); c, n = math.cos(th), math.sin(th); o = []
        for g, u, v in ((dx, c, -n), (dy, n, c)):
            a, b = (u*p[..., 0]+v*p[..., 1])[..., None], (u*d[..., 0]+v*d[..., 1])[..., None]
            with np.errstate(divide='ignore', invalid='ignore'): o.append(np.where(abs(b) > 1e-14, (g-a)/b, 1e9))
        return np.concatenate(o, -1)
    def cross(s, r, dx, dy, th):
        c, n = math.cos(th), math.sin(th); A, B = s.V*(1+r*s.k[:, None]), s.W*(1+r*s.kw[:, None]); o = []
        for g, u, v in ((dx, c, -n), (dy, n, c)):
            a, b = u*A[:, 0]+v*A[:, 1], u*B[:, 0]+v*B[:, 1]
            with np.errstate(divide='ignore', invalid='ignore'): z = (g[:, None]-a)/(b-a)
            pa = u*s.V[:, 0]*s.k+v*s.V[:, 1]*s.k; pb = u*s.W[:, 0]*s.kw+v*s.W[:, 1]*s.kw; y = pa/(pa-pb)      # rays parallel to the line: their meeting jumps from one end to the other
            i, j = np.nonzero((z >= 0) & (z <= 1)); o.append(j+z[i, j]); i = np.nonzero((y >= 0) & (y <= 1))[0]; o.append(i+y[i])
        return np.concatenate(o)
    def back(s, X, Y):
        a = np.mod(np.arctan2(Y, X)-s.ang[0], 2*PI)+s.ang[0]; i = np.clip(np.searchsorted(s.ang, a, 'right')-1, 0, s.ns-1); p, q = s.V[i], s.W[i]; det = p[..., 0]*q[..., 1]-p[..., 1]*q[..., 0]; u = (X*q[..., 1]-Y*q[..., 0])/det; v = (p[..., 0]*Y-p[..., 1]*X)/det; A, B = s.k[i], s.kw[i]; c = 1-u-v; b = A+B-u*B-v*A; t = -2*c/(b+np.sqrt(np.maximum(b*b-4*A*B*c, 0))); return i+np.clip(v/(1+t*B), 0, 1-1e-12), t
    def weight(s, S, r): w, d = step01((r-s.tf)/(1-s.tf), s.kind); z = np.zeros(S.shape+(1,)); a, b = s.toxy(S, r, z, z+1); d = d/(1-s.tf); return w, d*a[..., 0], d*b[..., 0]
    def outside(s, X, Y): return s.back(X, Y)[1] > (1+s.tf)/2
    def inzone(s, S, r): return np.ones(len(np.atleast_1d(S)), bool)
    def holds(s, S, r): return r < 1
    def depth(s, X, Y): return (s.back(X, Y)[1]-s.tf)*(s.D-s.far)
class Pts:                                         # a set of patches: body cell (bi, bj) or -1, room cell (ix, iy) or -1, points in both frames, weights
    def __init__(s, bi, bj, ix, iy, S, r, x, y, w): s.bi, s.bj, s.ix, s.iy, s.S, s.r, s.x, s.y, s.w = bi, bj, ix, iy, S, r, x, y, w
def pieces(bd, room, pose, nq=7, cut=True):
    """[both-or-rim patches, body patches, room patches]. cut=False: the body cells' own points (the control that must fail)"""
    cx, cy, th = pose; g, gw = gauss(nq); H = room.H; e = 1.4143*H; c, n = math.cos(th), math.sin(th); out = []
    ex, ey = (bd.D, bd.D) if bd.ring else (abs(c)*bd.Lx+abs(n)*bd.Ly, abs(n)*bd.Lx+abs(c)*bd.Ly); assert room.xl[0] <= cx-ex and cx+ex <= room.xl[-1] and room.yl[0] <= cy-ey and cy+ey <= room.yl[-1], "the body's grid passes a wall"
    dx, dy = room.xl-cx, room.yl-cy; big = 2.5*(max(getattr(bd, 'Lx', 0), getattr(bd, 'Ly', 0), getattr(bd, 'D', 0))+e); dx, dy = dx[abs(dx) < big], dy[abs(dy) < big]
    NX, NY = [z.ravel() for z in np.meshgrid(dx, dy)]; NS, NR = bd.back(c*NX+n*NY, -n*NX+c*NY); NS = bd.wrap(NS); sr = bd.srange(e); acc = []
    for r0, r1, j in bd.rows(e):
        k = (NR > r0) & (NR < r1) & bd.inzone(NS, NR); br = [sr, NS[k]]
        for r in (r0, r1): q = bd.wrap(bd.cross(r, dx, dy, th)); br.append(q[bd.inzone(q, np.full(len(q), r))])
        b = np.concatenate(br) if cut else np.asarray(sr); b = np.sort(b[(b >= sr[0]) & (b <= sr[-1])]); w = np.diff(b); k = w > 1e-13; b0, w = b[:-1][k], w[k]; i = bd.cell(b0+w/2)
        k = (bd.fade[i, j] & (i >= 0)) if j >= 0 else np.ones(len(i), bool); k = k | (i < 0); b0, w, i = b0[k], w[k], i[k]
        if not len(i): continue
        S = b0[:, None]+w[:, None]*g; L = np.clip(bd.lines(S, dx, dy, th), r0, r1) if cut else np.zeros(S.shape+(0,)); one = np.ones(S.shape+(1,)); L = np.sort(np.concatenate([r0*one, L, r1*one], -1), -1); d = np.diff(L, axis=-1); a, m = np.nonzero(d.max(1) > 1e-13)
        lo, d = L[a, :, m], d[a, :, m]; r = lo[..., None]+d[..., None]*g; SS = np.broadcast_to(S[a][..., None], r.shape); W = gw[:, None]*gw*w[a][:, None, None]*d[..., None]*bd.jac(SS, r); N = len(a); acc.append((i[a], np.full(N, j), SS.reshape(N, -1), r.reshape(N, -1), W.reshape(N, -1)))
    i, j, S, r, W = [np.concatenate(z) for z in zip(*acc)]; j = np.where(i < 0, -1, j); i = np.where(j < 0, -1, i)
    X, Y = bd.xy(S, r); x, y = cx+c*X-n*Y, cy+n*X+c*Y; ix, iy = [np.floor((z.mean(1)-o)/H).astype(int) for z, o in ((x, room.x0), (y, room.y0))]
    if not cut:                                    # own points: every point its own patch
        nn = S.shape[1]; i, j = np.repeat(i, nn), np.repeat(j, nn); S, r, W, x, y = [z.reshape(-1, 1) for z in (S, r, W, x, y)]; ix, iy = np.floor((x[:, 0]-room.x0)/H).astype(int), np.floor((y[:, 0]-room.y0)/H).astype(int)
    ok = (ix >= 0) & (ix < room.nx) & (iy >= 0) & (iy < room.ny); assert ok[i >= 0].all(), 'fade reaches the wall'
    T = np.zeros((room.nx, room.ny), bool); f = i >= 0; T[ix[f], iy[f]] = 1
    if cut: k = f | (ok & T[np.clip(ix, 0, room.nx-1), np.clip(iy, 0, room.ny-1)]); bo = f[k]; P = [z[k] for z in (i, j, ix, iy, S, r, x, y, W)]
    else: P = [z[f] for z in (i, j, ix, iy, S, r, x, y, W)]; bo = np.ones(f.sum(), bool)
    out += [Pts(*[z[bo] for z in P]), Pts(*[z[~bo] for z in P])]
    i, j = np.nonzero(bd.there & ~bd.fade); hs, hr = np.diff(bd.sl)[i], np.diff(bd.rl)[j]; S = (bd.sl[i][:, None, None]+hs[:, None, None]*g[:, None]+0*g).reshape(len(i), -1); r = (bd.rl[j][:, None, None]+hr[:, None, None]*g+0*g[:, None]).reshape(len(i), -1)
    W = (gw[:, None]*gw).ravel()*(hs*hr)[:, None]*bd.jac(S, r); X, Y = bd.xy(S, r); out.append(Pts(i, j, None, None, S, r, cx+c*X-n*Y, cy+n*X+c*Y, W))
    xm, ym = np.meshgrid(room.xl[:-1]+H/2-cx, room.yl[:-1]+H/2-cy, indexing='ij'); X, Y = c*xm+n*ym, -n*xm+c*ym
    fr = ~T & bd.outside(X, Y); ix, iy = np.nonzero(fr); g3, w3 = gauss(4); x = (room.xl[ix][:, None, None]+H*g3[:, None]+0*g3).reshape(len(ix), -1); y = (room.yl[iy][:, None, None]+H*g3+0*g3[:, None]).reshape(len(ix), -1)
    if not cut:                                    # rim cells whole, points inside the fade left out
        a, b = np.nonzero(T); g9, w9 = gauss(9); xx = (room.xl[a][:, None, None]+H*g9[:, None]+0*g9).ravel(); yy = (room.yl[b][:, None, None]+H*g9+0*g9[:, None]).ravel(); a, b = np.repeat(a, 81), np.repeat(b, 81); X, Y = c*(xx-cx)+n*(yy-cy), -n*(xx-cx)+c*(yy-cy)
        k = (np.hypot(X, Y) > bd.D) if bd.ring else (abs(X) > bd.Lx) | (abs(Y) > bd.Ly); k &= bd.outside(X, Y); out[1] = Pts(-np.ones(k.sum(), int), -np.ones(k.sum(), int), a[k], b[k], None, None, xx[k][:, None], yy[k][:, None], np.tile((w9[:, None]*w9).ravel()*H*H, len(T[T]))[k][:, None])
    out.append(Pts(None, None, ix, iy, None, None, x, y, np.broadcast_to((w3[:, None]*w3).ravel()*H*H, x.shape))); return out
class Tab:                                         # functions at the points of one set of patches: global ids, values, slopes in room axes. k = 2 with lifts (velocity), 1 (pressure), 'dg' linear and jumping
    def __init__(t, P, bd, room, pose, k, lifts=True, rider=None):
        cx, cy, th = pose; c, n = math.cos(th), math.sin(th); ID, V, X, Y, T = [], [], [], [], []; nb = bd.size(k) if k != 'dg' else 3*bd.ns*bd.nr; nl = 3 if lifts else 0; hasb = P.bi is not None and P.S is not None and (len(P.bi) == 0 or P.bi[0] >= 0); hasr = P.ix is not None
        if hasb: w, wX, wY = bd.weight(P.S, P.r); wx, wy = c*wX-n*wY, n*wX+c*wY
        else: w, wx, wy = np.zeros_like(P.x), np.zeros_like(P.x), np.zeros_like(P.x)
        def tens(a, b, da, db, ha, hb):
            if k == 'dg': o = np.ones_like(a); z = 0*o; return np.stack([o, a-.5, b-.5], -1), np.stack([z, o/ha, z], -1), np.stack([z, z, o/hb], -1)
            A, DA = bern(a, k); B, DB = bern(b, k); s = a.shape+(-1,); f = lambda p, q: (p[..., :, None]*q[..., None, :]).reshape(s); return f(A, B), f(DA, B)/ha[..., None], f(A, DB)/hb[..., None]
        ho = rider is not None
        if ho: om = rider(P.x, P.y); ow = om[0]*wx+om[1]*wy
        if hasb:
            hs, hr = np.diff(bd.sl)[P.bi][:, None], np.diff(bd.rl)[P.bj][:, None]; v, ds, dr = tens((P.S-bd.sl[P.bi][:, None])/hs, (P.r-bd.rl[P.bj][:, None])/hr, 0, 0, hs+0*P.S, hr+0*P.S); gX, gY = bd.toxy(P.S, P.r, ds, dr); gx, gy = c*gX-n*gY, n*gX+c*gY
            ID.append(bd.ids(P.bi, P.bj, k) if k != 'dg' else 3*(P.bi*bd.nr+P.bj)[:, None]+np.arange(3)); W = w[..., None]; V.append(W*v); X.append(W*gx+v*wx[..., None]); Y.append(W*gy+v*wy[..., None])
            if ho: T.append(-(om[0][..., None]*X[-1]+om[1][..., None]*Y[-1]))
            if lifts:
                a, b = P.x-cx, P.y-cy; ID.append(np.tile(nb+np.arange(3), (len(P.bi), 1))); V.append(np.stack([w, w*a, w*b], -1)); X.append(np.stack([wx, wx*a+w, wx*b], -1)); Y.append(np.stack([wy, wy*a, wy*b+w], -1))
                if ho: v0 = rider(cx, cy); T.append(np.stack([-ow, -ow*a-w*v0[0], -ow*b-w*v0[1]], -1))
        if hasr:
            h = np.full_like(P.x, room.H); v, gx, gy = tens((P.x-room.xl[P.ix][:, None])/room.H, (P.y-room.yl[P.iy][:, None])/room.H, 0, 0, h, h); W = (1-w)[..., None]; ID.append(nb+nl+(room.ids(P.ix, P.iy, k) if k != 'dg' else 3*(P.ix*room.ny+P.iy)[:, None]+np.arange(3)))
            V.append(W*v); X.append(W*gx-v*wx[..., None]); Y.append(W*gy-v*wy[..., None])
            if ho: T.append(v*ow[..., None])
        t.id = np.concatenate(ID, 1); t.V, t.X, t.Y = [np.concatenate(z, -1) for z in (V, X, Y)]; t.T = np.concatenate(T, -1) if ho else None; t.w = P.w; t.P = P        # T: rate at a fixed place of a function whose coefficient stands still
def nfun(bd, room, k, lifts=True): return (3*bd.ns*bd.nr+3*room.nx*room.ny) if k == 'dg' else bd.size(k)+(3 if lifts else 0)+room.size(k)
def summed(L, m, n):                               # L: [(row ids, col ids, local matrices)]
    I = np.concatenate([np.repeat(a, b.shape[1], 1).ravel() for a, b, _ in L]); J = np.concatenate([np.tile(b, (1, a.shape[1])).ravel() for a, b, _ in L]); return sp.csr_matrix((np.concatenate([z.ravel() for *_, z in L]), (I, J)), shape=(m, n))
def gram(A, B, w): return np.matmul(np.swapaxes(A*w[..., None], 1, 2), B)
def weak(tabs, f, g, m, n, tq=None): return summed([(p.id, t.id, gram(getattr(p, f), getattr(t, g), t.w)) for p, t in zip(tq or tabs, tabs) if len(t.id)], m, n)
class Mats:
    """at one pose: mass M, slopes Kxx, Kxy (test d/dx, trial d/dy), Kyy, volume Dx, Dy (pressure rows), pressure mass Q; all on scalar functions"""
    def __init__(s, bd, room, pose, kp=1, nq=7, cut=True, pres=True):
        s.P = pieces(bd, room, pose, nq, cut); s.pose, s.bd, s.room = pose, bd, room; N = s.N = nfun(bd, room, 2); s.t = [Tab(P, bd, room, pose, 2) for P in s.P]; w = lambda f, g: weak(s.t, f, g, N, N); s.M, s.Kxx, s.Kxy, s.Kyy = w('V', 'V'), w('X', 'X'), w('X', 'Y'), w('Y', 'Y')
        s.nb = bd.size(2); s.fixed = np.r_[bd.surf | bd.gone, np.ones(3, bool), room.wall()]; s.on = s.M.diagonal() > 0; s.free = s.on & ~s.fixed; s.npts = sum(P.x.size for P in s.P); s.npc = len(s.P[0].x)+len(s.P[1].x)
        if pres:
            m = s.m = nfun(bd, room, kp, False); tq = [Tab(P, bd, room, pose, kp, False) for P in s.P]; s.tq = tq; s.Dx, s.Dy = [weak(s.t, 'V', g, m, N, tq) for g in 'XY']; s.Q = weak(tq, 'V', 'V', m, m); s.ponn = s.Q.diagonal() > 0
        s.rig = sp.csr_matrix(([1., 1., -1., 1.], ([s.nb, N+s.nb, s.nb+2, N+s.nb+1], [0, 1, 2, 2])), shape=(2*N, 3))
    def visc(s, mu=1.): return mu*sp.bmat([[2*s.Kxx+s.Kyy, s.Kxy.T], [s.Kxy, s.Kxx+2*s.Kyy]], 'csr')
    def lap(s): return sp.block_diag([s.Kxx+s.Kyy]*2, 'csr')
    def mass(s): return sp.block_diag([s.M]*2, 'csr')
    def div(s): return sp.hstack([s.Dx, s.Dy], 'csr')
class Saddle:                                      # [A B'; B -eps Q] with rounds that take eps out. Scaled by the diagonals
    def __init__(s, A, B, Q, eps=1e-8):
        import pypardiso; s.sol = pypardiso.PyPardisoSolver(mtype=11); d = 1/np.sqrt(A.diagonal()); e = 1/np.sqrt(Q.diagonal()); Dd, De = sp.diags(d), sp.diags(e); s.A, s.Q = Dd@A@Dd, De@Q@De; b = abs(De@B@Dd).max(); s.e = e/b; De = sp.diags(s.e); s.B = De@B@Dd; s.d, s.eps, s.nv = d, eps, len(d)
        s.K = sp.bmat([[s.A, s.B.T], [s.B, -eps*s.Q]], 'csr'); s.K.sort_indices(); s.sol.factorize(s.K)
    again = 0
    def raw(s, r): return s.sol.solve(s.K, r)
    def __call__(s, f, g, tol=1e-12, most=30):
        z = np.zeros(len(s.d)+len(s.e)); F, G = f*s.d, g*s.e; h = []
        for i in range(most):
            r = np.r_[F-s.A@z[:s.nv]-s.B.T@z[s.nv:], G-s.B@z[:s.nv]]; c = s.raw(r); z += c; h.append(np.linalg.norm(c[:s.nv])/max(np.linalg.norm(z[:s.nv]), 1e-300))
            if h[-1] < tol or (i > 2 and h[-1] > .5*h[-2] and h[-1] < 1e-8): break
        F2 = np.r_[F, G]; bad = lambda z: np.linalg.norm(F2-np.r_[s.A@z[:s.nv]+s.B.T@z[s.nv:], s.B@z[:s.nv]])/max(np.linalg.norm(F2), 1e-300)
        s.res = bad(z)
        if not s.res < 1e-9:                       # the fast solver doesn't pivot between blocks and can fail without a word: once more with pivoting
            import scipy.sparse.linalg as sla; lu = sla.splu(s.K.tocsc()); z = lu.solve(F2)
            for _ in range(60):
                z += lu.solve(F2-np.r_[s.A@z[:s.nv]+s.B.T@z[s.nv:], s.B@z[:s.nv]])
                if bad(z) < 1e-10: break
            s.res = bad(z); Saddle.again += 1; assert s.res < 1e-7, 'solve failed %g' % s.res
        s.rounds = i+1; s.last = h[-1]; return z[:s.nv]*s.d, z[s.nv:]*s.e
    def close(s): s.sol.free_memory(everything=True)
def pairconst(m, k=4):                             # smallest constants of the volume pair, |grad v| norm, all walls and the body held
    import scipy.sparse.linalg as sla; f = np.r_[m.free, m.free]; A = m.lap()[f][:, f]; B = m.div()[m.ponn][:, f]; Q = m.Q[m.ponn][:, m.ponn]; S = Saddle(A, B, Q, 1e-2); b = (S.e*np.sqrt(Q.diagonal()))[0]; q = len(S.e)      # scaled: B S^-1 B' p = lam b^2 Q p
    op = sla.LinearOperator((q, q), matvec=lambda v: -S.raw(np.r_[np.zeros(S.nv), np.asarray(v).ravel()])[S.nv:], dtype=float); lam = sla.eigsh(S.Q, k=min(k, q-1), M=S.Q, sigma=-S.eps, OPinv=op, which='LM', return_eigenvectors=False, tol=1e-9); S.close(); lam = np.sort(lam)/b**2; return np.sqrt(np.maximum(lam, 0))
def coef(room, f):                                 # Bernstein coefficients of the quadratic through f at the nodes, room functions
    H = room.H; x = np.sort(np.r_[room.xl, room.xl[:-1]+H/2]); y = np.sort(np.r_[room.yl, room.yl[:-1]+H/2]); X, Y = np.meshgrid(x, y, indexing='ij'); U = f(X.ravel(), Y.ravel()); out = []
    for u in U: u = u.reshape(X.shape).copy(); u[1::2] = 2*u[1::2]-(u[:-1:2]+u[2::2])/2; u[:, 1::2] = 2*u[:, 1::2]-(u[:, :-1:2]+u[:, 2::2])/2; out.append(u.ravel())
    return out
