"""Integration points in the plane from the lengths the functions declare, and a second reading of the solved flow at other points.
A function here is polynomial x analytic pieces. Gauss with n points on a stretch L misses  rho^(q-2n),  log rho = asinh(2 r/L), r = way to the nearest singular place (a corner), q = degree of the polynomial part;
for a layer exp(-b y):  (bL)^(2n+1) (n!)^4 / ((2n+1) (2n)!^3) exp(-b y0).  One number eps: each piece takes the least n that keeps both under eps; pieces shrink to a corner down to sqrt(eps) of the free width."""
import math, numpy as np, leanb as L
from numba import njit
base = L.quad
@njit(cache=True)
def cutup(T0, V, lam, seg, sgn, lay, fac):
    """leanb.split and one line more: a piece behind a side (the far face of a thin body) is thin against its way to that side"""
    floor = lam.min(); st = [T0[i].copy() for i in range(len(T0))]; out = []; tiny = 0
    while len(st):
        z = st.pop(); x0, x1, a, b, c, d = z[0], z[1], z[2], z[3], z[4], z[5]; xm = .5*(x0+x1); hy = (c+d*xm)-(a+b*xm); sx = (x1-x0)*math.sqrt(1+max(b*b, d*d)); sl = min(abs(b), abs(d)) if b*d > 0 else 0.; sy = hy/math.sqrt(1+sl*sl); wx = wy = 0.
        for i in range(len(V)):
            r = fac*max(L._tile_v(x0, x1, a, b, c, d, V[i, 0], V[i, 1]), lam[i]); wx = max(wx, sx/r); wy = max(wy, sy/r)
        P = ((x0, a+b*x0), (x1, a+b*x1), (x0, c+d*x0), (x1, c+d*x1))
        for e in range(len(seg)):
            ax, ay, bx, by = seg[e]; l = math.hypot(bx-ax, by-ay); nx, ny = -(by-ay)/l*sgn[e], (bx-ax)/l*sgn[e]; lo = 1e300; hi = -1e300; r = 1e300
            for x, y in P: q = (x-ax)*nx+(y-ay)*ny; lo = min(lo, q); hi = max(hi, q); r = min(r, L._pq(x, y, ax, ay, bx, by))
            if hi <= 1e-12*l:
                r = max(r, floor)
                if hi-lo > fac*r:
                    k = (hi-lo)/(fac*r); ex = abs((x1-x0)*(nx+.5*(b+d)*ny)); ey = abs(hy*ny)
                    if ex > ey: wx = max(wx, k)
                    else: wy = max(wy, k)
                continue
            r = min(r, L._tile_v(x0, x1, a, b, c, d, ax, ay), L._tile_v(x0, x1, a, b, c, d, bx, by))
            if hi-lo > 3*lay+fac*r:
                k = (hi-lo)/(3*lay+fac*r); ex = abs((x1-x0)*(nx+.5*(b+d)*ny)); ey = abs(hy*ny)
                if ex > ey: wx = max(wx, k)
                else: wy = max(wy, k)
        if max(wx, wy) <= 1 or len(z) > 6 and z[6] > 60: out.append(z); continue
        if wx > wy:
            for p, q in ((x0, xm), (xm, x1)): w = z.copy(); w[0] = p; w[1] = q; w[6] += 1; st.append(w)
        else: w = z.copy(); w[4] = .5*(a+c); w[5] = .5*(b+d); w[6] += 1; st.append(w); w = z.copy(); w[2] = .5*(a+c); w[3] = .5*(b+d); w[6] += 1; st.append(w)
    o = np.zeros((len(out), 6))
    for i in range(len(out)): o[i] = out[i][:6]
    return o
@njit(cache=True)
def _need(T, V, lam, seg, sgn, bs, le, q, n0, nmax):
    floor = lam.min(); N = np.zeros((len(T), 2)); lg = np.zeros(4*nmax+4)
    for i in range(2, len(lg)): lg[i] = lg[i-1]+math.log(i)
    for t in range(len(T)):
        x0, x1, a, b, c, d = T[t]; xm = .5*(x0+x1); hy = (c+d*xm)-(a+b*xm); sx = (x1-x0)*math.sqrt(1+max(b*b, d*d)); sl = min(abs(b), abs(d)) if b*d > 0 else 0.; sy = hy/math.sqrt(1+sl*sl); b0 = max(q/2, n0[t]); m = [b0+.5, b0+.5]
        for i in range(len(V)):
            r = max(L._tile_v(x0, x1, a, b, c, d, V[i, 0], V[i, 1]), lam[i])
            for k, s in ((0, sx), (1, sy)): m[k] = max(m[k], b0+le/(2*math.asinh(2*r/s)))
        for e in range(len(seg)):
            ax, ay, bx, by = seg[e]; l = math.hypot(bx-ax, by-ay); nx, ny = -(by-ay)/l*sgn[e], (bx-ax)/l*sgn[e]; lo = 1e300; hi = -1e300
            for x, y in ((x0, a+b*x0), (x1, a+b*x1), (x0, c+d*x0), (x1, c+d*x1)): z = (x-ax)*nx+(y-ay)*ny; lo = min(lo, z); hi = max(hi, z)
            if hi <= 1e-12*l:                                                  # behind this side: the smooth distance has a break of its own scale, the thickness
                r = 1e300
                for x, y in ((x0, a+b*x0), (x1, a+b*x1), (x0, c+d*x0), (x1, c+d*x1)): r = min(r, L._pq(x, y, ax, ay, bx, by))
                r = max(min(r, L._tile_v(x0, x1, a, b, c, d, ax, ay), L._tile_v(x0, x1, a, b, c, d, bx, by)), floor)
                for k, ex in ((0, abs((x1-x0)*(nx+.5*(b+d)*ny))), (1, abs(hy*ny))):
                    if ex > 1e-9: m[k] = max(m[k], b0+le/(2*math.asinh(2*r/ex)))
                continue
            lo = max(lo, 0.)
            for k, ex in ((0, abs((x1-x0)*(nx+.5*(b+d)*ny))), (1, abs(hy*ny))):
                for bb in bs:
                    if ex*bb < 1e-3: continue
                    n = int(m[k]+.999999)
                    while n < nmax and (2*n+1)*math.log(bb*ex)+4*lg[n]-math.log(2*n+1)-3*lg[2*n]-bb*lo > -le: n += 1
                    m[k] = max(m[k], float(n))
        for k in (0, 1): N[t, k] = min(nmax, math.ceil(m[k]-1e-9))
    return N
def count(T, off, h, alive, rows=2):
    """least n for every piece so that the readings in its lattice cell are at least as many as the functions alive there (same n in all pieces of a cell). alive(X, cell) -> number"""
    c = np.stack([.5*(T[:, 0]+T[:, 1]), .5*(T[:, 2]+T[:, 4])+.25*(T[:, 3]+T[:, 5])*(T[:, 0]+T[:, 1])], 1); q = [np.stack([T[:, i], T[:, j]+T[:, j+1]*T[:, i]], 1) for i in (0, 1) for j in (2, 4)]; n0 = np.zeros(len(T)); I = np.floor((c-off)/h).astype(int)
    for g in L.groups(I): n0[g] = math.sqrt(alive(np.concatenate([c[g]]+[c[g]+.98*(p[g]-c[g]) for p in q]), I[g[0]])/(rows*len(g)))
    return n0
def tiles(P, off, h, lay, small, fac, back=True):
    """pieces of leanb.quad (same arithmetic): its own function asked with one point a piece would lose the outline, so cut here"""
    keep = {}; s = L.split
    def catch(*a): keep['T'] = (cutup if back else s)(*a); return keep['T']
    L.split = catch
    try: base(P, off, h, lay, 1, small, fac)
    finally: L.split = s
    return keep['T']
G = {}
def gauss(n):
    if n not in G: g, w = np.polynomial.legendre.leggauss(n); G[n] = ((g+1)/2, w/2)
    return G[n]
def place(T, N, off, h):
    """points of all pieces: X, W, lattice cell, piece"""
    X, W, J = [], [], []
    for nx, ny in np.unique(N, axis=0).astype(int):
        i = np.flatnonzero((N[:, 0] == nx) & (N[:, 1] == ny)); t = T[i]; g, w = gauss(nx); k, v = gauss(ny); x = t[:, 0, None]+(t[:, 1]-t[:, 0])[:, None]*g; a = t[:, 2, None]+t[:, 3, None]*x; b = t[:, 4, None]+t[:, 5, None]*x
        X.append(np.stack([np.repeat(x[:, :, None], ny, 2), a[:, :, None]+(b-a)[:, :, None]*k], -1).reshape(-1, 2)); W.append(((t[:, 1]-t[:, 0])[:, None, None]*w[:, None]*v*(b-a)[:, :, None]).ravel()); J.append(np.repeat(i, nx*ny))
    X, W, J = np.concatenate(X), np.concatenate(W), np.concatenate(J); k = W > 0; X, W, J = X[k], W[k], J[k]
    return X, W, np.floor((X-off)/h).astype(int), J
class Rule:
    """stands in for leanb.quad. eps: rule by lengths; eps None: n points everywhere (as before)"""
    def __init__(s, eps=1e-3, n=12, Ls=None, q=8., small=None, fac=1., nmax=40, count=None, reach=2.): s.count, s.reach = count, reach; s.eps, s.n, s.Ls, s.q, s.fac, s.nmax = eps, n, Ls, q, fac, nmax; s.small = small if small else (.05 if eps is None else math.sqrt(eps))
    def __call__(s, P, off, h, lay, nq=0, small=0, fac=0):
        s.P = P; s.T = T = tiles(P, off, h, lay, s.small, s.fac, s.eps is not None); s.off, s.h = off, h
        if s.eps is None: s.N = np.full((len(T), 2), s.n)
        else: V, lam = L.corners(P, h, s.small); seg, cur, sgn = L.sides(P); bs = 2/np.array(s.Ls if s.Ls is not None else [lay]); s.N = _need(T, V, lam, seg, sgn, bs, math.log(1/s.eps), s.q, count(T, off, h, alive(P, s.Ls, h, s.reach) if s.count == 'auto' else s.count) if s.count else np.zeros(len(T)), s.nmax)
        X, W, I, s.J = place(T, s.N, off, h); return X, W, I
def second(S, rule, C, add=1, w=None, load=None):
    """the solved flows C (columns) read again with `add` more points a direction in every piece (Gauss sets of n and n+1 interlace). -> pieces x columns x columns of 2 D:D + a|u|^2 (minus a w.u twice when load is given), and the same at the solve's own points"""
    o = []
    for N in (rule.N, rule.N+add):
        X, W, I, J = place(rule.T, N, rule.off, rule.h); m = C.shape[1]; E = np.zeros((len(rule.T), m, m)); r = np.zeros((len(rule.T), m)); c0 = np.zeros(len(rule.T))
        for g in L.groups(I):
            c = C[S.index(I[g[0]])]
            for u in range(0, len(g), 4000):
                q = g[u:u+4000]; T = S.rows(X[q], I[g[0]], True); Z = np.einsum('dpn,nm->dpm', T, c); v = W[q]; e = np.einsum('dpm,dpk,p->pmk', Z[2:], Z[2:], v)
                if S.a: e += S.a*np.einsum('dpm,dpk,p->pmk', Z[:2], Z[:2], v)
                np.add.at(E, J[q], e)
                if w is not None: y = w(X[q]); np.add.at(r, J[q], S.a*np.einsum('pd,dpm,p->pm', y, Z[:2], v)); np.add.at(c0, J[q], .5*S.a*v*(y**2).sum(1))
        o.append((E, r, c0, len(W)))
    return o

def force_error(S, rule, Z, C, w=None, add=1):
    """what the forces miss by the points: Z unit motions' flows (columns), C the solved flow; force i is stationary, so its miss is z_i'(dK C - dr) (first order). -> forces' estimate, own balance"""
    (E1, r1, c1, n1), (E2, r2, c2, n2) = second(S, rule, np.column_stack([Z, C]), add, w); k = Z.shape[1]
    f = [E[:, :k, k].sum(0)-r[:, :k].sum(0) for E, r in ((E1, r1), (E2, r2))]; return f[1]-f[0], np.sqrt(np.abs(np.diag(E1.sum(0))[:k])), float(c2.sum()-c1.sum())
def alive(P, Ls, h, reach=2., gs=1, nk=3):
    """number of functions alive in a lattice cell: 4 a body + 9 splines x shapes (wall factors everywhere, layers within the reach)"""
    seg, cur, _ = L.sides(P); nc = len(P)
    def f(X, ij):
        _, S = L.shapes(X, seg, cur, nc, nk, Ls, reach*h, gs, 1); return 4*(nc-1)+9*int((np.abs(S).sum((0, 2)) > 0).sum())
    return f
