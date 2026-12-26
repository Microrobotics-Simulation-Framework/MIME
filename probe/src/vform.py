"""Velocity form, plane. u = T curl(wall potential) + m (shares x wall speeds + chi x lattice Q2); one volume row a lattice corner on the whole u.
One problem for each connected bit of fluid. Lengths in cells: film flow alone where the local width is under 1, none over 2; lattice factor reaches its open value 2 cells from a wall."""
import numpy as np, numba as nb, scipy.sparse as sp, scipy.sparse.linalg as sla
import iface
from dist import dists, mul, power
OPT = dict(nq=10, nqo=4, k=.35, floor=.02, cut=1, mean=1, nt=6, rings=12, rays=6, reach=2., guard=1e-13, refine=4, disc=128, diff=1., slope=1, edge=1)      # diff, slope, edge: 0 = control arms only (edge=2: the term without its own share)
gl = {n: (lambda a: ((a[0]+1)/2, a[1]/2))(np.polynomial.legendre.leggauss(n)) for n in range(2, 25)}


class J:
    """Taylor numbers to second order: value, x, y, xx, xy, yy (derivatives, not coefficients)"""
    __slots__ = ('a',)
    def __init__(s, *a): s.a = a
    def __add__(s, o): return J(*[p+q for p, q in zip(s.a, o.a)]) if isinstance(o, J) else J(s.a[0]+o, *s.a[1:])
    __radd__ = __add__
    def __neg__(s): return J(*[-p for p in s.a])
    def __sub__(s, o): return s+(-o)
    def __rsub__(s, o): return (-s)+o
    def __mul__(s, o):
        if not isinstance(o, J): return J(*[p*o for p in s.a])
        a, x, y, xx, xy, yy = s.a; b, X, Y, XX, XY, YY = o.a; return J(a*b, a*X+b*x, a*Y+b*y, a*XX+2*x*X+b*xx, a*XY+x*Y+y*X+b*xy, a*YY+2*y*Y+b*yy)
    __rmul__ = __mul__
    def f(s, v, d, e): a, x, y, xx, xy, yy = s.a; return J(v, d*x, d*y, d*xx+e*x*x, d*xy+e*x*y, d*yy+e*y*y)
    def inv(s): r = 1/s.a[0]; return s.f(r, -r*r, 2*r**3)


def clip(P, n, c):
    """the part of P where n.x >= c"""
    if len(P) < 3: return P[:0]
    d = P@n-c
    if (d >= 0).all(): return P
    e = np.roll(d, -1); Q = np.roll(P, -1, 0); out = []
    for i in range(len(P)):
        if d[i] >= 0: out.append(P[i])
        if d[i]*e[i] < 0: out.append(P[i]+(Q[i]-P[i])*(d[i]/(d[i]-e[i])))
    return np.array(out) if len(out) > 2 else P[:0]
def area(P):
    if len(P) < 3: return 0.
    x, y = (P-P[0]).T; return .5*(x@np.roll(y, -1)-y@np.roll(x, -1))
TINY = 1e-15
def outside(R, B, all=False):
    """convex parts of R less the convex polygon B: strips over its sides, wedges at its corners"""
    t = np.roll(B, -1, 0)-B; t = t/np.hypot(*t.T)[:, None]; n = np.stack([t[:, 1], -t[:, 0]], 1); c = (n*B).sum(1); far = (R@n.T-c).min(0)
    if (far >= -1e-14).any() and not all: return [R]
    out = []; N = len(B); hit = (R@n.T-c).max(0) > 1e-14
    if N <= 8:
        for k in range(N):
            j = (k+1) % N
            if hit[k]:
                Q = clip(clip(clip(R, n[k], c[k]), t[k], t[k]@B[k]), -t[k], -t[k]@B[j])
                if area(Q) > TINY: out.append(Q)
            Q = clip(clip(R, t[k], t[k]@B[j]), -t[j], -t[j]@B[j])
            if area(Q) > TINY: out.append(Q)
        return out
    m = B.mean(0); r = B-m; e = np.stack([-r[:, 1], r[:, 0]], 1); f = e@m
    for k in range(N):
        if not hit[k]: continue
        j = (k+1) % N; Q = clip(clip(R, e[k], f[k]), -e[j], -f[j])
        if len(Q) and area(Q := clip(Q, n[k], c[k])) > TINY: out.append(Q)
    return out


def ring(d, others, n0):
    """a disc as a polygon carried by the body; sides halved where the bow of the arc is over .005 of the gap there"""
    c, r = np.array(d[:2]), d[2]; ph = np.arange(n0+1)*2*np.pi/n0; o = []; st = [(ph[i], ph[i+1]) for i in range(n0)][::-1]
    while st:                                                                    # sides touch the circle: no point ever lies in the disc
        a, b = st.pop(); m = (a+b)/2; x = c+r*np.array([np.cos(m), np.sin(m)]); g = min([f(x) for f in others], default=1e9)
        if r*(b-a)**2/8 > .002*max(g, 1e-9) and b-a > 1e-5: st += [(m, b), (a, m)]
        else: o.append(m)
    o = np.array(o); q = np.roll(o, 1); q[0] -= 2*np.pi; m, k = (o+q)/2, r/np.cos((o-q)/2); return c+np.stack([k*np.cos(m), k*np.sin(m)], 1)


class Bit:
    """one connected bit of fluid in one pose: walls as closed curves, obstacles to cut out"""
    def __init__(s, sc, S, key, inn, turn=0.):
        W = sc['wall']; s.curves = []; s.body = []; s.key = key                      # curve 0: the outer one
        if key[0] == 'r': s.outer = np.array(W['rooms'][key[1]], float); s.curves.append(('p', s.outer)); s.body.append(-1)
        else: q = S[key[1]]; s.outer = np.array(q['rim'][key[2]], float); s.curves.append(('p', s.outer)); s.body.append(q['body'])
        for k in inn: q = S[k]; s.curves.append(('d', np.array(q['disc'], float)) if q['disc'] else ('p', np.array(q['rim'][0], float))); s.body.append(q['body'])
        s.body = np.array(s.body); s.ns = len(s.curves); seg, own, circ, cown = [], [], [], []
        for i, (t, p) in enumerate(s.curves):
            if t == 'p': seg.append(np.hstack([p, np.roll(p, -1, 0)])); own += [i]*len(p)
            else: circ.append(p); cown.append(i)
        s.seg = np.vstack(seg); s.own = np.array(own); s.side = np.array([(1. if i == 0 else -1.)*(1. if t == 'd' or area(p) > 0 else -1.) for i, (t, p) in enumerate(s.curves)]); s.circ = np.array(circ, float).reshape(-1, 3); s.cown = np.array(cown, np.int64)
        s.obst = [np.array(b, float) for b in W['blocks']] if key[0] == 'r' else []
        for k, q in enumerate(S):
            if key[0] == 'h' and k == key[1]: s.obst += [np.array(c, float) for c in q['conv']]
            elif k in inn:
                if q['disc']: s.obst.append(ring(q['disc'], [lambda x, g=g, k=k: g(x, k) for g in [s.gap]], OPT['disc']))
                else: s.obst += [np.array(c, float) for c in q['conv']]
        s.obst = [b if area(b) > 0 else b[::-1] for b in s.obst]; C = []                                    # sharp corners with the free room beside them
        for i, (t, p) in enumerate(s.curves):
            if t == 'd': continue
            e = np.roll(p, -1, 0)-p; e = e/np.hypot(*e.T)[:, None]; u = np.roll(e, 1, 0); z = u[:, 0]*e[:, 1]-u[:, 1]*e[:, 0]
            for x, v, v1, v2 in zip(p, z, u, e):
                if abs(v) > .3 and not (i == 0 and v*area(p) > 0): a0, a1 = np.arctan2(v2[1], v2[0]), np.arctan2(-v1[1], -v1[0]); w = (a1-a0) % (2*np.pi); a0, w = (a0, w) if w > np.pi else (a1, 2*np.pi-w); C.append([*x, max(min(s.gapc(x, i), .4), 1e-9), a0, w])      # corners that stick out into the fluid (a room's inside corner is smooth)
        s.C = np.array(C).reshape(-1, 5); s.lo, s.hi = s.outer.min(0), s.outer.max(0)
    def _segd(s, x, seg):
        a, b = seg[:, :2], seg[:, 2:]; e = b-a; t = np.clip(((x-a)*e).sum(1)/(e*e).sum(1), 0, 1); return np.hypot(*(a+t[:, None]*e-x).T).min() if len(seg) else 1e9
    def true(s, x): return min([s._segd(x, s.seg)]+[abs(np.hypot(*(x-c[:2]))-c[2]) for c in s.circ])
    def clear(s, X):
        """plain distance to the nearest wall; a point nearer than 1e-12 is not used: by rounding it may lie in the solid"""
        o = np.full(len(X), 1e9)
        for q in s.seg: a, e = q[:2], q[2:]-q[:2]; t = np.clip((X-a)@e/(e@e), 0, 1); o = np.minimum(o, np.hypot(*(X-a-t[:, None]*e).T))
        for c in s.circ: o = np.minimum(o, abs(np.hypot(X[:, 0]-c[0], X[:, 1]-c[1])-c[2]))
        return o
    def gapc(s, x, i): return min([s._segd(x, s.seg[s.own != i])]+[abs(np.hypot(*(x-c[:2]))-c[2]) for c in s.circ])
    def gap(s, x, k):
        me = [q for q in range(len(s.circ)) if abs(np.hypot(*(x-s.circ[q, :2]))-s.circ[q, 2]) < 1e-9*(1+s.circ[q, 2])]; return min([s._segd(x, s.seg)]+[abs(np.hypot(*(x-c[:2]))-c[2]) for q, c in enumerate(s.circ) if q not in me])
    def dist(s, X): return dists(np.ascontiguousarray(X), s.seg, s.own, s.circ, s.cown, s.ns, s.side, 1)


def width(d3):
    """local width of a film: D = sum(1/d) / sum over pairs 1/(d_a d_b), over cos^2 of half the angle between the two walls (pairs weighed alike). -> value, x, y"""
    n = len(d3); i = [1/np.maximum(np.nan_to_num(c[0]), 1e-100) for c in d3]; S = sum(i); Q = 0.; C = 0.; Sg = [0., 0.]; Qg = [0., 0.]; Cg = [0., 0.]
    g = [[np.nan_to_num(c[1]), np.nan_to_num(c[2])] for c in d3]
    for a in range(n):
        for b in range(a):
            p = i[a]*i[b]; c = -(g[a][0]*g[b][0]+g[a][1]*g[b][1]); Q = Q+p; C = C+p*c
            for k in (0, 1):
                pk = -p*(i[a]*g[a][k]+i[b]*g[b][k]); h = lambda e: ((2*e[3], e[4]) if k == 0 else (e[4], 2*e[5])); A, B = h(d3[a]), h(d3[b]); ck = -(A[0]*g[b][0]+A[1]*g[b][1]+g[a][0]*B[0]+g[a][1]*B[1]); Qg[k] = Qg[k]+pk; Cg[k] = Cg[k]+pk*c+p*ck
    f = np.maximum((1+C/Q)/2, 1e-12); D = S/(Q*f)
    o = [D]; q = np.clip(1+C/Q, 0, 1); o.append(q*q*(3-2*q)); q = 6*q*(1-q); fs = []
    for k in (0, 1): Sk = -sum(q*q*z[k] for q, z in zip(i, g)); fk = .5*(Cg[k]/Q-C*Qg[k]/Q**2); o.insert(1+k, np.where(f > 1e-12, D*(Sk/S-Qg[k]/Q-fk/f), 0.)); fs.append(q*fk*2)
    return o+fs


def share(d, gx, gy, h, slope):
    """T with second derivatives, from the distances and their slopes as Taylor numbers (same rule as width and glob)"""
    i = [q.inv() for q in d]; S = i[0]; Q = C = None
    for a in range(1, len(d)):
        S = S+i[a]
        for b in range(a): p = i[a]*i[b]; c = -(p*(gx[a]*gx[b]+gy[a]*gy[b])); Q = p if Q is None else Q+p; C = c if C is None else C+c
    q = C*Q.inv()+1.; w = S*(Q*q*.5).inv(); ramp = lambda j: (lambda t: j.f(t*t*(3-2*t), 6*t*(1-t), (6-12*t)*((t > 0) & (t < 1))))(np.clip(j.a[0], 0, 1)); T = 1-ramp(w*(1/h)-1.); return (T*ramp(q) if slope else T), S
def spl(z): return np.stack([(1-z)**2/2, .5+z-z*z, z*z/2], 1), np.stack([z-1, 1-2*z, z], 1), np.stack([1+0*z, -2+0*z, 1+0*z], 1)


def halve(P, n):
    a = P@n; c = (a.min()+a.max())/2; return [Q for Q in (clip(P, n, c), clip(P, -n, -c)) if area(Q) > TINY]
def longest(P): e = np.roll(P, -1, 0)-P; L = np.hypot(*e.T); j = int(L.argmax()); return L[j], e[j]/L[j]
def refine(P, C, out, k, h, depth=0):
    L, n = longest(P)
    if len(C) and depth < 40:
        e = np.roll(P, -1, 0)-P; t = np.clip(((C[:, None, :2]-P[None])*e).sum(2)/np.maximum((e*e).sum(1), 1e-300), 0, 1); d = np.hypot(*(P[None]+t[:, :, None]*e-C[:, None, :2]).transpose(2, 0, 1)).min(1)
        if (L > np.maximum(k*d, np.minimum(C[:, 2], OPT['floor']*h))*1.42).any():
            for Q in halve(P, n): refine(Q, C, out, k, h, depth+1)
            return
    out.append(P)


def graded(P, C, h):
    """a convex part cut by lines that move with the body only: nearest sharp corner; rays from it; rings of a fixed count, from its gap (at most floor x h) to 2 h. No choice depends on the lattice, so parts come and go at size nothing"""
    d = ((P[:, None]-C[None, :, :2])**2).sum(2); out = []; J_, m = OPT['rings'], OPT['rays']
    own = [a for a in range(len(C)) if not (d[:, a, None] > d).all(0).any()]
    for a in own:
        c = C[a, :2]; Q = P
        for b in own:
            if b != a and len(Q): n = c-C[b, :2]; Q = clip(Q, n, n@(C[b, :2]+c)/2)
        if len(Q) < 3: continue
        s = min(C[a, 2], OPT['floor']*h); r = np.r_[0, s*(OPT['reach']*h/s)**(np.arange(J_+1)/J_), 1e9]; a0, w = C[a, 3:]; an = np.r_[a0+w*np.arange(m+1)/m, a0+2*np.pi]
        for i in range(m+1):
            t0, t1 = an[i], an[i+1]
            if t1-t0 < 1e-9: continue
            n0, n1 = np.array([-np.sin(t0), np.cos(t0)]), np.array([np.sin(t1), -np.cos(t1)])
            q = clip(clip(Q, n0, n0@c), n1, n1@c)
            if len(q) < 3: continue
            b = np.array([np.cos((t0+t1)/2), np.sin((t0+t1)/2)]); x = (q-c)@b
            for j in range(max(np.searchsorted(r, x.min(), 'right')-1, 0), np.searchsorted(r, x.max())):
                o = clip(clip(q, -b, -b@c-r[j+1]), b, b@c+r[j])
                if len(o) > 2 and area(o) > 1e-10*longest(o)[0]**2: out.append(o)                  # thinner is rounding, not fluid
    return out
def fan(P, n):
    """points of a convex polygon: a triangle from its centre to each side, so a side that comes or goes changes nothing at once"""
    s, w = gl[n]; x, y = (P-P[0]).T; X, Y = np.roll(x, -1), np.roll(y, -1); z = x*Y-X*y; A = z.sum(); c = P[0]+np.array([((x+X)*z).sum(), ((y+Y)*z).sum()])/(3*A) if A > 1e-30 else P.mean(0)
    u, v = P-c, np.roll(P, -1, 0)-c; t = abs(u[:, 0]*v[:, 1]-u[:, 1]*v[:, 0]); e = u[:, None]*(1-s)[None, :, None]+v[:, None]*s[None, :, None]; return (c+s[:, None, None, None]*e[None]).reshape(-1, 2), ((w*s)[:, None, None]*t[None, :, None]*w[None, None]).ravel()


def quad(P, n):
    """points of a convex polygon: four sides at a time from its first corner"""
    if len(P) > 4: a = quad(P[:4], n); b = quad(np.vstack([P[:1], P[3:]]), n); return np.vstack([a[0], b[0]]), np.r_[a[1], b[1]]
    if len(P) == 3: P = np.vstack([P, P[2:]])
    s, w = gl[n]; a, b = np.repeat(s, n), np.tile(s, n); X = ((1-a)*(1-b))[:, None]*P[0]+(a*(1-b))[:, None]*P[1]+(a*b)[:, None]*P[2]+((1-a)*b)[:, None]*P[3]
    U = (1-b)[:, None]*(P[1]-P[0])+b[:, None]*(P[2]-P[3]); V = (1-a)[:, None]*(P[3]-P[0])+a[:, None]*(P[2]-P[1]); return X, abs(U[:, 0]*V[:, 1]-U[:, 1]*V[:, 0])*np.repeat(w, n)*np.tile(w, n)


def pieces(b, h, off):
    """convex parts of the fluid, cell by cell, small towards corners that stick out"""
    i0 = np.floor((b.lo-off)/h+1e-12).astype(int); i1 = np.ceil((b.hi-off)/h-1e-12).astype(int); P, cell, fine = [], [], []
    for i in range(i0[0], i1[0]):
        for j in range(i0[1], i1[1]):
            a = np.maximum(off+np.array([i, j])*h, b.lo); e = np.minimum(off+np.array([i+1, j+1])*h, b.hi); ps = [np.array([a, [e[0], a[1]], e, [a[0], e[1]]])]
            if (e-a).min() < 1e-13: continue
            if OPT['cut']:                                                     # near a wall: every line of every body cuts, whether the body reaches this cell or not
                m, r = ps[0].mean(0), np.hypot(*(e-a))/2
                D = b.dist(m[None])[:, 0, 0]
                if not (D.min()-r > OPT['reach']*h and b.true(m) > r):
                    for B in b.obst: ps = [q for p in ps for q in outside(p, B, True)]
                    near = True
                else: near = False
            for B in b.obst if not OPT['cut'] else []:
                if (B.min(0) < e).all() and (B.max(0) > a).all(): ps = [q for p in ps for q in outside(p, B)]
            if len(b.outer) != 4 or b.key[0] == 'h': ps = [p for p in ps if iface.inpoly(b.outer, [p.mean(0)])[0]]
            o = []
            if OPT['cut'] == 2: o = [q for p in ps for q in graded(p, b.C, h)] if near and len(b.C) else ps
            else:
                for p in ps: refine(p, b.C, o, OPT['k'], h)
            fine += [bool(OPT['cut']) and near]*len(o); P += o; cell += [(i, j)]*len(o)
    b.fine = fine; return P, np.array(cell), i0, i1


def q2(t): return np.stack([2*(t-.5)*(t-1), -4*t*(t-1), 2*t*(t-.5)], 1), np.stack([4*t-3, -8*t+4, 4*t-1], 1)


def rest(d3, i, film):
    """1 / (sum of 1/d over all curves but i), Taylor numbers to third order"""
    o = [d3[k][:, film] for k in range(len(d3)) if k != i]; return o[0] if len(o) == 1 else harmonic(np.array(o))
@nb.njit(cache=True, error_model='numpy')
def harmonic(o):
    r = np.zeros(o.shape[1:])
    for j in range(o.shape[2]):
        z = np.zeros(10)
        for k in range(o.shape[0]): z += power(np.ascontiguousarray(o[k, :, j]), -1.)
        r[:, j] = power(z, -1.)
    return r


class Space:
    """functions, points, matrices of one bit. Unknowns: lattice velocity, one level a curve but the first; given: 3 speeds a body"""
    def __init__(s, sc, S, key, inn, h, off, a=0., old=None):
        s.b = b = Bit(sc, S, key, inn); s.h, s.off, s.a, s.nb = h, np.asarray(off, float), a, len(sc['paths']); s.ref = np.array([next((q['ref'] for q in S if q['body'] == k), (0., 0.)) for k in range(s.nb)], float).reshape(-1, 2)
        P, cell, i0, i1 = pieces(b, h, s.off); s.i0 = i0; s.n = i1-i0; s.NY = 2*s.n[1]+1; s.nl = int(2*(2*s.n[0]+1)*s.NY); s.nz = b.ns-1; s.np_ = int((s.n[0]+2)*(s.n[1]+2)) if OPT['edge'] and b.ns > 1 else 0; s.lg = s.nl+s.np_; s.N = s.lg+s.nz; s.ng = s.nz+3*s.nb
        plain = {}; X, W, K = [], [], []; ce, inv = np.unique(cell, axis=0, return_inverse=True); inv = inv.ravel(); count = np.bincount(inv); lo = np.array([p.min(0) for p in P]); hi = np.array([p.max(0) for p in P])
        cen = np.array([p.mean(0) for p in P]); d = b.dist(cen)[:, :, 0].min(0); r = np.hypot(*(hi-lo).T); openw = (d-r > OPT['reach']*h) & (r > 0)
        for p, c, o in zip(P, inv, openw if not OPT['cut'] else ~np.array(b.fine)): x, w = fan(p, OPT['nt']) if OPT['cut'] == 2 and not o else quad(p, OPT['nqo'] if o else OPT['nq']); X.append(x); W.append(w); K.append(np.full(len(w), c))
        o = np.argsort(np.concatenate(K), kind='stable'); s.X = np.concatenate(X)[o]; s.w = np.concatenate(W)[o]; k = np.concatenate(K)[o]; good = b.clear(s.X) > 1e-12; s.lost = float(s.w[~good].sum()); s.X, s.w, k = s.X[good], s.w[good], k[good]; s.cells = ce; s.cut = np.r_[0, np.cumsum(np.bincount(k, minlength=len(ce)))]; s.np = len(s.X)
        s.assemble(np.repeat(ce, np.diff(s.cut), 0), old)
    def glob(s, X):
        """lattice factor (value, slopes) and the level / speed columns: velocity (n, g, 2), gradient (n, g, 2, 2)"""
        b, h, n = s.b, s.h, len(X); R = OPT['reach']*h; V = np.zeros((n, s.ng, 2)); G = np.zeros((n, s.ng, 2, 2)); D = b.dist(X); d3 = [D[i].T for i in range(b.ns)]
        d = [J(c[0], c[1], c[2], 2*c[3], c[4], 2*c[5]) for c in d3]; a = []
        for q in d: t = q.a[0]/R; v = np.minimum(t, 1.); a.append(q.f((1-v)**2/v, -(1-v)*(1+v)/v**2/R, 0*v))
        S = a[0]
        for q in a[1:]: S = S+q
        chi = (S+1.).inv(); inv = [q.inv() for q in d]; one = np.ones(n); z = np.zeros(n)
        if b.ns > 1:
            S = inv[0]; Q = None
            for q in inv[1:]: z_ = S*q; Q = z_ if Q is None else Q+z_; S = S+q
            Df = Q.inv()*S; w = width(d3); t = np.clip(w[0]/h-1, 0, 1); e = 6*t*(1-t)/h; m = J(t*t*(3-2*t), e*w[1], e*w[2], z, z, z); T = 1-m
            if OPT['slope']: T = T*J(w[3], w[4], w[5], z, z, z); m = 1-T
            film = np.flatnonzero(T.a[0] > 0)
        else: m = J(one, z, z, z, z, z); T = 1-m; film = np.zeros(0, int)
        s.T = T.a[0].copy(); s.film = film; s.pot = None; cf = chi*m; Wv, Wg, Fv, Fg = [np.zeros(q.shape) for q in (V, G, V, G)]; s.parts = chi.a[:3], Wg, (Wv, Fv), Fg; bd = b.body; X_ = [X-s.ref[max(k, 0)] if k >= 0 else None for k in bd]
        for i in range(b.ns):                                                     # open water: share x wall speed
            k = bd[i]
            if k < 0: continue
            g = s.nz+3*k; x, y = X_[i].T; rg = [(one, z, 0., 0.), (z, one, 0., 0.), (-y, x, -1., 1.)]
            for q, V_, G_ in ((a[i]*cf, V, G), (a[i]*chi, Wv, Wg)):
                for j, (ux, uy, uxy, vyx) in enumerate(rg):
                    V_[:, g+j, 0] += q.a[0]*ux; V_[:, g+j, 1] += q.a[0]*uy; G_[:, g+j, 0, 0] += q.a[1]*ux; G_[:, g+j, 0, 1] += q.a[2]*ux+q.a[0]*uxy; G_[:, g+j, 1, 0] += q.a[1]*uy+q.a[0]*vyx; G_[:, g+j, 1, 1] += q.a[2]*uy
        g3 = lambda e: (J(e[0], e[1], e[2], 2*e[3], e[4], 2*e[5]), J(e[1], 2*e[3], e[4], 6*e[6], 2*e[7], 2*e[8]), J(e[2], e[4], 2*e[5], 2*e[7], 2*e[8], 6*e[9]))
        if len(film) and s.np_: T2, S2 = share(*zip(*[g3(e[:, film]) for e in d3]), h, OPT['slope']); w2 = (S2*h+1.).inv(); w2 = w2*w2; s.pot = w2, T2*w2
        if len(film):
            c = lambda q: J(*[p[film] for p in q.a]); Si = c(S).inv(); sh = [c(q)*Si for q in inv]; H = [q*q*(3-2*q) for q in sh]; Z = H[0]
            for q in H[1:]: Z = Z+q
            Z = Z.inv(); Df = c(Df); T = c(T); o, z = np.ones(len(film)), np.zeros(len(film))
            def add(col, p):
                v, x, y, xx, xy, yy = p.a; t, tx, ty = T.a[:3]; Fv[film, col, 0] += y; Fv[film, col, 1] -= x; Fg[film, col, 0, 0] += xy; Fg[film, col, 0, 1] += yy; Fg[film, col, 1, 0] -= xx; Fg[film, col, 1, 1] -= xy; V[film, col, 0] += t*y; V[film, col, 1] -= t*x; G[film, col, 0, 0] += t*xy+tx*y; G[film, col, 0, 1] += t*yy+ty*y; G[film, col, 1, 0] -= t*xx+tx*x; G[film, col, 1, 1] -= t*xy+ty*x
            for i in range(b.ns):
                Hi = H[i]*Z
                if i: add(i-1, Hi)
                k = bd[i]
                if k < 0: continue
                x, y = X_[i][film].T; x = J(x, o, z, z, z, z); y = J(y, z, o, z, z, z); db, bx, by = g3(d3[i][:, film]); do, ox, oy = g3(rest(d3, i, film))
                dx, dy = (ox-bx)*.5, (oy-by)*.5                                    # across the gap: mean of the other walls' normal and the wall's own
                q = sh[i]*(1-sh[i]); q = q*q*Df*2.; g = s.nz+3*k
                add(g, Hi*y+q*dy); add(g+1, -(Hi*x)-q*dx); add(g+2, -(Hi*(x*x+y*y)*.5)-q*(x*dx+y*dy))
        return cf.a[:3], V, G
    def lat(s, X, c): t = (X-s.off)/s.h-c; a, da = q2(t[:, 0]); b, db = q2(t[:, 1]); n = len(X); return t, (a[:, :, None]*b[:, None]).reshape(n, 9), (da[:, :, None]*b[:, None]).reshape(n, 9)/s.h, (a[:, :, None]*db[:, None]).reshape(n, 9)/s.h
    def edge(s, X, c):
        """the film's free shape: curl(T W^2 Phi) and, for its share, curl(W^2 Phi); W = 1 / (1 + h sum 1/d), Phi quadratic splines on the lattice. -> [(velocity, gradient)] x 2 at the film points"""
        t = (X[s.film]-s.off)/s.h-np.broadcast_to(c, X.shape)[s.film]; h = s.h; (a, a1, a2), (b, b1, b2) = spl(t[:, 0]), spl(t[:, 1]); f = lambda p, q: (p[:, :, None]*q[:, None]).reshape(len(t), 9); B = J(f(a, b), f(a1, b)/h, f(a, b1)/h, f(a2, b)/h**2, f(a1, b1)/h**2, f(a, b2)/h**2); o = []
        for w in s.pot[::-1]: v, x, y, xx, xy, yy = (J(*[q[:, None] for q in w.a])*B).a; o.append((np.stack([y, -x], -1), np.stack([np.stack([xy, yy], -1), np.stack([-xx, -xy], -1)], -2)))
        return o
    def splines(s, c): i, j = np.asarray(c)-s.i0; return s.nl+((i+np.arange(3))[:, None]*(s.n[1]+2)+(j+np.arange(3))[None]).ravel()
    def nodes(s, c): i, j = np.asarray(c)-s.i0; return ((2*i+np.arange(3))[:, None]*s.NY+(2*j+np.arange(3))[None]).ravel()
    def assemble(s, c, old):
        m, V, G = s.glob(s.X); t, N, Nx, Ny = s.lat(s.X, c); f = m[0][:, None]*N; fx = m[0][:, None]*Nx+m[1][:, None]*N; fy = m[0][:, None]*Ny+m[2][:, None]*N; ng = s.ng; nt = s.lg+ng; r2 = 2**-.5; I, Jc, A, RI, RJ, RV, MM = [], [], [], [], [], [], []
        uo = old(s.X) if old is not None else None; s.old = uo; s.fv = np.zeros(nt); s.e0 = .5*s.a*float(s.w@(uo**2).sum(1)) if uo is not None else 0.; s.NR = (s.n[0]+1)*(s.n[1]+1); hx = np.stack([1-t[:, 0], t[:, 0]], 1); hy = np.stack([1-t[:, 1], t[:, 1]], 1)
        if s.pot is not None: nX = len(s.X); W_ = [(np.zeros((nX, 9, 2)), np.zeros((nX, 9, 2, 2))) for _ in (0, 1)]; [(p[0].__setitem__(s.film, e[0]), p[1].__setitem__(s.film, e[1])) for p, e in zip(W_, s.edge(s.X, c))]
        V0, G0 = V, G; cv, cg, fv, fg = s.parts
        for k, ce in enumerate(s.cells):
            q = slice(s.cut[k], s.cut[k+1]); w = np.sqrt(s.w[q])[:, None]; n = len(w); z = np.zeros((n, 9)); pt = s.pot is not None and s.T[q].max() > 0; V, G, dv, dg = V0[q], G0[q], fv[0][q]-fv[1][q], cg[q]-fg[q]
            if pt: V, G = np.concatenate([W_[0][0][q], V], 1), np.concatenate([W_[0][1][q], G], 1); e = float(OPT['edge'] == 1); dv, dg = np.concatenate([-e*W_[1][0][q], dv], 1), np.concatenate([-e*W_[1][1][q], dg], 1)
            ux = np.hstack([fx[q], z, G[:, :, 0, 0]]); vy = np.hstack([z, fy[q], G[:, :, 1, 1]]); sh = np.hstack([fy[q], fx[q], G[:, :, 0, 1]+G[:, :, 1, 0]])*r2
            E = np.vstack([ux*w, vy*w, sh*w]); nd = s.nodes(ce); ix = np.r_[2*nd, 2*nd+1, s.splines(ce) if pt else [], s.lg+np.arange(ng)].astype(int); M = 2*E.T@E
            if s.a:
                vx_ = np.hstack([f[q], z, V[:, :, 0]])*w; vy_ = np.hstack([z, f[q], V[:, :, 1]])*w; m1 = vx_.T@vx_+vy_.T@vy_; M += s.a*m1; MM.append(m1.ravel())
                if uo is not None: s.fv[ix] += s.a*(vx_.T@(uo[q, 0]*w[:, 0])+vy_.T@(uo[q, 1]*w[:, 0]))
            tm = s.T[q]*(1-s.T[q])*OPT['diff']
            if tm.max() > 0:                                                           # what the two flows differ by pays, weight T m: so film and lattice flow each pay for their share
                y = w*np.sqrt(tm)[:, None]; h0 = cv[0][q][:, None]*N[q]; hx_ = cv[0][q][:, None]*Nx[q]+cv[1][q][:, None]*N[q]; hy_ = cv[0][q][:, None]*Ny[q]+cv[2][q][:, None]*N[q]; g, v = dg, dv
                E = np.vstack([np.hstack([hx_, z, g[:, :, 0, 0]])*y, np.hstack([z, hy_, g[:, :, 1, 1]])*y, np.hstack([hy_, hx_, g[:, :, 0, 1]+g[:, :, 1, 0]])*r2*y]); M += 2*E.T@E
                if s.a: E = np.vstack([np.hstack([h0, z, v[:, :, 0]])*y, np.hstack([z, h0, v[:, :, 1]])*y]); M += s.a*(E.T@E)
            hat = (hx[q][:, :, None]*hy[q][:, None]).reshape(n, 4); B = (hat*w*w).T@(ux+vy); i, j = ce-s.i0; r = np.array([(i+p)*(s.n[1]+1)+j+o for p in (0, 1) for o in (0, 1)]); L = len(ix)
            I.append(np.repeat(ix, L)); Jc.append(np.tile(ix, L)); A.append(M.ravel()); RI.append(np.repeat(r, L)); RJ.append(np.tile(ix, 4)); RV.append(B.ravel())
        f_ = np.concatenate; s.K = sp.csr_matrix((f_(A), (f_(I), f_(Jc))), (nt, nt)); s.M = sp.csr_matrix((f_(MM), (f_(I), f_(Jc))), (nt, nt)) if s.a else None; s.B = sp.csr_matrix((f_(RV), (f_(RI), f_(RJ))), (s.NR, nt)); s.hm = np.zeros(s.NR); ij = np.repeat(s.cells, np.diff(s.cut), 0)-s.i0; [np.add.at(s.hm, (ij[:, 0]+p)*(s.n[1]+1)+ij[:, 1]+o, s.w*hx[:, p]*hy[:, o]) for p in (0, 1) for o in (0, 1)]
    def solve(s, U, jw=None):
        """U (3 bodies, m) given speeds; jw: the column that has the old flow. -> least a/2|u - old|^2 + D:D a column"""
        U = np.asarray(U, float).reshape(3*s.nb, -1); m = U.shape[1]; K = s.K; d = K.diagonal(); act = np.flatnonzero(d[:s.N] > 1e-300); fx = np.arange(s.N, s.N+3*s.nb); sc = 1/np.sqrt(d[act]); F = np.zeros((len(d), m))
        if jw is not None: F[:, jw] = s.fv
        Dg = sp.diags(sc); A = Dg@K[act][:, act]@Dg; r = sc[:, None]*(F[act]-K[act][:, fx]@U); C = s.B[:, act]@Dg; rn = np.sqrt(np.asarray(C.multiply(C).sum(1)).ravel()); tot = np.sqrt(np.asarray(s.B.multiply(s.B).sum(1)).ravel()); ok = rn > 1e-13*max(rn.max(), 1e-300); s.unpaid = float(abs(s.B[~ok][:, fx]@U).max()) if (~ok).any() else 0.
        Dr = sp.diags(1/rn[ok]); C = Dr@C[ok]; g = -(Dr@(s.B[ok][:, fx]@U)); n, k = len(act), int(ok.sum()); e = OPT['guard']; s.act, s.sc, s.ok, s.rn = act, sc, ok, rn; s.A, s.C = A, C
        q = s.hm[ok]/s.hm[ok].sum()/rn[ok]; s.q = q = sp.csr_matrix(q/np.linalg.norm(q)).T                       # the pressure has no mean: the rows' sum, nothing but integration error, is not asked for
        if OPT['mean']: M = sp.bmat([[A, C.T, None], [C, None, q], [None, q.T, None]], format='csc'); M_ = sp.bmat([[A+e*sp.eye(n), C.T, None], [C, -e*sp.eye(k), q], [None, q.T, None]], format='csc')
        else: M = sp.bmat([[A, C.T], [C, None]], format='csc'); M_ = sp.bmat([[A+e*sp.eye(n), C.T], [C, -e*sp.eye(k)]], format='csc')
        lu = sla.splu(M_, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=.01, options=dict(SymmetricMode=True)); b = np.vstack([r, g, np.zeros((OPT['mean'], m))]); x = lu.solve(b); s.hist = []
        for _ in range(OPT['refine']): q = b-M@x; s.hist.append(float(abs(q).max()/max(abs(b).max(), 1e-300))); x = x+lu.solve(q)
        c = np.zeros((len(d), m)); c[act] = sc[:, None]*x[:n]; c[fx] = U; s.c = c; s.sum = float(abs(x[n+k:]).max()) if OPT['mean'] else 0.; s.res = float(abs((M@x-b)[n:]).max()); s.p = np.zeros((s.NR, m)); s.p[ok] = x[n:n+k]/rn[ok][:, None]; E = .5*((c*(K@c)).sum(0))-(c*F).sum(0)
        if jw is not None: E[jw] += s.e0
        s.info = dict(unknowns=n, rows=k, points=s.np, res=s.res, hist=s.hist); s.F = F; return E
    def at(s, X):
        d = np.abs(np.nan_to_num(s.b.dist(X)[:, :, 0])); i = d.argmin(0); bad = d.min(0) < 1e-12       # on a wall: the wall's speed
        if not bad.any(): return s._at(X)
        V = np.zeros((s.c.shape[1], len(X), 2)); V[:, ~bad] = s._at(X[~bad])
        for j in np.flatnonzero(bad):
            k = s.b.body[i[j]]
            if k >= 0: V[:, j] = [iface.rigid(X[j:j+1], s.ref[k], u)[0] for u in s.c[s.N+3*k:s.N+3*k+3].T]
        return V
    def _at(s, X):
        c = np.floor((X-s.off)/s.h).astype(int); c = np.clip(c, s.i0, s.i0+s.n-1); m, V, _ = s.glob(X); _, N, _, _ = s.lat(X, c); q = c-s.i0; nd = ((2*q[:, :1, None]+np.arange(3)[None, :, None])*s.NY+(2*q[:, 1:, None]+np.arange(3)[None, None])).reshape(len(X), 9); f = m[0][:, None]*N; g = s.c[s.lg:]; o = np.stack([np.einsum('pn,pnj->jp', f, s.c[2*nd+k])+np.einsum('pg,gj->jp', V[:, :, k], g) for k in (0, 1)], -1)
        if s.pot is not None: q = q[s.film]; ix = s.nl+((q[:, :1, None]+np.arange(3)[None, :, None])*(s.n[1]+2)+q[:, 1:, None]+np.arange(3)[None, None]).reshape(len(q), 9); o[:, s.film] += np.einsum('pnk,pnj->jpk', s.edge(X, c)[0][0], s.c[ix])
        return o


def bits(sc):
    """which curves bound which connected bit of fluid"""
    from zpot_space import bits as f
    return f(sc)


class Pose:
    """all bits of one pose, with the same interface"""
    def __init__(s, sc, P, h, off, a=0., old=None, every=False):
        s.sc, s.P = sc, P; S = s.S = iface.placed(sc, P); s.sp = []
        for key, inn in bits(sc):
            mv = any(S[k]['body'] >= 0 for k in inn) or (key[0] == 'h' and S[key[1]]['body'] >= 0)
            if mv or old is not None or every: s.sp.append(Space(sc, S, key, inn, h, off, a, old))
    def solve(s, U, jw=None): E = sum(p.solve(U, jw) for p in s.sp); s.m = np.asarray(U).reshape(3*s.nb(), -1).shape[1]; return E
    def nb(s): return len(s.sc['paths'])
    def at(s, X, q):
        from near import fillin
        V = np.zeros((s.m, len(X), 2)); so = iface.solid_at(s.S, X) < 0
        for p in s.sp:
            i = so & iface.inpoly(p.b.outer, X); i = np.flatnonzero(i)
            if len(i): V[:, i] = p.at(X[i])
        return fillin(s.sc, s.P, q, X, V)


class Form:
    def near(s, sc, P, off, h, q, w, a, X):
        jw = [j for j in range(len(q)) if w[j] is not None]; f = w[jw[0]] if jw else None; po = Pose(sc, P, h, off, a, f); E = po.solve(np.array(q, float).reshape(len(q), -1).T, jw[0] if jw else None); s.po = po
        s.info = dict(unknowns=sum(p.info['unknowns'] for p in po.sp), rows=sum(p.info['rows'] for p in po.sp), sizes=[h]*sum(len(p.cells) for p in po.sp), res=max(p.res for p in po.sp), points=sum(p.np for p in po.sp)); return E, po.at(X, q)


def react(p, c, y, F): return p.K[p.N:]@c+p.B[:, p.N:].T@y-F[p.N:]                  # force each driven speed needs


def path(sc, h=1., off=(0., 0.), dt=.01, steps=10, t0=0., pts=None, steady=True):
    """march: bodies on given paths or free ({'free': dict(mass, inertia, load)} in a path). New places first (free bodies: old speed), then one step from the old flow, read at the same point; a point that lay in a body has that body's old speed."""
    nb_, rho = len(sc['paths']), sc['rho']; free = [k for k, p in enumerate(sc['paths']) if 'free' in p]; fr = [3*k+a for k in free for a in range(3)]
    def rate(t): return np.array([np.zeros(3) if 'free' in p else iface.rate(dict(paths=[p]), t)[0] for p in sc['paths']])
    def pose(t): return np.array([np.zeros(3) if 'free' in p else iface.pose(dict(paths=[p]), t)[0] for p in sc['paths']])
    X, q = pose(t0), rate(t0); old = Pose(sc, X, h, off, every=True); old.solve(q.reshape(-1, 1) if steady else 0*q.reshape(-1, 1)); qo = q if steady else 0*q; out = dict(t=[], pose=[], q=[], F=[], K=[], Kw=[], Kd=[], D=[], P=[], res=[], u=[])
    for n in range(1, steps+1):
        t = t0+n*dt; Y = pose(t); q1 = rate(t)
        for k in free: Y[k] = X[k]+dt*q[k]
        po = Pose(sc, Y, h, off, rho/dt, lambda Z: old.at(Z, [qo.tolist()])[0], every=True); U = np.zeros((3*nb_, 1+len(fr))); U[:, 0] = q1.ravel()
        for i, k in enumerate(fr): U[k, 1+i] = 1.
        po.solve(U, 0); G = sum(react(p, p.c, p.p, p.F) for p in po.sp)
        if fr:
            M = G[np.ix_(fr, range(1, 1+len(fr)))].copy(); b = -G[fr, 0]
            for i, k in enumerate(free): f = sc['paths'][k]['free']; m = np.array([f['mass'], f['mass'], f['inertia']]); j = np.arange(3*i, 3*i+3); M[j, j] += m/dt; b[j] += np.array(f['load'])+m/dt*q[k]
            q1.reshape(-1)[fr] = np.linalg.solve(M, b)
        co = np.r_[1., q1.reshape(-1)[fr]]; F = (G@co).reshape(nb_, 3); e = np.zeros(4)
        for p in po.sp:
            p.c = p.c@co[:, None]; p.p = p.p@co[:, None]; c = p.c[:, 0]; w = p.old; f = p.fv@c; mass = c@(p.M@c)
            e += [rho/2*mass, rho/2*(p.w@(w**2).sum(1)), rho/2*(mass-2*f/max(p.a, 1e-300)+p.w@(w**2).sum(1)), c@(p.K@c)-p.a*mass]
        po.m = 1
        for k, v in zip(out, (t, Y.copy(), q1.copy(), F, *e, float((F*q1).sum()), max(p.res for p in po.sp), po.at(np.asarray(pts, float), [q1.tolist()])[0] if pts is not None else 0)): out[k].append(v)
        X, q, old, qo = Y, q1, po, q1.copy()
    return {k: np.array(v) for k, v in out.items()}
