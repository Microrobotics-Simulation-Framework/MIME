"""Plane flow on a fixed lattice: Q2 functions times a wall weight, volume rows (1,x,y) on groups of cut pieces.
Convex bodies (polygons), at most one body in a cell. Weight: T = 1 + sum(h I + [Q] h^2 v v'), W = 1/T."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
ROOM = np.array([0., 0., 9., 6.])


# ---------------- bodies
class Body:
    def __init__(s, P0, c0): s.P0 = np.array(P0, float); s.c0 = np.array(c0, float)
    def at(s, q):
        c, n = np.cos(q[2]), np.sin(q[2]); return s.P0@np.array([[c, n], [-n, c]])+s.c0+q[:2]
def box(c, a, b, t=0.):
    P = np.array([[-a, -b], [a, -b], [a, b], [-a, b]])/2; k, n = np.cos(t), np.sin(t); return Body(P@np.array([[k, n], [-n, k]]), c)
def disc(c, r, n=48): t = 2*np.pi*(np.arange(n)+.234)/n; return Body(r*np.stack([np.cos(t), np.sin(t)], 1), c)


def clip(P, n, c):
    """keep n.x >= c"""
    if len(P) < 3: return P[:0]
    d = P@n-c; e = np.roll(d, -1); Q = np.roll(P, -1, 0); out = []
    for i in range(len(P)):
        if d[i] >= 0: out.append(P[i])
        if (d[i] > 0 > e[i]) or (d[i] < 0 < e[i]): out.append(P[i]+(Q[i]-P[i])*(d[i]/(d[i]-e[i])))
    return np.array(out) if len(out) > 2 else P[:0]
def area(P):
    if len(P) < 3: return 0.
    x, y = (P-P[0]).T; return .5*(x@np.roll(y, -1)-y@np.roll(x, -1))
def edges(B):
    t = np.roll(B, -1, 0)-B; L = np.hypot(*t.T); n = np.stack([t[:, 1], -t[:, 0]], 1)/L[:, None]; return n, (n*B).sum(1)   # outward
def outside(R, B, n, c):
    """convex parts of rectangle R less convex body B"""
    out = []
    if len(B) <= 8:                                              # strips over the sides, wedges at the corners: each corner is a vertex
        N = len(B); T = np.stack([-n[:, 1], n[:, 0]], 1)
        for k in range(N):
            j = (k+1) % N; Q = clip(clip(clip(R, n[k], c[k]), T[k], T[k]@B[k]), -T[k], -T[k]@B[j])
            if area(Q) > 1e-15: out.append(Q)
            Q = clip(clip(R, T[k], T[k]@B[j]), -T[j], -T[j]@B[j])
            if area(Q) > 1e-15: out.append(Q)
        return out
    m = B.mean(0); r = B-m; e = np.stack([-r[:, 1], r[:, 0]], 1); f = e@m
    for k in range(len(B)):
        j = (k+1) % len(B); Q = clip(clip(clip(R, n[k], c[k]), e[k], f[k]), -e[j], -f[j])
        if area(Q) > 1e-15: out.append(Q)
    return out


# ---------------- pieces of a pose: which cells, which connected parts, wet faces
class Geo:
    def __init__(s, bodies, Q, h, off):
        s.h = h; s.off = off; s.B = [b.at(q) for b, q in zip(bodies, Q)]; s.E = [edges(B) for B in s.B]
        i0 = np.floor((ROOM[:2]-off)/h).astype(int); i1 = np.ceil((ROOM[2:]-off)/h).astype(int); s.i0 = i0; s.n = i1-i0
        s.wet = {}; s.core = {}; s.rec = {}
        for i in range(s.n[0]):
            for j in range(s.n[1]):
                a = np.maximum(off+(np.array([i, j])+i0)*h, ROOM[:2]); b = np.minimum(off+(np.array([i, j])+i0+1)*h, ROOM[2:])
                s.rec[i, j] = (a, b); w = [(0., 4., None)]
                for m, (B, (n, c)) in enumerate(zip(s.B, s.E)):
                    if (B.min(0) >= b).any() or (B.max(0) <= a).any(): continue
                    R = np.array([a, [b[0], a[1]], b, [a[0], b[1]]]); K = R
                    for k in range(len(B)): K = clip(K, -n[k], -c[k])
                    if area(K) < 1e-15: continue
                    s.core[i, j] = (m, K.mean(0)); w = s.perim(R, n, c)
                s.wet[i, j] = w
    @staticmethod
    def perim(R, n, c):
        """wet arcs of the rectangle's rim, as intervals of the rim number 0..4 (joined over 0=4)"""
        dry = []
        for k in range(4):
            p, d = R[k], R[(k+1) % 4]-R[k]; lo, hi = 0., 1.
            for m in range(len(c)):
                g, f = n[m]@d, c[m]-n[m]@p                       # inside: g t <= f
                if g > 1e-300: hi = min(hi, f/g)
                elif g < -1e-300: lo = max(lo, f/g)
                elif f <= 0: hi = -1.
            if hi > lo: dry.append((k+lo, k+hi))
        if not dry: return [(0., 4., None)]
        cut = []; x = 0.
        for a, b in dry:
            if a > x+1e-13: cut.append((x, a))
            x = b
        if x < 4-1e-13: cut.append((x, 4.))
        if len(cut) > 1 and cut[0][0] == 0. and cut[-1][1] == 4.: cut = [(cut[-1][0]-4, cut[0][1])]+cut[1:-1]
        return [(a, b, None) for a, b in cut]
    def comp(s, key, t):
        for k, (a, b, _) in enumerate(s.wet[key]):
            if a-1e-9 <= t <= b+1e-9 or a-1e-9 <= t-4 <= b+1e-9: return k
        return int(np.argmin([min(abs(t-a), abs(t-b), abs(t-4-a), abs(t-4-b)) for a, b, _ in s.wet[key]]))
    def rim(s, key, p):
        """rim number of the exit of the ray from the body's core through p"""
        a, b = s.rec[key]; o = s.core[key][1]; d = p-o; t = 1e30; k = 0
        for ax in (0, 1):
            if abs(d[ax]) > 1e-300:
                u = ((b if d[ax] > 0 else a)[ax]-o[ax])/d[ax]
                if u < t: t = u; k = (1 if d[0] > 0 else 3) if ax == 0 else (2 if d[1] > 0 else 0)
        z = (o+t*d-a)/(b-a); return k+[z[0], z[1], 1-z[0], 1-z[1]][k]
    def faces(s):
        """shared wet faces: ((cell, part), (cell, part), length, line direction)"""
        out = []
        for (i, j), w in s.wet.items():
            a, b = s.rec[i, j]
            for (o, k, k2, L) in (((i+1, j), 1, 3, b[1]-a[1]), ((i, j+1), 2, 0, b[0]-a[0])):
                if o not in s.wet: continue
                for c, (x, y, _) in enumerate(w):
                    for z in (0., 4.):
                        lo, hi = max(x+z, k), min(y+z, k+1)
                        if hi-lo > 1e-12:
                            # same place seen from the neighbour: rim number runs backwards
                            for c2, (x2, y2, _) in enumerate(s.wet[o]):
                                for z2 in (0., 4.):
                                    l2, h2 = max(x2+z2, k2), min(y2+z2, k2+1); l3, h3 = k+(k2+1-h2), k+(k2+1-l2)
                                    m = min(hi, h3)-max(lo, l3)
                                    if h2-l2 > 1e-12 and m > 1e-12: out.append((((i, j), c), (o, c2), m*L, k))
        return out
    def parts(s): return [(k, c) for k, w in s.wet.items() for c in range(len(w))]


# ---------------- wall measure I and its first two derivatives
def seg(X, A, Bp):
    t = Bp-A; L = np.hypot(*t); t = t/L; r = X-A; x = r@t; y = r@np.array([-t[1], t[0]]); a, b = -x, L-x; ra, rb = a*a+y*y, b*b+y*y
    F = np.empty(len(X)); Fy = F.copy(); Fyy = F.copy(); same = (a*b > 0) & (abs(y) < .03*np.minimum(abs(a), abs(b))); m = ~same
    y1 = y[m]; A0 = np.arctan2(L*y1, a[m]*b[m]+y1*y1); F[m] = A0/y1; Ay = -b[m]/rb[m]+a[m]/ra[m]; Ayy = 2*y1*(b[m]/rb[m]**2-a[m]/ra[m]**2)
    Fy[m] = (Ay-F[m])/y1; Fyy[m] = (Ayy-2*Fy[m])/y1
    y1, a1, b1 = y[same], a[same], b[same]; f = fy = fyy = 0.
    for k in range(8):
        g = (-1)**k/(2*k+1)*(a1**-(2*k+1)-b1**-(2*k+1)); f = f+g*y1**(2*k)
        if k: fy = fy+g*2*k*y1**(2*k-1); fyy = fyy+g*2*k*(2*k-1)*y1**(2*k-2)
    F[same] = f; Fy[same] = fy; Fyy[same] = fyy
    Fx = 1/ra-1/rb; Fxx = 2*(a/ra**2-b/rb**2); Fxy = -2*y*(1/ra**2-1/rb**2)
    R = np.array([t, [-t[1], t[0]]]); G = np.stack([Fx, Fy], 1)@R; H = np.stack([np.stack([Fxx, Fxy], 1), np.stack([Fxy, Fyy], 1)], 1)
    return F, G, np.einsum('ai,pab,bj->pij', R, H, R)
DIST = [None]                                                               # R5DA: None = the plain sum (R5W2's), or p for M_p of dist.py
def body_I(X, B):
    if DIST[0]: import dist; return dist.inv_true(X, B) if DIST[0] < 0 else dist.inv_d(X, B, DIST[0])
    F = np.zeros(len(X)); G = np.zeros((len(X), 2)); H = np.zeros((len(X), 2, 2))
    for k in range(len(B)):
        f, g, k2 = seg(X, B[k], B[(k+1) % len(B)]); F += f; G += g; H += k2
    return F/np.pi, G/np.pi, H/np.pi
def weight(X, Bs, h, Q):
    """W, dW, and for each body its lift matrix L and dL. dW[p,i,j,k] = d_k W_ij"""
    n = len(X); I2 = np.eye(2); hs = []
    for ax in (0, 1):
        for sgn, pos in ((1, ROOM[ax]), (-1, ROOM[ax+2])):
            d = sgn*(X[:, ax]-pos); e = np.zeros(2); e[ax] = sgn; hs.append((1/d, -e/d[:, None]**2, 2*np.outer(e, e)/d[:, None, None]**3))
    hs += [body_I(X, B) for B in Bs]
    a = np.ones(n); da = np.zeros((n, 2)); S = np.zeros((n, 2, 2)); dS = np.zeros((n, 2, 2, 2)); vs = []; prt = []
    for F, G, H in hs:
        s = np.zeros((n, 2, 2)); ds = np.zeros((n, 2, 2, 2)); v = G/F[:, None]
        if Q:
            dv = H/F[:, None, None]-v[:, :, None]*v[:, None, :]; s = Q*h*h*v[:, :, None]*v[:, None, :]
            ds = Q*h*h*(dv[:, :, None, :]*v[:, None, :, None]+v[:, :, None, None]*dv[:, None, :, :])
        a += h*F; da += h*G; S += s; dS += ds; vs.append(v); prt.append((h*F, h*G, s, ds))
    tr = S[:, 0, 0]+S[:, 1, 1]; det = a*a+a*tr
    if Q:
        for i in range(len(vs)):
            for j in range(i): det = det+(Q*h*h)**2*(vs[i][:, 0]*vs[j][:, 1]-vs[i][:, 1]*vs[j][:, 0])**2
    adj = np.stack([S[:, 1, 1], -S[:, 0, 1], -S[:, 1, 0], S[:, 0, 0]], 1).reshape(-1, 2, 2); W = (a[:, None, None]*I2+adj)/det[:, None, None]
    dT = da[:, None, None, :]*I2[None, :, :, None]+dS; dW = -np.einsum('pij,pjkl,pkm->piml', W, dT, W)
    Ls = []
    for f, g, s, ds in prt[4:]:
        M = f[:, None, None]*I2+s; dM = g[:, None, None, :]*I2[None, :, :, None]+ds
        Ls.append((W@M, np.einsum('pijk,pjm->pimk', dW, M)+np.einsum('pij,pjmk->pimk', W, dM)))
    return W, dW, Ls


def q2(X, off, h, i0, n):
    z = (X-off)/h-i0; c = np.clip(np.floor(z).astype(int), 0, n-1); return c, z-c
def hats(x):
    N = np.stack([(2*x-1)*(x-1), 4*x*(1-x), x*(2*x-1)], -1); D = np.stack([4*x-3, 4-8*x, 4*x-1], -1); return N, D
def shapes(c, z, h, n):
    a, da = hats(z[:, 0]); b, db = hats(z[:, 1]); N = (a[:, :, None]*b[:, None, :]).reshape(-1, 9)
    G = np.stack([(da[:, :, None]*b[:, None, :]).reshape(-1, 9), (a[:, :, None]*db[:, None, :]).reshape(-1, 9)], 2)/h
    k = np.arange(3); ix = (2*c[:, 0, None, None]+k[:, None])*(2*n[1]+1)+2*c[:, 1, None, None]+k[None, :]; return N, G, ix.reshape(-1, 9)
_g = {}
def gauss(n):
    if n not in _g: x, w = np.polynomial.legendre.leggauss(n); _g[n] = ((x+1)/2, w/2)
    return _g[n]
def quad(P, n, B=()):
    """B: body corners. A part with a corner closer than its size is fanned from its nearest point, points graded towards it (r = u^2)"""
    x, w = gauss(n); u, v = [t.ravel() for t in np.meshgrid(x, x, indexing='ij')]; ww = np.outer(w, w).ravel(); near = None
    if 0 < len(B):
        e = np.roll(P, -1, 0)-P; t = np.clip(((B[:, None]-P[None])*e).sum(2)/(e*e).sum(1), 0, 1); q = P[None]+t[:, :, None]*e; d = np.hypot(*(q-B[:, None]).transpose(2, 0, 1))
        size = np.hypot(*(P.max(0)-P.min(0))); m = d.min(1); i = np.flatnonzero(m < 1e-12)
        if len(i) > 1:                                               # two corners in one part: halve it
            f = B[i[1]]-B[i[0]]; c = f@(B[i[0]]+B[i[1]])/2; a, b = quad(clip(P, -f, -c), n, B[i[:1]]), quad(clip(P, f, c), n, B[i[1:2]]); return np.concatenate([a[0], b[0]]), np.concatenate([a[1], b[1]])
        k = int(np.argmin(m))
        if m[k] < 1.5*size: near = q[k, int(np.argmin(d[k]))]
    if near is not None:
        T = [(near, P[k], P[(k+1) % len(P)], near) for k in range(len(P))]; T = [t for t in T if abs((t[1]-near)[0]*(t[2]-near)[1]-(t[1]-near)[1]*(t[2]-near)[0]) > 1e-15]; ww = ww*2*u; u = u*u
    elif len(P) == 4: T = [P]
    else: T = [np.array([P[0], P[k], P[k+1], P[0]]) for k in range(1, len(P)-1)]
    Xs, Ws = [], []
    for a, b, c, d in T:
        Xs.append(a+np.outer(u, b-a)+np.outer(v, d-a)+np.outer(u*v, a-b+c-d)); du = (b-a)+np.outer(v, a-b+c-d); dv = (d-a)+np.outer(u, a-b+c-d)
        Ws.append(ww*(du[:, 0]*dv[:, 1]-du[:, 1]*dv[:, 0]))
    return np.concatenate(Xs), np.concatenate(Ws)


class Field:
    """a flow kept as a function: coefficients, pose, body speeds"""
    def __init__(s, geo, Q, c, V, cen): s.geo, s.Q, s.c, s.V, s.cen = geo, Q, c, V, cen
    def __call__(s, X):
        g = s.geo; u = np.zeros((len(X), 2)); ins = np.zeros(len(X), bool)
        for B, (n, c), V, m in zip(g.B, g.E, s.V, s.cen):
            i = (X@n.T-c).max(1) <= 1e-13; ins |= i; u[i] = V[:2]+V[2]*np.stack([-(X[i, 1]-m[1]), X[i, 0]-m[0]], 1)
        o = ~ins; Y = X[o]; W, _, Ls = weight(Y, g.B, g.h, s.Q); c, z = q2(Y, g.off, g.h, g.i0, g.n); N, _, ix = shapes(c, z, g.h, g.n)
        r = np.einsum('pij,pn,pnj->pi', W, N, s.c[ix])
        for (L, _), V, m in zip(Ls, s.V, s.cen): r += np.einsum('pij,pj->pi', L, V[:2]+V[2]*np.stack([-(Y[:, 1]-m[1]), Y[:, 0]-m[0]], 1))
        u[o] = r; return u


class Pose:
    """matrices at one pose, free of the row set; solve(groups, old) gives flow and force"""
    def __init__(s, bodies, q, h, off, Q, a, mu=1., nq=6, stat=None):
        s.g = g = Geo(bodies, q, h, off); s.Q, s.a, s.mu = Q, a, mu; s.cen = [b.c0+k[:2] for b, k in zip(bodies, q)]
        X, w, cp = [], [], []; s.pl = {}; crn = [b for b in g.B if len(b) <= 8]; crn = np.concatenate(crn) if crn else ()
        for key, wet in g.wet.items():
            A, Bb = g.rec[key]; R = np.array([A, [Bb[0], A[1]], Bb, [A[0], Bb[1]]])
            # every cell near a body is cut by the same lines, entered or not: then no integration point jumps when a corner enters
            m = g.core[key][0] if key in g.core else next((m for m, B in enumerate(g.B) if (B.min(0)-h < Bb).all() and (B.max(0)+h > A).all()), None)
            ps = [R] if m is None else outside(R, g.B[m], *g.E[m])
            for P in ps:
                c = g.comp(key, g.rim(key, P.mean(0))) if key in g.core and len(wet) > 1 else 0
                x, ww = quad(P, nq, crn); X.append(x); w.append(ww); k = s.pl.setdefault((key, c), len(s.pl)); cp.append(np.full(len(ww), k))
        s.X, s.w, s.cp = np.concatenate(X), np.concatenate(w), np.concatenate(cp)
        W, dW, Ls = weight(s.X, g.B, h, Q); c, z = q2(s.X, off, h, g.i0, g.n); N, G, ix = shapes(c, z, h, g.n); s.nn = np.prod(2*g.n+1)
        # functions: component j of node n -> value W_ij N, gradient dW_ijk N + W_ij G_k
        s.phi = np.einsum('pij,pn->pnji', W, N).reshape(len(N), 18, 2)
        s.dph = (np.einsum('pijk,pn->pnjik', dW, N)+np.einsum('pij,pnk->pnjik', W, G)).reshape(len(N), 18, 2, 2)
        s.ix = (2*ix[:, :, None]+np.arange(2)).reshape(-1, 18); s.lam, s.dla = [], []
        for (L, dL), m in zip(Ls, s.cen):
            r = s.X-m
            for V in np.eye(3):
                U = V[:2]+V[2]*np.stack([-r[:, 1], r[:, 0]], 1); J = V[2]*np.array([[0., -1.], [1., 0.]])
                s.lam.append(np.einsum('pij,pj->pi', L, U)); s.dla.append(np.einsum('pijk,pj->pik', dL, U)+np.einsum('pij,jk->pik', L, J))
        s.lam = np.stack(s.lam, 1); s.dla = np.stack(s.dla, 1); n = 2*s.nn
        cid = c[:, 0]*g.n[1]+c[:, 1]; o = np.argsort(cid, kind='stable'); s.blk = np.split(o, np.flatnonzero(np.diff(cid[o]))+1)
        s.F = np.concatenate([s.phi, s.lam], 1); s.D = np.concatenate([s.dph, s.dla], 1); nl = s.lam.shape[1]
        s.dof = np.concatenate([s.ix, np.tile(n+np.arange(nl), (len(N), 1))], 1); I, J, V = [], [], []
        for b in s.blk:
            f = s.F[b].reshape(len(b), -1, 2); d = s.D[b].reshape(len(b), f.shape[1], 4); wb = s.w[b][:, None, None]
            k = np.tensordot(f*wb*a, f, ([0, 2], [0, 2]))+np.tensordot(d*wb*mu, d, ([0, 2], [0, 2])); t = s.dof[b[0]]
            I.append(np.repeat(t, len(t))); J.append(np.tile(t, len(t))); V.append(k.ravel())
        s.K = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (n+nl, n+nl)); s.n, s.nl = n, nl
        s.div = s.D[:, :, 0, 0]+s.D[:, :, 1, 1]
    def rows(s, grp, soft=None):
        """grp: (cell, part) -> any label. Three rows a group."""
        lab = {}; k = np.empty(len(s.pl), int)
        for p, i in s.pl.items(): k[i] = lab.setdefault(grp[p], len(lab))
        gid = k[s.cp]; m = len(lab); lo = np.full((m, 2), 1e9); hi = -lo
        np.minimum.at(lo, gid, s.X); np.maximum.at(hi, gid, s.X); z = 2*(s.X-lo[gid])/(hi-lo)[gid]-1
        rich = np.array([isinstance(l, tuple) and l[0] == 'J2' for l in lab]); x, y = z.T; R = rich[gid]; o = np.ones(len(z)); d = 6 if rich.any() else 3
        P = np.stack([o, x, y]+([R*x*x, R*x*y, R*y*y] if d == 6 else []), 1)*s.w[:, None]
        v = P[:, :, None]*s.div[:, None, :]; z0 = lab[grp[((0, 0), 0)]]; v[gid == z0, 0] = 0.   # the level of the pressure: the volume row of the far corner cell follows from the others
        r = np.broadcast_to((d*gid[:, None]+np.arange(d))[:, :, None], v.shape); c = np.broadcast_to(s.dof[:, None, :], v.shape)
        return sp.csr_matrix((v.ravel(), (r.ravel(), c.ravel())), (d*m, s.n+s.nl))
    def solve(s, grp, V, old=None, tie=None):
        """V: speeds (bodies*3). old: values at s.X. Returns c, force on fluid by each body motion, dict"""
        B = s.rows(grp); V = np.asarray(V, float).ravel(); n = s.n; f = np.zeros(n+s.nl)
        if old is not None: np.add.at(f, s.dof, np.einsum('pni,pi,p->pn', s.F, old, s.w*s.a))
        d = s.K.diagonal()[:n]; act = np.flatnonzero(d > 0); sc = 1/np.sqrt(d[act]); Kf = s.K[act]; Kff = sp.diags(sc)@Kf[:, act]@sp.diags(sc)
        Bf = B[:, act]@sp.diags(sc); rn = np.asarray(Bf.multiply(Bf).sum(1)).ravel(); rn = np.where(rn > 0, 1/np.sqrt(np.maximum(rn, 1e-300)), 0.); Bf = sp.diags(rn)@Bf
        rf = sc*(f[act]-Kf[:, n:]@V); rg = -rn*(B[:, n:]@V); na = len(act); m = len(rn)
        A = sp.bmat([[Kff+1e-13*sp.eye(na), Bf.T], [Bf, -1e-10*sp.eye(m)]], format='csc'); lu = sl.splu(A)
        x = np.zeros(na+m); b = np.concatenate([rf, rg])
        for it in range(5):
            r = b-np.concatenate([Kff@x[:na]+Bf.T@x[na:], Bf@x[:na]]); x += lu.solve(r)
        c = np.zeros(n+s.nl); c[act] = sc*x[:na]; c[n:] = V; p = rn*x[na:]
        F = (s.K@c-f+B.T@p)[n:]; vel = np.einsum('pni,pn->pi', s.F, c[s.dof]); ke = .5*(s.w*(vel**2).sum(1)).sum()
        return dict(c=c[:n].reshape(-1, 2), F=F, vel=vel, ke=ke, vis=s.mu*(c@(s.K@c))-s.a*s.mu*2*ke, res=abs(Bf@x[:na]-rg).max(), p=p, V=V)
    def field(s, r): return Field(s.g, s.Q, r['c'], r['V'].reshape(-1, 3), s.cen)
def plain(pose): return {p: p for p in pose.pl}
