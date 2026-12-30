"""R8LT3: the plane form of r8lat in three dimensions, single steps. solve(scene, cell, lift=, ...) -> dict (interface: IFACE3D.md).
flow = curl of  psi = sum_b H(s_b) [R_b(x) + soft: sum c_i phi_i(x)] + (1 - sum_b H(s_b)) room(x) + sum_b sum_j P_bj(x) q_bj(x);  psi, c_i, room, q_bj have three parts each
  s_b  0 on body b, 1 at whatever comes first (a wall, another body; W: a coat's depth in cells, not used): 1 - s^4 = product over the limits of (1 - (d/(d+e))^4)
  H = 1 - 3 s^2 + 2 s^3;  P_bj = d s_j (1-s)^2, s_j = s with one limit more, a layer length L_j: h/4, and in a dense step down to the step's own layer;  R_b the six rigid motions
  d    smooth mean distance: 1/d^3 = (3 / 2 pi) x integral over the surface of dA / r^5: exact sums over flat faces, closed form for a ball
A jet is (10, n): f, x, y, z, xx, xy, xz, yy, yz, zz."""
import time, math, itertools, numpy as np, scipy.sparse as sp, scipy.linalg as la, numba as nb
# wl: so many lines of the room's lattice more beside each wall, at h/2, h/4, ...; -1: down to the shortest layer
# slot: cells across the ball that touches a face in the water, where the body is joined to another (an inner edge): 5; it stops at at deep halvings of hb, and at the smallest cell that keeps all unknowns under most_n, so that it fits 10 GiB (printed)
# solid: the cells asked for by inner edges carry the solid's own functions only, not its layer in the water (1), or all families (0)
# inn: pieces inside soft matter: no longer than half its thickness (2); at least two through it (1), as before (0): for comparison
# bmin: smallest cell at an edge, x cell (the plane form: the shortest layer; the same at rest)
SET = dict(W=2., walls=0, wl=-1, hb=.5, lays=1, l1=.25, lift=1e-8, ng=4, rs=.25, lev=8, wall=.5, anc=1, seg=.0625, ang=.4, tmax=.35, pc=1., cut=4., fault=0, two=0, gauge=1, bend=.5, bmin=.25, gap=2., slot=5., inn=2, deep=4, most_n=65000, solid=1, tear=0, prec=0, plift=1e-5, tol=1e-5, most=400)      # prec 0: direct; 1: steps, helper = the whole factor in singles, plift added; 2: each body with all its functions exact, room exact; 3: each family of each body exact, room exact
II = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2)); OFF = (.13, .29, .21)
def mul(a, b): return np.stack([a[0]*b[0]]+[a[i]*b[0]+a[0]*b[i] for i in (1, 2, 3)]+[a[4+k]*b[0]+a[1+i]*b[1+j]+a[1+j]*b[1+i]+a[0]*b[4+k] for k, (i, j) in enumerate(II)])
def comp(a, f, g, h): return np.stack([f+0*a[0]]+[g*a[i] for i in (1, 2, 3)]+[h*a[1+i]*a[1+j]+g*a[4+k] for k, (i, j) in enumerate(II)])
def inv(a): v = 1/a[0]; return comp(a, v, -v*v, 2*v**3)
def rest(a): b = -a; b[0] = 1-a[0]; return b
class Line:                                          # cubic splines on knots t: the four alive at x, with two slopes
    def __init__(s, t): s.t, s.n = np.asarray(t, float), len(t)-4
    def at(s, x): return np.clip(np.searchsorted(s.t, x, 'right')-1, 3, s.n-1)
    def __call__(s, x):
        i = s.at(x); t = lambda k: s.t[i+k]; N = [np.ones(len(x))]; D = {}
        for p in (1, 2, 3): z = [0*x]+N+[0*x]; q = [z[j]/np.where(j, t(j)-t(j-p), 1.) if 0 < j <= p else 0*x for j in range(p+2)]; D[p] = q; N = [(x-t(j-p))*q[j]+(t(j+1)-x)*q[j+1] for j in range(p+1)]
        a = [2*(D[2][j]-D[2][j+1]) for j in range(3)]; b = [0*x]+[a[j-1]/(t(j)-t(j-3)) for j in (1, 2, 3)]+[0*x]
        return i-3, np.stack([np.stack(N, 1), np.stack([3*(D[3][j]-D[3][j+1]) for j in range(4)], 1), np.stack([3*(b[j]-b[j+1]) for j in range(4)], 1)], 2)
# --- the mean distance
@nb.njit(cache=False)
def jm(a, b, o):
    o[0] = a[0]*b[0]
    for i in range(1, 4): o[i] = a[i]*b[0]+a[0]*b[i]
    k = 4
    for i in range(1, 4):
        for j in range(i, 4): o[k] = a[k]*b[0]+a[i]*b[j]+a[j]*b[i]+a[0]*b[k]; k += 1
@nb.njit(cache=False)
def jc(a, f, g, h, o):
    k = 4
    for i in range(1, 4):
        for j in range(i, 4): o[k] = h*a[i]*a[j]+g*a[k]; k += 1
    for i in range(1, 4): o[i] = g*a[i]
    o[0] = f
@nb.njit(cache=False)
def edge(p, u, z, o, w):                             # one end of a side: p to the side, u along it, z > 0 over the plane
    r2, q2, r, X, Y, a, b, c = w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]; r2[:] = 0; q2[:] = 0
    q2[0] = p*p+z*z; q2[1] = 2*p; q2[3] = 2*z; q2[4] = 2; q2[9] = 2; r2[:] = q2; r2[0] += u*u; r2[2] = 2*u; r2[7] = 2; v = r2[0]**.5; jc(r2, v, .5/v, -.25/v**3, r); a[:] = 0; a[0] = p; a[1] = 1; jm(a, r, X); Y[:] = 0; Y[0] = z*u; Y[2] = z; Y[3] = u; Y[8] = 1   # X = p r, Y = z u
    if Y[0]*Y[0] < .09*X[0]*X[0]:
        v = 1/X[0]; jc(X, v, -v*v, 2*v**3, a); jm(Y, a, b); jm(b, b, c); t = c[0]; f = g = h = 0.; pw = 1.      # c = tau, series C
        for k in range(1, 15): e = (-1.)**k/(2*k+1); f += e*pw; pw *= t
        pw = 1.
        for k in range(2, 16): e = (-1.)**k/(2*k+1)*(k-1); g += e*pw; pw *= t
        pw = 1.
        for k in range(3, 17): e = (-1.)**k/(2*k+1)*(k-1)*(k-2); h += e*pw; pw *= t
        jc(c, f, g, h, b); c[:] = 0; c[0] = u; c[2] = 1; jm(c, a, X); jm(X, X, Y); jm(Y, b, c); v = 1/q2[0]; jc(q2, v, -v*v, 2*v**3, a); a += c; jm(X, a, o)
        for i in range(10): o[i] = -o[i]
    else:
        Q = X[0]*X[0]+Y[0]*Y[0]; a[0] = math.atan(Y[0]/X[0]); k = 4
        for i in range(1, 4): a[i] = (X[0]*Y[i]-Y[0]*X[i])/Q
        for i in range(1, 4):
            for j in range(i, 4): a[k] = (X[j]*Y[i]+X[0]*Y[k]-Y[j]*X[i]-Y[0]*X[k])/Q-a[i]*2*(X[0]*X[j]+Y[0]*Y[j])/Q; k += 1
        b[:] = 0; b[0] = -z**-3; b[3] = 3*z**-4; b[9] = -12*z**-5; jm(a, b, o)
        v = 1/r[0]; jc(r, v, -v*v, 2*v**3, a); v = 1/q2[0]; jc(q2, v, -v*v, 2*v**3, b); jm(a, b, c); a[:] = 0; a[0] = u*p; a[1] = u; a[2] = p; a[5] = 1; jm(a, c, b); a[:] = 0; a[0] = z**-2; a[3] = -2*z**-3; a[9] = 6*z**-4; jm(a, b, c); o += c
@nb.njit(parallel=True, cache=False)
def faces(X, V, st, N):                              # sum over flat faces: corners V[st[f]:st[f+1]] in order round the outer normal N[f]
    n = len(X); S = np.zeros((10, n)); nf = len(N)
    for q in nb.prange(n):
        w = np.empty((8, 10)); o = np.empty(10); s = np.zeros(10); T = np.zeros(10); x = X[q]
        for f in range(nf):
            a, b = st[f], st[f+1]; m0, m1, m2 = N[f, 0], N[f, 1], N[f, 2]; z = (x[0]-V[a, 0])*m0+(x[1]-V[a, 1])*m1+(x[2]-V[a, 2])*m2; sg = 1. if z >= 0 else -1.; z = max(abs(z), 1e-13); wind = 0
            for k in range(a, b):
                i = k; j = k+1 if k+1 < b else a; e0, e1, e2 = V[j, 0]-V[i, 0], V[j, 1]-V[i, 1], V[j, 2]-V[i, 2]; L = (e0*e0+e1*e1+e2*e2)**.5; e0 /= L; e1 /= L; e2 /= L; c0, c1, c2 = e1*m2-e2*m1, e2*m0-e0*m2, e0*m1-e1*m0      # way out of the face, in its plane
                p = (V[i, 0]-x[0])*c0+(V[i, 1]-x[1])*c1+(V[i, 2]-x[2])*c2; u = (V[i, 0]-x[0])*e0+(V[i, 1]-x[1])*e1+(V[i, 2]-x[2])*e2
                if abs(p) < 1e-13: p = 1e-13
                T[:] = 0; edge(p, u+L, z, o, w); T += o; edge(p, u, z, o, w); T -= o
                d0 = (-c0, -c1, -c2); d1 = (-e0, -e1, -e2); d2 = (sg*m0, sg*m1, sg*m2); s[0] += T[0]
                for g in range(3): s[1+g] += T[1]*d0[g]+T[2]*d1[g]+T[3]*d2[g]
                h = 4
                for g in range(3):
                    for l in range(g, 3): s[h] += T[4]*d0[g]*d0[l]+T[7]*d1[g]*d1[l]+T[9]*d2[g]*d2[l]+T[5]*(d0[g]*d1[l]+d1[g]*d0[l])+T[6]*(d0[g]*d2[l]+d2[g]*d0[l])+T[8]*(d1[g]*d2[l]+d2[g]*d1[l]); h += 1
                if k == a: g0, g1, g2 = m1*e2-m2*e1, m2*e0-m0*e2, m0*e1-m1*e0      # across the first side, inwards
                y0 = (V[i, 0]-x[0])*g0+(V[i, 1]-x[1])*g1+(V[i, 2]-x[2])*g2; y1 = (V[j, 0]-x[0])*g0+(V[j, 1]-x[1])*g1+(V[j, 2]-x[2])*g2
                if y0 <= 0 and y1 > 0 and p > 0: wind += 1      # how often the sides go round x, by the signs the sides' own terms use
                if y0 > 0 and y1 <= 0 and p < 0: wind -= 1
            if wind != 0:
                F = 2*math.pi/z**3; s[0] += F; G = -3*F/z*sg; H = 12*F/z**2; s[1] += G*m0; s[2] += G*m1; s[3] += G*m2; s[4] += H*m0*m0; s[5] += H*m0*m1; s[6] += H*m0*m2; s[7] += H*m1*m1; s[8] += H*m1*m2; s[9] += H*m2*m2
        S[:, q] = s/(2*math.pi)
    return S
def ball(X, c, R):
    r = (X-c).T; q = np.zeros((10, len(X))); q[0] = (r*r).sum(0); q[1:4] = 2*r; q[4] = q[7] = q[9] = 2; v = np.sqrt(q[0]); r = comp(q, v, .5/v, -.25/v**3)
    p3 = lambda e: comp(r, (r[0]+e)**-3., -3*(r[0]+e)**-4., 12*(r[0]+e)**-5.); return R*mul(inv(r), p3(-R)-p3(R))
# --- bodies
def graded(l, h, top, extra=()):                     # pieces of 0..l doubling away from both ends
    a = [0.]
    while a[-1]+1.5*h < l/2: a.append(a[-1]+h); h = min(2*h, top)
    a = np.array(a); b = np.r_[a, l/2, l-a]; b = np.unique(np.round(np.r_[b, [v for v in extra if 0 < v < l]], 12)); return b
def even(l, top, extra=()):
    b = np.unique(np.round(np.r_[0, [v for v in extra if 1e-9 < v < l-1e-9], l], 12)); return np.concatenate([np.linspace(p, q, max(1, math.ceil((q-p)/top-1e-9))+1)[:-1] for p, q in zip(b[:-1], b[1:])]+[[l]])
def plain(b, x):
    q = b.inv(x)
    if b.shape == 'ball': return np.abs(np.linalg.norm(q, axis=-1)-b.half[0])
    if b.shape == 'steps': b = getattr(b, 'b', b); return np.where(np.any([((q > lo) & (q < hi)).all(-1) for lo, hi in b.boxes], 0), np.min([np.linalg.norm(np.maximum(np.maximum(lo-q, q-hi), 0), axis=-1) for lo, hi, a, sg in sides(b)[0]], 0), np.min([np.linalg.norm(np.maximum(np.maximum(lo-q, q-hi), 0), axis=-1) for lo, hi in b.boxes], 0))
    e = np.abs(q)-b.half; return np.where((e < 0).all(-1), -e.max(-1), np.linalg.norm(np.maximum(e, 0), axis=-1))
def sides(b):                                        # a union of boxes, cut along all their planes: outer faces (lo, hi, axis, sign), outer edges (lo, hi, axis, signs), outer corners (place, signs), solid cells (lo, hi)
    if hasattr(b, 'skin'): return b.skin
    g = [np.unique(np.round(b.boxes[:, :, a], 12)) for a in range(3)]; n = [len(v)-1 for v in g]; F = np.zeros([v+2 for v in n], bool); M, E, C, O = [], [], [], []; at = lambda i: np.array([g[a][i[a]] for a in range(3)])
    for i in np.ndindex(*n): m = np.array([(g[a][i[a]]+g[a][i[a]+1])/2 for a in range(3)]); F[tuple(np.array(i)+1)] = any((m > lo).all() and (m < hi).all() for lo, hi in b.boxes)
    for i in np.ndindex(*n):
        i = np.array(i)
        if not F[tuple(i+1)]: continue
        lo, hi = at(i), at(i+1); O.append((lo, hi)); e = np.eye(3, dtype=int)
        for a in range(3):
            j, k = [v for v in range(3) if v != a]
            for sg in (-1, 1):
                if not F[tuple(i+1+sg*e[a])]: p, q = lo.copy(), hi.copy(); p[a] = q[a] = (hi if sg > 0 else lo)[a]; M.append((p, q, a, sg))
            for sj, sk in itertools.product((-1, 1), repeat=2):
                if not (F[tuple(i+1+sj*e[j])] or F[tuple(i+1+sk*e[k])] or F[tuple(i+1+sj*e[j]+sk*e[k])]): p, q = lo.copy(), hi.copy(); p[j] = q[j] = (hi if sj > 0 else lo)[j]; p[k] = q[k] = (hi if sk > 0 else lo)[k]; E.append((p, q, a, sj, sk))
        for sg in itertools.product((-1, 1), repeat=3):
            if not any(F[tuple(i+1+np.array(d)*sg)] for d in itertools.product((0, 1), repeat=3) if any(d)): C.append((np.where(np.array(sg) > 0, hi, lo), sg))
    b.skin = (M, E, C, O); return b.skin
def touch(b, y, n, top, same=1e-9):                  # radius of the ball that touches the body's own face at y, on the side n points to, and the body again
    p, q = 0*y[:, 0], np.full(len(y), top); far = plain(b, y+top*n) >= top*(1-same)
    for _ in range(40): m = (p+q)/2; k = plain(b, y+m[:, None]*n) >= m*(1-same); p, q = np.where(k, m, p), np.where(k, q, m)
    return np.where(far, top, p)
def reach(c, y, n, top):                             # radius of the ball that touches the face at y from outside (normal n) and another body c; 0 where c covers y
    a, b = 0*y[:, 0], np.full(len(y), top); far = plain(c, y+top*n) >= top*(1-1e-9)
    for _ in range(40): m = (a+b)/2; k = plain(c, y+m[:, None]*n) >= m*(1-1e-9); a, b = np.where(k, m, a), np.where(k, b, m)
    return np.where(plain(c, y) < 1e-9, 0, np.where(far, top, a))
class Wall: shape, rigid, rho = 'room', True, 0.
class Body:
    def __init__(s, S, b, i, hb, W, lays, o, h0=1., tie=(), stop=0., whole=()):
        s.tie, s.marks, s.inner = tie, {}, [[], [], []]; s.b, s.i, s.hb, s.W, s.lays, s.rigid, s.shape = b, i, hb, W, lays, b.rigid, b.shape; s.bend = b.shape == 'bent'; room = S.room
        if b.shape == 'room': s.c, s.half = room/2, room/2; s.fwd = lambda q: s.c+q; s.inv = lambda x: x-s.c
        else: s.c, s.half, s.fwd, s.inv = b.c, b.half, b.fwd, b.inv
        s.Rad = b.Rad if s.bend else np.inf; h = s.half; s.steps = s.shape == 'steps'
        if b.shape != 'ball':
            n = max(1, math.ceil(2*h[0]/o['seg'])) if s.bend else 1; s.qx = np.linspace(-h[0], h[0], n+1); V, st, N = [], [0], []; P = lambda *q: s.fwd(np.array(q, float))
            def put(v):
                v = np.array(v); m = np.cross(v[1]-v[0], v[2]-v[0]) if len(v) == 4 else np.cross(v[len(v)//2-1]-v[0], v[-1]-v[0]); m = m/np.linalg.norm(m); mid = s.fwd(s.inv(v).mean(0)*(1-1e-3)); w = 1. if m@(v.mean(0)-mid) > 0 or len(v) > 4 else -1.
                if len(v) > 4: w = 1. if m@(v[0]-s.c) > 0 else -1.
                V.extend(v if w > 0 else v[::-1]); st.append(len(V)); N.append(m*w)
            for p, q in () if s.shape == 'steps' else zip(s.qx[:-1], s.qx[1:]):
                for z in (-h[2], h[2]): put([P(p, -h[1], z), P(q, -h[1], z), P(q, h[1], z), P(p, h[1], z)])
            if s.shape == 'steps':
                for lo, hi, a, sg in sides(b)[0]: j, k = (a+1) % 3, (a+2) % 3; v = np.array([lo, lo, hi, hi]); v[1, j] = hi[j]; v[3, j] = lo[j]; v = s.fwd(v); m = np.zeros(3); m[a] = sg; m = s.fwd(m)-s.c; V.extend(v if sg > 0 else v[::-1]); st.append(len(V)); N.append(m)
            for y in () if s.shape == 'steps' else (-h[1], h[1]): put([P(p, y, -h[2]) for p in s.qx]+[P(p, y, h[2]) for p in s.qx[::-1]])
            for x in () if s.shape == 'steps' else (-h[0], h[0]): put([P(x, -h[1], -h[2]), P(x, h[1], -h[2]), P(x, h[1], h[2]), P(x, -h[1], h[2])])
            s.V, s.st, s.N = np.array(V), np.array(st), np.array(N)
        g = np.stack(np.meshgrid(*[np.linspace(-1, 1, 33)]*3, indexing='ij'), -1).reshape(-1, 3)*h; g = s.fwd(g); lo, hi = np.maximum(g.min(0)-1.5*W, -.01*hb), np.minimum(g.max(0)+1.5*W, room+.01*hb); s.lat = []; n0 = 0; w, Y = [], []
        for a in range(3):                           # where two faces look at each other through the body, and the width there
            if s.shape != 'box' and not s.bend: break
            j, k = [v for v in range(3) if v != a]
            if min(h[j], h[k]) > h[a]: u = [np.linspace(-h[v]+h[a], h[v]-h[a], max(2, math.ceil(2*(h[v]-h[a])/max(h[a], hb/8))+1)) for v in (j, k)]; q = np.zeros((2, len(u[0]), len(u[1]), 3)); q[..., j] = u[0][:, None]; q[..., k] = u[1]; q[0, ..., a] = -h[a]; q[1, ..., a] = h[a]; Y.append(s.fwd(q.reshape(-1, 3))); w.append(np.full(len(Y[-1]), 2*h[a]/o['wall']))
        if s.shape not in ('room', 'steps') and (o['bend'] or o['gap']):      # places all over the surface
            hs = min(o['bmin']/2, .125)*min(1., h0)
            if s.shape == 'ball': n = max(4, math.ceil(math.pi/2*h[0]/hs)); t = np.tan((np.arange(n+1)/n*2-1)*math.pi/4); q = np.stack(np.meshgrid([-1, 1], t, t, indexing='ij'), -1).reshape(-1, 3); q = np.concatenate([np.roll(q, a, 1) for a in range(3)]); q *= h[0]/np.linalg.norm(q, axis=1)[:, None]; e = np.full(len(q), 9.)
            else: q = np.concatenate([np.roll(np.stack(np.meshgrid([-h[a], h[a]], *[np.linspace(-h[(a+v) % 3], h[(a+v) % 3], math.ceil(2*h[(a+v) % 3]/hs)+1) for v in (1, 2)], indexing='ij'), -1).reshape(-1, 3), a, 1) for a in range(3)]); e = np.sort(s.half-np.abs(q), 1)[:, 1]
            y = s.fwd(q); v = np.full(len(q), np.inf)
            if o['bend']: v = np.where(e < 9., np.maximum(2*e/o['bend'], o['bmin']), np.inf)      # the circle that touches the face there and the next face round the edge
            if o['gap']: v = np.minimum(v, np.sqrt(2*h0*np.maximum(np.min([np.minimum(y, room-y).min(1)]+[plain(c, y) for k, c in enumerate(S.bodies) if c is not b and k not in tie], 0), 1e-9))/o['gap'])      # another surface at g: the length over which such a gap doubles between bodies whose radius is a cell
            w.append(v); Y.append(y)
        lo_, hi_ = lo, hi; w0 = list(w)
        if s.shape == 'steps':                       # one body with inner edges: squares of its faces, halved until they are half as long as the cell asked for
            T = []; fl = stop/min(1., h0)
            for lo, hi, a, sg in sides(b)[0]:
                j, k = [v for v in range(3) if v != a]; l = min(hi[j]-lo[j], hi[k]-lo[k], hb/2); u = [np.linspace(lo[v], hi[v], math.ceil((hi[v]-lo[v])/l-1e-9)+1) for v in (j, k)]; J, K = [v.ravel() for v in np.meshgrid(*[(v[:-1]+v[1:])/2 for v in u], indexing='ij')]; t = np.zeros((len(J), 7)); t[:, a], t[:, j], t[:, k], t[:, 3], t[:, 4] = sg*0+lo[a], J, K, a, sg; t[:, 5], t[:, 6] = u[0][1]-u[0][0], u[1][1]-u[1][0]; T.append(t)
            T = np.concatenate(T); opp = lambda y, a, sg, r_: np.any([(aa == a) & (ss == -sg) & (np.abs(np.linalg.norm(np.maximum(np.maximum(lo-y, y-hi), 0), axis=1)-r_) < 1e-6) for lo, hi, aa, ss in sides(b)[0]], 0)      # the ball touches a face that looks at this one
            while len(T):
                a, sg = T[:, 3].astype(int), T[:, 4]; n_ = np.arange(len(T)); q = T[:, :3]; N = np.zeros((len(T), 3)); N[n_, a] = sg; y = s.fwd(q); m = s.fwd(q+N)-y; top = 4*hb
                r_ = touch(s, y, -m, top); v = np.where(opp(q-r_[:, None]*N, a, sg, r_), 4*r_, np.maximum(4*r_, o['bmin'])); v0 = v; r_ = touch(s, y, m, top); f = opp(q+r_[:, None]*N, a, sg, r_) & (r_ < top)
                v = np.minimum(v, np.where(r_ >= top, np.inf, np.maximum(2*r_/(o['slot']*np.abs(m).sum(1)), fl) if o['slot'] else np.where(f, .4*r_/np.abs(m).sum(1), np.maximum(4*r_, o['bmin']))))      # slot=0: the older rule, a fifth only where two faces look at each other
                if o['gap']: ga = np.sqrt(2*h0*np.maximum(np.min([np.minimum(y, room-y).min(1)]+[plain(c, y) for k, c in enumerate(S.bodies) if c is not b], 0), 1e-9))/o['gap']; v, v0 = np.minimum(v, ga), np.minimum(v0, ga)
                Y.append(y); w.append(v); w0.append(v0); L_ = np.maximum(T[:, 5], T[:, 6]); k = (L_ > v/2*(1+1e-9)) & (v < 2*hb/min(1., h0)); T, a = T[k], a[k]; Q_ = []
                for d in itertools.product((-.25, .25), repeat=2): t = T.copy(); n_ = np.arange(len(t)); j, k = np.where(a == 0, 1, 0), np.where(a == 2, 1, 2); t[n_, j] += d[0]*T[:, 5]; t[n_, k] += d[1]*T[:, 6]; t[:, 5:] /= 2; Q_.append(t)
                T = np.concatenate(Q_)
        lo, hi = lo_, hi_
        if o['slot'] and tie and s.shape == 'box':    # inner edges: squares of the surface, halved until they are half as long as the cell asked for there
            u = [np.linspace(-v, v, max(1, math.ceil(2*v/(hb/2)))+1) for v in h]; T = []
            for a in range(3):
                j, k = [v for v in range(3) if v != a]; J, K = [v.ravel() for v in np.meshgrid((u[j][:-1]+u[j][1:])/2, (u[k][:-1]+u[k][1:])/2, indexing='ij')]
                for sg in (-1, 1): t = np.zeros((len(J), 5)); t[:, a], t[:, j], t[:, k] = sg*h[a], J, K; t[:, 3] = a; t[:, 4] = max(u[j][1]-u[j][0], u[k][1]-u[k][0]); T.append(t)
            T = np.concatenate(T); fl = stop/min(1., h0)
            while len(T):
                a = T[:, 3].astype(int); n_ = np.arange(len(T)); N = np.zeros((len(T), 3)); N[n_, a] = np.sign(T[n_, a]); y = s.fwd(T[:, :3]); m = s.fwd(T[:, :3]+N)-y; r_ = np.min([reach(S.bodies[k], y, m, 4*hb) for k in whole], 0); k = r_ > 0; T, y, m, r_, a = T[k], y[k], m[k], r_[k], a[k]; v = np.maximum(np.where(r_ < 4*hb, 2*r_/(o['slot']*np.abs(m).sum(1)), np.inf), fl); Y.append(y); w.append(v); w0.append(np.full(len(v), np.inf)); k = (T[:, 4] > np.maximum(v/2, fl/2)) & (v < 2*hb); T, a = T[k], a[k]; Q_ = []
                for d in itertools.product((-.25, .25), repeat=2): t = T.copy(); n_ = np.arange(len(t)); t[n_, (a+1) % 3] += d[0]*T[:, 4]; t[n_, (a+2) % 3] += d[1]*T[:, 4]; t[:, 4] /= 2; Q_.append(t[(np.abs(t[:, :3]) <= h+1e-12).all(1)])
                T = np.concatenate(Q_)
        w, w0, Y = (np.concatenate(w), np.concatenate(w0), np.concatenate(Y)) if w else (np.zeros(0), np.zeros(0), np.zeros((0, 3)))
        keep = []; w, w0 = w*min(1., h0), w0*min(1., h0)                             # finer cells: these with them
        for j in range(int(o['lev'])+1):
            c = hb/2**j; k = w < 2*c
            if j and not k.any(): break
            p0, p1 = (np.floor(lo/hb)-3, np.ceil(hi/hb)+4) if not j else (np.floor(Y[k].min(0)/hb)-1-math.ceil(8/2**j), np.ceil(Y[k].max(0)/hb)+1+math.ceil(8/2**j))
            l = [Line((np.arange(p0[a], p1[a], 2.**-j)+OFF[a])*hb) for a in range(3)]; m = np.ones([v.n for v in l], bool)
            if j:
                m[:] = False; i = [l[a].at(Y[k][:, a])-3 for a in range(3)]
                for d in itertools.product(range(4), repeat=3): m[i[0]+d[0], i[1]+d[1], i[2]+d[2]] = True
            else:
                for a in range(3): t = l[a].t; q = (t[4:] > lo[a]+1e-9) & (t[:-4] < hi[a]-1e-9); m &= q.reshape([-1 if v == a else 1 for v in range(3)])       # functions that touch the coat
            kp = np.ones(int(m.sum()), bool)
            if j and o['solid'] and True:   # which of them the other rules ask for too
                m2 = np.zeros(m.shape, bool); k = w0 < 2*c; i = [l[a].at(Y[k][:, a])-3 for a in range(3)]
                for d in itertools.product(range(4), repeat=3): m2[i[0]+d[0], i[1]+d[1], i[2]+d[2]] = True
                kp = m2[m]
            keep.append(kp); mp = np.full(m.size, -1); mp[m.ravel()] = n0+np.arange(m.sum()); n0 += int(m.sum()); s.lat.append((c, l, mp))
        s.np = n0; s.keep = np.concatenate(keep); l = s.lat[0][1]; q = np.stack([v.ravel() for v in np.meshgrid(*[(v.t[1:-3]+v.t[3:-1])/2 for v in l], indexing='ij')], 1); s.live = int((s.dist(q) < W+.4*hb).sum()); s.halved = lambda: 3*(not s.rigid)*(s.np-len(keep[0]))+int(s.keep[len(keep[0]):].sum())*(3*(s.nf-(not s.rigid))-2*s.gauge); s.cost = np.concatenate([np.full((q[2] >= 0).sum(), hb/q[0]) for q in s.lat]); s.gauge = int(o['gauge']) > (not s.rigid); s.nf = (not s.rigid)+len(lays)+s.gauge+int(o['two'])
    def S5(s, x): return ball(x, s.c, s.half[0]) if s.shape == 'ball' else faces(x, s.V, s.st, s.N)
    def d(s, x): S = s.S5(x); v = S[0]**(-1/3); return comp(S, v, -v/3/S[0], 4/9*v/S[0]**2)
    def dist(s, x):                                  # plain distance, for sizing cells only
        return plain(s, x)
    def ids(s, x):
        O = []
        for c, l, mp in s.lat: i = [l[a].at(x[:, a])-3 for a in range(3)]; O.append(mp[(((i[0][:, None]+np.arange(4))[:, :, None, None]*l[1].n+(i[1][:, None]+np.arange(4))[:, None, :, None])*l[2].n+(i[2][:, None]+np.arange(4))[:, None, None]).reshape(len(x), 64)])
        return O
    def size(s, x):
        if len(x) > 200000: return np.concatenate([s.size(x[i:i+200000]) for i in range(0, len(x), 200000)])      # in parts: memory only
        z = np.full(len(x), s.hb)
        if len(s.lat) > 1:
            for (c, l, mp), I in zip(s.lat, s.ids(x)): z = np.where((I >= 0).any(1), c, z)
        return z
    def least(s, x): return np.min([s.size(x)]+[c.size(x) for c in s.mates], 0)      # smallest cell alive at x, bodies joined to this one too: their functions reach into its points
    # places and rays: param cells -> q (place in the body's own box), N (its direction), weight A + B t + C t^2; bent bodies: q is bent afterwards
    def patches(s, hm, o):
        h = s.half; top = s.hb/2; O = []
        if s.shape == 'ball':
            n = max(3, math.ceil(math.pi/2*h[0]/top/1.3)); e = np.linspace(-1, 1, n+1)*math.pi/4
            for a in range(3):
                for sg in (-1, 1):
                    def f(u, v, a=a, sg=sg): p, q = np.tan(u), np.tan(v); r = np.sqrt(1+p*p+q*q); N = np.stack([sg/r, p/r, q/r], 1); N = np.roll(N, a, 1); J = (1+p*p)*(1+q*q)/r**3; return h[0]*N, N, J*h[0]**2, 2*J*h[0], J
                    O.append((e, e, f))
            return O
        an = np.linspace(0, math.pi/2, max(1, round(math.pi/2/o['ang']))+1)
        if s.shape == 'steps':
            M, E, C, _ = sides(s.b); gr = lambda lo, hi: lo+graded(hi-lo, min(hm, (hi-lo)/4), top)
            for lo, hi, a, sg in M:
                j, k = [v for v in range(3) if v != a]
                def f(u, v, a=a, j=j, k=k, sg=sg, z=lo[a]): q = np.zeros((len(u), 3)); q[:, a], q[:, j], q[:, k] = z, u, v; N = np.zeros_like(q); N[:, a] = sg; return q, N, 0*u+1, 0*u, 0*u
                O.append((gr(lo[j], hi[j]), gr(lo[k], hi[k]), f))
            for lo, hi, a, sj, sk in E:
                j, k = [v for v in range(3) if v != a]
                def f(u, v, a=a, j=j, k=k, sj=sj, sk=sk, z=lo): q = np.tile(z, (len(u), 1)); q[:, a] = u; N = np.zeros_like(q); N[:, j], N[:, k] = sj*np.cos(v), sk*np.sin(v); return q, N, 0*u, 0*u+1, 0*u
                O.append((gr(lo[a], hi[a]), an, f))
            for z, sg in C:
                def f(u, v, sg=np.array(sg), z=z): N = np.stack([np.sin(u)*np.cos(v), np.sin(u)*np.sin(v), np.cos(u)], 1)*sg; return np.tile(z, (len(u), 1)), N, 0*u, 0*u, np.sin(u)
                O.append((an, an, f))
            return O
        g = [graded(2*v, hm, top)-v for v in h]; rm = s.shape == 'room'
        for a in range(3):
            j, k = [v for v in range(3) if v != a]
            for sg in (-1, 1):
                def f(u, v, a=a, j=j, k=k, sg=sg): q = np.zeros((len(u), 3)); q[:, a], q[:, j], q[:, k] = sg*h[a], u, v; N = np.zeros_like(q); N[:, a] = -sg if rm else sg; return q, N, 0*u+1, 0*u, 0*u
                M = s.marks.get((a, sg), {}); O.append((*[np.unique(np.round(np.r_[g[v], M[v]], 12)) if v in M else g[v] for v in (j, k)], f))
        if rm: return O
        an = np.linspace(0, math.pi/2, max(1, round(math.pi/2/o['ang']))+1)
        for a in range(3):
            j, k = [v for v in range(3) if v != a]
            for sj, sk in itertools.product((-1, 1), repeat=2):
                def f(u, v, a=a, j=j, k=k, sj=sj, sk=sk): q = np.zeros((len(u), 3)); q[:, a], q[:, j], q[:, k] = u, sj*h[j], sk*h[k]; N = np.zeros_like(q); N[:, j], N[:, k] = sj*np.cos(v), sk*np.sin(v); return q, N, 0*u, 0*u+1, 0*u
                O.append((g[a], an, f))
        for sg in itertools.product((-1, 1), repeat=3):
            def f(u, v, sg=np.array(sg)): N = np.stack([np.sin(u)*np.cos(v), np.sin(u)*np.sin(v), np.cos(u)], 1)*sg; return np.tile(sg*h, (len(u), 1)), N, 0*u, 0*u, np.sin(u)
            O.append((an, an, f))
        return O
    def bent(s, q): return (s.Rad-q[..., 2])/s.Rad if s.bend else 1.
class Form:
    def __init__(s, S, cell=1., lift=1., **kw):
        s.S = S; o = s.o = {**SET, **{k: v for k, v in kw.items() if k in SET}}; h = s.h = cell; s.hb = hb = o['hb']*h; al = S.al; s.lift = o['lift']*lift; W = o['W']*h; s.w = 1.3*h; s.w0 = min(W, h); lays = [h*o['l1']/4**j for j in range(int(o['lays']))]
        if o['anc'] and al and al**-.5 < lays[-1]: dl = al**-.5; m = max(1, math.ceil(math.log(lays[-1]/dl, 4)-.4)); lays += [dl*4.**j for j in range(m-1, -1, -1)]
        s.lays = lays; wl = int(o['wl']); wl = s.wl = max(0, math.floor(math.log2(h/lays[-1])+1e-9)) if wl < 0 else wl; far = .9 if wl else .35; s.ln = [Line(np.sort(np.r_[[0.]*4, [v for v in np.arange(f*hb, L, h) if far*h < v < L-far*h]+[v for j in range(1, wl+1) for v in (h/2**j, L-h/2**j)], [L]*4])) for L, f in zip(S.room, OFF)]; n = [l.n for l in s.ln]; m = np.zeros(n, bool); m[2:-2, 2:-2, 2:-2] = True; s.rm = np.full(m.size, -1); s.rm[m.ravel()] = np.arange(m.sum()); s.nr = int(m.sum())
        s.over = {}; s.tied = {frozenset(q) for q in S.d.get('welds', [])}
        for i, j in S.d.get('welds', []):            # joined bodies: the stiffer one's fade goes on into the other
            i, j = (i, j) if S.bodies[i].rigid or S.bodies[i].ratio >= S.bodies[j].ratio else (j, i); s.over.setdefault(j, []).append(i)
            if S.bodies[j].rigid or 'box' != S.bodies[i].shape or 'box' != S.bodies[j].shape: raise ValueError('joined: only a soft box on a box is written')
        make = lambda c: [Body(S, b, i, hb, W, lays, o, h, [k for k in range(len(S.bodies)) if frozenset((i, k)) in s.tied], c, s.whole(i)) for i, b in enumerate(S.bodies)]; s.stop = hb
        if o['slot'] and (s.tied or any(b.shape == 'steps' for b in S.bodies)):                     # the smallest cell at inner edges: halved while all unknowns stay under most_n
            for j in range(1, int(o['deep'])+1):
                B = make(hb/2**j); n = 3*s.nr+sum(b.live*(3*b.nf-2*b.gauge)+b.halved() for b in B)
                if j > 1 and n > o['most_n']: break
                s.b, s.stop, s.guess = B, hb/2**j, n
            print('  inner edges: smallest cell %.4g (about %d unknowns; the next halving %d, over %d)' % (s.stop, s.guess, n, o['most_n']), flush=True)
        else: s.b = make(hb)
        for k, b in enumerate(s.b): b.mates = [s.b[t] for t in s.whole(k)]
        for j, u in s.over.items():
            for i in u: s.joint(s.b[i], s.b[j])
        if o['walls']: s.b.append(Body(S, Wall(), -9, hb, W, lays, o, h)); s.b[-1].mates = []
        s.of = np.cumsum([s.nr]+[b.np*b.nf for b in s.b]); s.nn = int(s.of[-1]); s.n = 3*s.nn; s.nb = len(S.bodies)      # nn functions, three parts each; the six motions of each body beside them
    def whole(s, i):                             # the bodies joined to body i, straight or through others
        o = {i}
        while True:
            n = o | {k for q in s.tied if q & o for k in q}
            if n == o: return sorted(o-{i})
            o = n
    def joint(s, p, q):                          # the end of q lies on a face of p: points get closer towards it, on both sides
        l = min([s.hb/8]+s.lays); g = [0.]+[l*2.**j for j in range(20) if l*2.**j < max(p.W, s.hb)]; ok = False
        for a in range(3):
            for sg in (-1, 1):
                e = np.zeros(3); e[a] = sg*q.half[a]; z = p.inv(q.fwd(e)[None])[0]; k = np.flatnonzero(np.abs(np.abs(z)-p.half) < 1e-7*(1+p.half))
                if len(k) == 1 and (np.abs(z) < p.half+1e-7).all():
                    ok = True; q.inner[a] += [q.half[a]+sg*(q.half[a]-v) for v in g if v < 2*q.half[a]]; k = k[0]; c = p.inv(q.fwd(np.array(list(itertools.product((-1, 1), repeat=3)))*q.half)); m = {}
                    for t in range(3):
                        u = np.unique(np.round(c[:, t], 9))
                        if t != k and len(u) == 2: m[t] = [v for w in u for d in g if d < s.hb for v in (w-d, w+d) if abs(v) < p.half[t]-1e-6]
                    p.marks[(k, 1 if z[k] > 0 else -1)] = m
        if not ok: raise ValueError('joined: the end of the softer body must lie on a face of the other')
    # --- the measure
    def measure(s, x, lab):                          # for each body: jets of d, s, and its share of the points
        D = [np.zeros((10, len(x))) for _ in s.b]; O = []
        for k, b in enumerate(s.b): m = np.flatnonzero(lab != b.i); D[k][:, m] = b.d(x[m])
        w = []
        if not s.o['walls']:
            for a in range(3):
                for lo in (0, 1): v = np.zeros((10, len(x))); v[0] = s.S.room[a]-x[:, a] if lo else x[:, a]; v[1+a] = -1 if lo else 1; w.append(v)
        for k, b in enumerate(s.b):
            m = np.flatnonzero(((lab == -1) | np.isin(lab, [l for l in b.tie if k in s.over.get(l, [])])) & (D[k][0] < b.W)); T = D[k][:, m]; one = 0*T; one[0] = 1/b.W; Z = s.more(T, None, one)
            for l in range(len(s.b)): Z = Z if l == k or l in b.tie else s.more(T, Z, inv(T+D[l][:, m]))
            Q = s.more(T, Z, 0*one+np.r_[1/s.h, np.zeros(9)][:, None])      # for sharing out the points: a limit of one cell, the walls no limit
            for v in w: Z = s.more(T, Z, inv(T+v[:, m]))
            O.append((m, T, s.share(T, Z), s.share(T, Q)[0], Z))
        return O
    @staticmethod
    def p4(q): f = q[0]; return comp(q, f**4, 4*f**3, 12*f*f)
    @classmethod
    def more(s, T, Z, c): c4 = s.p4(c); return c4 if Z is None else Z+mul(rest(mul(s.p4(T), Z)), c4)
    @staticmethod
    def share(T, Z): z = Z[0]; v = z**.25; return mul(T, comp(Z, v, v/4/z, -3/16*v/z**2))
    def factors(s, x, lab):                          # jets of every family's factor: room; for each body H, P_0, P_1, ...; shares
        n = len(x); r = np.zeros((10, n)); r[0] = 1; O, Hs, M, full = [None]*len(s.b), [None]*len(s.b), s.measure(x, lab), {}
        for kb in sorted(range(len(s.b)), key=lambda k: k in s.over):
            b, (m, T, q, vp, Z) = s.b[kb], M[kb]; up = None      # joined under stiffer ones: times 1 - their shares
            for i in s.over.get(kb, []): up = rest(full[i]) if up is None else mul(up, rest(full[i]))
            v = q[0]; ins = lab == b.i; H = np.zeros((10, n)); H[:, m] = comp(q, (1-v)**2*(1+2*v), -6*v*(1-v), 12*v-6); H[0, ins] = 1; H = H if up is None else mul(up, H); full[kb] = H; r -= H; h = np.zeros(n); h[m] = np.where(vp < 1, (1-vp)**2*(1+2*vp), 0); h[ins] = 1; h = h if up is None else h*up[0]; Hs[kb] = h; E = comp(q, (1-v)**2, -2*(1-v), 2+0*v); TE = mul(T, E); P = [mul(TE, q)] if s.o['two'] else []
            for L in b.lays: e = 0*T; e[0] = L; P.append(mul(TE, s.share(T, s.more(T, Z, inv(T+e)))))      # the layer: one limit more in the same measure
            F = []
            if s.o['fault'] == 1: P[0] = 0*P[0]      # planted: the layer left out
            for p in P: f = np.zeros((10, n)); f[:, m] = p; F.append(f if up is None else mul(up, f))
            O[kb] = (H, F)
        for k, b in enumerate(s.b):                  # inside a body the shares sum to one; joined under two stiffer ones they pass one by the product of their fades, and the room's flow takes that back inside as it does outside
            if s.o['tear'] and b.i >= 0: r[:, lab == b.i] = 0      # planted (the older rule): nought inside, not outside
        return r, O, Hs
    # --- the points
    def way(s, b, X, N):                             # along a ray in the body's own box: first stop, end, crossings with other bodies
        t = np.linspace(0, s.w, 25); n = len(X); place = lambda T: b.fwd(X[:, None]+T[..., None]*N[:, None]); wd = lambda x: np.minimum(x, s.S.room-x).min(-1)
        if b.shape == 'room': i = np.abs(N).argmax(1); g = b.half-np.abs(X); g[np.arange(n), i] = 9e9; end = np.minimum(s.w, np.minimum(g.min(1), b.half[i]))
        else:
            out = wd(place(np.tile(t, (n, 1)))) < 0; k = out.any(1); end = np.full(n, s.w); a = np.where(k, t[np.maximum(out.argmax(1)-1, 0)], 0); c = a+t[1]
            for _ in range(45): m = (a+c)/2; z = wd(place(m[:, None])[:, 0]) < 0; a, c = np.where(z, a, m), np.where(z, m, c)
            end = np.where(k, a, end)
            if b.shape == 'steps': m = b.fwd(X+N)-b.fwd(X); end = np.minimum(end, touch(b, b.fwd(X), m, s.w))      # each place belongs to the nearest face, edge or corner
        cr = []
        for c in s.b:
            if c is b or c.i < 0: continue
            if b.bend or c.bend: raise ValueError('bent bodies beside others: not written')
            p = c.inv(b.fwd(X)); q = c.inv(b.fwd(X+N))-p
            if c.shape == 'ball': B, C = (p*q).sum(1), (p*p).sum(1)-c.half[0]**2; D = B*B-C; k = D > 0; D = np.sqrt(np.maximum(D, 0)); t0, t1 = -B-D, -B+D
            else: q = np.where(np.abs(q) < 1e-14, 1e-14, q); u, v = (1e-9-c.half-p)/q, (c.half-1e-9-p)/q; t0, t1 = np.minimum(u, v).max(1), np.maximum(u, v).min(1); k = t1 > t0
            if s.S.d.get('welds') and c.i in b.tie: t0 = np.where((np.abs(t0) < 1e-7) & (t1 > 1e-7), 1e-9, t0)      # from the joint straight into the other
            k &= (t0 > 1e-12) & (t0 < end); cr.append(np.where(k[:, None], np.stack([t0, t1], 1), np.inf))
        first = np.minimum(end, np.min([v[:, 0] for v in cr], 0)) if cr else end; return first, end, cr
    def rays(s, b):
        g, w = np.polynomial.legendre.leggauss(int(s.o['ng'])); g = (g+1)/2; w = w/2; e = np.array([.02, .25, .5, .75, .98]); O = []
        for cu, cv, f in b.patches(min([s.hb/8]+b.lays[-1:]), s.o):
            C = np.stack([v.ravel() for v in np.meshgrid(np.arange(len(cu)-1), np.arange(len(cv)-1), indexing='ij')], 1); C = np.c_[cu[C[:, 0]], cu[C[:, 0]+1], cv[C[:, 1]], cv[C[:, 1]+1]]; C = np.c_[C, np.full(len(C), s.o['cut'])]
            while len(C):                            # cells round the body are halved until the free way over them changes by less than a factor 2, and to the finest lattice cell
                U = C[:, :1]+(C[:, 1:2]-C[:, :1])*e; V = C[:, 2:3]+(C[:, 3:4]-C[:, 2:3])*e; u = np.repeat(U, 5, 1).ravel(); v = np.tile(V, (1, 5)).ravel(); X, N, *_ = f(u, v); t = s.way(b, X, N)[0].reshape(-1, 5, 5); t = np.maximum(t, 1e-9); cu_ = (t.max(1)/t.min(1)).max(1) > 2; cv_ = (t.max(2)/t.min(2)).max(1) > 2; X = X.reshape(-1, 25, 3)
                if len(b.lat) > 1 or b.mates: sz = b.least(b.fwd(X[:, 12])); L = lambda p, q: np.linalg.norm(X[:, p]-X[:, q], axis=1)/.48*.5; cu_ |= np.linalg.norm(X[:, 22]-X[:, 2], axis=1)/.96 > s.o["pc"]*sz; cv_ |= np.linalg.norm(X[:, 14]-X[:, 10], axis=1)/.96 > s.o["pc"]*sz
                dead = C[:, 4] <= 0; cu_ &= ~dead; cv_ &= ~dead; k = ~(cu_ | cv_); D = C[k]
                if len(D):
                    u = D[:, :1]+(D[:, 1:2]-D[:, :1])*g; v = D[:, 2:3]+(D[:, 3:4]-D[:, 2:3])*g; u = np.repeat(u, len(g), 1).ravel(); v = np.tile(v, (1, len(g))).ravel(); a = ((D[:, 1]-D[:, 0])*(D[:, 3]-D[:, 2]))[:, None]*np.outer(w, w).ravel(); X, N, A, B, Q = f(u, v); a = a.ravel(); O.append((X, N, A*a, B*a, Q*a))
                E = [];
                for q, x_, y_ in zip(C[~k], cu_[~k], cv_[~k]):
                    us = [(q[0], (q[0]+q[1])/2), ((q[0]+q[1])/2, q[1])] if x_ else [(q[0], q[1])]; vs = [(q[2], (q[2]+q[3])/2), ((q[2]+q[3])/2, q[3])] if y_ else [(q[2], q[3])]; E += [(*u, *v, q[4]-.5*(x_+y_)-(.0 if x_ and y_ else .5)) for u in us for v in vs]
                C = np.array(E).reshape(-1, 5)
        return [np.concatenate(v) for v in zip(*O)]
    def points(s):
        ng = int(s.o['ng']); g, w = np.polynomial.legendre.leggauss(ng); g = (g+1)/2; w = w/2; O = []; tm = s.o['tmax']*s.h
        for b in s.b:
            X, N, A, B, Q = s.rays(b); first, end, cr = s.way(b, X, N); least = min([s.h/2]+b.lays); J = np.maximum(1, np.ceil(np.log2(np.maximum(first/least, 1))-1e-9)).astype(int); P = []
            for j in range(J.max()+1): k = np.flatnonzero(J >= j); P.append((k, np.where(j == 0, 0., first[k]*2.**(j-1.-J[k])), first[k]*2.**(j-J[k]*1.)))
            for v in cr:                             # behind another body the coat goes on
                k = np.flatnonzero(v[:, 1] < end-1e-12); br = np.array([0, 1/8, 1/4, 1/2, 1.]); P += [(k, v[k, 1]+(end[k]-v[k, 1])*p, v[k, 1]+(end[k]-v[k, 1])*q) for p, q in zip(br[:-1], br[1:])]
            i, p0, p1 = [np.concatenate(v) for v in zip(*P)]
            while True:
                cut = p1-p0 > np.minimum(tm, s.o["pc"]*b.least(b.fwd(X[i]+((p0+p1)/2)[:, None]*N[i])))
                if not cut.any(): break
                m = (p0+p1)/2; i, p0, p1 = np.r_[i[~cut], i[cut], i[cut]], np.r_[p0[~cut], p0[cut], m[cut]], np.r_[p1[~cut], m[cut], p1[cut]]
            t = p0[:, None]+(p1-p0)[:, None]*g; q = (X[i, None]+t[..., None]*N[i, None]).reshape(-1, 3); W = ((p1-p0)[:, None]*w*(A[i, None]+B[i, None]*t+Q[i, None]*t*t)).ravel()*b.bent(q); x = b.fwd(q); l = np.full(len(x), -1); k = (s.S.where(x) == -1) & (x > 0).all(1) & (x < s.S.room).all(1); O.append((x[k], W[k], l[k], np.full(k.sum(), b.i), x[k]))
            if b.i >= 0 and (not b.rigid or b.b.rho > 0):       # inside
                e = [list(v) for v in b.inner]
                for L in s.S.loads:
                    for p in L.get('parts', []):
                        if p['on'] == b.b.name and p.get('box'):
                            for a in range(3): e[a] += [v+b.half[a] for v in np.array(p['box'])[:, a]]
                G = [even(2*v, min(s.hb/2, [9, v, b.half.min()][int(s.o['inn'])]), e[a])-v for a, v in enumerate(b.half)]
                if b.shape == 'ball': raise ValueError('ball with an inside: not written')
                if b.bend: G[0] = np.unique(np.round(np.r_[G[0], b.qx], 12))
                mesh = lambda G: [np.stack([v.ravel() for v in np.meshgrid(*[c[k] for c in G], indexing='ij')], 1) for k in (slice(None, -1), slice(1, None))]; lo, hi = mesh(G)
                if b.shape == 'steps': cl = lambda p, q, a: p[a]+even(q[a]-p[a], min(s.hb/2, [9, (q[a]-p[a])/2, (q-p).min()/2][int(s.o['inn'])]), [v-b.half[a]-p[a] for v in e[a]]); lo, hi = [np.concatenate(v) for v in zip(*[mesh([cl(p, q, a) for a in range(3)]) for p, q in sides(b.b)[3]])]
                done = []; pr = np.array(list(itertools.product((-.49, .49), repeat=3))+[(0, 0, 0)])
                while len(lo):                       # pieces no longer than the smallest cell that is alive in them
                    z = np.min([b.least(b.fwd((lo+hi)/2+(hi-lo)*p)) for p in pr], 0)*s.o['pc'] if len(b.lat) > 1 or b.mates else np.full(len(lo), 9.); ax = hi-lo > 1.01*z[:, None]; cut = ax.any(1); done.append((lo[~cut], hi[~cut])); lo, hi, ax = lo[cut], hi[cut], ax[cut]; c = (lo+hi)/2; Pp = [(np.where(np.array(d) & ax, c, lo)[k], np.where((np.array(d) == 0) & ax, c, hi)[k]) for d in itertools.product((0, 1), repeat=3) for k in [(ax | (np.array(d) == 0)).all(1)]]; lo, hi = [np.concatenate(v) for v in zip(*Pp)]
                lo, hi = [np.concatenate(v) for v in zip(*done)]; T = np.stack([v.ravel() for v in np.meshgrid(g, g, g, indexing='ij')], 1); q = (lo[:, None]+(hi-lo)[:, None]*T).reshape(-1, 3); W = ((hi-lo).prod(1)[:, None]*np.einsum('i,j,k->ijk', w, w, w).ravel()).ravel()
                if b.bend:                           # flat pieces, as the distance sees them
                    j = np.clip(np.searchsorted(b.qx, q[:, 0])-1, 0, len(b.qx)-2); a0, a1 = b.qx[j], b.qx[j+1]; f = ((q[:, 0]-a0)/(a1-a0))[:, None]; at = lambda v: b.fwd(np.stack([v, q[:, 1], q[:, 2]], 1)); p, r = at(a0), at(a1); x = p+(r-p)*f; dz = lambda v: np.stack([-np.sin(v/b.Rad), 0*v, np.cos(v/b.Rad)], 1); T = (r-p)/(a1-a0)[:, None]; Z = dz(a0)*(1-f)+dz(a1)*f; W = W*np.abs(T[:, 0]*Z[:, 2]-T[:, 2]*Z[:, 0])
                else: x = b.fwd(q)
                O.append((x, W, np.full(len(x), b.i), np.full(len(x), -2), b.fwd(q*(1-1e-12))))
        O.append(s.room()); return [np.concatenate(v) for v in zip(*O)]
    def room(s):
        ng = int(s.o['ng']); g, w = np.polynomial.legendre.leggauss(ng); g = (g+1)/2; w = w/2; e = [np.unique(np.r_[0, [v for v in (np.arange(-1, L/s.hb+1)+f)*s.hb if .05*s.hb < v < L-.05*s.hb], L]) for L, f in zip(s.S.room, OFF)]; I = np.stack([v.ravel() for v in np.meshgrid(*[np.arange(len(v)-1) for v in e], indexing='ij')], 1); lo = np.stack([e[a][I[:, a]] for a in range(3)], 1); hi = np.stack([e[a][I[:, a]+1] for a in range(3)], 1); done = []; B = [b for b in s.b if b.i >= 0]
        while len(lo):
            c = (lo+hi)/2; sz = (hi-lo).max(1); dm = np.min([b.dist(c) for b in B], 0); k = ~((s.S.where(c) >= 0) & (dm > .87*sz)); lo, hi, c, sz, dm = lo[k], hi[k], c[k], sz[k], dm[k]; fn = np.min([b.size(c) for b in B], 0); lw = min([s.h/2**max(1, s.wl)]+[4*v for v in s.lays[1:]])
            cut = ((sz > 1.01*np.where(fn < s.hb, fn, s.o['rs']*s.h)) & (dm < .87*sz+s.w)) | ((sz > 1.01*np.maximum(.7*dm, s.h/8)) & (dm < 2.5*sz)); ax = cut[:, None] | ((hi-lo > 1.01*np.maximum(lw, np.minimum(c, s.S.room-c))) & (len(s.lays) > 1 or s.wl > 0)); cut = ax.any(1)      # beside walls only across them
            done.append((lo[~cut], hi[~cut])); lo, hi, c, ax = lo[cut], hi[cut], c[cut], ax[cut]; P = [(np.where(np.array(d) & ax, c, lo)[k], np.where((np.array(d) == 0) & ax, c, hi)[k]) for d in itertools.product((0, 1), repeat=3) for k in [(ax | (np.array(d) == 0)).all(1)]]; lo, hi = np.concatenate([p[0] for p in P]), np.concatenate([p[1] for p in P])
        lo, hi = [np.concatenate(v) for v in zip(*done)]; dl = hi-lo; T = np.stack([v.ravel() for v in np.meshgrid(g, g, g, indexing='ij')], 1); x = (lo[:, None]+dl[:, None]*T).reshape(-1, 3); W = (dl.prod(1)[:, None]*np.einsum('i,j,k->ijk', w, w, w).ravel()).ravel(); k = s.S.where(x) == -1; k = np.flatnonzero(k); return x[k], W[k], np.full(len(k), -1), np.full(len(k), -1), x[k]
# --- the energy (six motions: rigid bodies only; a soft body's own splines hold them already)
@nb.njit(cache=False)
def write(A, r, n, p, g, h, c, a, b):                # part c of psi with gradient g and second slopes h (xx xy xz yy yz zz): five strains, three speeds
    if c == 0: xx, yy, zz, xy, xz, yz, u, v, w = 0., h[4], -h[4], .5*h[2], -.5*h[1], .5*(h[5]-h[3]), 0., g[2], -g[1]
    elif c == 1: xx, yy, zz, xy, xz, yz, u, v, w = -h[2], 0., h[2], -.5*h[4], .5*(h[0]-h[5]), .5*h[1], -g[2], 0., g[0]
    else: xx, yy, zz, xy, xz, yz, u, v, w = h[1], -h[1], 0., .5*(h[3]-h[0]), .5*h[4], -.5*h[2], g[1], -g[0], 0.
    A[r, p] += a*(xx-yy)*.7071067811865476; A[r, n+p] += a*zz*1.224744871391589; A[r, 2*n+p] += a*xy*1.4142135623730951; A[r, 3*n+p] += a*xz*1.4142135623730951; A[r, 4*n+p] += a*yz*1.4142135623730951; A[r, 5*n+p] += b*u; A[r, 6*n+p] += b*v; A[r, 7*n+p] += b*w
@nb.njit(parallel=True, cache=False)
def rows(A, G, pos, bx, by, bz, F, a, b):
    n = len(a)
    for th in nb.prange(8):
        g = np.empty(3); h = np.empty(6)
        for p in range(n*th//8, n*(th+1)//8):
            if F[0, p] == 0. and F[1, p] == 0. and F[2, p] == 0. and F[3, p] == 0. and F[4, p] == 0. and F[7, p] == 0.: continue
            f0, fx, fy, fz, fxx, fxy, fxz, fyy, fyz, fzz = F[0, p], F[1, p], F[2, p], F[3, p], F[4, p], F[5, p], F[6, p], F[7, p], F[8, p], F[9, p]
            for i in range(4):
                for j in range(4):
                    for k in range(4):
                        q = G[p, 16*i+4*j+k]
                        if q < 0: continue
                        x0, x1, x2, y0, y1, y2, z0, z1, z2 = bx[p, i, 0], bx[p, i, 1], bx[p, i, 2], by[p, j, 0], by[p, j, 1], by[p, j, 2], bz[p, k, 0], bz[p, k, 1], bz[p, k, 2]
                        N = x0*y0*z0; Nx = x1*y0*z0; Ny = x0*y1*z0; Nz = x0*y0*z1; g[0] = fx*N+f0*Nx; g[1] = fy*N+f0*Ny; g[2] = fz*N+f0*Nz
                        h[0] = fxx*N+2*fx*Nx+f0*x2*y0*z0; h[1] = fxy*N+fx*Ny+fy*Nx+f0*x1*y1*z0; h[2] = fxz*N+fx*Nz+fz*Nx+f0*x1*y0*z1; h[3] = fyy*N+2*fy*Ny+f0*x0*y2*z0; h[4] = fyz*N+fy*Nz+fz*Ny+f0*x0*y1*z1; h[5] = fzz*N+2*fz*Nz+f0*x0*y0*z2; r = 3*pos[q]
                        for c in range(3): write(A, r+c, n, p, g, h, c, a[p], b[p])
@nb.njit(parallel=True, cache=False)
def still(A, G, pos, bx, by, bz, F, a, b):           # potentials without a flow of their own: H x gradient of a spline c; flow = grad H x grad c
    n = len(a)
    for th in nb.prange(8):
        t = np.empty((3, 3)); H = np.empty((3, 3)); C = np.empty((3, 3))
        for p in range(n*th//8, n*(th+1)//8):
            if F[1, p] == 0. and F[2, p] == 0. and F[3, p] == 0.: continue
            hx, hy, hz = F[1, p], F[2, p], F[3, p]; H[0, 0] = F[4, p]; H[0, 1] = H[1, 0] = F[5, p]; H[0, 2] = H[2, 0] = F[6, p]; H[1, 1] = F[7, p]; H[1, 2] = H[2, 1] = F[8, p]; H[2, 2] = F[9, p]
            for i in range(4):
                for j in range(4):
                    for k in range(4):
                        q = G[p, 16*i+4*j+k]
                        if q < 0: continue
                        x0, x1, x2, y0, y1, y2, z0, z1, z2 = bx[p, i, 0], bx[p, i, 1], bx[p, i, 2], by[p, j, 0], by[p, j, 1], by[p, j, 2], bz[p, k, 0], bz[p, k, 1], bz[p, k, 2]; cx, cy, cz = x1*y0*z0, x0*y1*z0, x0*y0*z1
                        C[0, 0] = x2*y0*z0; C[0, 1] = C[1, 0] = x1*y1*z0; C[0, 2] = C[2, 0] = x1*y0*z1; C[1, 1] = x0*y2*z0; C[1, 2] = C[2, 1] = x0*y1*z1; C[2, 2] = x0*y0*z2
                        for l in range(3): t[0, l] = H[1, l]*cz+hy*C[2, l]-H[2, l]*cy-hz*C[1, l]; t[1, l] = H[2, l]*cx+hz*C[0, l]-H[0, l]*cz-hx*C[2, l]; t[2, l] = H[0, l]*cy+hx*C[1, l]-H[1, l]*cx-hy*C[0, l]
                        r = 3*pos[q]; A[r, p] += a[p]*(t[0, 0]-t[1, 1])*.7071067811865476; A[r, n+p] += a[p]*t[2, 2]*1.224744871391589; v = a[p]*.7071067811865476; A[r, 2*n+p] += v*(t[0, 1]+t[1, 0]); A[r, 3*n+p] += v*(t[0, 2]+t[2, 0]); A[r, 4*n+p] += v*(t[1, 2]+t[2, 1]); A[r, 5*n+p] += b[p]*(hy*cz-hz*cy); A[r, 6*n+p] += b[p]*(hz*cx-hx*cz); A[r, 7*n+p] += b[p]*(hx*cy-hy*cx)
@nb.njit(parallel=True, cache=False)
def motions(A, r0, y, F, a, b):                      # the six motions times the fade: e x y / 2, and -|y|^2 e / 2
    n = len(a)
    for m in nb.prange(6):
        g = np.empty(3); h = np.empty(6); t = np.empty(10); o = np.empty(10); f = np.empty(10)
        for p in range(n):
            f[:] = F[:, p]
            for c in range(3):
                t[:] = 0
                if m < 3:
                    if c == m: continue
                    k = 3-m-c; s = .5 if (k-m) % 3 == 1 else -.5      # (e_m x y)_c = eps_{c m k} y_k
                    t[0] = s*y[p, k]; t[1+k] = s
                else:
                    if c != m-3: continue
                    t[0] = -.5*(y[p, 0]**2+y[p, 1]**2+y[p, 2]**2); t[1] = -y[p, 0]; t[2] = -y[p, 1]; t[3] = -y[p, 2]; t[4] = t[7] = t[9] = -1
                jm(f, t, o); g[:] = o[1:4]; h[:] = o[4:]; write(A, r0+m, n, p, g, h, c, a[p], b[p])
@nb.njit(parallel=True, cache=False)
def scatter(V, ptr, ind, C, D):                      # block D into the upper 3 x 3 blocks; C sorted
    m = len(C)
    for a in nb.prange(m):
        i = C[a]; k = ptr[i]
        for b in range(a, m):
            while ind[k] != C[b]: k += 1
            for p in range(3):
                for q in range(3): V[k, p, q] += D[3*a+p, 3*b+q]
@nb.njit(cache=False)
def expand(V, ptr, ind, new, d, g, n):               # -> upper triangle, unit diagonal + g, only kept unknowns
    m = 0; nn = len(ptr)-1; P = np.zeros(n+1, np.int32)
    for i in range(nn):
        for p in range(3):
            if new[3*i+p] < 0: continue
            for k in range(ptr[i], ptr[i+1]):
                for q in range(3): m += new[3*ind[k]+q] >= new[3*i+p]
            P[new[3*i+p]+1] = m
    J = np.empty(m, np.int32); X = np.empty(m); m = 0
    for i in range(nn):
        for p in range(3):
            r = new[3*i+p]
            if r < 0: continue
            for k in range(ptr[i], ptr[i+1]):
                for q in range(3):
                    c = new[3*ind[k]+q]
                    if c >= r: J[m] = c; X[m] = V[k, p, q]*d[r]*d[c]+(g[r] if c == r else 0.); m += 1
    return P, J, X
def chunks(key, most):                               # runs of equal keys, cut to at most `most`
    c = np.flatnonzero(np.r_[True, (key[1:] != key[:-1]).any(1), True]); return [(p, min(p+most, b)) for a, b in zip(c[:-1], c[1:]) for p in range(a, b, most)]
def build(s, only=False):
    S = s.S; t0 = time.time(); x, w, lab, own, xf = s.points(); k = w > 0; x, w, lab, own, xf = x[k], w[k], lab[k], own[k], xf[k]; s.pts = len(x); s.t_points = time.time()-t0; key = np.stack([np.floor(x[:, a]/s.hb-OFF[a]) for a in range(3)], 1); fine = np.zeros((len(x), 3)); lev = max(len(b.lat) for b in s.b)
    if lev > 1:
        z = np.min([b.size(x) for b in s.b], 0); fine = np.where(z[:, None] < s.hb, np.floor(x/z[:, None]-np.array(OFF)*s.hb/z[:, None]), 0)
    k = np.lexsort((*fine.T, *key.T)); x, w, lab, own, xf = x[k], w[k], lab[k], own[k], xf[k]; Ch = chunks(np.c_[key, fine][k].astype(np.int64), 700); s.nchunk = len(Ch)
    def groups(y, l):                                # (functions at the points, splines, family, body)
        i = [s.ln[a].at(y[:, a])-3 for a in range(3)]; n = [q.n for q in s.ln]; G = s.rm[(((i[0][:, None]+np.arange(4))[:, :, None, None]*n[1]+(i[1][:, None]+np.arange(4))[:, None, :, None])*n[2]+(i[2][:, None]+np.arange(4))[:, None, None]).reshape(len(y), 64)]; O = [(np.where(((l == -1) | np.isin(l, [s.b[k].i for k, u in s.over.items() if len(u) > 1]))[:, None], G, -1), s.ln, 'room', 0)]
        for k, b in enumerate(s.b):
            for I, (c, ln, mp) in zip(b.ids(y), b.lat):
                for f in range(b.nf):
                    if f == 0 and not b.rigid: ok = (l == -1) | (l == b.i)
                    else: ok = l == -1
                    for t in b.tie: ok = ok | (l == t) if k in s.over.get(t, []) else ok
                    if b.W < 1e2: ok &= (l == b.i) | (b.dist(y) < b.W*(1.3 if b.shape == 'steps' else 1.))      # outside the coat its functions are nought
                    O.append((np.where((I >= 0) & ok[:, None] & (b.keep[I] if f or b.rigid else True), I+s.of[k]+f*b.np, -1), ln, f, k))
        return O
    R, C = [], []; cols = []
    for q, (a, b) in enumerate(Ch): u = np.unique(np.concatenate([np.unique(g[0]) for g in groups(x[a:b], lab[a:b])])); u = u[u >= 0]; cols.append(u.astype(np.int32)); R.append(np.full(len(u), q, np.int32))
    B = sp.csr_matrix((np.ones(sum(map(len, cols)), np.float32), (np.concatenate(R), np.concatenate(cols))), (len(Ch), s.nn)); P = sp.csr_matrix((s.nn, s.nn), dtype=np.float32)
    BT = B.T.tocsr(); parts = []
    for i in range(0, s.nn, 4000): Q = (BT[i:i+4000]@B).tocoo(); k = Q.col >= Q.row+i; parts.append(sp.csr_matrix((np.ones(k.sum(), np.int8), (Q.row[k], Q.col[k])), Q.shape))
    P = sp.vstack(parts, format='csr'); P.sort_indices(); s.ptr, s.ind = P.indptr.astype(np.int64), P.indices.astype(np.int32); del P, B, BT, parts, R, C
    if only: return len(s.ind)
    V = s.V = np.zeros((len(s.ind), 3, 3)); s.t_pattern = time.time()-t0-s.t_points; nr = 6*len(s.b); s.KR = np.zeros((s.n, nr)); s.RR = np.zeros((nr, nr)); s.F = np.zeros((s.n, len(S.names))); s.FR = np.zeros((nr, len(S.names))); pos = np.zeros(s.nn, np.int32); s.vol = np.zeros(len(s.b)+1); big = 40
    for j in range(len(S.names)):
        for i, b in enumerate(S.bodies):
            if b.rigid: s.FR[6*i:6*i+6, j] = S.resultant(j, i) if S.names[j] != 'old' else 0
    for c0 in range(0, len(Ch), big):
        A0, A1 = Ch[c0][0], Ch[min(c0+big, len(Ch))-1][1]; X, L, O_ = x[A0:A1], lab[A0:A1], own[A0:A1]; r, FF, Hs = s.factors(X, L); wt = w[A0:A1].copy(); rr = np.clip(1-sum(Hs), 0, None); su = np.maximum(rr+sum(Hs), 1e-300)
        for i, h in [(-1, rr)]+[(b.i, h) for b, h in zip(s.b, Hs)]: m = O_ == i; wt[m] *= (h/su)[m]
        np.add.at(s.vol, L+1, wt); mu = S.mu(L); mu = np.where(np.isfinite(mu), mu, 0); rho = S.rho(L); fo = [S.force(j, xf[A0:A1], L) for j in range(len(S.names))]
        for i, b in enumerate(S.bodies):             # loads on rigid bodies are in FR already
            if b.rigid:
                for j, f in enumerate(fo):
                    if S.names[j] != 'old': f[L == i] = 0
        for q in range(c0, min(c0+big, len(Ch))):
            a, b = Ch[q]; e = slice(a-A0, b-A0); n = b-a; C = cols[q]; pos[C] = np.arange(len(C)); m = 3*len(C); A = np.zeros((m+nr, 8*n)); sw = np.sqrt(wt[e]); aa = np.sqrt(2*mu[e])*sw; y = X[e]; done = {}
            for G, ln, f, k in groups(y, L[e]):
                if not (G >= 0).any(): continue
                if id(ln) not in done: done[id(ln)] = [ln[c](y[:, c])[1] for c in range(3)]
                bb = s.b[k]
                if f != 'room' and bb.gauge and f == bb.nf-1: still(A, G, pos, *done[id(ln)], np.ascontiguousarray(FF[k][0][:, e]), aa, sw); continue
                F = r if f == 'room' else (FF[k][0] if f == 0 and not bb.rigid else FF[k][1][f-(not bb.rigid)]); rows(A, G, pos, *done[id(ln)], np.ascontiguousarray(F[:, e]), aa, sw)
            for k, bb in enumerate(s.b):
                if bb.i >= 0: motions(A, m+6*k, y-bb.c, np.ascontiguousarray(FF[k][0][:, e]), aa, sw)
            D = A[:, :5*n]@A[:, :5*n].T; U = A[:, 5*n:]
            for j, f in enumerate(fo):
                z = f[e]
                if z.any(): v = U@(z*sw[:, None]).T.ravel(); s.F[(3*C[:, None]+np.arange(3)).ravel(), j] += v[:m]; s.FR[:, j] += v[m:]
            if rho[e].any(): U = U*np.tile(np.sqrt(rho[e]), 3); D += U@U.T
            scatter(V, s.ptr, s.ind, C, np.ascontiguousarray(D[:m, :m])); s.KR[(3*C[:, None]+np.arange(3)).ravel()] += D[:m, m:]; s.RR += D[m:, m:]
    s.t_build = time.time()-t0; return s
class Direct:
    def __init__(s, T, single=False, plift=0.):
        import pypardiso; s.T = T; s.p = pypardiso.PyPardisoSolver(mtype=2); [s.p.set_iparm(k, v) for k, v in ((1, 1), (2, 2), (8, 0 if single else 1), (10, 8), (18, -1), (21, 1), (24, 1))]
        if single: s.p.set_iparm(28, 1); s.T = sp.csr_matrix((T.data.astype(np.float32), T.indices, T.indptr), T.shape); s.T.data[T.indptr[:-1]] += np.float32(plift)
        s.p.set_iparm(12, 0); s.T.sort_indices(); s.ia, s.ja = s.T.indptr.astype(np.int32)+1, s.T.indices.astype(np.int32)+1; s.p.set_phase(12); s.call(np.zeros((T.shape[0], 1), s.T.dtype, 'F')); s.p.set_phase(33); s.nnz = int(s.p.get_iparm(18)); s.nnz = s.nnz if s.nnz > 0 else s.nnz+2**32; s.gib = (s.p.get_iparm(16)+s.p.get_iparm(17))/2**20
    def call(s, b):                                  # as pypardiso does it, but the index lists are copied once only
        import ctypes as ct; from pypardiso.pardiso_wrapper import PyPardisoError; x = np.zeros(b.shape, b.dtype, 'F'); e = ct.c_int32(0); I = ct.POINTER(ct.c_int32); D = ct.POINTER(ct.c_double); r = lambda v: ct.byref(ct.c_int32(v)); p = s.p
        p._mkl_pardiso(p.pt.ctypes.data_as(ct.POINTER(p._pt_type[0])), r(1), r(1), r(p.mtype), r(p.phase), r(s.T.shape[0]), s.T.data.ctypes.data_as(D), s.ia.ctypes.data_as(I), s.ja.ctypes.data_as(I), p.perm.ctypes.data_as(I), r(b.shape[1]), p.iparm.ctypes.data_as(I), r(p.msglvl), b.ctypes.data_as(D), x.ctypes.data_as(D), ct.byref(e))
        if e.value: s.free(); raise PyPardisoError(e.value)
        return x
    def free(s):
        if s.p.phase != -1:
            s.p.set_phase(-1)
            try: s.call(np.zeros((s.T.shape[0], 1), s.T.dtype, 'F'))
            except Exception: pass
    def __call__(s, b): return np.asarray(s.call(np.asfortranarray(b.reshape(len(b), -1), s.T.dtype)), float).reshape(b.shape)
class Steps:                                         # conjugate gradients, all right sides at once, with exact blocks as helper; keeps the work done after each step
    def __init__(s, T, mv, lab, o):
        s.mv, s.o, s.hist = mv, o, []; k = int(o['prec'])
        if k == 1:
            e = o['plift']
            while True:                              # the smallest helper, of e, 10 e, ..., with which singles factor; it changes the number of steps, never the answer
                try: s.H = [(None, Direct(T, True, e))]; break
                except Exception as x:
                    if e > 1e-3: raise
                    e *= 10
            s.plift = e
        else:
            s.H = []
            for v in np.unique(lab if k == 3 else lab//100): i = np.flatnonzero((lab if k == 3 else lab//100) == v); s.H.append((i, Direct(sp.csr_matrix(T[i][:, i]))))
        s.nnz, s.gib = sum(h.nnz for _, h in s.H), sum(h.gib for _, h in s.H)
    def free(s): [h.free() for _, h in s.H]
    def help(s, r):
        if s.H[0][0] is None: return s.H[0][1](r)
        z = np.zeros_like(r)
        for i, h in s.H: z[i] = h(r[i])
        return z
    def __call__(s, b):
        on = np.flatnonzero(np.abs(b).max(0) > 0); X = np.zeros_like(b)
        if not len(on): return X
        b = b[:, on]; x = 0*b; r = b.copy(); z = s.help(r); p = z.copy(); rz = (r*z).sum(0); r0 = rz.copy(); go = np.ones(len(on), bool); W = []; n = 0
        while n < s.o['most'] and go.any(): q = s.mv(p); a = np.where(go, rz/np.where(go, (p*q).sum(0), 1), 0); x += a*p; r -= a*q; z = s.help(r); t = (r*z).sum(0); W.append((b*x).sum(0)); go = go & (t > s.o['tol']**2*r0); p = z+np.where(go, t/np.where(rz > 0, rz, 1), 0)*p; rz = np.where(go, t, rz); n += 1
        W = np.array(W); left = 1-W/W[-1]; s.hist.append(dict(n=n, plift=getattr(s, 'plift', None), reached=bool(not go.any()), to=[int((left > t).sum(0).max())+1 for t in (1e-2, 1e-3, 1e-4, 1e-6)])); X[:, on] = x; return X
def solve_form(s, it=3):                             # one helper term: lift x what a whole function of that lattice costs; none on the six motions
    g = np.zeros(s.nn); g[:s.nr] = 1/s.h
    for k, b in enumerate(s.b): f0 = [] if b.rigid else [b.cost/b.hb]; g[s.of[k]:s.of[k+1]] = np.concatenate(f0+[s.w0**2*b.cost/b.hb]*(int(s.o['two'])+len(b.lays))+([(b.cost/b.hb)**3] if b.gauge else []))
    g = np.repeat(g*s.lift, 3); has = np.diff(s.ptr) > 0; dg = np.zeros((s.nn, 3)); dg[has] = np.stack([s.V[s.ptr[:-1][has], a, a] for a in range(3)], 1); dg = dg.ravel(); ok = dg > 1e-14*s.lift/1e-7*g/s.lift; new = np.full(s.n, -1); i = np.flatnonzero(ok); new[i] = np.arange(len(i)); D = dg[i]+g[i]; d = 1/np.sqrt(D); nr = np.flatnonzero([b.i >= 0 and b.rigid for b in s.b for _ in range(6)]); dr = 1/np.sqrt(np.diag(s.RR)[nr])
    P, J, X = expand(s.V, s.ptr, s.ind, new, d, g[i]*d*d, len(i)); s.stored = len(J); s.V = None; T = sp.csr_matrix((X, J, P), (len(i),)*2); T.sort_indices(); s.nsolve = len(i)+len(nr); Td = T.diagonal(); mv = lambda z: T@z+T.T@z-Td[:, None]*z
    F, FR, KR, RR = d[:, None]*s.F[i], dr[:, None]*s.FR[nr], d[:, None]*s.KR[i][:, nr]*dr, dr[:, None]*s.RR[np.ix_(nr, nr)]*dr; t = time.time(); lab = np.repeat(np.concatenate([np.zeros(s.nr, int)]+[np.repeat(100*(k+1)+np.arange(b.nf), b.np) for k, b in enumerate(s.b)]), 3)[i]; it_ = s.o['prec'] > 0; L = Steps(T, mv, lab, s.o) if it_ else Direct(T); s.t_factor = time.time()-t; s.factor, s.gib = L.nnz, L.gib; Y = L(KR) if len(nr) else KR; it = 0 if it_ else it
    if not it_ and len(nr): Y += L(KR-mv(Y))
    C = RR-KR.T@Y; C = (C+C.T)/2; C = la.cho_factor(C+1e-15*np.eye(len(C))) if len(nr) else None
    def go(a, b): u = L(a); v = la.cho_solve(C, b-KR.T@u) if len(nr) else 0*b; return u-Y@v, v
    z, v = go(F, FR)
    for _ in range(it): a, b = go(F-mv(z)-KR@v, FR-KR.T@z-RR@v); z += a; v += b
    s.steps = L.hist if it_ else None
    s.res = float(max(abs(F-mv(z)-KR@v).max(), abs(FR-KR.T@z-RR@v).max(initial=0))/max(abs(F).max(), abs(FR).max(initial=0))); s.Pw = F.T@z+FR.T@v
    G = z.T@((g[i]*d*d)[:, None]*z); k = np.diag(s.Pw) > 0; e = 1/np.sqrt(np.diag(s.Pw)[k]); w, U = np.linalg.eigh(s.Pw[np.ix_(k, k)]*e*e[:, None]); w = np.maximum(w, 1e-7*w.max()); U = U/np.sqrt(w); s.idle = [100*float((np.diag(G)[k]*e*e).max()), 100*float(np.linalg.eigvalsh(U.T@(G[np.ix_(k, k)]*e*e[:, None])@U)[-1])]      # % of the work that sits in the helper term: worst load, worst mixture
    L.free(); s.i, s.d, s.z, s.v = i, d, z, v; return s
def solve(S, cell=1., lift=1., **k):
    t0 = time.time(); f = build(Form(S, cell, lift, **k)); t1 = time.time(); solve_form(f); t2 = time.time(); wa = [] if f.res < (1e-3 if f.steps else 1e-6) else ['solve: residue %.0e' % f.res]
    if f.idle[0] > .5 or f.idle[1] > 1: wa.append('helper term holds %.2f %% of a load, %.2f %% of a mixture' % tuple(f.idle))
    real = [float(np.prod(S.room))-sum(b.vol for b in S.bodies)]+[b.vol for b in S.bodies]; print('  functions x3: room %d, bodies %s, families %s, levels %s; points %d in %d blocks; volumes off %s; seconds: points %.0f pattern %.0f build %.0f factor %.0f; matrix %.0f M, factor %.0f M numbers, factor memory %.1f GiB; residue %.0e; helper holds %.3f / %.3f %%' % (f.nr, [b.np for b in f.b], [b.nf for b in f.b], [len(b.lat) for b in f.b], f.pts, f.nchunk, ['%.1e' % (a/b-1) for a, b in zip(f.vol, real)], f.t_points, f.t_pattern, f.t_build, f.t_factor, f.stored/1e6, f.factor/1e6, f.gib, f.res, *f.idle), flush=True)
    np.savez('P_%s_%.2f_%g_%d.npz' % (S.name, cell, lift, len(k)), P=f.Pw)
    return dict(P=f.Pw, n=f.nsolve, pts=f.pts, steps=f.steps, stored=f.stored, t_setup=round(t1-t0, 1), t_solve=round(t2-t1, 1), warn=wa)
