"""R8LAT: one measure, unknowns on plain lattices of place. solve(scene, cell, own=, lift=) -> dict (interface of the round's test seat).
flow = curl of  psi = sum_b H(s_b) [R_b(x) + soft: sum c_i phi_i(x)] + (1 - sum_b H(s_b)) room(x) + sum_b sum_j P_bj(x) q_bj(x)
  s_b   0 on body b, 1 where its coat ends (W cells away, a wall, another body, whichever is first): 1 - s^4 = product over the limits of (1 - (d/(d+e))^4), for W: 1 - (d/W)^4
  H     = 1 - 3 s^2 + 2 s^3;  P_bj = d s_j (1-s)^2, s_j = s with one limit more: a layer length L_j;  R_b the rigid motions;  phi, q on the body's own lattice of place
  d     smooth mean distance of the outline: 1/d^3 = (2/pi) sum over sides of the integral of ds / r^4
  joined bodies: the stiffer one's H goes on into the other, whose terms are times 1 - H;  a body that can be squeezed: speed + d(from inside) x lattice
A body's cell: at most 2 x the width of the circle that touches its face there (edges: not below the shortest layer), 1/5 of a slot (4 is the width of a cubic function, 1 more so that the water between can move by itself), sqrt(2 g h)/2 at a gap g to another surface.
A jet is (6, n): f, x, y, xx, xy, yy."""
import time, math, numpy as np, scipy.sparse as sp, scipy.linalg as la
SET = dict(W=2., hb=.5, l1=.25, lift=1e-8, slot=5., circ=2., gap=2., lev=8, ng=8, fat=0, fi=1., fo=1., lean=0, all=0)
# W coat depth, hb a body's cell, l1 second layer length (all in room cells); lift helper; slot cells across water; circ cell / width of the touching circle;
# gap cell at most sqrt(2 g h) / gap near another surface; lev most halvings; ng Gauss points
def mul(a, b):
    if a.ndim == 2 and b.ndim == 3: a = a[..., None]
    return np.stack([a[0]*b[0], a[1]*b[0]+a[0]*b[1], a[2]*b[0]+a[0]*b[2], a[3]*b[0]+2*a[1]*b[1]+a[0]*b[3], a[4]*b[0]+a[1]*b[2]+a[2]*b[1]+a[0]*b[4], a[5]*b[0]+2*a[2]*b[2]+a[0]*b[5]])
def comp(a, f, g, h): return np.stack([f, g*a[1], g*a[2], h*a[1]**2+g*a[3], h*a[1]*a[2]+g*a[4], h*a[2]**2+g*a[5]])
def inv(a): v = 1/a[0]; return comp(a, v, -v*v, 2*v**3)
def rest(a): b = -a; b[0] = 1-a[0]; return b          # 1 - a
class Line:                                          # cubic splines on knots t: the four alive at x, with two slopes
    def __init__(s, t): s.t, s.n = np.asarray(t, float), len(t)-4
    def __call__(s, x):
        i = np.clip(np.searchsorted(s.t, x, 'right')-1, 3, s.n-1); t = lambda k: s.t[i+k]; N = [np.ones(len(x))]; D = {}
        for p in (1, 2, 3):                          # N[j]: the function of degree p that starts at knot i - p + j
            z = [0*x]+N+[0*x]; q = [z[j]/np.where(j, t(j)-t(j-p), 1.) if 0 < j <= p else 0*x for j in range(p+2)]; D[p] = q; N = [(x-t(j-p))*q[j]+(t(j+1)-x)*q[j+1] for j in range(p+1)]
        a = [2*(D[2][j]-D[2][j+1]) for j in range(3)]; b = [0*x]+[a[j-1]/(t(j)-t(j-3)) for j in (1, 2, 3)]+[0*x]
        return i[:, None]-3+np.arange(4), [np.stack(N, 1), np.stack([3*(D[3][j]-D[3][j+1]) for j in range(4)], 1), np.stack([3*(b[j]-b[j+1]) for j in range(4)], 1)]
def lattice(lx, ly, x): I, A = lx(x[:, 0]); J, B = ly(x[:, 1]); m = lambda a, b: (A[a][:, :, None]*B[b][:, None]).reshape(len(x), -1); return (I[:, :, None]*ly.n+J[:, None]).reshape(len(x), -1), np.stack([m(0, 0), m(1, 0), m(0, 1), m(2, 0), m(1, 1), m(0, 2)])
def tail(u, p):                                      # T = integral of dv / (v^2 + p^2)^2 from u > 0 to infinity, T_p, T_pp
    z = p/u; z2 = z*z; near = z2 < .04; zz = np.where(near, z2, 0); T = np.full_like(u, 1/3); g1 = np.zeros_like(u); g2 = np.zeros_like(u); pw = np.ones_like(u)
    for k in range(1, 13): c = (-1)**k*(k+1)/(2*k+3); g1 += c*2*k*pw; g2 += c*2*k*(2*k-1)*pw; pw = pw*zz; T += c*pw
    q = np.where(near, 1., np.abs(p)); P = np.where(near, 1., p); D = u*u+p*p; F = np.arctan2(q, u)/(2*q**3)-u/(2*q*q*D); Fp = (-3*F+u/D**2)/P; Fpp = (-4*Fp-u*4*p/D**3)/P
    return np.where(near, T/u**3, F), np.where(near, g1*z/u**4, Fp), np.where(near, g2/u**5, Fpp)
def distance(P, x, Q=None):                          # jets of the smooth mean distance to the sides P to Q (default: the closed outline P)
    e = (np.roll(P, -1, 0) if Q is None else Q)-P; L = np.hypot(*e.T); e = e/L[:, None]; m = np.stack([e[:, 1], -e[:, 0]], 1); r = x[:, None]-P[None]; p = (r*m).sum(2); u0 = (r*e).sum(2); u1 = u0-L; s1, s0 = u1 > 0, u0 < 0; big = lambda v: np.maximum(np.abs(v), 1e-290)
    pp = np.where(~s1 & ~s0, np.maximum(np.abs(p), 1e-14), 1.); sg = np.where(p >= 0, 1., -1.); A, B = tail(np.maximum(np.abs(u1), 1e-14), p), tail(np.maximum(np.abs(u0), 1e-14), p); full = (math.pi/2/pp**3, -1.5*math.pi/pp**4*sg, 6*math.pi/pp**5)
    f = [np.where(s1, A[i]-B[i], np.where(s0, B[i]-A[i], full[i]-A[i]-B[i])) for i in range(3)]; D1, D0 = np.maximum(u1*u1+p*p, 1e-28), np.maximum(u0*u0+p*p, 1e-28); fu = D0**-2-D1**-2; fuu = -4*u0/D0**3+4*u1/D1**3; fup = -4*p*(1/D0**3-1/D1**3); ex, ey, mx, my = e[:, 0], e[:, 1], m[:, 0], m[:, 1]
    S = 2/math.pi*np.stack([f[0].sum(1), (fu*ex+f[1]*mx).sum(1), (fu*ey+f[1]*my).sum(1), (fuu*ex*ex+2*fup*ex*mx+f[2]*mx*mx).sum(1), (fuu*ex*ey+fup*(ex*my+ey*mx)+f[2]*mx*my).sum(1), (fuu*ey*ey+2*fup*ey*my+f[2]*my*my).sum(1)]); v = S[0]**(-1/3); return comp(S, v, -v/3/S[0], 4/9*v/S[0]**2)
def parts(n, m, most=300000): return np.array_split(np.arange(n), n*m//most+1)
def segdist(x, P):
    o = np.zeros(len(x)); e = np.roll(P, -1, 0)-P; l = (e*e).sum(1)
    for q in parts(len(x), len(P)): r = x[q, None]-P[None]; u = np.clip((r*e).sum(2)/l, 0, 1); o[q] = np.hypot(*np.moveaxis(r-u[..., None]*e, 2, 0)).min(1)
    return o
def cross(P, X, N, end):                             # ways along the rays at which they go through the sides of P, sorted, inf where none
    e = np.roll(P, -1, 0)-P; o = []
    for q in parts(len(X), len(P)):
        r = P[None]-X[q, None]; n0, n1 = N[q, 0, None], N[q, 1, None]; D = n0*e[:, 1]-n1*e[:, 0]; D = np.where(np.abs(D) > 1e-14, D, 1e-14); t = (r[..., 0]*e[:, 1]-r[..., 1]*e[:, 0])/D; u = (r[..., 0]*n1-r[..., 1]*n0)/D; t = np.where((u >= 0) & (u < 1) & (t > 1e-13) & (t < end[q, None]), t, np.inf); t = np.sort(t, 1)[:, :8]; o.append(np.pad(t, ((0, 0), (0, 8-t.shape[1])), constant_values=np.inf))
    return np.concatenate(o)
class Body:
    def __init__(s, b, i, W, hb, lays, o, room, others, h):
        s.o = o; lev, slot, circ, gap = int(o['lev']), o['slot'], o['circ'], o['gap']
        P = s.P = np.asarray(b.outline, float); s.i, s.rigid, s.W, s.hb, s.lays, s.c = i, b.rigid, W, hb, lays, b.mid; e = np.roll(P, -1, 0)-P; s.L = np.hypot(*e.T); s.e = e/s.L[:, None]; s.m = np.stack([s.e[:, 1], -s.e[:, 0]], 1); q = np.roll(s.e, 1, 0); s.turn = np.arctan2(q[:, 0]*s.e[:, 1]-q[:, 1]*s.e[:, 0], (q*s.e).sum(1))   # turn at the start of side k
        lo, hi = P.min(0)-1.5*W, P.max(0)+1.5*W; lo, hi = np.maximum(lo, -.01*hb), np.minimum(hi, np.array(room)+.01*hb); s.lat = []; off = ((0, .13), (1, .29)); n0 = 0; Y, w = s.facing(hb/2**lev, slot, circ); w = w*min(1., h)      # finer cells: these with them
        j = w.argmin(); s.tight = (w[j]/(hb/2**lev), Y[j], w[j]/min(1., h)*slot*np.abs(s.near[j]).sum())      # under 1: faces nearer than the lattice can part
        w = np.minimum(w, np.sqrt(2*h*np.min([segdist(Y, q) for q in others], 0))/gap)   # another surface at g: the length over which such a gap doubles between bodies whose radius is a cell
        for j in range(lev+1):                       # the lattice; halved where the body faces itself nearer than the cell
            c = hb/2**j; k = w < 2*c
            if j and not k.any(): break
            l = [Line((np.arange(math.floor(lo[k_]/hb)-3, math.ceil(hi[k_]/hb)+4, 2.**-j)+o)*hb) for k_, o in off]; m = np.ones(l[0].n*l[1].n, bool)
            if j: m[:] = False; r_ = np.arange(-int(o['fat']), int(o['fat'])+1)*c; Yk = (Y[k][:, None]+np.stack(np.meshgrid(r_, r_), 2).reshape(1, -1, 2)).reshape(-1, 2); Yk = Yk[((Yk > lo) & (Yk < hi)).all(1)]; I, F = lattice(*l, np.unique(np.round(Yk/c*4).astype(int), axis=0)*c/4 if o['fat'] else Yk); m[I] = True
            mp = np.full(len(m), -1); mp[m] = n0+np.arange(m.sum()); n0 += int(m.sum()); s.lat.append((c, l, mp))
        s.nq = n0; s.n = 4+n0*(len(lays)+(not s.rigid)); s.cost = np.concatenate([np.full((q[2] >= 0).sum(), (q[0]/hb)**-2.) for q in s.lat])
    def facing(s, c, slot, circ):                                # places round the outline and the width there: the circle that touches there and at a place facing it
        X, N, O = [], [], []; m = len(s.L); rd = np.abs(s.turn) > .1
        for k in range(m): n = max(1, math.ceil(s.L[k]/max(c, s.L[k]/400))); u = (np.arange(n)+.5)/n*s.L[k]; X.append(s.P[k]+u[:, None]*s.e[k]); N.append(np.tile(s.m[k], (n, 1))); O.append(np.tile([k, k if rd[k] else k-1, (k if rd[(k+1) % m] else k+1) % m], (n, 1)))
        X, N, O = np.concatenate(X), np.concatenate(N), np.concatenate(O); w = np.full(len(X), np.inf); nb = O % m
        for g in (1., -1.): r, k = s.reach(X, g*N, nb, True); w = np.minimum(w, np.where(((N*s.m[k]).sum(1) < -1e-6) | (s.o['all'] > 0) & (g > 0) & np.isfinite(r), 2*r/(slot*np.abs(N).sum(1)) if g > 0 else 2*r*circ, np.maximum(2*r*circ, min(s.lays)*s.o['fi' if g > 0 else 'fo'])))      # across water: no function (4 cells square) touches both faces
        s.near = N; return X, w
    def basis(s, x):                                 # functions of all levels at x: columns, jets, the finest cell present
        I, F, z = [], [], np.full(len(x), np.inf)
        for c, l, mp in s.lat: i, f = lattice(*l, x); k = mp[i]; I.append(np.maximum(k, 0)); F.append(f*(k >= 0)); z = np.where((k >= 0).any(1), c, z)
        return np.concatenate(I, 1), np.concatenate(F, 2), z
    def exact(s, x, w):                              # factor near 1 that makes the points' moments up to degree 3 those of the polygon: a load must have its exact force and place
        z, v = np.polynomial.legendre.leggauss(3); q = ((s.P-s.c)[:, None]+((z+1)/2)[:, None]*(s.e*s.L[:, None])[:, None])/s.hb; dy = (s.e[:, 1]*s.L)[:, None]*v/2/s.hb; D = [(i, j) for i in range(4) for j in range(4-i)]; Q = np.array([(q[..., 0]**(i+1)/(i+1)*q[..., 1]**j*dy).sum() for i, j in D])*s.hb**2; y = (x-s.c)/s.hb; M = np.stack([y[:, 0]**i*y[:, 1]**j for i, j in D], 1); return 1+M@np.linalg.lstsq(M.T@(w[:, None]*M), Q-M.T@w, rcond=1e-13)[0]
    def fine(s, C, k):                               # pieces of side k no longer than the finest cell present
        C = np.asarray(C); o = []
        while len(C) and len(s.lat) > 1: m = C.mean(1); cut = C[:, 1]-C[:, 0] > 1.001*s.size(s.P[k]+m[:, None]*s.e[k]); o.append(C[~cut]); C = C[cut]; m = m[cut]; C = np.r_[np.c_[C[:, 0], m], np.c_[m, C[:, 1]]]
        return np.concatenate(o+[C])
    def size(s, x):
        z = np.full(len(x), s.hb)
        for c, l, mp in s.lat[1:]: i = [np.clip(np.searchsorted(q.t, x[:, j], 'right')-1, 3, q.n-1)[:, None]-3+np.arange(4) for j, q in enumerate(l)]; k = mp[(i[0][:, :, None]*l[1].n+i[1][:, None]).reshape(len(x), -1)]; z = np.where((k >= 0).any(1), c, z)
        return z
    def reach(s, X, N, own, who=False):                            # radius of the largest circle touching at X (normal N) that crosses the outline nowhere: beyond it another face is nearer. Exact over sides
        o = np.full(len(X), np.inf); wh = np.zeros(len(X), int); e, L = s.e, s.L
        for q in parts(len(X), len(L)):
            y = s.P[None]-X[q, None]; A = (y*y).sum(2); B = 2*(y*e).sum(2); C = 2*(y*N[q, None]).sum(2); D = 2*N[q]@e.T
            def f(u): a, c = A+B*u+u*u, C+D*u; k = (c > 1e-11) & (a > 1e-22); return np.where(k, a/np.where(k, c, 1.), np.inf)
            A[np.arange(len(q))[:, None], own[q]] = 1e30; v = np.minimum(f(0*A), f(0*A+L)); d = np.where(np.abs(D) > 1e-12, D, 1e-12); r = np.sqrt(np.maximum((C/d)**2-B*C/d+A, 0))
            for g in (-1, 1): v = np.minimum(v, f(np.clip(-C/d+g*r, 0, L)))
            o[q] = v.min(1); wh[q] = v.argmin(1)
        return (o, wh) if who else o
def lean(b, k, u):                                   # direction of a round outline that is cut into short sides: turns evenly along the side (real corners: not)
    t = np.where(np.abs(b.turn) > .1, 0., b.turn); L0 = np.roll(b.L, 1); a = (t*b.L/(b.L+L0))[k]; z = np.roll(t*L0/(b.L+L0), -1)[k]; q = -a+(a+z)*u/b.L[k]; return np.cos(q)[:, None]*b.e[k]-np.sin(q)[:, None]*b.m[k]
class Sum:                                           # K = sum of A^T A, small dense blocks
    def __init__(s, n): s.n, s.K, s.O, s.m, s.Q = n, sp.csr_matrix((n, n)), [], 0, []
    def add(s, A):
        c = np.unique(A.indices); d = np.full(s.n, 0); d[c] = np.arange(len(c)); B = np.zeros((A.shape[0], len(c))); B[np.repeat(np.arange(A.shape[0]), np.diff(A.indptr)), d[A.indices]] = A.data; B = la.qr(B, mode='r', overwrite_a=True, check_finite=False)[0][:len(c)]; u = np.triu(np.ones(B.shape, bool)) & (B != 0); s.Q.append((B[u], np.broadcast_to(c.astype(np.int32), B.shape)[u], u.sum(1))); D = B.T@B; i, j = np.nonzero(D); s.O.append((c[i].astype(np.int32), c[j].astype(np.int32), D[i, j])); s.m += len(i)
        if s.m > 2e7: s.done()
    def done(s):
        if s.O: r, c, v = [np.concatenate(z) for z in zip(*s.O)]; s.K = s.K+sp.csr_matrix((v, (r, c)), (s.n, s.n)); s.O, s.m = [], 0
        return s.K
    def root(s):                                 # A with A^T A = K, never squared: what the correction steps multiply by
        v, c, k = [np.concatenate(z) for z in zip(*s.Q)]; s.Q = []; return sp.csr_matrix((v, c, np.r_[0, np.cumsum(k)]), (len(k), s.n))
class Form:
    def __init__(s, S, cell=1., own=1., lift=1., **kw):
        s.S = S; o = s.o = {**SET, **{k: v for k, v in kw.items() if k in SET}}; s.h = cell; W = o['W']*cell; hb = o['hb']*cell*own; al = S.rho0; s.lift = o['lift']*lift; dl = al**-.5 if al else np.inf
        lays = [cell*o['l1']]
        if al and dl < lays[-1]: m = max(1, math.ceil(math.log(lays[-1]/dl, 4)-.4)); lays += [dl*4.**j for j in range(m-1, -1, -1)]       # the layer one step leaves at a wall, and lengths a factor 4 apart above it
        near = cell*2.**-np.arange(1, 1+max(0, math.floor(math.log2(cell/lays[-1])+1e-9))); far = 1. if len(near) else .35      # the room's lines get closer across a wall, down to the shortest layer
        s.ln = [Line(np.r_[[0.]*4, near[::-1], [v for v in np.arange(f*cell, L, cell) if far*cell < v < L-far*cell], L-near, [L]*4]) for L, f in zip(S.room, (.37, .21))]; s.nr = s.ln[0].n*s.ln[1].n; i, j = np.divmod(np.arange(s.nr), s.ln[1].n); s.w = 1.3*cell; s.dead = (i < 2) | (i > s.ln[0].n-3) | (j < 2) | (j > s.ln[1].n-3)
        s.over = {}
        for i, j in S.welds: i, j = (i, j) if S.bodies[i].rigid or S.bodies[i].stiff >= S.bodies[j].stiff else (j, i); s.over.setdefault(j, []).append(i)      # joined bodies: the stiffer one's fade goes on into the other
        s.tied = {frozenset(w) for w in S.welds}; s.b = [Body(b, i, W, hb, lays, o, S.room, [q.outline for j, q in enumerate(S.bodies) if j != i and frozenset((i, j)) not in s.tied]+[np.array([[0, 0], [S.room[0], 0], S.room, [0, S.room[1]]], float)], cell) for i, b in enumerate(S.bodies)]
        s.of = np.cumsum([s.nr]+[b.n for b in s.b]); s.N = int(s.of[-1]); s.squeeze(S, hb)
    def squeeze(s, S, hb):                           # a body that can be squeezed: speed + D(x) x lattice, D the mean distance to its outline from inside; joined ones share it
        s.g = []; left = [i for i, b in enumerate(S.bodies) if b.K is not None]
        while left:
            g = [left.pop(0)]
            for i in g:
                for j in list(left):
                    if frozenset((i, j)) in s.tied: g.append(j); left.remove(j)
            A, B = [], []
            for i in g:
                P = s.b[i].P; Q = np.roll(P, -1, 0)
                for a, b in zip(P, Q):               # sides, without what another of the group covers
                    L = np.hypot(*(b-a)); e = (b-a)/L; keep = [(0., L)]
                    for j in g:
                        if j == i: continue
                        for c, d in zip(s.b[j].P, np.roll(s.b[j].P, -1, 0)):
                            q = np.array([c-a, d-a]); n = np.abs(q@[e[1], -e[0]]).max(); u = np.sort(q@e)
                            if n < 1e-9*(1+L): keep = [k for p, r in keep for k in ((p, min(r, u[0])), (max(p, u[1]), r)) if k[1]-k[0] > 1e-9]
                    A += [a+p*e for p, r in keep]; B += [a+r*e for p, r in keep]
            for c, A, B in [(g, np.array(A), np.array(B))]+[([j], s.b[j].P, np.roll(s.b[j].P, -1, 0)) for j in g[1:]]:      # and one that ends at the joint for each further body: the strain may jump there
                l = [Line((np.arange(math.floor(lo/hb)-3, math.ceil(hi/hb)+4)+o)*hb) for lo, hi, o in zip(A.min(0), A.max(0), (.13, .29))]; s.g.append((c, A, B, l, s.N)); s.N += 2*l[0].n*l[1].n
    def extra(s, x, lab):                            # rows on (u, v, u_x, u_y, v_x, v_y) of those functions
        O = [[] for _ in range(3)]
        for g, A, B, l, q in s.g:
            m = np.flatnonzero(np.isin(lab, g))
            if len(m): I, F = lattice(*l, x[m]); J = mul(distance(A, x[m], B), F); O[0].append(np.repeat(m, I.shape[1])); O[1].append(q+I.ravel()); O[2].append(J.reshape(6, -1))
        if not O[0]: return None
        r, c, v = np.concatenate(O[0]), np.concatenate(O[1]), np.concatenate(O[2], 1); M = lambda k, w: sp.csr_matrix((v[k], (r, c+w*np.concatenate([np.repeat(l[0].n*l[1].n, o.size) for (_, _, _, l, _), o in zip([z for z in s.g if np.isin(lab, z[0]).any()], O[0])]))), (len(x), s.N)); return [M(0, 0), M(0, 1), M(1, 0), M(2, 0), M(1, 1), M(2, 1)]
    # --- the measure
    def measure(s, x, lab):                          # for each body: places in its coat, jets of d, s and 1 - s^4 there
        D = []; w = np.zeros((4, 6, len(x))); w[0, 0], w[0, 1] = x[:, 0], 1; w[1, 0], w[1, 1] = s.S.room[0]-x[:, 0], -1; w[2, 0], w[2, 2] = x[:, 1], 1; w[3, 0], w[3, 2] = s.S.room[1]-x[:, 1], -1
        O = []
        for b in s.b:
            d = np.zeros((6, len(x))); q = np.flatnonzero(lab != b.i)
            for c in parts(len(q), len(b.P)): d[:, q[c]] = distance(b.P, x[q[c]])
            D.append(d)
        for k, b in enumerate(s.b):
            tie = [l for l in range(len(s.b)) if frozenset((k, l)) in s.tied]; m = np.flatnonzero(((lab == -1) | np.isin(lab, [l for l in tie if k in s.over.get(l, [])])) & (D[k][0] < b.W)); T = D[k][:, m]; one = 0*T; one[0] = 1/b.W; Z = s.more(T, None, one)
            for l in range(len(s.b)): Z = Z if l == k or l in tie else s.more(T, Z, inv(T+D[l][:, m]))
            for v in w: Z = s.more(T, Z, inv(T+v[:, m]))
            one = 0*T; one[0] = 1/s.h; O.append((m, T, s.share(T, Z), Z, s.share(T, s.more(T, Z, one))[0]))      # last: the same with a limit of one cell, only for sharing out the points
        return O
    @staticmethod
    def p4(q): f = q[0]; return comp(q, f**4, 4*f**3, 12*f*f)
    @classmethod
    def more(s, T, Z, c):                            # one limit more: s^4 = 1 - product of (1 - (d c_i)^4), kept as s^4 = d^4 Z
        c4 = s.p4(c); return c4 if Z is None else Z+mul(rest(mul(s.p4(T), Z)), c4)
    @staticmethod
    def share(T, Z): z = Z[0]; v = z**.25; return mul(T, comp(Z, v, v/4/z, -3/16*v/z**2))
    def rows(s, x, lab):
        n = len(x); M = s.measure(x, lab); r = np.zeros((6, n)); r[0] = 1; R, C, V, Hs = [], [], [], []; full = {}
        def put(m, I, F):
            if up is not None: F = mul(up[:, m], F)
            R.append(np.repeat(m, I.shape[1])); C.append(I.ravel()); V.append(F.reshape(6, -1))
        for k in sorted(range(len(s.b)), key=lambda k: k in s.over):
            b = s.b[k]; up = None                    # joined under stiffer ones: times 1 - their shares
            for o in s.over.get(k, []): up = rest(full[o]) if up is None else mul(up, rest(full[o]))
            m, T, Sj, Z, vp = M[k]; ins = np.flatnonzero(lab == b.i); v = Sj[0]; H = comp(Sj, (1-v)**2*(1+2*v), -6*v*(1-v), 12*v-6); J = np.zeros((6, n)); J[:, m] = H; J[0, ins] = 1; J = J if up is None else mul(up, J); full[k] = J; h = np.zeros(n); h[m] = np.where(vp < 1, (1-vp)**2*(1+2*vp), 0)*(1 if up is None else up[0, m]); h[ins] = 1; Hs.append(h); r -= J; r[:, ins] = 0; a = np.r_[m, ins]
            if not len(a): continue
            HH = np.zeros((6, len(a))); HH[:, :len(m)] = H; HH[0, len(m):] = 1; z = np.zeros(len(a)); o = z+1; X, Y = (x[a]-b.c).T; rig = np.stack([np.stack([o, z, z, z, z, z]), np.stack([Y, z, o, z, z, z]), np.stack([-X, -o, z, z, z, z]), np.stack([-(X*X+Y*Y)/2, -X, -Y, -o, z, -o])], 2); put(a, np.tile(s.of[k]+np.arange(4), (len(a), 1)), mul(HH, rig)); q0 = s.of[k]+4; I, F, _ = b.basis(x[a])
            if not b.rigid: put(a, q0+I, mul(HH, F)); q0 += b.nq
            if len(m):
                I, F = I[:len(m)], F[:, :len(m)]; TE = mul(T, comp(Sj, (1-v)**2, -2*(1-v), 2+0*v))
                for j, L in enumerate(b.lays): e = 0*T; e[0] = L; put(m, q0+j*b.nq+I, mul(mul(TE, s.share(T, s.more(T, Z, inv(T+e)))), F))
        Hs = [Hs[i] for i in np.argsort(sorted(range(len(s.b)), key=lambda k: k in s.over))]; up = None; m = np.flatnonzero(np.abs(r).max(0) > 1e-14)
        if len(m): I, F = lattice(*s.ln, x[m]); put(m, I, mul(r[:, m], F))
        R, C, V = np.concatenate(R), np.concatenate(C), np.concatenate(V, 1); return [sp.csr_matrix((v, (R, C)), (n, s.N)) for v in V], Hs, 1-sum(Hs)
    # --- the points
    def way(s, b, X, N, own, sg):                       # of each ray: first stop, end (another face of the same body nearer, a wall, the coat's depth), crossings with other bodies
        end = b.reach(X, N, own)
        if sg < 0: return end, end, None
        end = np.minimum(end, s.w); c = np.where(np.abs(N) > 1e-12, N, 1e-12); end = np.minimum(end, np.maximum(np.where(c > 0, (s.S.room-X)/c, -X/c), 0).min(1)); cr = [cross(c.P, X, N, end) for c in s.b if c is not b]; cr = np.sort(np.concatenate(cr, 1), 1) if len(cr) else None; return (np.minimum(end, cr[:, 0]) if cr is not None else end), end, cr
    def halve(s, b, C, make, sg):                    # cells round the outline are halved until the free way over them changes by less than a factor 2
        o = []; q = np.array([1e-6, .25, .5, .75, 1-1e-6]); C = np.array(C, float).reshape(-1, 2); l0 = C[:, 1]-C[:, 0]; C = np.c_[C, l0]
        if sg < 0: return C[:, :2]
        while len(C): u = C[:, :1]+(C[:, 1:2]-C[:, :1])*q; t = s.way(b, *make(u.ravel()), sg)[0].reshape(-1, 5); cut = (t.max(1) > 2*t.min(1)) & (C[:, 1]-C[:, 0] > 2.**-12*C[:, 2]); o.append(C[~cut]); C = C[cut]; m = C[:, :2].mean(1); C = np.r_[np.c_[C[:, 0], m, C[:, 2]], np.c_[m, C[:, 1], C[:, 2]]]
        return np.concatenate(o)[:, :2]
    def rays(s, b, sg):                              # places and normals round the outline, with what each stands for at way t: a + b t
        ng = int(s.o['ng']); hm = min([b.hb/8]+b.lays[-1:]); real = np.abs(b.turn) > .1; O = []; G = {k: np.polynomial.legendre.leggauss(k) for k in (1, 2, ng)}
        L0 = np.roll(b.L, 1); tr = np.where(real, 0., b.turn); t0_, t1_ = np.tan(tr*b.L/(b.L+L0))*sg, np.roll(np.tan(tr*L0/(b.L+L0)), -1)*sg      # where a round outline is cut into short sides, two strips meet at a line between the normals (the turn shared by length): the rays lean
        for k in range(len(b.P)):
            l = b.L[k]; nb = [k, k if real[k] else k-1, k if real[(k+1) % len(b.P)] else (k+1) % len(b.P)]; f0, f1 = real[k], real[(k+1) % len(b.P)]; g0, g1 = t0_[k], t1_[k]; br = np.linspace(0, l, max(1, math.ceil(l/(b.hb/2)-1e-9))+1)
            if f0 or f1:                             # doubling away from real corners
                c = l/2 if f0 and f1 else l; a = [0.]; h = hm
                while a[-1]+1.5*h < c: a.append(a[-1]+h); h = min(2*h, b.hb/2)
                a = np.array(a); br = np.unique(np.concatenate([a if f0 else [0.], l-a if f1 else [l], [l/2] if f0 and f1 else []]))
            mk = lambda u: (b.P[k]+u[:, None]*b.e[k], sg*b.m[k]+(g1*np.clip((u-br[-2])/(l-br[-2]), 0, 1)-g0*np.clip((br[1]-u)/br[1], 0, 1))[:, None]*b.e[k], np.tile(nb, (len(u), 1))); g, w = G[2 if l < .3*b.hb and not (f0 or f1) else ng]
            for a0, a1 in b.fine(s.halve(b, list(zip(br[:-1], br[1:])), mk, sg), k): u = a0+(a1-a0)*(g+1)/2; A = w*(a1-a0)/2; O.append((*mk(u), A, A*(g1/(l-br[-2])*(u > br[-2])+g0/br[1]*(u < br[1]))))
            t = b.turn[k]*sg
            if real[k] and t > 0:                    # a fan of rays at a corner that bulges
                t0 = math.atan2(sg*b.m[k-1, 1], sg*b.m[k-1, 0]); mk = lambda u: (np.tile(b.P[k], (len(u), 1)), np.stack([np.cos(t0+sg*u), np.sin(t0+sg*u)], 1), np.tile([k, k-1, k], (len(u), 1))); q = np.linspace(0, t, max(1, round(t/.4))+1); g, w = G[ng]
                for a0, a1 in s.halve(b, list(zip(q[:-1], q[1:])), mk, sg): u = a0+(a1-a0)*(g+1)/2; O.append((*mk(u), 0*u, w*(a1-a0)/2))
        return [np.concatenate(v) for v in zip(*O)]
    def near(s, b, X, N, first, pc):                 # a ray that passes close by another body gets pieces that shrink towards the nearest place
        o = []; C = [c for c in s.b if c is not b]; q, p0, p1 = np.array([p[0] for p in pc], int), np.array([p[1] for p in pc]), np.array([p[2] for p in pc]); dist = lambda x: np.min([segdist(x, c.P) for c in C], 0)
        while len(q): u = p0[:, None]+(p1-p0)[:, None]*np.array([.1, .3, .5, .7, .9]); d = dist((X[q, None]+u[..., None]*N[q, None]).reshape(-1, 2)).reshape(-1, 5); k = (d.min(1) < .35*(p1-p0)) & ~((first[q] <= p1+1e-12) & (p0 < first[q])) & (p1-p0 > 1e-4*s.h); o += list(zip(q[~k], p0[~k], p1[~k])); m = (p0+p1)/2; q, p0, p1 = np.r_[q[k], q[k]], np.r_[p0[k], m[k]], np.r_[m[k], p1[k]]
        return o
    def points(s):
        g, w = np.polynomial.legendre.leggauss(int(s.o['ng'])); g, w = (g+1)/2, w/2; O = []
        for b in s.b:
            for sg in (1., -1.):
                X, N, M, A, B = s.rays(b, sg); first, end, cr = s.way(b, X, N, M, sg); mx = np.where(B < 0, -A/np.where(B < 0, B, -1.), np.inf); first, end = np.minimum(first, mx), np.minimum(end, mx); pc = []
                if sg < 0: m = np.maximum(1, np.ceil(end/(b.hb/2)-1e-9)).astype(int); pc = [(i, end[i]*j/m[i], end[i]*(j+1)/m[i]) for i in range(len(X)) for j in range(m[i])]
                else:                                # up to the first stop: pieces doubling away from the face, from the shortest layer up; two at least
                    least = min([s.h/2]+b.lays); J = np.maximum(1, np.ceil(np.log2(np.maximum(np.minimum(first, s.w)/least, 1))-1e-9)).astype(int)
                    for i in range(len(X)):
                        br = np.r_[0., first[i]*2.**-np.arange(J[i], -1., -1.)]; pc += [(i, p, q) for p, q in zip(br[:-1], br[1:]) if q > p]
                        if cr is not None and np.isfinite(cr[i, 0]):      # behind another body the coat goes on
                            c = [*cr[i][np.isfinite(cr[i])], end[i]]
                            for p, q in zip(*((c[:-1], c[1:]) if s.tied else (c[1::2], c[2::2]))): br = p+(q-p)*np.array([0, 1/16, 1/8, 1/4, 1/2, 1.]); pc += list(zip([i]*5, br[:-1], br[1:])) if q > p+1e-12 else []
                    if cr is not None: pc = s.near(b, X, N, first, pc)
                q = np.array([p[0] for p in pc], int); p0, p1 = np.array([p[1] for p in pc]), np.array([p[2] for p in pc]); o = []
                while len(q) and len(b.lat) > 1: m = (p0+p1)/2; cut = p1-p0 > 1.001*b.size(X[q]+m[:, None]*N[q]); o.append((q[~cut], p0[~cut], p1[~cut])); q, p0, p1, m = q[cut], p0[cut], p1[cut], m[cut]; q, p0, p1 = np.r_[q, q], np.r_[p0, m], np.r_[m, p1]
                if o: q, p0, p1 = [np.concatenate(v) for v in zip(*o)]
                t = p0[:, None]+(p1-p0)[:, None]*g; x = (X[q, None]+t[..., None]*N[q, None]).reshape(-1, 2); W = ((p1-p0)[:, None]*w*(A[q, None]+B[q, None]*t)).ravel(); W = W*b.exact(x, W) if sg < 0 else W; O.append((x, W, np.full(t.size, b.i if sg < 0 else -1), np.full(t.size, -2 if sg < 0 else b.i)))
        O.append(s.room()); O = [np.concatenate(v) for v in zip(*O)]
        if s.tied: k = (O[3] == -2) | (s.S.where(O[0]) == -1); O = [v[k] for v in O]      # a ray that leaves through a joined face starts in the other body
        return O
    def room(s):                                     # room cells: a share of the lattice cell within a coat's depth, smaller near faces; none inside bodies
        ng = int(s.o['ng']); g, w = np.polynomial.legendre.leggauss(ng); g, w = (g+1)/2, w/2; e = [np.unique(l.t) for l in s.ln]; I, J = np.meshgrid(np.arange(len(e[0])-1), np.arange(len(e[1])-1), indexing='ij'); I, J = I.ravel(), J.ravel(); C = np.c_[e[0][I], e[0][I+1], e[1][J], e[1][J+1]]; W = s.w; done = []
        while len(C):
            c = np.c_[C[:, :2].mean(1), C[:, 2:].mean(1)]; sz = np.maximum(C[:, 1]-C[:, 0], C[:, 3]-C[:, 2]); dm = np.min([segdist(c, b.P) for b in s.b], 0); k = ~((s.S.where(c) >= 0) & (dm > .71*sz)); C, dm, sz = C[k], dm[k], sz[k]; fn = np.min([b.size(c[k]) for b in s.b], 0); al = np.min([np.where(segdist(c[k], b.P) < 1.3*b.W+.71*sz, b.size(c[k]), np.inf) for b in s.b], 0); cut = (sz > 1.0001*al) | ((sz > np.minimum(s.h/4, np.where(fn < min(b.hb for b in s.b), fn, fn/2))*1.0001) & (dm < .7*sz+W)) | ((sz > np.maximum(.7*dm, s.h/8)) & (dm < 2.5*sz)); done.append(C[~cut]); C = C[cut]; x, y = C[:, :2].mean(1), C[:, 2:].mean(1); C = np.concatenate([np.c_[p, q, u, v] for p, q in ((C[:, 0], x), (x, C[:, 1])) for u, v in ((C[:, 2], y), (y, C[:, 3]))])
        d = np.concatenate(done); gx = d[:, :1]+(d[:, 1:2]-d[:, :1])*g; gy = d[:, 2:3]+(d[:, 3:4]-d[:, 2:3])*g; x = np.stack([np.repeat(gx, ng, 1), np.tile(gy, (1, ng))], 2).reshape(-1, 2); w = (((d[:, 1]-d[:, 0])*(d[:, 3]-d[:, 2]))[:, None]*np.outer(w, w).ravel()).ravel(); k = s.S.where(x) == -1; return x[k], w[k], np.full(k.sum(), -1), np.full(k.sum(), -1)
    # --- the energy: laws at points
    @staticmethod
    def law(R, G, m=None): return sum(sp.diags(R[:, i]*c)@(G[j] if m is None else G[j][m]) for i, (j, c) in enumerate(((2, 1), (1, -1), (4, 1), (5, 1), (3, -1), (4, -1)))).tocsr()     # rows on (u, v, u_x, u_y, v_x, v_y)
    def build(s):
        S = s.S; x, w, lab, own = s.points(); s.pts = len(x); c = np.floor(x/s.h*2048).astype(np.int64); k = np.argsort(sum(((c[:, a] >> b) & 1) << (2*b+a) for a in (0, 1) for b in range(17)), kind='stable')      # neighbours together, so blocks stay small
        x, w, lab, own = x[k], w[k], lab[k], own[k]; K = Sum(s.N); F = np.zeros((s.N, len(S.names))); s.area = np.zeros(len(s.b)+1)
        for q in np.array_split(np.arange(len(x)), len(x)//1200+1):
            G, Hs, r = s.rows(x[q], lab[q]); _, gx, gy, xx, xy, yy = G; wt = w[q].copy(); r = np.clip(r, 0, None); su = np.maximum(r+sum(Hs), 1e-300)
            for i, h in [(-1, r)]+[(b.i, h) for b, h in zip(s.b, Hs)]: m = own[q] == i; wt[m] *= (h/su)[m]
            np.add.at(s.area, lab[q]+1, wt); mu = S.mu(lab[q]); mu = np.where(np.isfinite(mu), mu, 0); a = np.sqrt(wt*mu); E = s.extra(x[q], lab[q]) if s.g else None; U = None if E is None else [gy+E[0], E[1]-gx, xy+E[2], yy+E[3], E[4]-xx, E[5]-xy]; A = [sp.diags(2*a)@xy, sp.diags(a)@(yy-xx)] if U is None else [sp.diags(2**.5*a)@U[2], sp.diags(2**.5*a)@U[5], sp.diags(a)@(U[3]+U[4])]
            if U is not None: kk = np.array([0. if b.K is None else b.K for b in S.bodies]+[0.])[lab[q]]; A.append(sp.diags(np.sqrt(wt*kk))@(U[2]+U[5]))
            rho = S.rho(lab[q])
            if rho.any(): a = np.sqrt(wt*rho); A += [sp.diags(a)@gx, sp.diags(a)@gy] if U is None else [sp.diags(a)@U[0], sp.diags(a)@U[1]]
            for l in S.laws:
                m = np.flatnonzero(lab[q] == l.body) if l.on == 'body' else []
                if len(m): B = l.rows(x[q][m])*np.sqrt(wt[m])[:, None]; A.append(s.law(B, G, m) if U is None else sum(sp.diags(B[:, i])@U[i][m] for i in range(6)).tocsr())
            K.add(sp.vstack(A).tocsr())
            for j in range(len(S.names)):
                f = S.force(j, x[q], lab[q])*wt[:, None]
                if f.any(): F[:, j] += gy.T@f[:, 0]-gx.T@f[:, 1] if U is None else U[0].T@f[:, 0]+U[1].T@f[:, 1]
        for l in S.laws:
            if l.on == 'face':
                b = s.b[l.body]; g, wg = np.polynomial.legendre.leggauss(4); O = []
                for k in range(len(b.P)): c = max(1, math.ceil(b.L[k]/(b.hb/4))); u = ((np.arange(c)[:, None]+(g+1)/2)/c).ravel()*b.L[k]; T_ = lean(b, k, u) if s.o['lean'] else np.tile(b.e[k], (len(u), 1)); O.append((b.P[k]+u[:, None]*b.e[k], T_, np.tile(wg/2/c*b.L[k], c)))
                X, T, W = [np.concatenate(v) for v in zip(*O)]; A = s.law(l.rows(X, T)*np.sqrt(W)[:, None], s.rows(X, np.full(len(X), b.i))[0]); K.add(A)
        s.K, s.F, s.A = K.done(), F, K.root(); return s
    def solve(s, it=3):                              # one helper term: lift x (what a whole function of that lattice costs) on every lattice unknown; none on the rigid motions
        g = np.zeros(s.N); g[:s.nr] = 1/s.h**2
        for k, b in enumerate(s.b): q = s.of[k]+4; z = [] if b.rigid else [b.cost/b.hb**2]; g[q:s.of[k+1]] = np.concatenate(z+[(s.h/b.hb)**2*b.cost]*len(b.lays))
        g[s.of[-1]:] = 1.; g *= s.lift; dg = s.K.diagonal(); ok = dg > 0; ok[:s.nr] &= ~s.dead; i = np.flatnonzero(ok); D = dg[i]+g[i]; d = 1/np.sqrt(D); F = d[:, None]*s.F[i]; A = s.K[i][:, i]; A = sp.diags(d)@A@sp.diags(d)+sp.diags(g[i]*d*d); s.nnz = A.nnz
        # rounding only: the least shift that lets the factor through; conjugate gradients on A itself take it out again
        for e in (0., 1e-15, 1e-14, 1e-13, 1e-12, 1e-11, 1e-10):
            try:
                if len(i) < 5000: L = la.cho_factor(A.toarray()+e*np.eye(len(i)), lower=True); go = lambda b: la.cho_solve(L, b)
                else: import pypardiso; T = sp.triu(A+e*sp.eye(len(i)), format='csr'); T.sort_indices(); L = pypardiso.PyPardisoSolver(mtype=2); L.factorize(T); go = lambda b: L.solve(T, np.asfortranarray(b))
                z = go(F)
                if np.isfinite(z).all(): break
            except Exception:
                if e == 1e-10: raise
        full = np.zeros(s.N); full[i] = d; B = s.A; B.data *= full[B.indices]; h = (g[i]*d*d)[:, None]
        def wide(v): w = np.zeros((s.N, v.shape[1])); w[i] = v; return w
        mul_ = lambda v: (B.T@(B@wide(v)))[i]+h*v; z = 0*F; r = F.copy(); y = go(r); p = y; m = (r*y).sum(0); s.shift = e
        for s.steps in range(1, 150):                # each load for itself
            q = mul_(p); pq = ((B@wide(p))**2).sum(0)+(h*p*p).sum(0); a = m/np.where(pq > 0, pq, np.inf); z = z+a*p; r = F-mul_(z) if s.steps % 10 == 0 else r-a*q; y = go(r); n = (r*y).sum(0); p = y+n/np.where(m > 0, m, np.inf)*p; m = n
            if (m < 1e-14*(F*z).sum(0)).all(): break                                  # m: what is still missing of each load's work
        r = F-mul_(z); s.res = float(((r*go(r)).sum(0)/(F*z).sum(0)).max()); s.x = np.zeros_like(s.F); s.x[i] = d[:, None]*z; s.Pw = s.F.T@s.x; s.n, s.idx, s.gl, s.pre = len(i), i, g, (i, d, go); return s
    def at(s, x): x = np.asarray(x, float); l = s.S.where(x); G = s.rows(x, l)[0]; E = s.extra(x, l) if s.g else None; return np.stack([G[2]@s.x, -(G[1]@s.x)], 1)+(0 if E is None else np.stack([E[0]@s.x, E[1]@s.x], 1))
def solve(S, cell=1., own=1., lift=1., **k):
    t0 = time.time(); f = Form(S, cell, own, lift, **k).build(); t1 = time.time(); f.solve(); wa = [] if f.res < 1e-9 else ['solve: work still missing %.0e' % f.res]; wa += ['body %d faces itself at (%.3f, %.3f), %.2g wide: under 5 of its finest cells, it is too stiff in opening or closing there' % (b.i, *b.tight[1], b.tight[2]) for b in f.b if b.tight[0] < 1 and not b.rigid]; return dict(P=f.Pw, n=f.n, pts=f.pts, steps=f.steps, stored=f.K.nnz, t_setup=t1-t0, t_solve=time.time()-t1, warn=wa, at=f.at, form=f)
