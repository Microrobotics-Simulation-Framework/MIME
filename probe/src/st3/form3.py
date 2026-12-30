"""Flow in space as the curl of a potential, one implicit step. A = (1 - sum c_b) room splines + sum over bodies [c_b (what the body itself can do) + R_b splines].
What a body itself can do: soft: any spline potential; rigid: six motions, and gradients of a scalar spline (they move nothing in it: the plane form's constant).
Every body has one straight cubic lattice that rides with it; its outline enters only through a smooth distance d (way3.py).
One measure s: 0 on the own face, 1 at the coat's end, a wall or another body. Share c = (1-s)^2 (1+2s), ramp R = d s (1-s)^2."""
import math, os, time, threading, numpy as np, scipy.linalg as la, scipy.sparse as sp
from concurrent.futures import ThreadPoolExecutor
from scipy.spatial import cKDTree
from way3 import way, wayball, pieces, mul, fun, HI, bend, bendball
from kern3 import edge, grad, stiff, pattern, scatter, scale
def boxsum(Z, w):                                  # sums over windows w
    Z = Z.astype(np.int32)
    for d in range(3): c = np.cumsum(np.pad(Z, [(1, 0) if e == d else (0, 0) for e in range(3)]), d); n = c.shape[d]; Z = np.take(c, np.arange(w[d], n), d)-np.take(c, np.arange(0, n-w[d]), d)
    return Z
class Body3:
    """what the form needs of a body: true way to its face, smooth way, inside, sharp edges, curvature, points on its face"""
    def __init__(s, b, lean=0.):
        s.b, s.shape, s.c, s.rigid = b, b.shape, b.c, b.rigid; s.Q = b.Q if b.shape == 'box' else np.eye(3); s.kap = 0.
        if lean: a = np.array([1., 2., 3.])/14**.5; s.Q = s.Q@la.expm(lean*np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]]))     # the lattice need not lie level with the faces
        if b.shape == 'ball': s.kap = 1/b.R; s.lo, s.hi = -np.full(3, b.R), np.full(3, b.R); s.E = np.zeros((0, 2, 3)); return
        h = b.half; n = 1 if b.shape == 'box' else max(8, math.ceil(2*h[0]/.06)); g = np.linspace(-h[0], h[0], n+1); q = []; F = b.fwd
        for a, c in zip(g[:-1], g[1:]):
            q += [[[a, -h[1], h[2]], [c, -h[1], h[2]], [c, h[1], h[2]], [a, h[1], h[2]]], [[a, -h[1], -h[2]], [a, h[1], -h[2]], [c, h[1], -h[2]], [c, -h[1], -h[2]]], [[a, -h[1], -h[2]], [c, -h[1], -h[2]], [c, -h[1], h[2]], [a, -h[1], h[2]]], [[a, h[1], -h[2]], [a, h[1], h[2]], [c, h[1], h[2]], [c, h[1], -h[2]]]]
        q += [[[h[0], -h[1], -h[2]], [h[0], h[1], -h[2]], [h[0], h[1], h[2]], [h[0], -h[1], h[2]]], [[-h[0], -h[1], -h[2]], [-h[0], -h[1], h[2]], [-h[0], h[1], h[2]], [-h[0], h[1], -h[2]]]]; s.S = pieces([F(np.array(v)) for v in q])+(np.ones(len(q)),)
        if b.shape == 'bent': s.kap = 1/b.Rad
        v = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)])*h; y = (F(np.stack(np.meshgrid(np.linspace(-h[0], h[0], 65), [-h[1], h[1]], [-h[2], h[2]], indexing='ij'), -1).reshape(-1, 3))-s.c)@s.Q; s.lo, s.hi = y.min(0), y.max(0)
        E = []
        for d in range(3):
            for i in (-1, 1):
                for j in (-1, 1): p = np.zeros((41, 3)); p[:, d] = np.linspace(-h[d], h[d], 41); p[:, (d+1) % 3] = i*h[(d+1) % 3]; p[:, (d+2) % 3] = j*h[(d+2) % 3]; p = F(p); E.append(np.stack([p[:-1], p[1:]], 1))
        s.E = np.array(E)                          # 12 edges of short bits
    def way(s, x): return wayball(x, s.c, s.b.R) if s.shape == 'ball' else way(x, s.S)
    def bend(s, x, d, F): return bendball(x, s.c, s.b.R, F) if s.shape == 'ball' else bend(x, s.S, d, F=F)
    def true(s, x):                                # distance to the face, in or out
        q = s.b.inv(x)
        if s.shape == 'ball': return abs(np.sqrt((q*q).sum(1))-s.b.R)
        p = abs(q)-s.b.half; o = np.sqrt((np.maximum(p, 0)**2).sum(1)); return np.where(o > 0, o, -p.max(1))
    def face(s, t):                                # points on the face about t apart
        if s.shape == 'ball': n = int(4*np.pi*s.b.R**2/t**2)+20; i = np.arange(n)+.5; z = 1-2*i/n; f = np.pi*(1+5**.5)*i; r = np.sqrt(1-z*z); return s.c+s.b.R*np.stack([r*np.cos(f), r*np.sin(f), z], 1)
        o = []
        for d in range(3):
            a, c = (d+1) % 3, (d+2) % 3; m = [max(1, math.ceil(2*s.b.half[e]/t)) for e in (a, c)]; u, v = np.meshgrid(*[(np.arange(k)+.5)/k*2-1 for k in m], indexing='ij')
            for sg in (-1, 1): p = np.zeros((u.size, 3)); p[:, d] = sg*s.b.half[d]; p[:, a] = u.ravel()*s.b.half[a]; p[:, c] = v.ravel()*s.b.half[c]; o.append(p)
        return s.b.fwd(np.concatenate(o))
def shared(M):
    """outline of touching flat-sided bodies: all their faces, less twice the part that two of them share"""
    P, c, n = (np.concatenate(v) for v in zip(*[b.S[:3] for b in M])); a, b = M; o = []
    for A, B in ((a, b), (b, a)):                  # a face of A that lies on B's outline whole
        for k in range(len(A.S[1])):
            q = A.S[0][k][:A.S[1][k]]
            if np.all(B.true(q) < 1e-7) and B.true(q.mean(0)[None])[0] < 1e-7: o.append((q, A.S[2][k]))
        if o: break
    assert o, 'no shared face'; m = P.shape[1]; Q = np.zeros((len(o), m, 3)); 
    for i, (q, _) in enumerate(o): Q[i, :len(q)] = q
    return np.concatenate([P, Q]), np.r_[c, [len(q) for q, _ in o]], np.concatenate([n, [v for _, v in o]]), np.r_[np.ones(len(c)), np.full(len(o), -2.)]
class Lattice3:
    """plain splines of spacing h, a cell halved again and again where want says so (nested levels; a function stays while one of its cells is not halved further). Numbers of level l: three edge families, then one scalar family"""
    def __init__(s, dom_, lo, hi, h, want, depth):
        s.h, s.lev = h, []; s.n = s.m = 0; o = np.floor(np.array(lo)/h).astype(int)-1; N = np.ceil(np.array(hi)/h).astype(int)+1-o; old = None
        for l in range(depth+1):
            H = h/2**l; c = np.stack(np.meshgrid(*[(o[d]+np.arange(N[d])+.5)*H for d in range(3)], indexing='ij'), -1); dom, wet = (v.reshape(N) for v in dom_(c.reshape(-1, 3), H)); on = dom
            if old is not None:
                p, f = old; J = [(np.arange(o[d], o[d]+N[d])//2)-p[d] for d in range(3)]; g = [(j >= 0) & (j < f.shape[d]) for d, j in enumerate(J)]; k = f[np.ix_(*[np.clip(j, 0, f.shape[d]-1) for d, j in enumerate(J)])]; on = dom & k & g[0][:, None, None] & g[1][:, None] & g[2]
            fin = np.zeros(N, bool)
            if l < depth:
                q = np.argwhere(on); w = want(c[on], H); z = np.zeros(N, bool); z[tuple(q[w].T)] = True; fin = boxsum(np.pad(z, 1), (3, 3, 3)) > 0; fin &= on
            sh, of, no = [], [], []; t = 0
            for m in range(4):                     # the three edge families, then the scalar one
                w = [4-(d == m) for d in range(3)]; W = lambda Z, v: boxsum(np.pad(Z, [(k-1, k-1) for k in w], constant_values=v), w); full = np.prod(w); act = (W(on & wet, False) > 0) & (W(on | ~dom, True) == full) & (W(fin | ~dom, True) < full)
                a = np.full(act.shape, -1); k = int(act.sum())
                if m < 3: a[act] = s.n+np.arange(k); s.n += k
                else: a[act] = s.m+np.arange(k); s.m += k
                sh.append(act.shape); of.append(t); no.append(a.ravel()); t += a.size
            s.lev.append((H, o.astype(np.int64), N.astype(np.int64), np.concatenate(no), np.array(of), np.array(sh)))
            if not fin.any(): break
            i = np.argwhere(fin); old = (o, fin); a, b = i.min(0), i.max(0)+1; o, N = 2*(o+a)-4, 2*(b-a)+8
    def cell(s, X):                                # level of the finest function alive at the point
        o = np.zeros(len(X), int)
        for l, (H, o_, N, no, of, sh) in enumerate(s.lev[1:], 1):
            i = np.floor(X/H).astype(int)-o_; k = np.flatnonzero(((i >= 0) & (i < N)).all(1)); i = i[k]; z = no[of[3]:].reshape(sh[3]) >= 0; w = boxsum(z, (4, 4, 4)) > 0; o[k[w[tuple(i.T)]]] = l
        return o
def knots(L, h, off, most, depth):
    g = np.arange((off % 1)*h, L-1e-9, h); g = np.r_[0., g[(g > .35*h) & (g < L-.35*h)], L]
    for l in range(depth):
        d = np.diff(g); k = np.zeros(len(d), bool); k[:2] = d[0] > most; k[-2:] |= d[-1] > most
        if not k.any(): break
        g = np.sort(np.r_[g, (g[:-1]+d/2)[k]])
    return np.r_[[0.]*3, g, [L]*3]
class Room3:                                       # potential's side parts and their slope 0 on the walls
    def __init__(s, L, h, off, most, depth, bar=0, only=None):
        k = [knots(l, h, o, most, depth if only in (None, d) else 0) for d, (l, o) in enumerate(zip(L, off))]; s.nk = np.array([len(v) for v in k]); s.kn = np.zeros((3, max(s.nk))); no, of, sh = [], [], []; t = s.n = 0
        for d in range(3): s.kn[d, :s.nk[d]] = k[d]; s.kn[d, s.nk[d]:] = k[d][-1]
        for m in range(3):
            q = [s.nk[d]-4-(d == m) for d in range(3)]; z = np.zeros(q, bool); z[tuple(slice(None) if bar and d == 1 else slice(2-(d == m), q[d]-2+(d == m)) for d in range(3))] = True
            if only is not None:                   # just the splines that the plain lines do not have
                p = 3-(only == m); v = k[only][1:-1] if p == 2 else k[only]; w = knots(L[only], h, off[only], most, 0); w = w[1:-1] if p == 2 else w; old = {tuple(np.round(w[i:i+p+2], 9)) for i in range(len(w)-p-1)}; z &= np.array([tuple(np.round(v[i:i+p+2], 9)) not in old for i in range(q[only])]).reshape([-1 if e == only else 1 for e in range(3)])
            a = np.full(q, -1); a[z] = s.n+np.arange(z.sum()); s.n += int(z.sum()); no.append(a.ravel()); of.append(t); sh.append(q); t += a.size
        s.no, s.of, s.sh = np.concatenate(no), np.array(of), np.array(sh)
    def key(s, x): return np.stack([np.searchsorted(s.kn[d, :s.nk[d]], x[:, d], 'right') for d in range(3)], 1)
    def size(s, x): k = s.key(x); return np.min([s.kn[d][np.minimum(k[:, d], s.nk[d]-1)]-s.kn[d][k[:, d]-1] for d in range(3)], 0)
def turnT(Q):                                      # 6 x 6 for strains, 3 x 3 for speeds, stacked
    P = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]; T = np.zeros((9, 6)); r = 2**.5
    for a, (i, j) in enumerate(P):
        for b, (k, l) in enumerate(P): T[a, b] = Q[i, k]*Q[j, l] if k == l else (Q[i, k]*Q[j, l]+Q[i, l]*Q[j, k])/r; T[a, b] *= r if a > 2 else 1
    T[6:, :3] = Q; return T
class Form3:
    """h room cell; w coat / h; depth: how often a body's cell may be halved, wdepth the same at the walls; turn: rad of face a cell may hold; near: reach of that look; slot: cells across a gap; lay: cells at a face or wall may be that many layers long; vary: factor by which the gap may change in a cell; kap: size of the pieces for the points / cell; nq: order of the points; still: gradients in a rigid body"""
    def __init__(s, bodies, room, rho0=0., h=1., w=2., off=(.37, .21, .43), loff=(.5, .5, .5), depth=2, wdepth=8, turn=1., near=1., slot=4., lay=0., vary=2., wall=1., ramps=-1, kap=.5, film=1., nq=7, still=1, lift=1e-13, nt=None, say=0, fault=0., bar=0., count=0, lean=0., shell=1, rim=1.5, rat=2., edge=0, most=1.25e8, welds=()):
        s.t0 = time.time(); K = int(ramps) if ramps >= 0 else (max(0, math.ceil(math.log(w*h/3*rho0**.5, rat)-.05)) if rho0 else 0); s.ws = [w*h/rat**k for k in range(K+1)]     # ramps < 0: again and again at 1/rat of the length until 3 layers
        s.__dict__.update(rho0=rho0, h=h, w=w*h, near=near, turn=turn, slot=slot, lay=lay, vary=vary, kap=kap, film=film, nq=int(nq), lift=lift, still=still, say=say, fault=fault, bar=bar, count=count, shell=shell, rim=rim, edge=edge, most=most, L=np.array(room, float)); s.nt = int(nt or os.cpu_count()); s.B = [Body3(b, lean) for b in bodies]; s.R = Room3(s.L, h, off, (lay or 3.)*rho0**-.5 if wall and rho0 else 1e9, int(wdepth), bar); s.Rs = [s.R]
        if wall == 1 and len(s.R.kn[0]) > len(Room3(s.L, h, off, 1e9, 0, bar).kn[0]): s.Rs = [Room3(s.L, h, off, 1e9, 0, bar)]+[Room3(s.L, h, off, (lay or 3.)*rho0**-.5, int(wdepth), bar, d) for d in range(3)]     # walls: lines halved towards one pair of walls at a time
        at = sum(r.n for r in s.Rs); mv = np.array(loff)*h; s.G = []
        g_ = list(range(len(s.B)))
        for a, b in welds: g_ = [g_[a] if q == g_[b] else q for q in g_]
        for k in sorted(set(g_)):                  # a group: bodies that share faces: one outline, one lattice, one coat
            m = [i for i, q in enumerate(g_) if q == k]; hard = [i for i in m if s.B[i].rigid]; assert len(hard) < 2; b = s.B[(hard or m)[0]]; M = [s.B[i] for i in m]; g = dict(m=m, hard=hard, soft=len(hard) < len(m), b=b, mv=mv, T=turnT(b.Q), turned=abs(b.Q-np.eye(3)).max() > 1e-14, S0=b.S if len(m) == 1 and b.shape != 'ball' else shared(M) if len(m) > 1 else None)
            back = lambda X, b=b: (X-mv)@b.Q.T+b.c; box = np.array([(np.array([[i, j, l] for i in (b_.lo[0], b_.hi[0]) for j in (b_.lo[1], b_.hi[1]) for l in (b_.lo[2], b_.hi[2])])@b_.Q.T+b_.c-b.c)@b.Q for b_ in M]).reshape(-1, 3)
            def dom(X, H, g=g, M=M):
                x = back(X); I = np.any([b.b.inside(x) for b in M], 0); H_ = np.any([b.b.inside(x) for b in M if b.rigid], 0) if g['hard'] else np.zeros(len(x), bool); d = np.min([b.true(x) for b in M], 0); t = .87*H; e = s.gway(g, x); near = I | (d < t) | (e[0]-np.sqrt((e[1:4]**2).sum(0))*t < s.w); return near, near & ((d < t) | ~H_)
            S = g['S'] = Lattice3(dom, box.min(0)+mv-s.w-h, box.max(0)+mv+s.w+h, h, lambda X, H, m=m: np.any([s.want(back(X), H, i, m) for i in m], 0), int(depth)); g['oh'] = at; at += 6 if hard else 0; g['og'] = at; at += S.m*int(still) if hard else 0; g['os'] = at; at += S.n if g['soft'] else 0; g['or'] = {}
            for i in m: g['or'][i] = at; at += S.n*(len(s.ws)+(K*(K+1)//2 if edge else 0))     # the ramp, the same again shorter, and the copies where the outline bends
            g['end'] = at; s.G.append(g)
        s.N = at; s.parts = dict(room=[r.n for r in s.Rs], bodies=[(g['S'].n, g['S'].m) for g in s.G])
    def gway(s, g, x): return g['b'].way(x) if g['S0'] is None else way(x, g['S0'])
    def want(s, x, H, i, mine):
        o = np.zeros(len(x), bool); b = s.B[i]; r = .71*H*s.near; d = b.true(x)
        if s.turn:
            a = np.where(d < r, 2*b.kap*np.sqrt(np.maximum(r*r-d*d, 0)), 0.)
            for e in b.E: p = e.mean(1); k = np.linalg.norm(e[:, 1]-e[:, 0], axis=1).max()/2; m = max(1, math.ceil(k/(.2*H))); p = np.concatenate([e[:, 0]*(1-t)+e[:, 1]*t for t in (np.arange(m)+.5)/m]); a += (cKDTree(p).query(x, distance_upper_bound=r)[0] < r)*np.pi/2
            o |= a > s.turn
        if s.vary:
            p = b.face(.25*H); g = np.min([p[:, 0], s.L[0]-p[:, 0], p[:, 1], s.L[1]-p[:, 1], p[:, 2], s.L[2]-p[:, 2]]+[c.true(p) for j, c in enumerate(s.B) if j not in mine], 0); k = np.flatnonzero(g < 8*H)
            if len(k):
                lo, hi = np.full(len(x), 1e9), np.zeros(len(x)); T = cKDTree(p[k]); q = np.flatnonzero(d < .87*H)
                for j, c in zip(q, T.query_ball_point(x[q], .87*H)):
                    if c: v = g[k[c]]; lo[j], hi[j] = v.min(), v.max()
                o |= (hi > s.vary*lo) & (lo < s.slot*H)
        if s.lay and s.rho0 and H > s.lay*s.rho0**-.5: o |= d < .87*H
        return o
    def shares(s, x, lab, D=None):
        """per group: share c, the ramps of its members, and a factor that is 0 with slope 0 on its rigid member; jets. D: ways of groups, then of members (None where the same)"""
        n = len(x); O = []; D, E_ = D or s.ways(x); free = lab < 0; out = []; p4 = lambda j: fun(j, j[0]**4, 4*j[0]**3, 12*j[0]**2)
        for d in range(3):
            for sg, L in ((1., 0.), (-1., s.L[d])):
                if s.bar and d == 1: continue
                j = np.zeros((10, n)); j[0] = np.maximum(sg*(x[:, d]-L)+s.fault*(d == 2 and sg > 0), 1e-300); j[1+d] = sg; O.append(j)
        def measure(dm, k, i, w):                  # s: 0 on the face dm counts from, 1 at the length w, a wall or another group
            E = p4(dm/w)
            for j, o in enumerate(D+O):
                if j != i: t = dm+o[:, k]; a = p4(mul(dm, fun(t, 1/t[0], -1/t[0]**2, 2/t[0]**3))); E = E+a-mul(E, a)
            v = fun(E, E[0]**.25, .25*E[0]**-.75, -.1875*E[0]**-1.75); v[0] = np.minimum(v[0], 1.); return v
        for i, (g, d) in enumerate(zip(s.G, D)):
            c = np.zeros((10, n)); c[0, np.isin(lab, g['m'])] = 1.; k = np.flatnonzero(free & (d[0] < s.w)); dm = d[:, k]; dm[0] = np.maximum(dm[0], 1e-14); v = measure(dm, k, i, s.w); e = v[0]; c[:, k] = fun(v, (1-e)**2*(1+2*e), -6*e*(1-e), 12*e-6); R = {}
            for l in g['m']:
                q = k if len(g['m']) == 1 else np.flatnonzero((free | np.isin(lab, g['m'])) & (lab != l) & (d[0] < s.w)); dl = dm if len(g['m']) == 1 else E_[l][:, q].copy(); dl[0] = np.maximum(dl[0], 1e-14); R[l] = []
                for w in s.ws: u = np.flatnonzero(dl[0] < w); v = measure(dl[:, u], q[u], i, w); e = v[0]; r = np.zeros((10, n)); r[:, q[u]] = mul(dl[:, u], fun(v, e*(1-e)**2, (1-e)*(1-3*e), 6*e-4)); R[l].append(r)
                if s.edge and len(s.ws) > 1:       # R8EDG's rule: where the outline bends within a ramp's length, that ramp and every shorter one once more
                    u = np.flatnonzero(dl[0] < s.ws[1]); z = s.B[l].bend(x[q[u]], dl[0, u], s.edge); K = len(s.ws)-1; own = R[l][:]
                    for k_ in range(1, K+1):
                        y = z.copy(); y[0] += math.log2(s.ws[k_]); t = np.clip(y[0], 0, 1); y = fun(y, t*t*(3-2*t), 6*t*(1-t), np.where((y[0] > 0) & (y[0] < 1), 6-12*t, 0.))
                        for r in own[k_:]: a = np.zeros((10, n)); a[:, q[u]] = mul(r[:, q[u]], y); R[l].append(a)
            m = None
            if g['hard'] and g['soft']: a = E_[g['hard'][0]]/s.w; b = mul(a, a); t = b.copy(); t[0] += 1; m = mul(b, fun(t, 1/t[0], -1/t[0]**2, 2/t[0]**3))
            out.append((c, R, m))
        return out
    def ways(s, x): return [s.gway(g, x) for g in s.G], [s.B[i].way(x) if len(g['m']) > 1 else None for i in range(len(s.B)) for g in s.G if i in g['m']]
    def fams(s, x, lab, D=None):
        """everything the loops need at points x"""
        C = s.shares(x, lab, D); f = -sum(c for c, r, m in C) if C else np.zeros((10, len(x))); f[0] += 1; f[abs(f) < 1e-13] = 0; o = []
        A = lambda v: np.ascontiguousarray(v.T); z = np.zeros(3, np.int64); at = 0; f = A(f)
        for R in s.Rs: o.append((edge, (x, f, True, R.kn, R.nk, 1., z, z, R.no, R.of, R.sh, at, np.zeros((9, 6)), False))); at += R.n
        for g, (c, rr, m) in zip(s.G, C):
            b = g['b']; X = (x-b.c)@b.Q+g['mv']; kn = np.zeros((3, 1)); n = g['S'].n
            def loc(j):
                if not g['turned']: return A(j)
                J = j.copy(); J[1:4] = b.Q.T@j[1:4]; M = np.einsum('ia,ijn,jb->abn', b.Q, j[HI], b.Q); J[4], J[5], J[6], J[7], J[8], J[9] = M[0, 0], M[1, 1], M[2, 2], M[0, 1], M[0, 2], M[1, 2]; return A(J)
            c_ = loc(c); F = [(loc(c if m is None else mul(c, m)), g['os'])] if g['soft'] else []; F += [(loc(r if m is None or l in g['hard'] else mul(r, m)), g['or'][l]+k*n) for l in g['m'] for k, r in enumerate(rr[l])]
            if g['hard']: o.append((stiff, (x-b.c, A(c), g['oh'])))
            for H, o_, N, no, of, sh in g['S'].lev:
                if g['hard'] and s.still: o.append((grad, (X, c_, H, o_, N, no, of[3], sh[3], g['og'], g['T'], g['turned'])))
                for r, at in F: o.append((edge, (X, r, False, kn, z, H, o_, N, no, of, sh, at, g['T'], g['turned'])))
        return o
    def block(s, x, lab, wv, wu, nr, pos, ids, D=None, fill=True):
        """columns alive at the points and their rows (nr a point: 6 strain, 3 speed)"""
        F = s.fams(x, lab, D); I9 = np.zeros((9, 6))
        def go(B, fill, n):
            for f, a in F: n = f(*a, wv, wu, nr, pos, ids, n, B, fill, *([I9] if f is stiff else []))
            return n
        n = go(np.zeros((1, 1)), 0, 0)
        if not fill: I = ids[:n].copy(); pos[I] = -1; return I, None
        B = np.zeros((nr*len(x), n)); go(B, 1, n); I = ids[:n].copy(); pos[I] = -1; return I, B
    def points(s, S):
        """tetrahedra fitted to every body (rigid ones left out), sized by the local cell and the gap"""
        import ngsolve as ng, netgen.occ as oc, netgen.meshing as me; ng.SetNumThreads(1); ng.ngsglobals.msg_level = 0
        s.t = np.zeros((3, 2))                     # a shell of level boxes at the walls when their lines are halved: thickness on each side, at most a cell and half the way to a body
        if len(s.Rs) > 1 or (s.rho0 and s.shell):
            p = np.concatenate([b.face(.2*s.h) for b in s.B]); s.t = np.stack([np.minimum(s.h, .5*p.min(0)), np.minimum(s.h, .5*(s.L-p.max(0)))], 1)
        room = oc.Box(tuple(s.t[:, 0]), tuple(s.L-s.t[:, 1])); parts = []
        for i, b in enumerate(s.B):
            q = b.b
            if q.shape == 'ball': g = oc.Sphere(oc.Pnt(*q.c), q.R)
            elif q.shape == 'box':
                g = oc.Box(oc.Pnt(*(-q.half)), oc.Pnt(*q.half)); ax = la.logm(q.Q).real if abs(q.Q-np.eye(3)).max() > 1e-14 else np.zeros((3, 3)); v = np.array([ax[2, 1], ax[0, 2], ax[1, 0]]); a = np.linalg.norm(v)
                if a > 1e-14: g = g.Rotate(oc.Axis((0, 0, 0), oc.Vec(*(v/a))), a*180/np.pi)
                g = g.Move(oc.Vec(*q.c))
            else:
                a, w, t = q.half; R = q.Rad; W = oc.WorkPlane(oc.Axes(oc.Pnt(*(q.c+[0, w, 0])), n=-oc.Y, h=oc.X)); f = q.half[0]/R; P = lambda r, u: (r*np.sin(u), R-r*np.cos(u)); p = [P(R+t, -f), P(R+t, 0), P(R+t, f), P(R-t, f), P(R-t, 0), P(R-t, -f)]; V = [oc.Pnt(q.c[0]+a_, q.c[1]-w, q.c[2]+b_) for a_, b_ in p]
                w_ = oc.Wire([oc.ArcOfCircle(V[0], V[1], V[2]), oc.Segment(V[2], V[3]), oc.ArcOfCircle(V[3], V[4], V[5]), oc.Segment(V[5], V[0])]); g = oc.Face(w_).Extrude(oc.Vec(0, 2*w, 0))
            g.mat('b%d' % i); room = room-g
            if not b.rigid: parts.append(g)
        room.mat('w'); geo = oc.OCCGeometry(oc.Glue([room]+parts) if parts else room); mp = me.MeshingParameters(maxh=s.kap*1.15*s.h, grading=.35); P, Z = [], []
        for b, g in [(s.B[i], g) for g in s.G for i in g['m']]:
            for l, (H, o, N, no, of, sh) in enumerate(g['S'].lev):
                X = (np.stack(np.meshgrid(*[np.arange(N[d]) for d in range(3)], indexing='ij'), -1).reshape(-1, 3)+o+.5)*H; X = X[g['S'].cell(X) == l]; x = (X-g['mv'])@g['b'].Q.T+g['b'].c; k = b.true(x) < s.w; P.append(x[k]); Z.append(np.full(k.sum(), s.kap*H))
            gap = lambda p: np.sort(np.stack([p[:, 0], s.L[0]-p[:, 0], p[:, 1], s.L[1]-p[:, 1], p[:, 2], s.L[2]-p[:, 2]]+[c.true(p) for j, c in enumerate(s.B) if s.B.index(b) not in [g for G in s.G if j in G['m'] for g in G['m']]]), 0)[0]
            if len(s.ws) > 1: z = s.rim*s.ws[-1]; p = b.face(1.2*z); P.append(p); Z.append(np.full(len(p), z))   # the shortest ramp
            t = .3*s.h                              # narrow gaps: the size follows the gap
            for _ in range(7):
                p = b.face(t); d = gap(p); k = d < .5*s.h; P.append(p[k]); Z.append(np.maximum(s.film*d[k], 1e-9))
                if not (k.any() and d.min()*s.film < t): break
                t /= 2
        for d in range(3):                          # walls with halved cells
            k = s.R.kn[d, :s.R.nk[d]]; q = np.diff(k[3:-3]); m = (k[3:-3][:-1]+q/2)[q < .9*s.h]; z = q[q < .9*s.h]
            for a, e in zip(m, z): u, v = np.meshgrid(*[np.arange(.5*s.kap*e*2, s.L[f], s.kap*e*2) for f in range(3) if f != d], indexing='ij'); p = np.zeros((u.size, 3)); p[:, d] = a; p[:, [f for f in range(3) if f != d]] = np.stack([u.ravel(), v.ravel()], 1); P.append(p); Z.append(np.full(len(p), s.kap*e*3))
        P, Z = np.concatenate(P), np.concatenate(Z); ok = ((P > s.t[:, 0]) & (P < s.L-s.t[:, 1])).all(1) & (Z < s.kap*s.h*.99); P, Z = P[ok], Z[ok]
        for p, z in zip(P, Z): mp.RestrictH(*map(float, p), float(z))
        M = ng.Mesh(geo.GenerateMesh(mp=mp)); M.Curve(3 if any(b.shape != 'box' for b in s.B) else 1); r = ng.IntegrationRule(ng.TET, s.nq); s.ne = M.ne; pt = M.MapToAllElements(r, ng.VOL); c = ng.CF((ng.x, ng.y, ng.z, ng.Det(ng.specialcf.JacobianMatrix(3)))); v = np.asarray(c(pt)); lab = np.array([-1 if e.mat == 'w' else int(e.mat[1:]) for e in M.Elements(ng.VOL)])
        s.x = np.ascontiguousarray(v[:, :3]); s.wt = abs(v[:, 3])*np.tile(np.array(r.weights), M.ne); s.lab = np.repeat(lab, len(r))
        if s.t.any():
            u, w = np.polynomial.legendre.leggauss(4); X, W, M_ = [], [], []
            for d in range(3):
                k = s.R.kn[d, 3:s.R.nk[d]-3]; a, b = s.t[d, 0], s.L[d]-s.t[d, 1]; g = np.unique(np.round(np.r_[k[k < a], a, np.linspace(a, b, max(1, math.ceil((b-a)/(.55*s.h)))+1), b, k[k > b]], 12)); e = np.diff(g); X.append((g[:-1, None]+(u+1)/2*e[:, None]).ravel()); W.append((e[:, None]*w/2).ravel()); M_.append(np.repeat((g[:-1] > a-1e-9) & (g[1:] < b+1e-9), 4))
            m = ~(M_[0][:, None, None] & M_[1][:, None] & M_[2]); q = np.argwhere(m); s.x = np.concatenate([s.x, np.stack([X[d][q[:, d]] for d in range(3)], 1)]); s.wt = np.r_[s.wt, W[0][q[:, 0]]*W[1][q[:, 1]]*W[2][q[:, 2]]]; s.lab = np.r_[s.lab, np.full(len(q), -1)]
        s.npt = len(s.x); s.vol = [s.wt[s.lab == i].sum() for i in range(-1, len(s.B))]
    def groups(s, most=300):
        """points that see nearly the same functions"""
        n = s.npt; key = np.zeros((n, 5), np.int64); key[:, 1:4] = s.R.key(s.x); best = np.full(n, s.w)
        for i, b, g in [(i, s.B[i], g) for g in s.G for i in g['m']]:
            d = b.true(s.x); d[s.lab == i] = 0; k = np.flatnonzero(d < best); best[k] = d[k]; X = (s.x[k]-g['b'].c)@g['b'].Q+g['mv']; l = g['S'].cell(X); H = s.h/2.**l; key[k, 0] = 1+i; key[k, 1:4] = np.floor(X/H[:, None]); key[k, 4] = l+20*(s.lab[k] == i)
        o = np.lexsort(key.T); k = np.flatnonzero(np.r_[True, (np.diff(key[o], axis=0) != 0).any(1), True]); G = []
        for a, b in zip(k[:-1], k[1:]): m = max(1, round((b-a)/most)); G += np.array_split(o[a:b], m)
        return G
    def solve(s, S):
        """S: scene (loads, stiffness, density)"""
        from threadpoolctl import threadpool_limits
        nl = len(S.names); s.points(S); s.tmesh = time.time()-s.t0; G = s.groups(); mu, rho = S.mu(s.lab), S.rho(s.lab); tl = threading.local(); N = s.N; run = lambda f, a: list(ex.map(f, a)); D = [np.empty((10, s.npt)) for g in s.G]; E = [np.empty((10, s.npt)) if len(g['m']) > 1 else None for i in range(len(s.B)) for g in s.G if i in g['m']]
        def tools():
            if not hasattr(tl, 'pos'): tl.pos = np.full(N, -1, np.int64); tl.ids = np.zeros(N, np.int64)
            return tl.pos, tl.ids
        def ways(q):
            a, b = s.ways(s.x[q])
            for u, v in zip(D+E, a+b):
                if u is not None: u[:, q] = v
        cut = lambda q: ([d[:, q] for d in D], [None if d is None else d[:, q] for d in E])
        def look(q): w = np.ones(len(q)); return np.sort(s.block(s.x[q], s.lab[q], w, w, 9, *tools(), cut(q), False)[0])
        with threadpool_limits(1), ThreadPoolExecutor(s.nt) as ex:
            run(ways, np.array_split(np.arange(s.npt), max(1, s.npt//4000))); C = run(look, G); seen = np.zeros(N, bool)
            for c in C: seen[c] = True
            new = np.cumsum(seen)-1; n = int(seen.sum()); s.lab_ = np.concatenate([np.zeros(sum(r.n for r in s.Rs), int)]+[np.full(g['end']-g['oh'], 1+i) for i, g in enumerate(s.G)])[seen]; C = [new[c] for c in C]; ip, ix = pattern(n, np.r_[0, np.cumsum([len(c) for c in C])].astype(np.int64), np.concatenate(C).astype(np.int64)); va = np.zeros(len(ix)); F = np.zeros((n, nl)); lock = threading.Lock(); s.tpat = time.time()-s.t0-s.tmesh
            if s.say: print('unknowns', n, 'of', N, s.parts, 'tets', s.ne, 'points', s.npt, 'groups', len(G), 'columns a group %.0f' % np.mean([len(c) for c in C]), 'stored %.1f M' % (len(ix)/1e6), 'volume', round(sum(s.vol), 4), 'mesh, pattern s %.0f %.0f' % (s.tmesh, s.tpat), flush=True)
            if len(ix) > s.most: raise MemoryError('%.0f M numbers to store: over 10 GiB, not run' % (len(ix)/1e6))
            def do(q):
                x, w, g = s.x[q], s.wt[q], s.lab[q]; I, B = s.block(x, g, np.sqrt(2*mu[q]*w), np.sqrt(w), 9, *tools(), cut(q)); V = B.reshape(len(q), 9, -1); py = V[:, 7]*np.sqrt(s.bar) if s.bar else None; f = np.stack([S.force(j, x, g) for j in range(nl)], 2)*np.sqrt(w)[:, None, None]; f = V[:, 6:].reshape(-1, len(I)).T@f.reshape(-1, nl); I = new[I]; o = np.argsort(I)
                if rho[q].any(): V[:, 6:] *= np.sqrt(rho[q])[:, None, None]; A = B
                else: A = V[:, :6].reshape(-1, len(I))
                if s.bar: A = np.concatenate([A, py])     # a bar from wall to wall: no speed along it
                A = A[:, o]; Ke = A.T@A
                with lock: scatter(ip, ix, va, I[o], Ke); F[I] += f
            run(do, G)
        del D, C, E
        for i, b, g in [(i, s.B[i], g) for g in s.G for i in g['m']]:
            if b.rigid:                            # the body itself: loads by resultant, mass by its six numbers
                k = new[g['oh']]; F[k:k+6] += np.stack([S.resultant(j, i) for j in range(nl)], 1)
                if b.b.rho:
                    assert S.old is None; M = b.b.rho*la.block_diag(b.b.vol*np.eye(3), b.b.J)
                    for a in range(6):
                        for c in range(a, 6): j = ip[k+a]+np.searchsorted(ix[ip[k+a]:ip[k+a+1]], k+c); va[j] += M[a, c]
        s.setup = time.time()-s.t0; t1 = time.time(); dg = va[ip[:-1]].copy(); dead = dg <= 1e-26*dg.max(); s.n = int((~dead).sum()); d = np.where(dead, 0., 1/np.sqrt(np.where(dead, 1., dg))); scale(ip, ix, va, d); s.nnz = len(ix); s.eq = (ip, ix, va, F*d[:, None], dead)
        import pypardiso; s.steps = None
        if s.count: from bench3 import steps; s.steps = steps(sp.csr_matrix((va, ix, ip), (n, n)), s.eq[3], s.lab_, s.lift, kinds=('diag', 'split'))
        A = sp.csr_matrix((va, ix.astype(np.int32, copy=False), ip.astype(np.int32)), (n, n)); b = F*d[:, None]; one = np.where(dead, 0., 1.); lift = s.lift; full = lambda v: A@v+A.T@v-(dia[:, None]+dia[:, None]-one[:, None])*v     # the helper is on the diagonal while solving, not in what is solved
        while True:
            dia = np.where(dead, 1., 1+lift); A.data[ip[:-1]] = dia; M = A; ps = pypardiso.PyPardisoSolver(mtype=2); ps.set_iparm(1, 1); ps.set_iparm(2, 3); ps.set_iparm(8, 0); ps.set_iparm(24, 0); ps.set_iparm(18, -1)
            try: ps.factorize(M); ok = True
            except Exception as e:
                if '-4' not in str(e) or lift > 1e-6: raise
                ok = False
            if ok:
                s.fac = int(ps.get_iparm(18)); z = np.zeros_like(b); r = b.copy()
                for _ in range(8):
                    z += ps.solve(M, np.asfortranarray(r)).reshape(b.shape); r = b-full(z); res = abs(r).max()/abs(b).max()
                    if res < 1e-12: break
                if res < 1e-7 or lift > 1e-6: break
            ps.free_memory(everything=True); lift *= 10      # broken down, or the rest does not go away: the helper ten times larger, said in the answer
        s.up = lift/s.lift
        s.res = float(res); s.c = z*d[:, None]; s.P = F.T@s.c; ps.free_memory(everything=True); s.tsol = time.time()-t1
        if s.say: print('factor %.1f M' % (s.fac/1e6), 'helper raised', s.up, 'rest %.1g' % s.res, 'set-up, solve s %.0f %.0f' % (s.setup, s.tsol), flush=True)
        return s
def solve(S, cell=1., lift=1., **o):
    """entry for the common judge"""
    f = Form3(S.bodies, S.room, S.al, h=cell, lift=1e-13*lift, welds=S.d.get('welds') or [] if hasattr(S, 'd') else [], **o).solve(S); w = [] if f.res < 1e-6 else ['solver rest %.1g' % f.res]; w += ['helper term raised %g times' % f.up] if f.up > 1.5 else []
    return dict(P=f.P, n=f.n, pts=f.npt, steps=f.steps, stored=f.nnz, factor=f.fac, t_setup=round(f.setup, 1), t_solve=round(f.tsol, 1), warn=w)
