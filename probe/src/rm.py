"""Fitted triangles that ride with the bodies and are rebuilt when they get too skew. Quadratic speed on every triangle cut in three, pressure linear and free to jump: speed exactly without divergence.
Kept state: the half-density sqrt(area)*speed, on each small triangle, so moving the mesh neither makes nor loses energy. Rebuild: at a fixed moment, bodies and walls unmoved, the old state is
projected on the new triangles (each its own quadratics, exact sums over the overlay of both meshes): a contraction. Time: second-order backward rule (or first order)."""
import numpy as np, numba as nb, scipy.sparse as sp, triangle, time
from scipy.sparse.linalg import splu
try: import pypardiso
except ImportError: pypardiso = None

# ---------- quadratics on a triangle, by its three shares L
def shp(L):
    a, b, c = L.T; N = np.stack([a*(2*a-1), b*(2*b-1), c*(2*c-1), 4*a*b, 4*b*c, 4*c*a], 1); z = 0*a
    D = np.stack([np.stack([4*a-1, z, z], 1), np.stack([z, 4*b-1, z], 1), np.stack([z, z, 4*c-1], 1), 4*np.stack([b, a, z], 1), 4*np.stack([z, c, b], 1), 4*np.stack([c, z, a], 1)], 1); return N, D
def _perm(a, b): return [[a, b, b], [b, a, b], [b, b, a]]
_s = 15**.5; Q5 = np.array([[1/3]*3]+_perm((9-2*_s)/21, (6+_s)/21)+_perm((9+2*_s)/21, (6-_s)/21)); W5 = np.array([.225]+[(155+_s)/1200]*3+[(155-_s)/1200]*3)
Q4 = np.array(_perm(.108103018168070, .445948490915965)+_perm(.816847572980459, .091576213509771)); W4 = np.array([.223381589678011]*3+[.109951743655322]*3); Q4 /= Q4.sum(1)[:, None]; W4 /= W4.sum()
N5, D5 = shp(Q5); MH = np.einsum('q,qi,qj->ij', W5, N5, N5); MI = np.linalg.inv(MH); MP = (np.ones((3, 3))+np.eye(3))/12; NV, DV = shp(np.eye(3)); NOD = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [.5, .5, 0], [0, .5, .5], [.5, 0, .5]])

# ---------- sizes and mesh
@nb.njit(parallel=True, cache=True)
def segd(x, a, b, own, no):                        # least distance to each owner's edges -> two smallest over owners
    o = np.empty((len(x), 2))
    for i in nb.prange(len(x)):
        d = np.full(no, 1e18)
        for k in range(len(a)):
            ex = b[k, 0]-a[k, 0]; ey = b[k, 1]-a[k, 1]; rx = x[i, 0]-a[k, 0]; ry = x[i, 1]-a[k, 1]; t = min(1., max(0., (rx*ex+ry*ey)/(ex*ex+ey*ey))); r = (rx-t*ex)**2+(ry-t*ey)**2
            if r < d[own[k]]: d[own[k]] = r
        d.sort(); o[i, 0] = d[0]**.5; o[i, 1] = d[1]**.5 if no > 1 else 1e9
    return o
def turn(p): a, b = p-np.roll(p, 1, 0), np.roll(p, -1, 0)-p; return np.arctan2(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0], (a*b).sum(1))
class Geo:
    """room: closed polygon (anticlockwise). bodies: closed polygons (anticlockwise), now. Walls that face each other count as owners by themselves (one owner a straight wall)."""
    def __init__(s, room, bodies, f=1., lay=.02, hmax=.5, hc=2e-3, film=.35, grade=.3, laywall=None):
        s.room, s.bodies, s.f, s.lay, s.hmax, s.hc, s.film, s.grade = np.asarray(room, float), [np.asarray(b, float) for b in bodies], f, lay, hmax, hc, film, grade; s.laywall = laywall or lay
        n = len(s.room); smooth = np.all(abs(turn(s.room)) < .3); ow = np.zeros(n, int) if smooth else np.arange(n); s.nw = ow.max()+1
        A = [s.room]; B = [np.roll(s.room, -1, 0)]; O = [ow]
        for i, b in enumerate(s.bodies): A.append(b); B.append(np.roll(b, -1, 0)); O.append(np.full(len(b), s.nw+i))
        s.a, s.b, s.o = np.concatenate(A), np.concatenate(B), np.concatenate(O).astype(np.int64); s.no = s.nw+len(s.bodies)
        c = [p[turn(p) > .3] for p in s.bodies]+[s.room[turn(s.room) < -.3]]; s.c = np.concatenate(c) if len(c) else np.zeros((0, 2))   # only corners that stick into the fluid
    def size(s, x):
        w = s.o < s.nw; dw = segd(x, s.a[w], s.b[w], s.o[w], s.nw); D = [dw]
        for i in range(len(s.bodies)): k = s.o == s.nw+i; D.append(np.stack([segd(x, s.a[k], s.b[k], 0*s.o[k], 1)[:, 0], np.full(len(x), 1e9)], 1))
        db = np.min([d[:, 0] for d in D[1:]], 0) if len(D) > 1 else np.full(len(x), 1e9); h = np.minimum(s.hmax, np.minimum(s.lay+s.grade*db, s.laywall+s.grade*dw[:, 0]))
        allb = np.sort(np.concatenate([dw[:, :1]]+[d[:, :1] for d in D[1:]], 1), 1)
        if allb.shape[1] > 1: h = np.minimum(h, s.film*(allb[:, 0]+allb[:, 1])+1e-9)
        if len(s.c): h = np.minimum(h, s.hc+s.grade*np.sqrt(segd(x, s.c, s.c+1e-12, np.zeros(len(s.c), int), 1)[:, 0]**2))
        return h*s.f
def cutl(P, size):                                 # closed polygon: edges cut to the wanted size
    o = []
    for a, b in zip(P, np.roll(P, -1, 0)):
        L = np.hypot(*(b-a)); m = min(20000, max(2, int(4*L/max(1e-9, size(np.stack([a, b, (a+b)/2])).min())))); s = np.linspace(0, 1, m+1); g = 1/size(a+(b-a)*s[:, None]); G = np.r_[0, np.cumsum((g[1:]+g[:-1])/2*np.diff(s)*L)]; k = max(1, int(np.ceil(G[-1]*.9)))
        o.append(a+(b-a)*np.interp(np.arange(k)*G[-1]/k, G, s)[:, None])
    return np.concatenate(o)
def mesh(g, given=None, flags=''):             # given: outlines already cut, kept corner for corner (flags 'Y')
    V, S, M = [], [], []; n = 0; H = []
    for i, P in enumerate([g.room]+g.bodies):
        Q = given[i] if given and given[i] is not None else cutl(P, g.size); m = len(Q); V.append(Q); S.append(np.stack([np.arange(m), (np.arange(m)+1) % m], 1)+n); M.append(np.full(m, i+1)); n += m
        if i: H.append(inside(P))
    d = dict(vertices=np.concatenate(V), segments=np.concatenate(S), segment_markers=np.concatenate(M)[:, None], vertex_markers=np.concatenate(M)[:, None])
    if H: d['holes'] = np.array(H)
    T = triangle.triangulate(d, 'pq28Q'+flags)
    for it in range(40):
        X, t = T['vertices'], T['triangles']; c = X[t]; a = .5*abs((c[:, 1, 0]-c[:, 0, 0])*(c[:, 2, 1]-c[:, 0, 1])-(c[:, 1, 1]-c[:, 0, 1])*(c[:, 2, 0]-c[:, 0, 0])); h = np.minimum(g.size(c.mean(1)), 1.5*g.size(X)[t].min(1)); am = .5*h**2
        if (a <= am*1.02).all(): break
        T['triangle_max_area'] = np.where(a <= am, a*2, np.maximum(am, a/8)).reshape(-1, 1); T = triangle.triangulate({k: T[k] for k in ('vertices', 'triangles', 'segments', 'segment_markers', 'vertex_markers', 'triangle_max_area')}|({'holes': d['holes']} if H else {}), 'rpq28aQ'+flags)
    return X.copy(), t.astype(np.int64), T['vertex_markers'].ravel()
def inside(P):                                     # a point inside: centre of the best triangle of the polygon alone
    T = triangle.triangulate(dict(vertices=P, segments=np.stack([np.arange(len(P)), (np.arange(len(P))+1) % len(P)], 1)), 'pQ'); c = T['vertices'][T['triangles']]; e = c[:, 1:]-c[:, :1]; return c[np.argmax(abs(e[:, 0, 0]*e[:, 1, 1]-e[:, 0, 1]*e[:, 1, 0]))].mean(0)

# ---------- overlay: exact projection from one mesh to the other
@nb.njit(cache=True)
def tree(lo, hi):
    n = len(lo); ix = np.arange(n); c = (lo+hi)/2; L = [(0, n)]; nd = [(0, 0)]; bx = [(0., 0., 0., 0.)]; i = 0
    while i < len(L):
        a, b = L[i]; k = ix[a:b]; x0 = lo[k, 0].min(); y0 = lo[k, 1].min(); x1 = hi[k, 0].max(); y1 = hi[k, 1].max(); bx[i] = (x0, y0, x1, y1)
        if b-a > 6:
            ax = 0 if x1-x0 > y1-y0 else 1; ix[a:b] = k[np.argsort(c[k, ax])]; m = (a+b)//2; nd[i] = (len(L), len(L)+1)
            for r in ((a, m), (m, b)): L.append(r); nd.append((0, 0)); bx.append((0., 0., 0., 0.))
        i += 1
    return ix, np.array(L), np.array(nd), np.array(bx)
@nb.njit(cache=True)
def _clip(P, n, ax, ay, nx, ny, R):                # keep the side (p-a).n >= 0
    m = 0
    for i in range(n):
        j = (i+1) % n; u = (P[i, 0]-ax)*nx+(P[i, 1]-ay)*ny; v = (P[j, 0]-ax)*nx+(P[j, 1]-ay)*ny
        if u >= 0: R[m] = P[i]; m += 1
        if (u >= 0) != (v >= 0): t = u/(u-v); R[m, 0] = P[i, 0]+t*(P[j, 0]-P[i, 0]); R[m, 1] = P[i, 1]+t*(P[j, 1]-P[i, 1]); m += 1
    return m
@nb.njit(parallel=True, cache=True)
def _over(X, Gb, C, F, Y, Gn, Cn, ix, L, nd, bx, Q, W):
    """old small triangles X (n,3,2), share gradients Gb, share at origin C, values F (n,6,k); new Y,Gn,Cn. returns sums F*N_new and covered area"""
    k = F.shape[2]; n = len(Y); o = np.zeros((n, 6, k)); ar = np.zeros(n); pr = np.zeros(n, np.int64)
    for e in nb.prange(n):
        lo0 = Y[e, :, 0].min(); hi0 = Y[e, :, 0].max(); lo1 = Y[e, :, 1].min(); hi1 = Y[e, :, 1].max(); st = np.empty(200, np.int64); st[0] = 0; ns = 1; P = np.empty((12, 2)); R = np.empty((12, 2)); A = np.empty((6,)); B = np.empty((6,)); f = np.empty(k)
        while ns:
            ns -= 1; q = st[ns]
            if bx[q, 0] > hi0 or bx[q, 2] < lo0 or bx[q, 1] > hi1 or bx[q, 3] < lo1: continue
            if nd[q, 0]: st[ns] = nd[q, 0]; st[ns+1] = nd[q, 1]; ns += 2; continue
            for z in range(L[q, 0], L[q, 1]):
                j = ix[z]; T = X[j]
                if T[:, 0].min() > hi0 or T[:, 0].max() < lo0 or T[:, 1].min() > hi1 or T[:, 1].max() < lo1: continue
                P[:3] = Y[e]; m = 3
                for s in range(3):
                    s1 = (s+1) % 3; m = _clip(P, m, T[s, 0], T[s, 1], Gb[j, (s+2) % 3, 0], Gb[j, (s+2) % 3, 1], R); P, R = R, P
                    if m == 0: break
                if m < 3: continue
                pr[e] += 1
                for s in range(1, m-1):
                    a = .5*((P[s, 0]-P[0, 0])*(P[s+1, 1]-P[0, 1])-(P[s, 1]-P[0, 1])*(P[s+1, 0]-P[0, 0]))
                    if a <= 0: continue
                    ar[e] += a
                    for g in range(len(W)):
                        x = Q[g, 0]*P[0, 0]+Q[g, 1]*P[s, 0]+Q[g, 2]*P[s+1, 0]; y = Q[g, 0]*P[0, 1]+Q[g, 1]*P[s, 1]+Q[g, 2]*P[s+1, 1]
                        for (G, c, V, bse, N) in ((Gb[j], C[j], T, 0, A), (Gn[e], Cn[e], Y[e], 0, B)):
                            r0 = 1/3+G[0, 0]*(x-c[0])+G[0, 1]*(y-c[1]); r1 = 1/3+G[1, 0]*(x-c[0])+G[1, 1]*(y-c[1]); r2 = 1-r0-r1
                            N[0] = r0*(2*r0-1); N[1] = r1*(2*r1-1); N[2] = r2*(2*r2-1); N[3] = 4*r0*r1; N[4] = 4*r1*r2; N[5] = 4*r2*r0
                        for c_ in range(k):
                            v = 0.
                            for i in range(6): v += A[i]*F[j, i, c_]
                            f[c_] = v*a*W[g]
                        for i in range(6):
                            for c_ in range(k): o[e, i, c_] += B[i]*f[c_]
    return o, ar, pr
def bary(X):                                       # gradients of the shares, areas
    e = np.stack([X[:, 2]-X[:, 1], X[:, 0]-X[:, 2], X[:, 1]-X[:, 0]], 1); A = .5*((X[:, 1, 0]-X[:, 0, 0])*(X[:, 2, 1]-X[:, 0, 1])-(X[:, 1, 1]-X[:, 0, 1])*(X[:, 2, 0]-X[:, 0, 0])); return np.stack([-e[..., 1], e[..., 0]], 2)/(2*A)[:, None, None], A
def project(X, F, Y, plain=False):
    """F (n,6,k) on small triangles X -> best quadratics on Y. plain: only read the old field at the new nodes (the planted fault)."""
    Gb, _ = bary(X); Gn, A = bary(Y); T = tree(X.min(1), X.max(1))
    if plain: return pick(X, Gb, X.mean(1), F, np.einsum('ni,eid->end', NOD, Y).reshape(-1, 2), *T).reshape(len(Y), 6, -1), 0., 0
    o, ar, pr = _over(X, Gb, X.mean(1), F, Y, Gn, Y.mean(1), *T, Q4, W4); return np.einsum('ij,ejk->eik', MI, o)/A[:, None, None], abs(ar/A-1).max(), int(pr.sum())
@nb.njit(parallel=True, cache=True)
def pick(X, Gb, C, F, x, ix, L, nd, bx):
    o = np.zeros((len(x), F.shape[2]))
    for e in nb.prange(len(x)):
        st = np.empty(400, np.int64); st[0] = 0; ns = 1; best = -1e9; B = 0; tol = 1e-12
        while ns:
            ns -= 1; q = st[ns]
            if bx[q, 0] > x[e, 0]+1e-9 or bx[q, 2] < x[e, 0]-1e-9 or bx[q, 1] > x[e, 1]+1e-9 or bx[q, 3] < x[e, 1]-1e-9: continue
            if nd[q, 0]: st[ns] = nd[q, 0]; st[ns+1] = nd[q, 1]; ns += 2; continue
            for z in range(L[q, 0], L[q, 1]):
                j = ix[z]; m = 1e9
                for i in range(3): m = min(m, 1/3+Gb[j, i, 0]*(x[e, 0]-C[j, 0])+Gb[j, i, 1]*(x[e, 1]-C[j, 1]))
                if m > best: best = m; B = j
        r = np.empty(3)
        for i in range(3): r[i] = 1/3+Gb[B, i, 0]*(x[e, 0]-C[B, 0])+Gb[B, i, 1]*(x[e, 1]-C[B, 1])
        N = np.array([r[0]*(2*r[0]-1), r[1]*(2*r[1]-1), r[2]*(2*r[2]-1), 4*r[0]*r[1], 4*r[1]*r[2], 4*r[2]*r[0]])
        for i in range(6): o[e] += N[i]*F[B, i]
    return o

# ---------- one mesh and its matrices
@nb.njit(parallel=True, cache=True)
def elems(Gb, A, mus, al, ro, pen, c, N, D, W, DV, MP):
    """viscous + al*mass + skew transport (speed c at the nodes) + pen*div*div"""
    n = len(A); K = np.empty((n, 12, 12)); B = np.empty((n, 3, 12))
    for e in nb.prange(n):
        mu = mus[e]; k = np.zeros((12, 12)); g = np.empty((6, 2)); b = np.empty((3, 12)); u = np.empty(6)
        for q in range(len(W)):
            cx = 0.; cy = 0.
            for i in range(6):
                g[i, 0] = D[q, i, 0]*Gb[e, 0, 0]+D[q, i, 1]*Gb[e, 1, 0]+D[q, i, 2]*Gb[e, 2, 0]; g[i, 1] = D[q, i, 0]*Gb[e, 0, 1]+D[q, i, 1]*Gb[e, 1, 1]+D[q, i, 2]*Gb[e, 2, 1]; cx += N[q, i]*c[e, i, 0]; cy += N[q, i]*c[e, i, 1]
            for i in range(6): u[i] = cx*g[i, 0]+cy*g[i, 1]
            w = W[q]*A[e]
            for i in range(6):
                for j in range(6):
                    xx = g[i, 0]*g[j, 0]; yy = g[i, 1]*g[j, 1]; s = w*(mu*(xx+yy)+al*N[q, i]*N[q, j]+.5*ro*(u[j]*N[q, i]-u[i]*N[q, j])); k[i, j] += s+w*mu*xx; k[i+6, j+6] += s+w*mu*yy; k[i, j+6] += w*mu*g[i, 1]*g[j, 0]; k[i+6, j] += w*mu*g[i, 0]*g[j, 1]
        for v in range(3):
            for i in range(6):
                for d in range(2): b[v, i+6*d] = DV[v, i, 0]*Gb[e, 0, d]+DV[v, i, 1]*Gb[e, 1, d]+DV[v, i, 2]*Gb[e, 2, d]
        B[e] = b; K[e] = k+pen*A[e]*(b.T@(MP@b))
    return K, B
class Tri:
    def __init__(s, X, t, mark, nbod, walls):
        s.X, s.t, s.mark, s.nb = X, t, mark, nbod; n = len(X); m = len(t); c = n+np.arange(m); s.s = np.concatenate([np.stack([t[:, 0], t[:, 1], c], 1), np.stack([t[:, 1], t[:, 2], c], 1), np.stack([t[:, 2], t[:, 0], c], 1)]); e = np.sort(np.concatenate([s.s[:, [0, 1]], s.s[:, [1, 2]], s.s[:, [2, 0]]]), 1); u, inv = np.unique(e[:, 0]*(n+m)+e[:, 1], return_inverse=True); s.e = np.stack([u//(n+m), u % (n+m)], 1); s.G = np.concatenate([s.s, n+m+inv.reshape(3, -1).T], 1); s.N = n+m+len(u); s.ns = len(s.s)
        # boundary edges by use count
        cnt = np.bincount(inv.ravel()); be = np.flatnonzero(cnt == 1); bn = np.concatenate([s.e[be].ravel(), n+m+be]); em = np.minimum(np.r_[mark, np.zeros(m, int)][s.e[be, 0]], np.r_[mark, np.zeros(m, int)][s.e[be, 1]]); em2 = np.concatenate([np.repeat(em, 2), em]); s.on = np.zeros(s.N, int); s.on[bn] = em2; s.fix = s.on > 0
        # which way a wall corner may glide: edges along x hold y, edges along y hold x, others both
        s.hold = np.zeros((n, 2), bool); w = be[em == 1]; a, b = s.e[w].T; d = X[b]-X[a]; tx = abs(d[:, 1]) < 1e-9; ty = abs(d[:, 0]) < 1e-9
        for z in (a, b): np.logical_or.at(s.hold[:, 1], z, ~ty); np.logical_or.at(s.hold[:, 0], z, ~tx)
        s.bn = [np.flatnonzero(s.on == i+2) for i in range(nbod)]; s.bv = [np.flatnonzero(mark == i+2) for i in range(nbod)]; f = np.flatnonzero(~s.fix); s.free = np.concatenate([f, f+s.N]); mp = np.full(2*s.N, -1); mp[s.free] = np.arange(len(s.free)); s.I = np.concatenate([s.G, s.G+s.N], 1); i = mp[np.repeat(s.I, 12, 1).ravel()]; j = mp[np.tile(s.I, (1, 12)).ravel()]; s.k = np.flatnonzero((i >= 0) & (j >= 0)); key = i[s.k]*len(s.free)+j[s.k]; u, s.inv = np.unique(key, return_inverse=True); s.ci = u % len(s.free); s.ip = np.r_[0, np.cumsum(np.bincount(u//len(s.free), minlength=len(s.free)))]
        c = X[t]; s.q0 = np.linalg.inv(np.stack([c[:, 1]-c[:, 0], c[:, 2]-c[:, 0]], 2)); s.w0 = 1/abs(bary(c)[1]); s.st = None
    def small(s, X=None): X = s.X if X is None else X; return np.concatenate([X, X[s.t].mean(1)])[s.s]
    def nodes(s, X=None): X = s.X if X is None else X; Z = np.concatenate([X, X[s.t].mean(1)]); return np.concatenate([Z, Z[s.e].mean(1)])
    def skew(s, X):                                # worst stretch of a triangle since birth (1: none)
        c = X[s.t]; F = np.stack([c[:, 1]-c[:, 0], c[:, 2]-c[:, 0]], 2)@s.q0; d = np.linalg.det(F); return np.inf if d.min() <= 0 else ((F**2).sum((1, 2))/(2*d)).max()
    def glide(s, to):                              # corners' shift: bodies go where told, walls hold their line, stiff where triangles are small
        c = s.X[s.t]; G, A = bary(c); k = np.einsum('eic,ejc->eij', G, G); I = np.repeat(s.t, 3, 1).ravel(); J = np.tile(s.t, (1, 3)).ravel(); n = len(s.X); K = sp.csr_matrix((k.ravel(), (I, J)), (n, n)); d = np.zeros((n, 2))
        for v, x in zip(s.bv, to): d[v] = x-s.X[v]
        b = s.mark >= 2
        for a in (0, 1): h = b | s.hold[:, a]; f = np.flatnonzero(~h); d[f, a] = splu(K[f][:, f].tocsc()).solve(-K[f][:, h]@d[h, a])
        return d
class Pardi:
    def __init__(s, A): s.A = A; s.p = pypardiso.PyPardisoSolver(); s.p.factorize(A)
    def __call__(s, b): return s.p.solve(s.A, np.asfortranarray(b)).reshape(b.shape)
    def free(s): s.p.free_memory(everything=True)
class Lu:
    def __init__(s, A): s.f = splu(A.tocsc())
    def __call__(s, b): return s.f.solve(b)
    def free(s): pass
