"""own truth of this seat: triangles fitted to every outline, closer and closer to corners. Plain field: six-point triangles. Flow: speeds on six points, pressure on three, stiff volume by the pressure (nothing locks).
(Copy of seats/r7scg/pub/tru.py; R7CPL changed one thing: only corners sharper than .3 get the tiny triangles, not every chord of a bent face.)
Shares no line with core/ or with the builder's references"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, triangle
from scipy.spatial import cKDTree
a_, b_ = .445948490915965, .091576213509771; L_ = np.array([[1-2*a_, a_, a_], [a_, 1-2*a_, a_], [a_, a_, 1-2*a_], [1-2*b_, b_, b_], [b_, 1-2*b_, b_], [b_, b_, 1-2*b_]]); Q_ = np.array([.223381589678011]*3+[.109951743655322]*3)
def shp(l): a, b, c = l.T; return np.stack([a*(2*a-1), b*(2*b-1), c*(2*c-1), 4*b*c, 4*c*a, 4*a*b], 1)
def dshp(l): a, b, c = l.T; z = 0*a; return np.stack([np.stack(r, 1) for r in ([4*a-1, z, z], [z, 4*b-1, z], [z, z, 4*c-1], [z, 4*c, 4*b], [4*c, z, 4*a], [4*b, 4*a, z])], 1)
N_ = shp(L_); D_ = dshp(L_)
def inside(X, P):
    c = np.zeros(len(X), bool)
    for a, b in zip(P, np.roll(P, -1, 0)): m = (a[1] > X[:, 1]) != (b[1] > X[:, 1]); c ^= m & (X[:, 0] < (b[0]-a[0])*(X[:, 1]-a[1])/(b[1]-a[1]+1e-300)+a[0])
    return c
def mesh(room, polys, q, tip=.004, gap=9.):
    """q: largest side; at a corner: tip x q; gap: narrowest film (four triangles across at q = 1/2)"""
    V, S = [], []
    for P in [room, *polys]: n = len(V); V += [tuple(p) for p in P]; S += [(n+i, n+(i+1) % len(P)) for i in range(len(P))]
    V = np.array(V); C = np.array([p[i] for p in [np.array(room, float), *[np.array(p, float) for p in polys]] for i in range(len(p)) if abs(np.angle(complex(*(np.roll(p, -1, 0)[i]-p[i]))/complex(*(p[i]-np.roll(p, 1, 0)[i])))) > .3]); P = [np.array(p, float) for p in polys]; W = [(p, np.roll(p, -1, 0)) for p in P]
    m = triangle.triangulate(dict(vertices=V, segments=np.array(S)), 'pq32a%.9f' % (.43*q*q))
    way = lambda X, p, r: np.min([np.hypot(*(X-a-np.clip((X-a)@(b-a)/((b-a)@(b-a)), 0, 1)[:, None]*(b-a)).T) for a, b in zip(p, r)], 0)
    for _ in range(24):
        T = m['triangles']; e = m['vertices'][T]; c = e.mean(1); A = abs(np.cross(np.c_[e[:, 1]-e[:, 0], 0*c[:, 0]], np.c_[e[:, 2]-e[:, 0], 0*c[:, 0]])[:, 2])/2; d = cKDTree(C).query(c)[0]; h = np.minimum(q, np.maximum(tip*q, .45*q*d))
        if gap < 1:                                                            # small wherever two outlines are close to each other
            R = [np.array(room, float)]+P; w = np.array([way(c, p, np.roll(p, -1, 0)) for p in R]); w.sort(0); h = np.minimum(h, np.maximum(.7*q*gap, .7*q*(w[0]+w[1])))
        lim = .43*h*h
        if (A <= lim*1.0001).all(): break
        m = triangle.triangulate(dict(vertices=m['vertices'], triangles=T, segments=m['segments'], triangle_max_area=lim[:, None]), 'rpq32a')
    X, T = m['vertices'], m['triangles']; c = X[T].mean(1); tag = np.zeros(len(T), int)
    for k, p in enumerate(P): tag[inside(c, p)] = k+1
    return X, T, tag
class Fem:
    def __init__(s, room, polys, q, **k):
        s.room = np.array(room, float); s.P, s.T, s.tag = P, T, tag = mesh(room, polys, q, **k); n = len(P); E = np.sort(np.concatenate([T[:, [1, 2]], T[:, [2, 0]], T[:, [0, 1]]]), 1); u, iv, ct = np.unique(E, axis=0, return_inverse=True, return_counts=True); s.D = np.hstack([T, n+iv.reshape(3, -1).T]); s.nv = n+len(u); s.xy = np.vstack([P, P[u].mean(1)]); e = P[T]; J = np.stack([e[:, 1]-e[:, 0], e[:, 2]-e[:, 0]], 2); I = np.linalg.inv(J); s.g = np.stack([-I.sum(1), I[:, 0], I[:, 1]], 1); s.w = abs(np.linalg.det(J))[:, None]/2*Q_; s.G = np.einsum('qab,tbd->tqad', D_, s.g); s.X = np.einsum('qa,tad->tqd', L_, e)
        b = np.flatnonzero(ct == 1); s.rim = np.unique(np.r_[u[b].ravel(), n+b]); s.tree = cKDTree(e.mean(1))
        s.side = [s.rim[abs(((s.xy[s.rim]-a) @ np.array([b[1]-a[1], a[0]-b[0]])))/np.hypot(*(b-a)) < 1e-8] for a, b in zip(s.room, np.roll(s.room, -1, 0))]
    extra = None
    def split(s, k=1):
        """stuff k gets its own copies of the face's points: the field may jump there"""
        f = s.face(k); new = {a: s.nv+i for i, a in enumerate(f)}; s.rimE = s.edges(k); t = np.flatnonzero(s.tag == k); s.D = s.D.copy(); s.D[t] = [[new.get(a, a) for a in r] for r in s.D[t]]; s.nv += len(f); s.xy = np.vstack([s.xy, s.xy[f]]); s.new = new; return s
    def edges(s, k=1):
        """sides of stuff k's triangles that lie on its face: (end, end, middle), length, tangent, normal out of k"""
        f = set(s.face(k)); o = []
        cnt = {}
        for T in s.D[s.tag != k]:
            for a, b, m in ((1, 2, 3), (2, 0, 4), (0, 1, 5)): cnt[T[m]] = 1
        for T in s.D[s.tag == k]:
            for a, b, m in ((1, 2, 3), (2, 0, 4), (0, 1, 5)):
                if T[m] in f and T[m] in cnt: o.append((T[a], T[b], T[m]))
        E = np.array(o); d = s.xy[E[:, 1]]-s.xy[E[:, 0]]; L = np.hypot(*d.T); t = d/L[:, None]; return E, L, t, np.c_[t[:, 1], -t[:, 0]]
    def put(s, A, D, D2=None, n=None): D2 = D if D2 is None else D2; return sp.csr_matrix((A.ravel(), (np.repeat(D, D2.shape[1], 1).ravel(), np.tile(D2, (1, D.shape[1])).ravel())), n or (s.nv,)*2)
    def face(s, k): return np.intersect1d(np.unique(s.D[s.tag == k]), np.unique(s.D[s.tag != k]))
    def find(s, X):
        I = s.tree.query(X, min(60, len(s.T)))[1]; l = np.einsum('nkab,nkb->nka', s.g[I][:, :, 1:], X[:, None]-s.P[s.T[I][:, :, 0]]); l = np.concatenate([1-l.sum(2, keepdims=True), l], 2); j = l.min(2).argmax(1); r = np.arange(len(X)); return I[r, j], l[r, j]
class Plain(Fem):
    """k: 2 x 2 or number, c: weight on the value, for each stuff; src(X, tag) -> (n, cases); hold {room side: value}"""
    def solve(s, k, c, src, hold):
        K = np.array([np.eye(2)*a if np.ndim(a) == 0 else np.array(a, float) for a in k])[s.tag]; c = np.array(c, float)[s.tag]; s.E = np.einsum('tq,tqad,tde,tqbe->tab', s.w, s.G, K, s.G, optimize=True)+np.einsum('tq,t,qa,qb->tab', s.w, c, N_, N_, optimize=True); A = s.put(s.E, s.D)+(s.extra(s) if s.extra is not None else 0); f = np.asarray(src(s.X.reshape(-1, 2), np.repeat(s.tag, 6)), float).reshape(*s.w.shape, -1); s.f = np.einsum('tq,tqc,qa->tac', s.w, f, N_); F = np.zeros((s.nv, f.shape[2])); np.add.at(F, s.D, s.f); x = np.zeros(F.shape); fix = np.concatenate([s.side[i] for i in hold]) if hold else np.array([], int)
        for i, v in hold.items(): x[s.side[i]] = v
        fr = np.setdiff1d(np.arange(s.nv), fix); x[fr] = sla.splu(A[fr][:, fr].tocsc()).solve((F-A@x)[fr]); s.U = x; s.F = F; s.work = np.einsum('ni,ni->i', F, x); s.pull = A@x-F; return s
    def through(s, k, phi):
        """flux out of stuff k weighed by phi (its values at s.face(k)): read as the pull on the outline's numbers, no slope"""
        t = s.tag == k; R = np.zeros(s.F.shape); np.add.at(R, s.D[t], s.f[t]-np.einsum('tab,tbc->tac', s.E[t], s.U[s.D[t]])); return phi.T@R[s.face(k)]
    def at(s, X): t, l = s.find(X); return np.einsum('na,nac->nc', shp(l), s.U[s.D[t]])
class Flow(Fem):
    """mu, K (None: constant volume) for each stuff; force(X, tag) -> (n, 2, cases); room walls still"""
    def solve(s, mu, K, force, drag=None):
        nt = len(s.T); mu = np.array(mu, float)[s.tag]; ik = np.array([0. if k is None else 1/k for k in K])[s.tag]; G, w = s.G, s.w; a = np.einsum('tq,t,tqad,tqbd->tab', w, mu, G, G, optimize=True); B = [np.einsum('tq,qp,tqa->tpa', w, L_, G[..., d], optimize=True) for d in (0, 1)]; x = [[np.einsum('tq,t,tqa,tqb->tab', w, mu, G[..., j], G[..., i], optimize=True) for j in (0, 1)] for i in (0, 1)]     # (grad u + grad u^T) : grad v
        n = s.nv; s.at0 = np.unique(np.c_[np.repeat(s.tag, 3), s.T.ravel()], axis=0); key = {tuple(z): i for i, z in enumerate(s.at0)}; pd = s.pd = np.array([key[(t, v)] for t, v in zip(np.repeat(s.tag, 3), s.T.ravel())]).reshape(-1, 3); m = len(s.at0)     # pressure jumps from stuff to stuff
        if drag is not None: a = a+np.einsum('tq,tq,qa,qb->tab', w, drag(s.X.reshape(-1, 2), np.repeat(s.tag, 6)).reshape(w.shape), N_, N_, optimize=True)
        blk = [[s.put(x[i][j]+(a if i == j else 0), s.D) for j in (0, 1)] for i in (0, 1)]; Bd = [s.put(b, pd, s.D, (m, n)) for b in B]; C = s.put(np.einsum('tq,t,qa,qb->tab', w, ik, L_, L_), pd, None, (m, m)); A = sp.bmat([[blk[0][0], blk[0][1], -Bd[0].T], [blk[1][0], blk[1][1], -Bd[1].T], [-Bd[0], -Bd[1], -C]]).tocsr()
        if s.extra is not None: A = A+sp.block_diag([s.extra(s), sp.csr_matrix((m, m))]).tocsr()
        f = np.asarray(force(s.X.reshape(-1, 2), np.repeat(s.tag, 6)), float).reshape(nt, 6, 2, -1); F = np.zeros((2*n+m, f.shape[3]))
        for d in (0, 1): z = np.zeros((n, f.shape[3])); np.add.at(z, s.D, np.einsum('tq,tqc,qa->tac', w, f[:, :, d], N_)); F[d*n:(d+1)*n] = z
        pin = 2*n+int(np.flatnonzero(s.at0[:, 0] == 0)[0]); fr = np.setdiff1d(np.arange(2*n+m), np.r_[s.rim, s.rim+n, pin]); U = np.zeros(F.shape); U[fr] = sla.splu(A[fr][:, fr].tocsc()).solve(F[fr]); s.U = U; s.W = F.T@U; s.n = n; return s
    def speed(s, X): t, l = s.find(X); S = shp(l); return np.stack([np.einsum('na,nac->nc', S, s.U[d*s.n+s.D[t]]) for d in (0, 1)], 1)
    def press(s, k): t = s.tag == k; return s.X[t].reshape(-1, 2), np.einsum('qa,tac->tqc', L_, s.U[2*s.n+s.pd[t]]).reshape(-1, s.U.shape[1]), s.w[t].ravel()
    def press_at(s, X, k):
        """pressure at points, read in stuff k"""
        j = np.flatnonzero(s.tag == k); e = s.P[s.T[j]]; I = j[cKDTree(e.mean(1)).query(X, min(60, len(j)))[1]]; l = np.einsum('nkab,nkb->nka', s.g[I][:, :, 1:], X[:, None]-s.P[s.T[I][:, :, 0]]); l = np.concatenate([1-l.sum(2, keepdims=True), l], 2); m = l.min(2).argmax(1); r = np.arange(len(X)); t = I[r, m]; return np.einsum('na,nac->nc', np.clip(l[r, m], 0, 1), s.U[2*s.n+s.pd[t]])
