"""reference: triangles fitted to every outline, quadratic speed, linear pressure broken between materials; faces shared or touching allowed. No lattice, no potential.
mesh rule: size follows the sum of the distances to the two nearest FACES (smooth runs of outline, ended by corners and by points where outlines meet), so films, thin bodies and contacts need no list"""
import math, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, triangle
from scipy.spatial import cKDTree
import mscene as ms
from mscene import inpoly
TOL = 1e-9
def pslg(polys):
    """corner points merged, sides split where another corner lies on them; returns points, edges, face number of each edge, corners"""
    P = np.concatenate(polys); T = cKDTree(P); key = np.arange(len(P))
    for i, j in T.query_pairs(TOL): key[max(i, j)] = min(key[i], key[j])
    u, ix = np.unique(key, return_inverse=True); V = P[u]; E = {}; at = 0
    for Q in polys:
        n = len(Q); m = ix[at:at+n]; at += n
        for i in range(n):
            a, b = m[i], m[(i+1) % n]; d = V[b]-V[a]; L = np.hypot(*d); y = V-V[a]; s = y@d/L; o = np.flatnonzero((abs(y[:, 0]*d[1]-y[:, 1]*d[0])/L < TOL) & (s > TOL) & (s < L-TOL)); c = [a, *o[np.argsort(s[o])], b]
            for p, q in zip(c[:-1], c[1:]): E[(min(p, q), max(p, q))] = 1
    E = np.array(sorted(E)); nb = [[] for _ in V]
    for k, (a, b) in enumerate(E): nb[a].append((k, b)); nb[b].append((k, a))
    cor = []; up = np.arange(len(E))
    def root(i):
        while up[i] != i: i = up[i]
        return i
    for v, l in enumerate(nb):
        if len(l) == 2:
            t = [V[w]-V[v] for _, w in l]; t = [z/np.hypot(*z) for z in t]
            if t[0]@t[1] < 0 and abs(t[0][0]*t[1][1]-t[0][1]*t[1][0]) < .25: up[root(l[0][0])] = root(l[1][0]); continue
        cor.append(v)
    f = np.array([root(i) for i in range(len(E))]); return V, E, np.unique(f, return_inverse=True)[1], np.array(cor, int)
def dist(X, V, E, f):
    """distance to each face"""
    o = np.full((len(X), f.max()+1), 1e9)
    for (a, b), k in zip(E, f): d = V[b]-V[a]; y = X-V[a]; t = np.clip(y@d/(d@d), 0, 1); o[:, k] = np.minimum(o[:, k], np.hypot(y[:, 0]-t*d[0], y[:, 1]-t*d[1]))
    return o
def mesh(sc, q, h0=.3):
    room = np.array(sc['room']); B = [np.array(b['poly']) for b in sc['bodies']]; V, E, f, cor = pslg([room]+B); th = [.5*math.sqrt(ms.area(p)) for p in B]; dc = dist(V[cor], V, E, f); own = [np.unique(f[(E == c).any(1)]) for c in cor]
    fl = np.array([min(.003, .15*np.delete(d, o).min() if len(o) < len(d) else 1.) for d, o in zip(dc, own)])*q; Tc = cKDTree(V[cor]) if len(cor) else None; l_ = lambda m, c: c*((sc['a']*m['rho']+m['k'])/(m['mu'] or 1.))**-.5 if sc['a']*m['rho']+m['k'] > 0 else 9.
    lays = [(l_(sc['fluid'], 1.), None)]+[(l_(b['mat'], 2.5 if b['mat']['k'] else 1.), p) for b, p in zip(sc['bodies'], B) if b['mat']['mu'] is not None]
    def size(X):
        d = np.sort(dist(X, V, E, f), 1); s = np.full(len(X), h0*q)
        if d.shape[1] > 1: g = .4*q*(d[:, 0]+d[:, 1]); s = np.minimum(s, np.maximum(g, fl[Tc.query(X)[1]] if Tc else 0))
        for t, p in zip(th, B): s = np.minimum(s, .5*q*t+.35*q*np.where(inpoly(X, p), 0, ms.segd(X, p) if len(p) < 13 else np.maximum(np.hypot(*(X-ms.cen(p)).T)-np.hypot(*(p-ms.cen(p)).T).max(), 0)))
        for l, p in lays:
            if l < 1: s = np.minimum(s, .8*q*l+.35*max(q, .6)*(d[:, 0] if p is None else ms.segd(X, p)))
        return s
    m = triangle.triangulate(dict(vertices=V, segments=E), 'pq28a%g' % (.45*(h0*q)**2))
    for _ in range(20):
        P, T = m['vertices'], m['triangles']; e = P[T]; A = abs((e[:, 1, 0]-e[:, 0, 0])*(e[:, 2, 1]-e[:, 0, 1])-(e[:, 2, 0]-e[:, 0, 0])*(e[:, 1, 1]-e[:, 0, 1]))/2; w = .45*size(e.mean(1))**2
        if (A <= w).all(): break
        m['triangle_max_area'] = np.maximum(w, A/6)[:, None]; m = triangle.triangulate(m, 'rpq28a')
    P, T = m['vertices'], m['triangles']; c = P[T].mean(1); tag = np.zeros(len(T), int)
    for k, Q in enumerate(B): tag[inpoly(c, Q)] = k+1
    return P, T, tag
x_, w_ = np.polynomial.legendre.leggauss(4); x_ = (x_+1)/2; w_ = w_/2; S_, T_ = np.repeat(x_, 4), np.tile(x_, 4); LAM = np.stack([1-S_, S_*(1-T_), S_*T_], 1); WQ = np.repeat(w_, 4)*np.tile(w_, 4)*S_*2
def p2(l): a, b, c = l.T; return np.stack([a*(2*a-1), b*(2*b-1), c*(2*c-1), 4*b*c, 4*c*a, 4*a*b], 1)
N = p2(LAM); a_, b_, c_ = LAM.T; z_ = 0*a_
DN = np.stack([np.stack([4*a_-1, z_, z_], 1), np.stack([z_, 4*b_-1, z_], 1), np.stack([z_, z_, 4*c_-1], 1), np.stack([z_, 4*c_, 4*b_], 1), np.stack([4*c_, z_, 4*a_], 1), np.stack([4*b_, 4*a_, z_], 1)], 1)
def force(l, X): y = X-np.array(l['c']); return np.array(l['f0'])+y@np.array(l['A']).T
class Ref:
    def __init__(s, sc, q=1., old=None):
        s.sc = sc; P, T, tag = s.P, s.T, s.tag = mesh(sc, q); n = len(P); mats = [sc['fluid']]+[b['mat'] for b in sc['bodies']]; giv = [None]+list(sc['given']); s.mats = mats
        E = np.sort(np.concatenate([T[:, [1, 2]], T[:, [2, 0]], T[:, [0, 1]]]), 1); u, inv, cnt = np.unique(E, axis=0, return_inverse=True, return_counts=True); inv = inv.ravel(); D = s.D = np.hstack([T, n+inv.reshape(3, -1).T]); nv = s.nv = n+len(u); xy = s.xy = np.vstack([P, P[u].mean(1)])
        e = P[T]; J = np.stack([e[:, 1]-e[:, 0], e[:, 2]-e[:, 0]], 2); Ji = np.linalg.inv(J); s.g = g = np.stack([-Ji.sum(1), Ji[:, 0], Ji[:, 1]], 1); s.G = np.einsum('qab,tbd->tqad', DN, g); s.w = w = abs(np.linalg.det(J))[:, None]/2*WQ; s.Xq = np.einsum('qa,tad->tqd', LAM, e)
        val = lambda f: np.array([f(m, o) for m, o in zip(mats, giv)])[tag]; rigid = np.array([m['mu'] is None for m in mats]); told = np.array([o is not None for o in giv]); assert not (told & ~rigid).any()
        s.mu0 = val(lambda m, o: 0. if m['mu'] is None else m['mu']); s.k = val(lambda m, o: 0. if m['mu'] is None else m['k']); s.ar = sc['a']*val(lambda m, o: 0. if o is not None else m['rho']); s.il = val(lambda m, o: 0. if m['lam'] is None else 1/m['lam']); s.rate = val(lambda m, o: m['rate'])
        # sides
        R = np.array(sc['room']); bd = np.flatnonzero(cnt == 1); eb = u[bd]; mid = xy[n+bd]; side = np.full(len(bd), -1)
        for i, (a, b) in enumerate(zip(R, np.roll(R, -1, 0))): t = b-a; L = np.hypot(*t); t = t/L; y = mid-a; side[(abs(y[:, 0]*t[1]-y[:, 1]*t[0]) < 1e-8) & (y@t > 0) & (y@t < L)] = i
        assert (side >= 0).all(); fixn = np.zeros(nv, bool); wall = ~np.isin(side, sc['open']); fixn[eb[wall].ravel()] = True; fixn[n+bd[wall]] = True
        rig = np.zeros(nv, int); own = {k: np.unique(D[tag == k]) for k in np.flatnonzero(rigid)}; shared = []            # rigid bodies that touch: equal speeds at every shared point
        for k, i in own.items(): shared += [(int(j), int(rig[j]), int(k)) for j in i[rig[i] > 0]]; rig[i] = np.where(rig[i] > 0, rig[i], k)
        shared += [(int(j), 0, int(k)) for k, i in own.items() for j in i[fixn[i]]]; fixn &= True; s.fix = np.zeros(2*nv); ce = lambda k: ms.cen(np.array(sc['bodies'][k-1]['poly'])); 
        fr = np.flatnonzero(~fixn & (rig == 0)); nf = len(fr); Z = [sp.csr_matrix((np.ones(2*nf), (np.r_[fr, fr+nv], np.arange(2*nf))), (2*nv, 2*nf))]; s.H = {}
        for k in np.flatnonzero(rigid):
            i = np.flatnonzero(rig == k); c0 = ms.cen(np.array(sc['bodies'][k-1]['poly'])); H = np.zeros((2*nv, 3)); H[i, 0] = 1; H[i+nv, 1] = 1; H[i, 2] = -(xy[i, 1]-c0[1]); H[i+nv, 2] = xy[i, 0]-c0[0]; s.H[k] = H
            if told[k]: s.fix += H@np.array(giv[k], float)
        fre = [k for k in np.flatnonzero(rigid) if not told[k]]; H = np.concatenate([s.H[k] for k in fre], 1) if fre else np.zeros((2*nv, 0)); C = []
        for j, k0, k1 in shared:
            for d in (0, nv):
                c = np.zeros(3*len(fre)); q = [np.r_[[1., 0] if d == 0 else [0, 1.], [-(xy[j, 1]-ce(k)[1]) if d == 0 else xy[j, 0]-ce(k)[0]]] if k else None for k in (k0, k1)]
                for k, z, sg in ((k0, q[0], 1), (k1, q[1], -1)):
                    if k: c[3*fre.index(k):3*fre.index(k)+3] = sg*z
                C.append(c)
        if C: U_, S_, Vt = np.linalg.svd(np.array(C)); s.join = Vt[int((S_ > 1e-9*S_.max()).sum()):].T; H = H@s.join
        if fre: Z.append(sp.csr_matrix(H))
        s.Z = sp.hstack(Z).tocsr(); s.rigid, s.told = rigid, told
        # right-hand sides
        def rhs(l):
            f = np.zeros(2*nv)
            if 'side' in l:
                i = l['side']; t = np.roll(R, -1, 0)[i]-R[i]; L = np.hypot(*t); nin = np.array([-t[1], t[0]])/L
                for (a, b), m in zip(eb[side == i], n+bd[side == i]):
                    L = np.hypot(*(xy[a]-xy[b]))
                    for j, z in ((a, 1/6), (b, 1/6), (m, 2/3)): f[j] += l['p']*L*z*nin[0]; f[j+nv] += l['p']*L*z*nin[1]
                return f
            t = np.flatnonzero(tag == l['body']+1); F = force(l, s.Xq[t].reshape(-1, 2)).reshape(len(t), -1, 2)
            for d in (0, 1): np.add.at(f, D[t]+d*nv, np.einsum('tq,tq,qa->ta', F[..., d], w[t], N))
            return f
        s.Fl = np.stack([rhs(l) for l in sc['loads']], 1) if sc['loads'] else np.zeros((2*nv, 0)); s.Fd = sum([rhs(l) for l in sc['drive']], np.zeros(2*nv)); s.vo = None
        if old is not None and sc['a']:
            vo = s.vo = old(s.Xq.reshape(-1, 2)).reshape(*w.shape, 2)
            for d in (0, 1): np.add.at(s.Fd, D+d*nv, np.einsum('tq,tq,qa->ta', vo[..., d], w*s.ar[:, None], N))
        v, pd = np.unique(T*32+tag[:, None], return_inverse=True); s.pd = pd = pd.reshape(T.shape); s.np = len(v); x, y = s.G[..., 0], s.G[..., 1]; r, c = np.repeat(pd, 6, 1).ravel(), np.tile(D, (1, 3)).ravel()
        s.B = sp.csr_matrix((np.r_[np.einsum('tq,qa,tqb->tab', w, LAM, x, optimize=True).ravel(), np.einsum('tq,qa,tqb->tab', w, LAM, y, optimize=True).ravel()], (np.r_[r, r], np.r_[c, c+nv])), (s.np, 2*nv)); C = np.einsum('tq,qa,qb->tab', w*s.il[:, None], LAM, LAM); s.C = sp.csr_matrix((C.ravel(), (np.repeat(pd, 3, 1).ravel(), np.tile(pd, (1, 3)).ravel())), (s.np,)*2)
        s.R = np.zeros(s.np); np.add.at(s.R, pd, s.rate[:, None]*np.einsum('tq,qa->ta', w, LAM))
        s.keep = np.setdiff1d(np.arange(s.np), pd[rigid[tag]]); s.solve()
    def mat(s, mu):
        x, y = s.G[..., 0], s.G[..., 1]; D, nv = s.D, s.nv; W = s.w*mu; I = lambda A, B: np.einsum('tq,tqa,tqb->tab', W, A, B, optimize=True); M = np.einsum('tq,qa,qb->tab', s.w*(s.k+s.ar)[:, None], N, N, optimize=True); xx, yy = I(x, x), I(y, y); K = [2*xx+yy+M, I(y, x), 2*yy+xx+M]; r, c = np.repeat(D, 6, 1).ravel(), np.tile(D, (1, 6)).ravel()
        return sp.csr_matrix((np.concatenate([K[0].ravel(), K[1].ravel(), K[1].transpose(0, 2, 1).ravel(), K[2].ravel()]), (np.r_[r, r, r+nv, r+nv], np.r_[c, c+nv, c, c+nv])), (2*nv,)*2)
    def lin(s, A, F, last):
        """columns F, all homogeneous but the last if last"""
        Z, keep = s.Z, s.keep; B = s.B[keep]; C = s.C[keep][:, keep]; Az = (Z.T@A@Z).tocsr(); Bz = (B@Z).tocsr(); d = 1/np.sqrt(Az.diagonal()); Az = sp.diags(d)@Az@sp.diags(d); Bz = Bz@sp.diags(d); t = np.asarray(Bz.multiply(Bz).sum(1)).ravel()+C.diagonal(); t = 1/np.sqrt(np.maximum(t, 1e-300)); Bz = sp.diags(t)@Bz; Cz = sp.diags(t)@C@sp.diags(t); m = len(d)
        b1 = Z.T@F; b2 = np.zeros((len(keep), F.shape[1]))
        if last: b1[:, -1] -= Z.T@(A@s.fix); b2[:, -1] = s.R[keep]-B@s.fix
        b = np.r_[d[:, None]*b1, t[:, None]*b2]; M0 = sp.bmat([[Az, Bz.T], [Bz, -Cz]]).tocsr(); S = sp.bmat([[Az, Bz.T], [Bz, -Cz-1e-10*sp.eye(len(keep))]]).tocsc(); lu = sla.splu(S, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=1e-3, options=dict(SymmetricMode=True)); z = lu.solve(b)
        for _ in range(5): z += lu.solve(b-M0@z)
        s.res = abs(b-M0@z).max()/max(abs(b).max(), 1e-300); U = Z@(d[:, None]*z[:m]); L = np.zeros((s.np, F.shape[1])); L[keep] = t[:, None]*z[m:]
        if last: U[:, -1] += s.fix
        s.n = len(b); return U, L
    def g2(s, u):
        q = u.reshape(2, -1)[:, s.D]; g = np.einsum('dta,tqae->tqde', q, s.G); return 2*g[..., 0, 0]**2+2*g[..., 1, 1]**2+(g[..., 0, 1]+g[..., 1, 0])**2
    def solve(s):
        F = np.c_[s.Fl, s.Fd]; nl = [m for m in s.mats if m['n'] != 1]; base = s.mu0[:, None]*np.ones_like(s.w); s.picard = 0
        if not nl: A = s.mat(base); s.U, s.L = s.lin(A, F, True); mus = [base]
        else:
            U, L, mus = [], [], []; n_ = np.array([m['n'] for m in s.mats])[s.tag][:, None]; g_ = np.array([m['g0'] for m in s.mats])[s.tag][:, None]
            for j in range(F.shape[1]):
                last = j == F.shape[1]-1; mu = base; o = None
                if last and not (abs(F[:, j]).any() or abs(s.fix).any() or s.R.any()): U.append(np.zeros(2*s.nv)); L.append(np.zeros(s.np)); mus.append(base); continue
                for it in range(60):
                    A = s.mat(mu); u, l = s.lin(A, F[:, [j]], last); u, l = u[:, 0], l[:, 0]; d = 1 if o is None else abs(u-o).max()/abs(u).max(); o = u; mus_ = mu
                    if d < 1e-5: break
                    mu = base*(1+s.g2(u)/g_**2)**((n_-1)/2)
                s.picard = max(s.picard, it); U.append(u); L.append(l); mus.append(mus_)
            s.U, s.L = np.stack(U, 1), np.stack(L, 1)
        s.Pm = s.Fl.T@s.U[:, :-1]; u = s.U[:, -1]; v = np.einsum('dta,qa->tqd', u.reshape(2, -1)[:, s.D], N); s.vq = v; lq = np.einsum('ta,qa->tq', s.L[:, -1][s.pd], LAM)
        s.visc = float((s.w*mus[-1]*s.g2(u)).sum()+(s.w*s.k[:, None]*(v**2).sum(2)).sum()+(s.w*s.il[:, None]*lq**2).sum()); s.W = s.visc+float((s.w*s.ar[:, None]*(v*(v-(0 if s.vo is None else s.vo))).sum(2)).sum()); s.kin = .5*float((s.w*np.array([m['rho'] for m in s.mats])[s.tag][:, None]*(v**2).sum(2)).sum())
        s.F = np.zeros((len(s.mats)-1, 3))
        if s.told.any(): r = s.mat(mus[-1])@u+s.B.T@s.L[:, -1]-s.Fd
        for k in np.flatnonzero(s.told): s.F[k-1] = s.H[k].T@r
        s.vol = [float((s.B@u)[np.unique(s.pd[s.tag == k])].sum()) for k in range(1, len(s.mats))]
        return s
    def flow(s, X):
        X = np.asarray(X, float); e = s.P[s.T]; K = getattr(s, 'tree', None) or cKDTree(e.mean(1)); s.tree = K; o = np.zeros((s.U.shape[1], len(X), 2)); todo = np.arange(len(X)); U = s.U.reshape(2, s.nv, -1)
        for k in (8, 40, 300, 3000):
            k = min(k, len(e)); nx = []
            for i in range(0, len(todo), 200000//k+1):
                q = todo[i:i+200000//k+1]; I = K.query(X[q], k)[1].reshape(len(q), -1); l = np.einsum('nkab,nkb->nka', s.g[I][:, :, 1:], X[q][:, None]-e[I][:, :, 0]); l = np.concatenate([1-l.sum(2, keepdims=True), l], 2); b = l.min(2); j = b.argmax(1); r = np.arange(len(q)); ok = (b[r, j] > -1e-9) | (k == min(3000, len(e))); t = I[r, j][ok]; M = p2(l[r, j][ok]); o[:, q[ok]] = np.einsum('dnaj,na->jnd', U[:, s.D[t]], M); nx.append(q[~ok])
            todo = np.concatenate(nx) if nx else todo[:0]
            if not len(todo): break
        return o
class Ans:
    def __init__(s, r): s.r = r; s.P, s.W, s.F, s.flow, s.warn, s.mark, s.info = r.Pm, r.W, r.F, r.flow, False, 0., dict(unknowns=r.n, triangles=len(r.T))
def solve(sc, q=.5, old=None): return Ans(Ref(sc, q, None if old is None else (lambda X: old.flow(X)[-1])))
def sample(sc, r):
    """what is stored and compared"""
    X, Y = ms.points(sc); fl = []
    for b in sc['bodies']: Z = ms.outline(b['poly']); fl.append(np.einsum('jnd,nd->j', r.flow(Z[:, :2]), Z[:, 2:]))
    return dict(div=[ms.divergence(r.flow, b['poly']) if b['mat']['lam'] is not None else None for b in sc['bodies']], P=r.Pm if hasattr(r, 'Pm') else r.P, W=r.W, F=r.F, A=r.flow(X), B=r.flow(Y) if len(Y) else np.zeros((len(sc['loads'])+1, 0, 2)), vol=np.array(fl).reshape(len(sc['bodies']), len(sc['loads'])+1))
