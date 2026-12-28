"""own truth: triangles fitted to every outline; speed quadratic + bubble, pressure linear and broken (inf-sup stable, contrast safe).
Also the RULE'S CEILING: tie(...) lets the speed on the outlines move only as nodes along the outline allow (cubic stream polynomial a node, smooth steps), every stuff filled by its own best flow."""
import math, numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, triangle
from atgeo import inpoly, segd
g_, wg = np.polynomial.legendre.leggauss(4); g_ = (g_+1)/2; wg = wg/2
S_, T_ = np.repeat(g_, 4), np.tile(g_, 4); LAM = np.stack([1-S_, S_*(1-T_), S_*T_], 1); WQ = np.repeat(wg, 4)*np.tile(wg, 4)*S_*2
def shp(l): a, b, c = l[..., 0], l[..., 1], l[..., 2]; return np.stack([a*(2*a-1), b*(2*b-1), c*(2*c-1), 4*b*c, 4*c*a, 4*a*b, 27*a*b*c], -1)
def dshp(l):
    a, b, c = l[..., 0], l[..., 1], l[..., 2]; z = 0*a; r = lambda *x: np.stack(x, -1)
    return np.stack([r(4*a-1, z, z), r(z, 4*b-1, z), r(z, z, 4*c-1), r(z, 4*c, 4*b), r(4*c, z, 4*a), r(4*b, 4*a, z), r(27*b*c, 27*a*c, 27*a*b)], -2)
def pslg(polys):
    V = []; E = set()
    def vid(p):
        for i, v in enumerate(V):
            if math.hypot(*(v-p)) < 1e-10: return i
        V.append(np.array(p, float)); return len(V)-1
    ids = [[vid(p) for p in P] for P in polys]; A = np.array(V)
    for I in ids:
        for a, b in zip(I, I[1:]+I[:1]):
            d = A[b]-A[a]; L = math.hypot(*d); y = A-A[a]; s = y@d/L; c = abs(y[:, 0]*d[1]-y[:, 1]*d[0])/L; o = [k for k in np.flatnonzero((c < 1e-10) & (s > 1e-10) & (s < L-1e-10))]; o.sort(key=lambda k: s[k]); q = [a, *o, b]
            for i, j in zip(q[:-1], q[1:]): E.add((min(i, j), max(i, j)))
    return A, np.array(sorted(E))
def mesh(sc, q=1., h0=.3, fine=(), corner=.02):
    """fine: list of (points, size, growth)"""
    polys = [np.array(sc['room'])]+[np.array(b['poly']) for b in sc['bodies']]; V, E = pslg(polys); src = list(fine)
    c = []; r = []
    for P in polys:
        a = P-np.roll(P, 1, 0); b = np.roll(P, -1, 0)-P; t = np.arctan2(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0], (a*b).sum(1)); c += list(P[abs(t) > .3])
        l = np.hypot(*b.T); per = l.sum()
        if len(P) > 12: k = np.linspace(0, 1, 5)[:-1]; src.append(((P[:, None]+k[None, :, None]*b[:, None]).reshape(-1, 2), max(.6*l.max(), .01*per), .35))
    if len(c): src.append((np.array(c), corner, .35))
    from scipy.spatial import cKDTree
    tr = [(cKDTree(np.atleast_2d(p)), s, g) for p, s, g in src]
    def size(X):
        s = np.full(len(X), h0)
        for T, s0, g in tr: s = np.minimum(s, s0+g*T.query(X)[0])
        return s*q
    m = triangle.triangulate(dict(vertices=V, segments=E), 'pq28a%g' % (.45*(h0*q)**2))
    for _ in range(25):
        P, T = m['vertices'], m['triangles']; e = P[T]; A = abs((e[:, 1, 0]-e[:, 0, 0])*(e[:, 2, 1]-e[:, 0, 1])-(e[:, 2, 0]-e[:, 0, 0])*(e[:, 1, 1]-e[:, 0, 1]))/2; w = .45*size(e.mean(1))**2
        if (A <= w).all(): break
        m['triangle_max_area'] = np.maximum(w, A/5)[:, None]; m = triangle.triangulate(m, 'rpq28a')
    P, T = m['vertices'], m['triangles']; e = P[T]; d = (e[:, 1, 0]-e[:, 0, 0])*(e[:, 2, 1]-e[:, 0, 1])-(e[:, 2, 0]-e[:, 0, 0])*(e[:, 1, 1]-e[:, 0, 1]); T[d < 0] = T[d < 0][:, [0, 2, 1]]
    tag = np.zeros(len(T), int); cc = P[T].mean(1)
    for k, Q in enumerate(polys[1:]): tag[inpoly(cc, Q)] = k+1
    return P, T, tag
class Fem:
    def __init__(s, sc, q=1., fine=(), h0=.3, corner=.02, msh=None):
        s.sc = sc; s.P, s.T, s.tag = msh or mesh(sc, q, h0, fine, corner); P, T = s.P, s.T; nt = len(T); np_ = len(P)
        ed = np.sort(np.concatenate([T[:, [1, 2]], T[:, [2, 0]], T[:, [0, 1]]]), 1); u, ix = np.unique(ed, axis=0, return_inverse=True); ix = ix.ravel(); s.X = np.concatenate([P, P[u].mean(1), P[T].mean(1)]); s.nv = np_+len(u)+nt
        s.C = np.column_stack([T, np_+ix.reshape(3, nt).T, np_+len(u)+np.arange(nt)]); e = P[T]; J = np.stack([e[:, 1]-e[:, 0], e[:, 2]-e[:, 0]], 2); D = J[:, 0, 0]*J[:, 1, 1]-J[:, 0, 1]*J[:, 1, 0]; s.A = D/2
        gb = np.stack([J[:, 1, 1], -J[:, 0, 1]], 1)/D[:, None]; gc = np.stack([-J[:, 1, 0], J[:, 0, 0]], 1)/D[:, None]; s.GL = np.stack([-gb-gc, gb, gc], 1); s.edge_on = u
        s.xq = np.einsum('qa,tad->tqd', LAM, e); s.w = s.A[:, None]*WQ; s.N = shp(LAM); s.G = np.einsum('qna,tad->tqnd', dshp(LAM), s.GL)
        s.on = []                                                                                   # nodes on each outline, room first
        on = lambda Q: np.flatnonzero(segd(s.X[:np_+len(u)], Q) < 1e-9)
        s.on = [on(np.array(sc['room']))]+[on(np.array(b['poly'])) for b in sc['bodies']]
    def system(s, U=None):
        sc = s.sc; M = [sc['fluid']]+[b['mat'] for b in sc['bodies']]; nt = len(s.T); mu = np.array([m['mu'] or 0. for m in M])[s.tag][:, None]*np.ones(len(WQ)); lam = np.array([0. if m['lam'] is None else m['lam'] for m in M])[s.tag]; k = np.array([m['k'] for m in M])[s.tag]
        G, w = s.G, s.w
        if any(m['n'] != 1 for m in M) and U is not None:
            g = np.einsum('tqnd,tne->tqed', G, U.reshape(-1, 2)[s.C]); D2 = 2*(g[..., 0, 0]**2+g[..., 1, 1]**2)+(g[..., 0, 1]+g[..., 1, 0])**2; n = np.array([m['n'] for m in M])[s.tag][:, None]; g0 = np.array([m['g0'] for m in M])[s.tag][:, None]; mu = mu*(1+D2/g0**2)**((n-1)/2)
        b = np.zeros((nt, len(WQ), 3, 14)); b[:, :, 0, 0::2] = G[..., 0]; b[:, :, 1, 1::2] = G[..., 1]; b[:, :, 2, 0::2] = G[..., 1]/math.sqrt(2); b[:, :, 2, 1::2] = G[..., 0]/math.sqrt(2); d = b[:, :, 0]+b[:, :, 1]
        K = 2*np.einsum('tqci,tqcj,tq->tij', b, b, w*mu, optimize=True)+np.einsum('tqi,tqj,tq->tij', d, d, w*lam[:, None], optimize=True)
        nn = np.einsum('qi,qj,tq->tij', s.N, s.N, w)*k[:, None, None]; K[:, 0::2, 0::2] += nn; K[:, 1::2, 1::2] += nn; B = np.einsum('qa,tqi,tq->tai', LAM, d, w)
        I = np.stack([2*s.C, 2*s.C+1], 2).reshape(nt, 14); hard = np.array([m['lam'] is None for m in M])[s.tag]
        rg = np.array([m['mu'] is None for m in M])[s.tag]; hard &= ~rg; K[rg] = 0
        A = sp.csr_matrix((K.ravel(), (np.repeat(I, 14, 1).ravel(), np.tile(I, (1, 14)).ravel())), (2*s.nv,)*2); h = np.flatnonzero(hard); p = 3*np.arange(len(h))[:, None]+np.arange(3)
        return A, sp.csr_matrix((B[h].ravel(), (np.repeat(p, 14, 1).ravel(), np.tile(I[h], (1, 3)).ravel())), (3*len(h), 2*s.nv))
    def rhs(s):
        F = []
        for l in s.sc['loads']:
            j = s.tag == l['body']+1; f = np.array(l['f0'])+(s.xq[j]-np.array(l['c']))@np.array(l['A']).T; v = np.einsum('tq,qn,tqd->tnd', s.w[j], s.N, f); b = np.zeros((s.nv, 2)); np.add.at(b, s.C[j], v); F.append(b.ravel())
        return np.array(F).T
    def tmap(s, tie=None):
        """free numbers -> node speeds: walls 0, open sides free, rigid bodies three motions, tied outlines by tie[b] = (nodes, 2, m) values"""
        sc = s.sc; R = np.array(sc['room']); st = np.zeros(s.nv, int); r_ = []; c_ = []; v_ = []; nc = 0; bub = s.nv-len(s.T)      # the bubble is an extra on top: no bubble inside a rigid body
        for i in range(len(R)):
            if i in sc['open']: continue
            a, b = R[i], R[(i+1) % len(R)]; st[segd(s.X, np.array([a, b])) < 1e-9] = 1
        def put(n, B):
            nonlocal nc; m = B.shape[2]; B = B.reshape(-1, m); r = np.stack([2*n, 2*n+1], 1).ravel(); a, b = np.nonzero(abs(B) > 1e-15); r_.append(r[a]); c_.append(b+nc); v_.append(B[a, b]); nc += m
        for k, b in enumerate(sc['bodies']):
            if b['mat']['mu'] is not None: continue
            n = np.unique(s.C[s.tag == k+1]); st[n[n >= bub]] = 1; n = n[n < bub]; y = s.X[n]-np.mean(b['poly'], 0); z = 0*y[:, 0]
            if (st[n] == 1).any(): st[n] = 1; continue
            put(n, np.stack([np.stack([z+1, z, -y[:, 1]], 1), np.stack([z, z+1, y[:, 0]], 1)], 1)); st[n] = 2
        if tie is not None:
            n, B = tie; k = st[n] == 0; put(n[k], B[k]); st[n[k]] = 2
        s.nz = nc; f = np.flatnonzero(st == 0); r_.append(np.stack([2*f, 2*f+1], 1).ravel()); c_.append(nc+np.arange(2*len(f))); v_.append(np.ones(2*len(f))); nc += 2*len(f)
        return sp.csr_matrix((np.concatenate(v_), (np.concatenate(r_), np.concatenate(c_))), (2*s.nv, nc))
    def solve(s, tie=None):
        T = s.tmap(tie); F = s.rhs(); M = [s.sc['fluid']]+[b['mat'] for b in s.sc['bodies']]; nl = any(m['n'] != 1 for m in M); closed = not s.sc['open']; U = []
        def one(U0, f):
            """dense columns (rigid, tied) by Schur; volume by penalty 1e-6 taken out again by refinement on the true system"""
            A, B = s.system(U0); K = (T.T@A@T).tocsr(); B = (B@T).tocsr(); n = K.shape[0]; m = B.shape[0]; nz = s.nz; nf = n-nz; ep = 1e-6/max(np.median(K.diagonal()), 1e-3); S = sp.bmat([[K, B.T], [B, None]], 'csr'); I = np.r_[nz:n, n:n+m]; J = np.arange(nz); a = 1.
            Sff = S[I][:, I]-sp.diags(np.r_[np.zeros(nf), np.full(m, ep)]); lu = sla.splu(Sff.tocsc(), permc_spec='COLAMD'); C = S[I][:, J].toarray(); Y = lu.solve(C) if nz else C; Sz = S[J][:, J].toarray()-C.T@Y if nz else None
            def sol(b):
                x = np.zeros_like(b); y = lu.solve(b[I])
                if nz: x[J] = np.linalg.solve(Sz, b[J]-C.T@y); y = y-Y@x[J]
                x[I] = y; return x
            b = np.concatenate([T.T@f, np.zeros((m, f.shape[1]))]); x = sol(b)
            for _ in range(8):
                r = b-S@x; d = sol(r); x += d
                if abs(d[:n]).max() < 1e-10*abs(x[:n]).max(): break
            s.res = abs(d[:n]).max()/abs(x[:n]).max(); return T@x[:n]
        if not nl: s.U = one(None, F)
        else:
            for c in range(F.shape[1]):
                u = one(None, F[:, [c]])
                for it in range(80):
                    v = one(u[:, 0], F[:, [c]]); dd = abs(v-u).max()/abs(v).max(); u = v
                    if dd < 1e-7: break
                U.append(u)
            s.U = np.concatenate(U, 1)
        s.Pm = F.T@s.U; return s
    def flow(s, X):
        m = triangle_find(s, X); l = np.einsum('nad,nd->na', s.GL[m], X-s.P[s.T[m]].mean(1))+1/3; return np.einsum('ni,nidc->cnd', shp(l), s.U.reshape(s.nv, 2, -1)[s.C[m]])
def triangle_find(s, X):
    from scipy.spatial import cKDTree
    if not hasattr(s, 'kd'): s.kd = cKDTree(s.P[s.T].mean(1))
    k = min(40, len(s.T)); j = s.kd.query(X, k)[1]; l = np.einsum('nkad,nkd->nka', s.GL[j], X[:, None]-s.P[s.T[j]].mean(2))+1/3; b = l.min(2).argmax(1); return j[np.arange(len(X)), b]
def trace(s, runs, h=1., dl=.25, lv=3, deg=3, grow=()):
    """nodes and values of the outline functions. runs: list of (polyline points, closed). A node of an open run at a wall is held by st"""
    out = []; allon = np.unique(np.concatenate(s.on[1:])); allon = allon[segd(s.X[allon], np.array(s.sc['room'])) > 1e-9]; ends = []; blk = []
    B = np.zeros((len(allon), 2, 0)); share = {}; colsets = []
    for Q, cl in runs:
        Q = np.asarray(Q, float); P = np.concatenate([Q, Q[:1]]) if cl else Q; l = np.hypot(*np.diff(P, axis=0).T); c = np.r_[0, np.cumsum(l)]; L = c[-1]; n = max(3 if cl else 1, int(math.floor(L/(dl*h)+.5))); d = L/n; y = np.arange(n+1)*d
        if not cl: g = d*.5**np.arange(lv, 0, -1); y = np.r_[0, g, y[1:-1], L-g[::-1], L] if n > 1 else np.r_[0, g, L-g[-2::-1], L]
        X = s.X[allon]; bd = np.full(len(X), 1e9); pl = np.zeros(len(X)); dp = np.zeros(len(X)); nm = np.zeros((len(X), 2))
        for i in range(len(l)):
            t = P[i+1]-P[i]; t = t/l[i]; z = np.clip((X-P[i])@t, 0, l[i]); r = np.hypot(*(X-P[i]-z[:, None]*t).T); k = r < bd-1e-12; f = min(l[i]/2, d); f0 = 1e-9 if (not cl and i == 0) else f; f1 = 1e-9 if (not cl and i == len(l)-1) else f
            u = np.clip(z/f0, 0, 1); a = np.where(z < f0, f0*(2*u*u-u**3), z); da = np.where(z < f0, 4*u-3*u*u, 1.); u = np.clip((l[i]-z)/f1, 0, 1); a = np.where(l[i]-z < f1, l[i]-f1*(2*u*u-u**3), a); da = np.where(l[i]-z < f1, 4*u-3*u*u, da)
            pl[k] = c[i]+a[k]; dp[k] = da[k]; nm[k] = [t[1], -t[0]]; bd[k] = r[k]
        me = bd < 1e-9; m = len(y)-1; Y = np.stack([np.interp(y, c, P[:, i]) for i in (0, 1)], 1); e = [(a, b) for a in range(deg+1) for b in range(deg+1-a)][1:]; J = np.clip(np.searchsorted(y, pl, 'right')-1, 0, m-1)
        for j in range(m if cl else m+1):
            H = 1.; v = np.zeros(len(X)); dv = np.zeros(len(X))
            for (jj, up) in ((j-1 if (j or not cl) else m-1, 1), (j, 0)):
                if jj < 0 or jj >= m: continue
                k = me & (J == jj); u = (pl[k]-y[jj])/(y[jj+1]-y[jj]); ss = 3*u*u-2*u**3; ds = (6*u-6*u*u)/(y[jj+1]-y[jj])*dp[k]; v[k] = ss if up else 1-ss; dv[k] = ds if up else -ds
            hh = dl*h; x = (X-Y[j])/hh; F = np.zeros((len(X), 2, len(e)))
            for q, (a, b) in enumerate(e):
                p = x[:, 0]**a*x[:, 1]**b; px = a*x[:, 0]**max(a-1, 0)*x[:, 1]**b if a else 0*p; py = b*x[:, 0]**a*x[:, 1]**max(b-1, 0) if b else 0*p; F[:, 0, q] = v*py+dv*hh*p*nm[:, 0]; F[:, 1, q] = -v*px+dv*hh*p*nm[:, 1]
            F0 = np.zeros((len(X), 2, 1)); F0[:, :, 0] = dv[:, None]*hh*nm; F = np.concatenate([F, F0], 2); key = None
            if not cl and j in (0, m): key = tuple(np.round(Y[j], 8))
            if key in share: share[key] = np.where((abs(share[key]).max((1, 2)) > 0)[:, None, None], share[key], F)      # the meeting point itself is on every run: counted once
            elif key is not None: share[key] = F
            else: colsets.append(F)
    B = np.concatenate(colsets+list(share.values()), 2)
    for b in s.sc['bodies']:
        if b['mat']['lam'] is not None: P = np.array(b['poly']); k = segd(s.X[allon], P) < 1e-9; G = np.zeros((len(allon), 2, 2)); y = s.X[allon]-P.mean(0); G[k, :, 0] = y[k]; B = np.concatenate([B, G[:, :, :1]], 2)
    u, sg, _ = np.linalg.svd(B.reshape(-1, B.shape[2])/np.maximum(np.linalg.norm(B.reshape(-1, B.shape[2]), axis=0), 1e-30), full_matrices=False); u = u[:, sg > 1e-9*sg[0]]; return allon, u.reshape(len(allon), 2, -1)
