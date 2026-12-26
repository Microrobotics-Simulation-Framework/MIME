"""fitted triangles, quadratic velocity, linear pressure broken across outlines; bodies: other viscosity, or rigid (three numbers), or swelling; inertia a. Own code."""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, triangle
def segd(X, P):
    e = np.roll(P, -1, 0)-P; out = np.full(len(X), 1e9)
    for a, b in zip(P, e): t = np.clip((X-a)@b/(b@b), 0, 1); out = np.minimum(out, np.hypot(*(X-a-t[:, None]*b).T))
    return out
def inpoly(X, P):
    c = np.zeros(len(X), bool)
    for a, b in zip(P, np.roll(P, -1, 0)): m = (a[1] > X[:, 1]) != (b[1] > X[:, 1]); c ^= m & (X[:, 0] < (b[0]-a[0])*(X[:, 1]-a[1])/(b[1]-a[1]+1e-300)+a[0])
    return c
def corners(P): t = np.roll(P, -1, 0)-P; t = t/np.hypot(*t.T)[:, None]; u = np.roll(t, 1, 0); return P[abs(u[:, 0]*t[:, 1]-u[:, 1]*t[:, 0]) > .25]
def mesh(room, polys, thick, q, a=0.):
    pts, seg = [], []
    for P in [room]+polys: n = len(pts); pts += np.asarray(P).tolist(); seg += [[n+i, n+(i+1) % len(P)] for i in range(len(P))]
    cor = np.concatenate([corners(P) for P in polys] or [np.zeros((0, 2))]); m = triangle.triangulate(dict(vertices=np.array(pts), segments=np.array(seg)), 'pq28a%g' % (.03*q*q))
    def size(X):
        s = np.full(len(X), .3*q)
        if len(cor): s = np.minimum(s, .003*q+.25*q*np.sqrt(((X[:, None]-cor[None])**2).sum(2)).min(1))
        d = np.stack([segd(X, P) for P in [room]+polys], 1); ins = np.stack([inpoly(X, P) for P in polys], 1); o = np.sort(d, 1); s = np.where(ins.any(1), s, np.minimum(s, .4*q*(o[:, 0]+o[:, 1])))
        for k, t in enumerate(thick): s = np.minimum(s, .5*q*t+.35*q*np.where(ins[:, k], 0, d[:, k+1]))
        if a: s = np.minimum(s, .8*q*a**-.5+.35*q*o[:, 0])
        return s
    for _ in range(16):
        P, T = m['vertices'], m['triangles']; e = P[T]; A = abs((e[:, 1, 0]-e[:, 0, 0])*(e[:, 2, 1]-e[:, 0, 1])-(e[:, 2, 0]-e[:, 0, 0])*(e[:, 1, 1]-e[:, 0, 1]))/2; w = .45*size(e.mean(1))**2
        if (A <= w).all(): break
        m['triangle_max_area'] = np.maximum(w, A/6)[:, None]; m = triangle.triangulate(m, 'rpq28a')
    P, T = m['vertices'], m['triangles']; c = P[T].mean(1); tag = np.zeros(len(T), int)
    for k, Q in enumerate(polys): tag[inpoly(c, Q)] = k+1
    return P, T, tag
x_, w_ = np.polynomial.legendre.leggauss(5); x_ = (x_+1)/2; w_ = w_/2; S_, T_ = np.repeat(x_, 5), np.tile(x_, 5); LAM = np.stack([1-S_, S_*(1-T_), S_*T_], 1); WQ = np.repeat(w_, 5)*np.tile(w_, 5)*S_*2
a_, b_, c_ = LAM.T; z_ = 0*a_
N = np.stack([a_*(2*a_-1), b_*(2*b_-1), c_*(2*c_-1), 4*b_*c_, 4*c_*a_, 4*a_*b_], 1)
DN = np.stack([np.stack([4*a_-1, z_, z_], 1), np.stack([z_, 4*b_-1, z_], 1), np.stack([z_, z_, 4*c_-1], 1), np.stack([z_, 4*c_, 4*b_], 1), np.stack([4*c_, z_, 4*a_], 1), np.stack([4*b_, 4*a_, z_], 1)], 1)
def solve(room, polys, thick, mus, load, q=1., a=0., rate=None, wall=None):
    """mus: viscosity, or None = rigid. load(X, body) -> (cases, 2, p). rate: swelling of body 0, wall(X) speed of the room's sides. Returns dict(P, D, n)"""
    P, T, tag = mesh(room, polys, thick, q, a); n = len(P); E = np.sort(np.concatenate([T[:, [1, 2]], T[:, [2, 0]], T[:, [0, 1]]]), 1); u, inv, cnt = np.unique(E, axis=0, return_inverse=True, return_counts=True); inv = inv.ravel(); D = np.hstack([T, n+inv.reshape(3, -1).T]); nv = n+len(u); xy = np.vstack([P, P[u].mean(1)])
    e = P[T]; J = np.stack([e[:, 1]-e[:, 0], e[:, 2]-e[:, 0]], 2); Ji = np.linalg.inv(J); g = np.stack([-Ji.sum(1), Ji[:, 0], Ji[:, 1]], 1); G = np.einsum('qab,tbd->tqad', DN, g); w = abs(np.linalg.det(J))[:, None]/2*WQ; X = np.einsum('qa,tad->tqd', LAM, e); m = np.array([1.]+[1. if v is None else v for v in mus])[tag]; W = w*m[:, None]
    x, y = G[..., 0], G[..., 1]; I = lambda A, B, W=W: np.einsum('tq,tqa,tqb->tab', W, A, B, optimize=True); M = a*np.einsum('tq,qa,qb->tab', w, N, N, optimize=True); K = [2*I(x, x)+I(y, y)+M, I(y, x), 2*I(y, y)+I(x, x)+M]
    r, c = np.repeat(D, 6, 1).ravel(), np.tile(D, (1, 6)).ravel(); A = sp.csr_matrix((np.concatenate([K[0].ravel(), K[1].ravel(), K[1].transpose(0, 2, 1).ravel(), K[2].ravel()]), (np.r_[r, r, r+nv, r+nv], np.r_[c, c+nv, c, c+nv])), (2*nv,)*2)
    v, pd = np.unique(T*8+tag[:, None], return_inverse=True); pd = pd.reshape(T.shape); r, c = np.repeat(pd, 6, 1).ravel(), np.tile(D, (1, 3)).ravel(); B = sp.csr_matrix((np.r_[np.einsum('tq,qa,tqb->tab', w, LAM, x, optimize=True).ravel(), np.einsum('tq,qa,tqb->tab', w, LAM, y, optimize=True).ravel()], (np.r_[r, r], np.r_[c, c+nv])), (len(v), 2*nv))
    nb = len(polys); Fs = []
    for k in range(1, nb+1):
        t = np.flatnonzero(tag == k); f = load(X[t].reshape(-1, 2), k-1); f = f.reshape(len(f), 2, len(t), -1)
        F = np.zeros((2*nv, len(f)))
        for i in range(len(f)):
            for d in (0, 1): np.add.at(F[:, i], D[t]+d*nv, np.einsum('tq,tq,qa->ta', f[i, d], w[t], N))
        Fs.append(F)
    F = sum(Fs); bd = np.zeros(nv, bool); bd[np.r_[u[cnt == 1].ravel(), n+np.flatnonzero(cnt == 1)]] = True; fix = np.zeros(2*nv); R = np.zeros(len(v))
    if rate is not None:
        z = wall(xy[bd]); fix[np.flatnonzero(bd)] = z[:, 0]; fix[nv+np.flatnonzero(bd)] = z[:, 1]; t = np.flatnonzero(tag == 1); np.add.at(R, pd[t], rate*np.einsum('tq,qa->ta', w[t], LAM)); fix *= R.sum()/(B@fix).sum()
    # free numbers: nodes not on the room's sides and not in rigid bodies, plus three a rigid body
    rig = np.zeros(nv, int)
    for k, mu in enumerate(mus):
        if mu is None: rig[np.unique(D[tag == k+1])] = k+1
    fr = np.flatnonzero(~bd & (rig == 0)); nf = len(fr); Z = [sp.csr_matrix((np.ones(2*nf), (np.r_[fr, fr+nv], np.arange(2*nf))), (2*nv, 2*nf))]
    for k, mu in enumerate(mus):
        if mu is None: i = np.flatnonzero(rig == k+1); c0 = polys[k].mean(0); H = np.zeros((2*nv, 3)); H[i, 0] = 1; H[i+nv, 1] = 1; H[i, 2] = -(xy[i, 1]-c0[1]); H[i+nv, 2] = xy[i, 0]-c0[0]; Z.append(sp.csr_matrix(H))
    Z = sp.hstack(Z).tocsr(); keep = np.setdiff1d(np.arange(len(v)), pd[np.isin(tag, [k+1 for k, mu in enumerate(mus) if mu is None])]); B = B[keep]; R = R[keep]
    Az = (Z.T@A@Z).tocsr(); Bz = (B@Z).tocsr(); d = 1/np.sqrt(Az.diagonal()); Az = sp.diags(d)@Az@sp.diags(d); Bz = Bz@sp.diags(d); s = 1/np.sqrt(np.asarray(Bz.multiply(Bz).sum(1)).ravel()); Bz = sp.diags(s)@Bz
    b1 = d[:, None]*(Z.T@np.c_[F, -(A@fix)]); b2 = np.zeros((len(keep), F.shape[1]+1)); b2[:, -1] = s*(R-B@fix); M0 = sp.bmat([[Az, Bz.T], [Bz, None]]).tocsr(); S = sp.bmat([[Az, Bz.T], [Bz, -1e-10*sp.eye(len(keep))]]).tocsc()
    lu = sla.splu(S, permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=1e-3, options=dict(SymmetricMode=True)); b = np.r_[b1, b2]; z = lu.solve(b)
    for _ in range(5): z += lu.solve(b-M0@z)
    res = abs(b-M0@z).max()/abs(b).max(); U = Z@(d[:, None]*z[:len(d)]); U0 = U[:, -1]+fix; U = U[:, :-1]
    return dict(P=F.T@U, D=U0@(A@U0) if rate is not None else None, n=len(b), res=res, U=U, U0=U0, xy=xy)
