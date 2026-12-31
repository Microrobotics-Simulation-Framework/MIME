"""matter.py: a soft inside. Its places X (corners and side middles of the small triangles) remember the rest shape; the stored energy is quadratic in them. And the coat's corners, placed by an energy of shape."""
import numpy as np, scipy.sparse as sp
import table as tb, pypardiso
class Matter:
    def __init__(s, G, shear):
        """rest shape = the laid grid's inside"""
        T = G.T[G.inside]; s.G = G; s.big = np.flatnonzero(G.inside); s.at = np.unique(T); no = np.full(len(G.X), -1); no[s.at] = np.arange(len(s.at)); n, m = len(s.at), len(T); e, inv = np.unique(G.side[G.inside], return_inverse=True); e_ = inv.reshape(m, 3)+n+m; s.N = n+m+len(e)+3*m; c = n+np.arange(m); q = n+m+len(e)+3*np.arange(m)
        s.el = np.concatenate([np.stack([c, no[T[:, (i+1) % 3]], no[T[:, (i+2) % 3]], q+(i+1) % 3, e_[:, i], q+(i+2) % 3], 1)[:, None] for i in range(3)], 1).reshape(-1, 6)       # places of each small triangle: middle, two corners, middles of the three sides
        s.l = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [.5, .5, 0], [0, .5, .5], [.5, 0, .5]]); s.tri = (3*s.big[:, None]+np.arange(3)).ravel(); s.Y = s.nodes(G.X); u, w = np.unique(s.el, return_index=True); s.pick = w                     # where each place is read
        P = s.Y[s.el[:, :3]]; d = tb.cr(P[:, 1]-P[:, 0], P[:, 2]-P[:, 0]); s.g = np.stack([np.stack([P[:, (a+1) % 3, 1]-P[:, (a+2) % 3, 1], P[:, (a+2) % 3, 0]-P[:, (a+1) % 3, 0]], 1) for a in range(3)], 1)/d[:, None, None]; s.A = d/2; s.area = s.A.sum()
        I, J, V, k = [], [], [], 0
        for l in ((2/3, 1/6, 1/6), (1/6, 2/3, 1/6), (1/6, 1/6, 2/3)):
            D = s.slope(l); w = np.sqrt(shear*s.A/3)[:, None]; r = np.arange(len(d))
            for a, b, sg in ((0, 1, -1), (1, 0, 1)):                                        # F00 - F11, F01 + F10
                I += [np.repeat(k+r, 6)]*2; J += [s.el.ravel(), s.el.ravel()+s.N]; V += [(w*D[:, :, a]).ravel(), (sg*w*D[:, :, b]).ravel()]; k += len(d)
        B = sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), shape=(k, 2*s.N)); s.C0 = (B.T@B).tocsr(); m0 = np.zeros((6, 6)); pt, pw = tb.gauss10()
        for (a, b), w in zip(pt, pw): f = s.shape(np.array([a, b, 1-a-b])); m0 += w*np.outer(f, f)
        s.M2 = sp.csr_matrix(((s.A[:, None, None]*m0).ravel(), (np.repeat(s.el, 6, 1).ravel(), np.tile(s.el, (1, 6)).ravel())), shape=(s.N, s.N))
    def nodes(s, X): P = X[s.G.T[s.big]]; m = P.mean(1); o = np.zeros((s.N, 2)); a = np.stack([np.stack([m, P[:, (i+1) % 3], P[:, (i+2) % 3]], 1) for i in range(3)], 1).reshape(-1, 3, 2); o[s.el] = np.einsum('ka,mad->mkd', s.l, a); return o
    @staticmethod
    def shape(l): return np.r_[l*(2*l-1), 4*l[0]*l[1], 4*l[1]*l[2], 4*l[2]*l[0]]
    def slope(s, l): a, b, c = l; d = np.array([[4*a-1, 0, 0], [0, 4*b-1, 0], [0, 0, 4*c-1], [4*b, 4*a, 0], [0, 4*c, 4*b], [4*c, 0, 4*a]]); return np.einsum('ka,mad->mkd', d, s.g)
    def det(s, X): o = [np.linalg.det(np.einsum('mkd,mkc->mcd', s.slope(l), X[s.el])) for l in np.r_[s.l, [[1/3]*3]]]; return np.min(o), np.max(o)
    def energy(s, X): x = X.T.ravel(); return x@(s.C0@x)/2
    def reach(s, C, L, dof, n):
        """matrix from the amounts to the speeds (x of every place, then y); C, L: the tables of this grid at the places now, dof its amounts' numbers, n of them"""
        k = s.tri[s.pick//6]; l = s.l[s.pick % 6]; g = L[k][:, :3]; D = np.zeros((s.N, 10, 2)); M = tb.MONO
        for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)): D += (l[:, M[:, b]]*l[:, M[:, c]])[:, :, None]*g[:, M[:, a]]
        S = np.einsum('kmf,kmd->kfd', C[k], D); r = np.repeat(np.arange(s.N), 12); d = dof[k//3].ravel(); return sp.csr_matrix((np.r_[S[:, :, 1].ravel(), -S[:, :, 0].ravel()], (np.r_[r, r+s.N], np.r_[d, d])), shape=(2*s.N, n))

def coat(G, X, tol=1e-13):
    """place the coat's corners: least of sum area |F|^2 (1 + 1/det^2) / 2 from the laid coat, the inside's corners given in X. Newton from the laid coat moved by the skin's best rigid fit, the rest of the skin's move spread as an elastic sheet's."""
    T = G.T[~G.inside]; keep = np.zeros(len(X), bool); keep[G.T[G.inside]] = True; fr = np.flatnonzero(~keep); a, b = G.X[G.skin], X[G.skin]; am, bm = a.mean(0), b.mean(0); H = (a-am).T@(b-bm); th = np.arctan2(H[0, 1]-H[1, 0], H[0, 0]+H[1, 1]); R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]); Z = (G.X-am)@R.T+bm
    E = np.stack([G.X[T[:, 1]]-G.X[T[:, 0]], G.X[T[:, 2]]-G.X[T[:, 0]]], 2); A = np.linalg.det(E)/2; Q = np.linalg.inv(E); S = np.stack([-Q[:, 0]-Q[:, 1], Q[:, 0], Q[:, 1]], 1); dof = (2*T[:, :, None]+np.arange(2)).reshape(-1, 6); free = np.zeros(2*len(X), bool); free[2*fr] = free[2*fr+1] = True
    def law(Z, hess=True):
        F = np.einsum('mkc,mkd->mcd', Z[T], S); J = np.linalg.det(F); I = (F*F).sum((1, 2)); C = np.stack([np.stack([F[:, 1, 1], -F[:, 1, 0]], 1), np.stack([-F[:, 0, 1], F[:, 0, 0]], 1)], 1); w = (A*I*(1+J**-2)/2).sum() if (J > 0).all() else np.inf
        if not hess: return w
        P = A[:, None, None]*(F*(1+J**-2)[:, None, None]-(I*J**-3)[:, None, None]*C); g = np.zeros(2*len(X)); np.add.at(g, dof, np.einsum('mcd,mkd->mkc', P, S).reshape(-1, 6)); f, c = F.reshape(-1, 4), C.reshape(-1, 4); dC = np.zeros((4, 4)); dC[0, 3] = dC[3, 0] = 1; dC[1, 2] = dC[2, 1] = -1
        K = A[:, None, None]*((1+J**-2)[:, None, None]*np.eye(4)-(2*J**-3)[:, None, None]*(f[:, :, None]*c[:, None]+c[:, :, None]*f[:, None])+(3*I*J**-4)[:, None, None]*c[:, :, None]*c[:, None]-(I*J**-3)[:, None, None]*dC); B = np.zeros((len(T), 4, 6))
        for k in range(3): B[:, 0, 2*k], B[:, 1, 2*k], B[:, 2, 2*k+1], B[:, 3, 2*k+1] = S[:, k, 0], S[:, k, 1], S[:, k, 0], S[:, k, 1]
        K = np.swapaxes(B, 1, 2)@K@B; return w, g, sp.csr_matrix((K.ravel(), (np.repeat(dof, 6, 1).ravel(), np.tile(dof, (1, 6)).ravel())), shape=(len(g), len(g)))
    K = law(Z)[2]; d = np.zeros(2*len(X)); d.reshape(-1, 2)[keep] = (X-Z)[keep]
    if abs(d).max() > 1e-14: d[free] = pypardiso.spsolve(K[free][:, free].tocsr(), -(K[free][:, ~free]@d[~free])); Z = Z+d.reshape(-1, 2)
    Z[keep] = X[keep]
    if not np.isfinite(law(Z, False)): raise SystemExit('STOP coat: the start is folded')
    for it in range(60):
        w, g, K = law(Z); K = K[free][:, free].tocsr(); d = np.zeros(2*len(X)); d[free] = -pypardiso.spsolve(K, g[free])
        if d@g > 0: d[free] = -g[free]/abs(K.diagonal()).max()
        t = 1.
        while not law(Z+t*d.reshape(-1, 2), False) <= w+1e-14*abs(w): t /= 2
        Z = Z+t*d.reshape(-1, 2)
        if abs(t*d).max() < tol*10: return Z
    raise SystemExit('STOP coat: not settled')
