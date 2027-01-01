"""matter.py: a soft inside. Its places X (corners and side middles of the small triangles) remember the rest shape; the stored energy is quadratic in them. And the coat's corners, placed by an energy of shape."""
import numpy as np, scipy.sparse as sp
import table as tb, bend as bd, pypardiso
cr3 = lambda a, b, c: tb.cr(b-a, c-a)
class Matter:
    def __init__(s, body):
        """rest shape = the laid grid's inside; where the skin bends, up to the true skin: the slivers of the coat's first cells beyond their chords count too"""
        G = body.G; s.G = G; wet = np.flatnonzero(~G.inside&np.isin(G.T, G.skin).any(1)) if body.bends else np.zeros(0, int); s.big = np.r_[np.flatnonzero(G.inside), wet]; T = G.T[s.big]; s.at = np.unique(G.T[G.inside]); a_ = np.unique(T); no = np.full(len(G.X), -1); no[a_] = np.arange(len(a_)); n, m = len(a_), len(T); e, inv = np.unique(G.side[s.big], return_inverse=True); e_ = inv.reshape(m, 3)+n+m; s.N = n+m+len(e)+3*m; c = n+np.arange(m); q = n+m+len(e)+3*np.arange(m); s.ncore = 3*G.inside.sum()
        s.el = np.concatenate([np.stack([c, no[T[:, (i+1) % 3]], no[T[:, (i+2) % 3]], q+(i+1) % 3, e_[:, i], q+(i+2) % 3], 1)[:, None] for i in range(3)], 1).reshape(-1, 6)       # places of each small triangle: middle, two corners, middles of the three sides
        s.l = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [.5, .5, 0], [0, .5, .5], [.5, 0, .5]]); s.tri = (3*s.big[:, None]+np.arange(3)).ravel(); s.Y = s.nodes(G.X); s.pick = np.unique(s.el, return_index=True)[1]                     # where each place is read
        P = s.Y[s.el[:, :3]]; d = tb.cr(P[:, 1]-P[:, 0], P[:, 2]-P[:, 0]); s.g = np.stack([np.stack([P[:, (a+1) % 3, 1]-P[:, (a+2) % 3, 1], P[:, (a+2) % 3, 0]-P[:, (a+1) % 3, 0]], 1) for a in range(3)], 1)/d[:, None, None]
        near = body.rim_cells[s.tri]; full = np.flatnonzero(~near); pt, pw = tb.gauss10(); pt = np.c_[pt, 1-pt.sum(1)]; E, Lb, W = [np.repeat(full, len(pw))], [np.tile(pt, (len(full), 1))], [np.outer(d[full]/2, pw).ravel()]          # which element, where in it, weight
        if near.any(): k = np.flatnonzero(near); X, w, o = bd.strips(P[k], G.X[G.loop], True, 6); o = k[o]; E.append(o); Lb.append(np.stack([(cr3(P[o, (a+1) % 3], P[o, (a+2) % 3], X))/d[o] for a in range(3)], 1)); W.append(w)
        s.e, s.lb, s.w = (np.concatenate(z) for z in (E, Lb, W)); s.area = s.w.sum(); D = s.slope(); k = len(s.w); r = np.repeat(np.arange(k), 6); j = s.el[s.e].ravel(); w = np.sqrt(body.shear*s.w)[:, None]; B = sp.vstack([sp.csr_matrix((np.r_[(w*D[:, :, a]).ravel(), (sg*w*D[:, :, b]).ravel()], (np.r_[r, r], np.r_[j, j+s.N])), shape=(k, 2*s.N)) for a, b, sg in ((0, 1, -1), (1, 0, 1))]); s.C0 = (B.T@B).tocsr()                     # F00 - F11, F01 + F10
        f = s.shape(s.lb); N = sp.csr_matrix((f.ravel(), (r, j)), shape=(k, s.N)); s.M2 = (N.T@sp.diags(s.w)@N).tocsr()
    def nodes(s, X): P = X[s.G.T[s.big]]; m = P.mean(1); o = np.zeros((s.N, 2)); a = np.stack([np.stack([m, P[:, (i+1) % 3], P[:, (i+2) % 3]], 1) for i in range(3)], 1).reshape(-1, 3, 2); o[s.el] = np.einsum('ka,mad->mkd', s.l, a); return o
    @staticmethod
    def shape(l): a, b, c = l.T; return np.stack([a*(2*a-1), b*(2*b-1), c*(2*c-1), 4*a*b, 4*b*c, 4*c*a], 1)
    def slope(s): a, b, c = s.lb.T; o = 0*a; d = np.array([[4*a-1, o, o], [o, 4*b-1, o], [o, o, 4*c-1], [4*b, 4*a, o], [o, 4*c, 4*b], [4*c, o, 4*a]]); return np.einsum('kap,pad->pkd', d, s.g[s.e])
    def det(s, X): s.S = getattr(s, 'S', None) if getattr(s, 'S', None) is not None else s.slope(); d = np.linalg.det(np.einsum('pkd,pkc->pcd', s.S, X[s.el[s.e]])); return float(d.min()), float(d.max())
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
        while abs(d).max() > 1e-6 and not law(Z+t*d.reshape(-1, 2), False) <= w+1e-14*abs(w): t /= 2                  # (nearer than that the law's own rounding hides the fall: Newton's full move)
        Z = Z+t*d.reshape(-1, 2)
        if abs(d).max() < tol*10: return Z
    raise SystemExit('STOP coat: not settled')
