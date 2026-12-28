"""truth for plain fields: triangles fitted to every outline (mesh of mref), quadratic values. Own code, nothing shared with core"""
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sla, mscene as ms, mref
from scipy.spatial import cKDTree
class Ref:
    """K: 2 x 2 matrix a stuff; c: weight on the value (capacity / step) a stuff; hold {room side: value}; src(X (n, 2), tag (n)) -> (n, cases); mesh: (P, T, tag) or a scene and size"""
    def __init__(s, sc, K, c, hold, src, q=.5, mesh=None):
        P, T, tag = mesh or mref.mesh(sc, q); s.P, s.T, s.tag = P, T, tag; n = len(P); E = np.sort(np.concatenate([T[:, [1, 2]], T[:, [2, 0]], T[:, [0, 1]]]), 1); u, inv, cnt = np.unique(E, axis=0, return_inverse=True, return_counts=True); s.D = D = np.hstack([T, n+inv.reshape(3, -1).T]); nv = n+len(u); xy = np.vstack([P, P[u].mean(1)]); s.nv = nv
        e = P[T]; J = np.stack([e[:, 1]-e[:, 0], e[:, 2]-e[:, 0]], 2); Ji = np.linalg.inv(J); s.g = g = np.stack([-Ji.sum(1), Ji[:, 0], Ji[:, 1]], 1); s.G = G = np.einsum('qab,tbd->tqad', mref.DN, g); s.w = w = abs(np.linalg.det(J))[:, None]/2*mref.WQ; s.X = np.einsum('qa,tad->tqd', mref.LAM, e); s.K = K = np.array([np.eye(2)*k if np.ndim(k) == 0 else np.array(k, float) for k in K])[tag]; s.c = c = np.array(c, float)[tag]
        A = np.einsum('tq,tqad,tde,tqbe->tab', w, G, K, G, optimize=True)+np.einsum('tq,qa,qb->tab', w*c[:, None], mref.N, mref.N, optimize=True); s.A = A = sp.csr_matrix((A.ravel(), (np.repeat(D, 6, 1).ravel(), np.tile(D, (1, 6)).ravel())), (nv, nv)); f = np.asarray(src(s.X.reshape(-1, 2), np.repeat(tag, w.shape[1])), float); f = f.reshape(*w.shape, -1); s.F = F = np.zeros((nv, f.shape[2]))
        np.add.at(F, D, np.einsum('tq,tqc,qa->tac', w, f, mref.N)); bd = np.flatnonzero(cnt == 1); R = np.array(sc['room']); s.side = {}; fix = {}
        for i, v in hold.items(): a, b = R[i], R[(i+1) % len(R)]; j = np.unique(np.r_[u[bd].ravel(), n+bd]); j = j[ms.segd(xy[j], np.array([a, b])) < 1e-8]; s.side[i] = j; fix.update({int(k): v for k in j})
        x0 = np.zeros(nv); ix = np.array(list(fix), int); x0[ix] = list(fix.values()); fr = np.setdiff1d(np.arange(nv), ix); lu = sla.splu(A[fr][:, fr].tocsc()); s.U = np.zeros(F.shape); b = F-(A@x0)[:, None]; s.U[fr] = lu.solve(b[fr]); s.U += x0[:, None]; s.pull = A@s.U-F; s.work = np.einsum('ni,ni->i', F, s.U)
    def out(s, i): return s.pull[s.side[i]].sum(0)                             # what enters through a held side
    def mean(s, k): t = s.tag == k; return np.einsum('tq,qa,tac->c', s.w[t], mref.N, s.U[s.D[t]])/s.w[t].sum()
    def slope(s, X, k):
        """slopes from the stuff k's side"""
        j = np.flatnonzero(s.tag == k); e = s.P[s.T[j]]; I = j[cKDTree(e.mean(1)).query(X, min(80, len(j)))[1]]; e = s.P[s.T]; l = np.einsum('nkab,nkb->nka', s.g[I][:, :, 1:], X[:, None]-e[I][:, :, 0]); l = np.concatenate([1-l.sum(2, keepdims=True), l], 2); m = l.min(2).argmax(1); r = np.arange(len(X)); t = I[r, m]; a, b, c = np.clip(l[r, m], 0, 1).T; z = 0*a
        D = np.stack([np.stack([4*a-1, z, z], 1), np.stack([z, 4*b-1, z], 1), np.stack([z, z, 4*c-1], 1), np.stack([z, 4*c, 4*b], 1), np.stack([4*c, z, 4*a], 1), np.stack([4*b, 4*a, z], 1)], 1); return np.einsum('nab,nbd,nac->ndc', D, s.g[t], s.U[s.D[t]])
    def at(s, X):
        e = s.P[s.T]; K = cKDTree(e.mean(1)); I = K.query(X, min(60, len(e)))[1]; l = np.einsum('nkab,nkb->nka', s.g[I][:, :, 1:], X[:, None]-e[I][:, :, 0]); l = np.concatenate([1-l.sum(2, keepdims=True), l], 2); j = l.min(2).argmax(1); r = np.arange(len(X)); t = I[r, j]; return np.einsum('na,nac->nc', mref.p2(l[r, j]), s.U[s.D[t]])
