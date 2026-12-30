"""fem8.py: the judge of round 8 in the plane. Fitted triangles, speeds of degree 3 whose divergence is exactly nought (pressure broken, degree 2, every triangle cut in three), so without squeezing every power is a LOWER bound.
Rigid bodies are exactly rigid (three motions). Squeezable bodies, extra laws and an old flow go in as the scene says. Built on r7acn/pub/mine.py (elements) and r7sin/pub/judge.py (sizes)."""
import numpy as np, scipy.sparse as sp, triangle
from scipy.spatial import cKDTree
from scene8 import inpoly
def rule(n): a, u = np.polynomial.legendre.leggauss(n); a, u = (a+1)/2, u/2; X, Y = np.meshgrid(a, a, indexing='ij'); return np.c_[X.ravel(), (Y*(1-X)).ravel()], (np.outer(u*(1-a), u)).ravel()
def lat(k): return np.array([(i, j) for i in range(k+1) for j in range(k+1-i)], float)/max(k, 1)
def mono(k, x): P = [(i, j) for i in range(k+1) for j in range(k+1-i)]; X, Y = x[:, 0], x[:, 1]; pw = lambda z, n: z**n if n > 0 else np.ones_like(z); return np.stack([pw(X, i)*pw(Y, j) for i, j in P], 1), np.stack([i*pw(X, i-1)*pw(Y, j) if i else 0*X for i, j in P], 1), np.stack([j*pw(X, i)*pw(Y, j-1) if j else 0*X for i, j in P], 1)
# ---------------------------------------------------------------- triangles
def segdist(x, P):
    a = P; e = np.roll(P, -1, 0)-P; L = (e*e).sum(1); d = np.full(len(x), 1e9)
    for i in range(0, len(x), 4000): r = x[i:i+4000, None]-a[None]; t = np.clip((r*e).sum(2)/L, 0, 1)[..., None]; d[i:i+4000] = np.sqrt((((r-t*e)**2).sum(2)).min(1))
    return d
def corners(P): a, b = P-np.roll(P, 1, 0), np.roll(P, -1, 0)-P; t = np.arctan2(a[:, 0]*b[:, 1]-a[:, 1]*b[:, 0], (a*b).sum(1)); return P[abs(t) > .3]
def widths(polys, room, m=.02):                    # places on the outlines, least way straight across water or body from there
    X, N = [], []
    for P in polys:
        for a, b in zip(P, np.roll(P, -1, 0)): L = np.hypot(*(b-a)); k = max(1, int(np.ceil(L/m))); t = (np.arange(k)+.5)/k; X.append(a+(b-a)*t[:, None]); N.append(np.tile([(b-a)[1]/L, -(b-a)[0]/L], (k, 1)))
    X, N = np.concatenate(X), np.concatenate(N); box = np.array([[0, 0], [room[0], 0], room, [0, room[1]]], float); S = np.concatenate([np.stack([P, np.roll(P, -1, 0)], 1) for P in [*polys, box]]); w = np.full(len(X), 9.); a, e = S[:, 0], S[:, 1]-S[:, 0]
    for d in (N, -N):
        for i in range(0, len(X), 2000):
            r = a[None]-X[i:i+2000, None]; q = d[i:i+2000, None]; D = q[..., 0]*e[:, 1]-q[..., 1]*e[:, 0]
            with np.errstate(all='ignore'): t = (r[..., 0]*e[:, 1]-r[..., 1]*e[:, 0])/D; u = (r[..., 0]*q[..., 1]-r[..., 1]*q[..., 0])/D
            t = np.where((abs(D) > 1e-12) & (u >= -1e-9) & (u <= 1+1e-9) & (t > 1e-7), t, 9.); w[i:i+2000] = np.minimum(w[i:i+2000], t.min(1))
    return X, w
def mesh(polys, room, k=2., f=1., layer=None, most=.3, corner=.004):
    """k triangles across every slot, gap and thin body; corner: size at a corner; layer: thickness of the thin layer in dense flow; f scales all"""
    room = np.asarray(room, float); box = np.array([[0, 0], [room[0], 0], room, [0, room[1]]], float); V, S, tab = [], [], {}
    for P in [box, *polys]:
        i = []
        for p in P: q = tuple(np.round(p, 9)); i.append(tab.setdefault(q, len(V))); V += [p] if len(V) == i[-1] else []
        S += [tuple(sorted(e)) for e in zip(i, i[1:]+i[:1])]
    S = np.array(sorted(set(S))); X, w = widths(polys, room); kc = cKDTree(np.concatenate([corners(P) for P in polys]+[np.full((1, 2), -50.)])); G = []; lw = np.round(np.log2(np.maximum(w, .0005))*2)
    for c in np.unique(lw): m = lw == c; G.append((w[m].min(), cKDTree(X[m])))
    def size(x):
        h = np.minimum(most, corner+.3*kc.query(x)[0])
        for w_, t in G: h = np.minimum(h, w_/k+.3*t.query(x)[0])
        if layer: h = np.minimum(h, 1.2*layer+.3*np.min([segdist(x, P) for P in polys], 0))
        return h*f
    T = triangle.triangulate(dict(vertices=np.array(V), segments=S), 'pqQ')
    for _ in range(40):
        c = T['vertices'][T['triangles']]; mid = c.mean(1); a = .5*abs((c[:, 1, 0]-c[:, 0, 0])*(c[:, 2, 1]-c[:, 0, 1])-(c[:, 1, 1]-c[:, 0, 1])*(c[:, 2, 0]-c[:, 0, 0])); amax = .56*size(mid)**2
        if (a <= amax*1.05).all(): break
        T['triangle_max_area'] = np.where(a <= amax*1.05, a*2, np.maximum(amax, a/9)).reshape(-1, 1); T = triangle.triangulate({q: T[q] for q in ('vertices', 'triangles', 'segments', 'triangle_max_area')}, 'rpqaQ')
    X, t = T['vertices'], T['triangles']; mid = X[t].mean(1); lab = np.full(len(t), -1); z = X[t]; s = (z[:, 1, 0]-z[:, 0, 0])*(z[:, 2, 1]-z[:, 0, 1])-(z[:, 1, 1]-z[:, 0, 1])*(z[:, 2, 0]-z[:, 0, 0]); t[s < 0] = t[s < 0][:, [0, 2, 1]]
    for i, P in enumerate(polys): lab[inpoly(mid, P)] = i
    return X, t, lab
# ---------------------------------------------------------------- the equations
DEL = 1e-7
class Fem:
    def __init__(s, S, M, k=3, solver='pardiso', keep=False):
        """S: Scene; M: (corners, triangles, label: -1 water, i body)"""
        p, e, lab = M; c = p[e].mean(1); n = len(p); ic = n+np.arange(len(e)); s.S = S; s.V = V = np.r_[p, c]; T = np.concatenate([np.c_[e[:, i], e[:, (i+1) % 3], ic] for i in range(3)]); lab = np.tile(lab, 3); s.T, s.lab, s.k = T, lab, k
        N = lat(k); Lm = np.round(np.c_[1-N.sum(1), N]*k).astype(int); G = np.zeros((len(T), len(N)), int); nn = len(V); Ed = np.sort(np.concatenate([T[:, [i, (i+1) % 3]] for i in range(3)]), 1); U, inv = np.unique(Ed, axis=0, return_inverse=True); inv = inv.reshape(3, -1); ni = 0; fl = lambda i: T[:, i] > T[:, (i+1) % 3]
        for a, l in enumerate(Lm):
            z = np.flatnonzero(l)
            if len(z) == 1: G[:, a] = T[:, z[0]]
            elif len(z) == 2: i = 0 if set(z) == {0, 1} else 1 if set(z) == {1, 2} else 2; w = l[(i+1) % 3]; G[:, a] = nn+inv[i]*(k-1)+np.where(fl(i), k-w, w)-1
            else: G[:, a] = nn+len(U)*(k-1)+np.arange(len(T))+ni*len(T); ni += 1
        s.G = G; s.N = Nn = G.max()+1; s.C = np.linalg.inv(mono(k, N)[0]); a = V[T[:, 0]]; J = np.stack([V[T[:, 1]]-a, V[T[:, 2]]-a], 2); dt = J[:, 0, 0]*J[:, 1, 1]-J[:, 0, 1]*J[:, 1, 0]; Ji = np.stack([np.stack([J[:, 1, 1], -J[:, 0, 1]], 1), np.stack([-J[:, 1, 0], J[:, 0, 0]], 1)], 1)/dt[:, None, None]; s.a, s.J, s.Ji, s.dt = a, J, Ji, dt
        rig = np.array([b.rigid for b in S.bodies]+[False])[lab]; mu = np.where(rig, 0., S.mu(lab)); rho = S.rho(lab); x, w = rule(k+1); f, fx, fy = [z@s.C for z in mono(k, x)]; g = np.stack([fx, fy], 1); Q = np.linalg.qr(mono(k-1, x)[0]*np.sqrt(w)[:, None])[0]/np.sqrt(w)[:, None]; b = len(N); np_ = Q.shape[1]; X = np.zeros((Nn, 2)); X[G] = a[:, None]+np.einsum('nr,edr->end', N, J); s.X = X
        Dg = np.einsum('qrn,erd->eqdn', g, Ji); W = w[None]*dt[:, None]; a_ = np.einsum('eq,eqdn,eqfm->edfnm', W*np.where(rig, 0., mu)[:, None], Dg, Dg, optimize=True); lap = a_[:, 0, 0]+a_[:, 1, 1]+np.einsum('q,e,qn,qm->enm', w, dt*rho, f, f); Ke = np.zeros((len(T), 2*b, 2*b))
        for i in range(2):
            for j in range(2): Ke[:, i*b:(i+1)*b, j*b:(j+1)*b] = a_[:, j, i]+(lap if i == j else 0)
        gd = np.concatenate([G, G+Nn], 1); n2 = 2*Nn; I = lambda r, c: (np.repeat(r, c.shape[1], 1).ravel(), np.tile(c, (1, r.shape[1])).ravel()); add = []
        for l in S.laws:
            if l.on == 'body': q = np.flatnonzero(lab == l.body); y = a[q][:, None]+np.einsum('qr,edr->eqd', x, J[q]); R = l.rows(y.reshape(-1, 2)).reshape(len(q), len(x), 6); d = Dg[q]; f_ = np.broadcast_to(f, (len(q), *f.shape)); r = np.concatenate([R[..., 0, None]*f_+R[..., 2, None]*d[:, :, 0]+R[..., 3, None]*d[:, :, 1], R[..., 1, None]*f_+R[..., 4, None]*d[:, :, 0]+R[..., 5, None]*d[:, :, 1]], 2); Ke[q] += np.einsum('eq,eqn,eqm->enm', W[q], r, r)
            else:                                  # along the outline: sides between label body and another label
                own = lab == l.body; cnt = np.zeros(len(U), int); cnt[inv[0][own]] += 1; ot = np.zeros(len(U), int); ot[inv[0][~own]] += 1; q = np.flatnonzero(own & (cnt[inv[0]] == 1) & (ot[inv[0]] == 1)); t1, w1 = np.polynomial.legendre.leggauss(k+2); t1 = (t1+1)/2; x1 = np.c_[t1, 0*t1]; F_, Fx, Fy = [z@s.C for z in mono(k, x1)]; d = np.einsum('qrn,erd->eqdn', np.stack([Fx, Fy], 1), Ji[q]); e_ = J[q][:, :, 0]; L = np.hypot(*e_.T); y = a[q][:, None]+t1[None, :, None]*e_[:, None]; R = l.rows(y.reshape(-1, 2), np.repeat(e_/L[:, None], len(t1), 0)).reshape(len(q), len(t1), 6); f_ = np.broadcast_to(F_, (len(q), *F_.shape)); r = np.concatenate([R[..., 0, None]*f_+R[..., 2, None]*d[:, :, 0]+R[..., 3, None]*d[:, :, 1], R[..., 1, None]*f_+R[..., 4, None]*d[:, :, 0]+R[..., 5, None]*d[:, :, 1]], 2); Ke[q] += np.einsum('q,e,eqn,eqm->enm', w1/2, L, r, r); s.facelen = L.sum()
        K = sp.csr_matrix((Ke.ravel(), I(gd, gd)), (n2, n2)); live = np.flatnonzero(~rig); m = len(live)*np_; B = np.einsum('q,e,qr,eqdn->erdn', w, dt[live], Q, Dg[live], optimize=True).reshape(len(live), np_, 2*b); gp = np.arange(m).reshape(len(live), np_); B = sp.csr_matrix((B.ravel(), I(gp, gd[live])), (m, n2)); iK = np.array([0. if b_.K is None else 1/b_.K for b_ in S.bodies]+[0.])[lab[live]]; Cq = np.repeat(iK*dt[live], np_); s.live, s.np_, s.Q = live, np_, np_
        F = np.zeros((n2, len(S.loads))); xq, wq = rule(k+3); fq = mono(k, xq)[0]@s.C; y = (a[:, None]+np.einsum('qr,edr->eqd', xq, J)).reshape(-1, 2); lq = np.repeat(lab, len(xq)); s.fq, s.wq, s.yq, s.lq = fq, wq, y, lq
        for j in range(len(S.loads)): s.put(F, j, S.force(j, y, lq))
        # rigid bodies: three motions each; room walls still
        own = np.full(Nn, -1); hi = S.room
        for i, z in enumerate(S.bodies):
            if z.rigid: own[np.unique(G[lab == i])] = i
        bd = (X[:, 0] < 1e-12) | (X[:, 1] < 1e-12) | (X[:, 0] > hi[0]-1e-12) | (X[:, 1] > hi[1]-1e-12); free = np.flatnonzero((own < 0) & ~bd); nf = len(free); rr, cc, vv = [free, free+Nn], [np.arange(nf), nf+np.arange(nf)], [np.ones(nf)]*2; o = 2*nf; s.mot = {}
        for i, z in enumerate(S.bodies):
            if z.rigid: q = np.flatnonzero(own == i); r = X[q]-z.mid; one = np.ones(len(q)); rr += [q, q+Nn, q, q+Nn]; cc += [one*o, one*(o+1), one*(o+2), one*(o+2)]; vv += [one, one, -r[:, 1], r[:, 0]]; s.mot[i] = o; o += 3
        R = s.R = sp.csr_matrix((np.concatenate(vv), (np.concatenate(rr).astype(int), np.concatenate(cc).astype(int))), (n2, o)); s.K, s.B, s.Cq = K, B, Cq
        A, D = (R.T@K@R).tocsr(), (B@R).tocsr(); s.d1 = d1 = 1/np.sqrt(A.diagonal()); s.d2 = d2 = 1/np.sqrt(np.maximum(np.asarray(D.power(2)@(d1**2)).ravel(), 1e-300)); s.A0 = sp.bmat([[sp.diags(d1)@A@sp.diags(d1), sp.diags(d1)@D.T@sp.diags(d2)], [sp.diags(d2)@D@sp.diags(d1), sp.diags(-Cq*d2*d2)]]).tocsr(); n_ = s.A0.shape[0]; s.n1 = o; Z = s.A0+sp.diags(np.r_[np.zeros(o), np.full(m, -DEL)]); Z = Z.tocsr(); Z.sort_indices()
        if solver == 'lu':
            import scipy.sparse.linalg as sl; e1 = np.zeros(n_); e1[o] = -DEL; lu = sl.splu((s.A0+sp.diags(e1)).tocsc(), permc_spec='COLAMD', diag_pivot_thresh=.1); s.fs = lu.solve
        else:
            import pypardiso; ps = pypardiso.PyPardisoSolver(mtype=11); s.Z, s.ps = Z, ps; s.fs = lambda b_: ps.solve(Z, b_)
        s.F = F; s.u = s.solve(F); s.P = F.T@s.u; s.P = (s.P+s.P.T)/2; s.nt = len(T); s.dv = 0.
        if not keep and solver != 'lu': s.ps.free_memory(everything=True); s.Z = None
    def put(s, F, j, v):
        nq = len(s.wq); v = v.reshape(len(s.T), nq, 2); r = np.einsum('q,e,eqd,qn->edn', s.wq, s.dt, v, s.fq, optimize=True)
        for d in range(2): F[:, j] += np.bincount((s.G+d*s.N).ravel(), r[:, d].ravel(), 2*s.N)
    def solve(s, F):
        b = np.r_[s.d1[:, None]*(s.R.T@F), np.zeros((len(s.d2), F.shape[1]))]; z = s.fs(b); old = 9e9
        for s.it in range(1, 40):
            dz = s.fs(b-s.A0@z); z = z+dz; s.last = float((abs(dz[:s.n1]).max(0)/np.maximum(abs(z[:s.n1]).max(0), 1e-300)).max())
            if s.last < 1e-10 or (s.it > 5 and s.last > .5*old): break
            old = s.last
        if not s.last < 1e-8:                      # correction did not settle (flat films under 1e-4): the same factor as helper of a minimal-residual search, twice
            for _ in (0, 1): z = z+s.search(b-s.A0@z); w = s.search(b-s.A0@z); z = z+w; s.last = float((abs(w[:s.n1]).max(0)/np.maximum(abs(z[:s.n1]).max(0), 1e-300)).max())
        s.p = s.d2[:, None]*z[s.n1:]; return s.R@(s.d1[:, None]*z[:s.n1])
    def search(s, B, m=60):                        # GMRES, one right side after another
        X = np.zeros_like(B)
        for j in range(B.shape[1]):
            be = np.linalg.norm(B[:, j])
            if be == 0: continue
            V = np.zeros((m+1, len(B))); Z = np.zeros((m, len(B))); H = np.zeros((m+1, m)); V[0] = B[:, j]/be
            for k in range(m):
                Z[k] = s.fs(V[k][:, None])[:, 0]; q = s.A0@Z[k]
                for _ in (0, 1): h = V[:k+1]@q; q = q-h@V[:k+1]; H[:k+1, k] += h
                H[k+1, k] = np.linalg.norm(q); V[k+1] = q/max(H[k+1, k], 1e-300); e = np.zeros(k+2); e[0] = be; y, *_ = np.linalg.lstsq(H[:k+2, :k+1], e, rcond=None); r = np.linalg.norm(e-H[:k+2, :k+1]@y)/be
                if r < 1e-13: break
            X[:, j] = y@Z[:k+1]
        return X
    def at(s, x, u=None):                          # speeds (points, 2, loads)
        u = s.u if u is None else u; x = np.atleast_2d(x); _, c = cKDTree(s.V[s.T].mean(1)).query(x, min(60, len(s.T))); r = np.einsum('pcij,pcj->pci', s.Ji[c], x[:, None]-s.a[c]); q = np.minimum(r.min(2), 1-r.sum(2)); j = q.argmax(1); i = np.arange(len(x)); e = c[i, j]; f = mono(s.k, r[i, j])[0]@s.C; return np.stack([np.einsum('pn,pnl->pl', f, u[s.G[e]+d*s.N]) for d in (0, 1)], 1)
