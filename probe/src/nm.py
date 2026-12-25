"""Plane slow flow and inertia on a square lattice, walls not fitted: matrix weight W and matrix lifts.
kinds: P  W = w I, lift_b = h Phi_b w I.
       Q  W = w I + (w^2 - w) D, lift_b = (Phi_b / Phi) (I - W);  D the direction matrix 2 N N' / (1 + |N|^4), N = grad (1 / Phi)
       B  every share: s_i I + (b_i - s_i) D, b_i = H(s_i) / sum H, H = t^2 (3 - 2 t), i = lattice and bodies
       C  as B with b_i = s_i (1 + g_i - sum_c s_c^2), sums over bodies, g = s for bodies, 0 for the lattice
       S  as C with D = g(q) N N' / q, q = |N|^2, g = 1 - (1 - q)^2 / (1 + q^3): full off outward corners too (diagnosis only)
       c  as C with the unit direction N / |N|
       Z  the rule of the page under attack: T = 1 + sum_b (h I_b + h^2 v_b v_b'), v_b = grad log I_b, W = T^-1, lift_b = W (h I_b + h^2 v_b v_b')
       Y  as Z with v_b v_b' replaced by |grad I_b| n n' (n the direction of grad I_b): the same at a wall, but it fades with the body's size
       n  as Q with the unit direction;  R  as Q with D = N N'"""
import numpy as np, numba as nb, scipy.sparse as sp, scipy.sparse.linalg as sl
from geo import *
from lat import *

def rigid(b, kinds):
    out = []
    for k in kinds:
        if k == 'x': out.append(((1., 0.), 0.))
        elif k == 'y': out.append(((0., 1.), 0.))
        else: out.append(((0., 0.), 1.))
    return [(np.array(u), r, np.array(b.c if not hasattr(b, 'ref') else b.ref, float)) for u, r in out]

class Fun:
    def __init__(s, h, bodies, mod, kind, mask=None): s.h, s.b, s.mod, s.kind, s.mask = h, bodies, mod, kind, mask
    def ruleZ(s, X):
        n = len(X); h = s.h; J = [jet2(b, X) for b in s.b]
        if s.mask: m = s.mask(X); J = [tuple((a.T*q).T for a in j) for j, q in zip(J, m)]
        I = np.eye(2); a = 1+h*sum(j[0] for j in J); da = h*sum(j[1] for j in J); S = []; dS = []; V = []; dV = []; Y = a[:, None, None]*I; dY = I[None, :, :, None]*da[:, None, None, :]
        for P, G, H in J:
            Q = np.where(P > 0, P, 1); v = G/Q[:, None]; dv = np.stack([np.stack([H[:, 0], H[:, 1]], 1), np.stack([H[:, 1], H[:, 2]], 1)], 1)/Q[:, None, None]-v[:, :, None]*v[:, None, :]
            if s.kind == 'Y':
                dG = dv*Q[:, None, None]+G[:, :, None]*v[:, None, :]; g = np.maximum(np.hypot(G[:, 0], G[:, 1]), 1e-300); dg = np.einsum('ni,nik->nk', G, dG)/g[:, None]
                v = G/np.sqrt(g)[:, None]; dv = dG/np.sqrt(g)[:, None, None]-.5*(G/g[:, None]**1.5)[:, :, None]*dg[:, None, :]
            sq = lambda v, dv: (v[:, :, None]*v[:, None, :], v[:, :, None, None]*dv[:, None]+v[:, None, :, None]*dv[:, :, None])
            q, dq = sq(v, dv); S.append(h*P[:, None, None]*I+h*h*q); dS.append(h*I[None, :, :, None]*G[:, None, None, :]+h*h*dq); V.append(v); dV.append(dv)
            p = np.stack([-v[:, 1], v[:, 0]], 1); dp = np.stack([-dv[:, 1], dv[:, 0]], 1); q, dq = sq(p, dp); Y += h*h*q; dY += h*h*dq
        t = sum((v*v).sum(1) for v in V); dt = 2*sum(np.einsum('ni,nik->nk', v, dv) for v, dv in zip(V, dV)); det = a*a+a*h*h*t; dd = (2*a+h*h*t)[:, None]*da+(a*h*h)[:, None]*dt
        for i in range(len(V)):
            for j in range(i):
                x = V[i][:, 0]*V[j][:, 1]-V[i][:, 1]*V[j][:, 0]; dx = dV[i][:, 0]*V[j][:, 1:2]+V[i][:, :1]*dV[j][:, 1]-dV[i][:, 1]*V[j][:, :1]-V[i][:, 1:2]*dV[j][:, 0]; det += h**4*x*x; dd += (2*h**4*x)[:, None]*dx
        W = Y/det[:, None, None]; dW = dY/det[:, None, None, None]-W[:, :, :, None]*(dd/det[:, None])[:, None, None, :]
        return W, dW, [W@q for q in S], [np.einsum('nijk,njl->nilk', dW, q)+np.einsum('nij,njlk->nilk', W, dq) for q, dq in zip(S, dS)]
    def __call__(s, X):
        if s.kind in 'ZY':
            W, dW, A, dA = s.ruleZ(X); mat = lambda i: (A[i-1], dA[i-1]); return s.lifts(X, W, dW, mat)
        n = len(X); h = s.h; J = [jet(b, X) for b in s.b]
        if s.mask: m = s.mask(X); J = [tuple((a.T*q).T for a in j) for j, q in zip(J, m)]
        P = sum(j[0] for j in J); G = sum(j[1] for j in J); H = sum(j[2] for j in J)
        w = 1/(1+h*P); dw = -(h*w*w)[:, None]*G; I = np.eye(2)
        D = np.zeros((n, 2, 2)); dD = np.zeros((n, 2, 2, 2))      # dD[:, i, j, k] = d_k D_ij
        if s.kind != 'P':
            Hm = np.stack([np.stack([H[:, 0], H[:, 1]], 1), np.stack([H[:, 1], H[:, 2]], 1)], 1)
            N = -G/(P**2)[:, None]; dN = -Hm/(P**2)[:, None, None]+(2/P**3)[:, None, None]*G[:, :, None]*G[:, None, :]
            q = (N*N).sum(1); dq = 2*np.einsum('ni,nik->nk', N, dN); NN = N[:, :, None]*N[:, None, :]
            dNN = N[:, :, None, None]*dN[:, None, :, :]+N[:, None, :, None]*dN[:, :, None, :]
            if s.kind in 'QBC': f = 2/(1+q*q); df = -4*q/(1+q*q)**2
            elif s.kind == 'S': u = 1+q**3; f = (2-q+q*q)/u; df = (2*q-1)/u-(2-q+q*q)*3*q*q/u**2
            elif s.kind in 'nc': f = 1/q; df = -1/q**2
            else: f = np.ones(n); df = 0*q
            D = f[:, None, None]*NN; dD = f[:, None, None, None]*dNN+(df[:, None]*dq)[:, None, None, :]*NN[:, :, :, None]
        sh = [w]+[h*j[0]*w for j in J]; ds = [dw]+[(h*w)[:, None]*j[1]+(h*j[0])[:, None]*dw for j in J]
        if s.kind == 'B':
            Hh = [t*t*(3-2*t) for t in sh]; dH = [(6*t*(1-t))[:, None]*d for t, d in zip(sh, ds)]; S = sum(Hh); dS = sum(dH)
            be = [a/S for a in Hh]; db = [d/S[:, None]-(a/S**2)[:, None]*dS for a, d in zip(Hh, dH)]
        elif s.kind in 'CcS':
            S = 1-sum(t*t for t in sh[1:]); dS = -2*sum(t[:, None]*d for t, d in zip(sh[1:], ds[1:])); be = [sh[0]*S]; db = [ds[0]*S[:, None]+sh[0][:, None]*dS]
            for t, d in zip(sh[1:], ds[1:]): be.append(t*(S+t)); db.append(d*(S+2*t)[:, None]+t[:, None]*dS)
        elif s.kind == 'P': be, db = sh, ds
        else:
            b0 = w*w; d0 = 2*w[:, None]*dw; be = [b0]; db = [d0]
            for t, d in zip(sh[1:], ds[1:]):                       # (Phi_b / Phi) (1 - w^2) = share (1 + w)
                be.append(t*(1+w)); db.append(d*(1+w)[:, None]+t[:, None]*dw)
        def mat(i):
            c = be[i]-sh[i]; dc = db[i]-ds[i]
            return sh[i][:, None, None]*I+c[:, None, None]*D, I[None, :, :, None]*ds[i][:, None, None, :]+D[:, :, :, None]*dc[:, None, None, :]+c[:, None, None, None]*dD
        return s.lifts(X, *mat(0), mat)
    def lifts(s, X, W, dW, mat):
        n = len(X); L = []; dL = []
        for i, M in enumerate(s.mod):
            if not M: continue
            A, dA = mat(i+1)
            for u, r, c in M:
                U = np.broadcast_to(u, (n, 2)).copy(); U[:, 0] -= r*(X[:, 1]-c[1]); U[:, 1] += r*(X[:, 0]-c[0]); dU = np.array([[0, -r], [r, 0]])
                L.append(np.einsum('nij,nj->ni', A, U)); dL.append(np.einsum('nijk,nj->nik', dA, U)+A@dU)
        z = np.zeros
        return W, dW, (np.stack(L, 2) if L else z((n, 2, 0))), (np.stack(dL, 3) if dL else z((n, 2, 2, 0)))

@nb.njit(cache=True)
def element(n, g, W, dW, L, dL, wt, pc, npc, Q):
    nm = L.shape[2]; m = 18+nm; A = np.zeros((npc, m, m)); M = np.zeros((npc, m, m)); B = np.zeros((npc, 3, m)); e = np.empty((3, m)); v = np.empty((2, m)); S = 0.
    for k in range(len(wt)):
        p = pc[k]; w = wt[k]
        for c in range(2):
            for i in range(9):
                j = 9*c+i; a = W[k, 0, c]; b = W[k, 1, c]; N = n[k, i]; gx = g[k, i, 0]; gy = g[k, i, 1]
                v[0, j] = N*a; v[1, j] = N*b
                e[0, j] = gx*a+N*dW[k, 0, c, 0]; e[1, j] = gy*b+N*dW[k, 1, c, 1]
                e[2, j] = gy*a+N*dW[k, 0, c, 1]+gx*b+N*dW[k, 1, c, 0]
        for i in range(nm):
            v[0, 18+i] = L[k, 0, i]; v[1, 18+i] = L[k, 1, i]
            e[0, 18+i] = dL[k, 0, 0, i]; e[1, 18+i] = dL[k, 1, 1, i]; e[2, 18+i] = dL[k, 0, 1, i]+dL[k, 1, 0, i]
        for i in range(m):
            a, b, c, r, s = 2*w*e[0, i], 2*w*e[1, i], w*e[2, i], w*v[0, i], w*v[1, i]; d = w*(e[0, i]+e[1, i])
            for j in range(i+1):
                A[p, i, j] += a*e[0, j]+b*e[1, j]+c*e[2, j]; M[p, i, j] += r*v[0, j]+s*v[1, j]
            for j in range(3): B[p, j, i] += d*Q[k, j]
    for p in range(npc):
        for i in range(m):
            for j in range(i): A[p, j, i] = A[p, i, j]; M[p, j, i] = M[p, i, j]
    return A, M, B

class Sys:
    def __init__(s, tree, bodies, mod, kind='Q', old=(), ng=6, split=True, hw=None, mask=None):
        s.tree, s.bodies = tree, bodies; s.fun = Fun(hw or tree.h, bodies, mod, kind, mask)
        s.X, s.W, s.a = X, wt, a = points(tree, bodies, old, None, ng)
        s.pc, s.off, s.wet = pieces(tree, bodies, X, a, split); npc = s.off[-1]; s.area = np.bincount(s.pc, wt, npc); s.has = has = s.area > 0
        s.WL = W, dW, L, dL = s.fun(X); n, g = s.basis(X, a); s.n = n; H = tree.H[a]
        cx = np.stack([np.bincount(s.pc, wt*X[:, i], npc)/np.where(has, s.area, 1) for i in (0, 1)], 1); Q = np.column_stack([np.ones(len(X)), (X-cx[s.pc])/H[:, None]])
        for i in (1, 2):                                          # to unit size on the piece, for rounding only
            z = np.zeros(npc); np.maximum.at(z, s.pc, np.abs(Q[:, i])); Q[:, i] /= z[s.pc]
        A, M, B = element(n, g, W, dW, L, dL, wt, s.pc, npc, Q)
        P1 = build_dofs(tree, s.off, has, s.wet); s.nd = P1.shape[1]; s.nm = L.shape[2]; m = 18+s.nm; C = P1.tocoo(); p, q = C.row//9, C.row % 9
        I = np.concatenate([p*m+q, p*m+9+q]+[np.arange(npc)*m+18+k for k in range(s.nm)]); J = np.concatenate([C.col, C.col+s.nd]+[np.full(npc, 2*s.nd+k) for k in range(s.nm)])
        s.T = T = sp.csr_matrix((np.concatenate([C.data, C.data, np.ones(npc*s.nm)]), (I, J)), (npc*m, 2*s.nd+s.nm)); s.unk = 2*s.nd
        blk = lambda Z: sp.bsr_matrix((Z, np.arange(npc), np.arange(npc+1)), (npc*Z.shape[1], npc*Z.shape[2]))
        s.A = (T.T@blk(A)@T).tocsr(); s.M = (T.T@blk(M)@T).tocsr(); s.B = (blk(B)@T).tocsr()
    def basis(s, X, a):
        H = s.tree.H[a]; t = (X-s.tree.X[a])/H[:, None]; (fx, dx), (fy, dy) = q2(t[:, 0]), q2(t[:, 1])
        o = lambda u, v: (v[:, :, None]*u[:, None, :]).reshape(-1, 9)
        return o(fx, fy), np.stack([o(dx, fy)/H[:, None], o(fx, dy)/H[:, None]], 2)
    def vel(s, full):
        """velocity at the points"""
        c = (s.T@full).reshape(-1, 18+s.nm)[s.pc]; W, _, L, _ = s.WL; return _vel(s.n, W, L, c)
    def moment(s, u):
        """int u . (every function)"""
        npc = s.off[-1]; W, _, L, _ = s.WL; return s.T.T@_mom(s.n, W, L, u*s.W[:, None], s.pc, npc).ravel()
    def solver(s, c=0.):
        """A + c M under the rows; rows of a piece made orthonormal in the scaled unknowns"""
        n = s.unk; K = (s.A+c*s.M).tocsr() if c else s.A; d = 1/np.sqrt(np.maximum(K.diagonal()[:n], 1e-300)); s.d, s.K = d, K
        B = s.B; R = []; Bd = (B[:, :n]@sp.diags(d)).tocsr(); I = []; J = []; V = []; nr = 0; s.cond = []
        for p in np.where(s.has)[0]:
            Z = Bd[3*p:3*p+3]; col = np.unique(Z.indices); Y = Z[:, col].toarray(); sc = 1/np.maximum(np.abs(Y).max(1), 1e-300); U, S, Vt = np.linalg.svd(sc[:, None]*Y, full_matrices=False)
            s.cond.append((S[-1]/S[0], *(1/sc))); T3 = (U.T*sc)/S[:, None]
            for i in range(3):
                for j in range(3): I.append(nr+i); J.append(3*p+j); V.append(T3[i, j])
            nr += 3
        s.R = sp.csr_matrix((V, (I, J)), (nr, B.shape[0])); s.BB = (s.R@B).tocsr(); Bn = s.BB[:, :n]@sp.diags(d); Dg = sp.diags(d)
        s.Kn = (Dg@K[:n, :n]@Dg).tocsr(); s.Bn = Bn.tocsr(); s.lu = sl.splu(sp.bmat([[s.Kn, Bn.T], [Bn, -1e-13*sp.eye(nr)]], format='csc'), permc_spec='COLAMD', options=dict(SymmetricMode=False)); s.nr = nr
        return s
    def solve(s, q, r=None):
        """unknowns for motions q (nm, k) and load r: full vector, forces, residual"""
        n = s.unk; q = np.asarray(q, float); one = q.ndim == 1; q = q.reshape(s.nm, -1); r = np.zeros((n+s.nm, 1)) if r is None else r.reshape(-1, 1)
        b = np.vstack([s.d[:, None]*(r[:n]-s.K[:n, n:]@q), -(s.BB[:, n:]@q)]); mul = lambda z: np.vstack([s.Kn@z[:n]+s.Bn.T@z[n:], s.Bn@z[:n]])
        z = s.lu.solve(b)
        for _ in range(3): z += s.lu.solve(b-mul(z))
        s.res = np.abs(b-mul(z)).max()/max(np.abs(b).max(), 1e-300); full = np.vstack([s.d[:, None]*z[:n], q]); F = s.K[n:]@full+s.BB[:, n:].T@z[n:]-r[n:]; s.p = z[n:]
        return (full[:, 0], F[:, 0]) if one else (full, F)
    def resist(s): s.solver(); f, F = s.solve(np.eye(s.nm)); return F
    def read(s, X, a, full):
        """a stored field anywhere in its fluid"""
        W, _, L, _ = s.fun(X); n, _ = s.basis(X, a); return _vel(n, W, L, (s.T@full).reshape(-1, 18+s.nm)[pieces(s.tree, s.bodies, X, a)[0]])
@nb.njit(cache=True)
def _vel(n, W, L, c):
    u = np.zeros((len(n), 2))
    for k in range(len(n)):
        a = 0.; b = 0.
        for i in range(9): a += n[k, i]*c[k, i]; b += n[k, i]*c[k, 9+i]
        for j in range(2):
            u[k, j] = W[k, j, 0]*a+W[k, j, 1]*b
            for i in range(L.shape[2]): u[k, j] += L[k, j, i]*c[k, 18+i]
    return u
@nb.njit(cache=True)
def _mom(n, W, L, u, pc, npc):
    R = np.zeros((npc, 18+L.shape[2]))
    for k in range(len(n)):
        p = pc[k]
        for c in range(2):
            z = W[k, 0, c]*u[k, 0]+W[k, 1, c]*u[k, 1]
            for i in range(9): R[p, 9*c+i] += n[k, i]*z
        for i in range(L.shape[2]): R[p, 18+i] += L[k, 0, i]*u[k, 0]+L[k, 1, i]*u[k, 1]
    return R
def oldfield(S, full, X, vel):
    """the last step's field at X: its own value in its fluid, the solid's velocity where a solid was"""
    C, E = pack(S.bodies); sol = whichsolid(X, C, E); U = np.zeros((len(X), 2)); f = sol < 0; a = S.tree.find(X); U[f] = S.read(X[f], a[f], full)
    for b in range(len(S.bodies)):
        k = sol == b
        if k.any(): U[k] = vel[b](X[k])
    return U
