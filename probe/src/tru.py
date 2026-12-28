"""own reference for plane flow round rigid bodies: fitted triangles (mesh rule borrowed), quadratic speed, linear pressure, only the fluid is meshed; many right-hand sides.
columns: unit motions of each body (x, y, spin), then the old flow w. stress = 2 D(u), density/step a"""
import math, numpy as np, scipy.sparse as sp, mref, mscene as ms
from scipy.spatial import cKDTree
from pypardiso import PyPardisoSolver
WQ, LAM, N, DN = mref.WQ, mref.LAM, mref.N, mref.DN
class T:
    def __init__(s, room, B, ref, a=0., q=1., w=None):
        room = np.array(room, float); B = [np.array(b, float) for b in B]; s.B, s.ref, s.room = B, np.array(ref, float), room; nb = len(B)
        P, E, tag = mref.mesh(dict(room=room.tolist(), bodies=[dict(poly=b.tolist(), mat=ms.mat(None)) for b in B], a=a, fluid=ms.mat(1.)), q); E = E[tag == 0]; u, E = np.unique(E, return_inverse=True); P = P[u]; E = E.reshape(-1, 3); s.P, s.E = P, E; n = len(P)
        ed = np.sort(np.concatenate([E[:, [1, 2]], E[:, [2, 0]], E[:, [0, 1]]]), 1); ed, inv = np.unique(ed, axis=0, return_inverse=True); D = s.D = np.hstack([E, n+inv.reshape(3, -1).T]); Y = np.vstack([P, P[ed].mean(1)]); nv = s.nv = len(Y); e = P[E]; J = np.stack([e[:, 1]-e[:, 0], e[:, 2]-e[:, 0]], 2); Ji = np.linalg.inv(J); s.g = g = np.stack([-Ji.sum(1), Ji[:, 0], Ji[:, 1]], 1); G = np.einsum('qab,tbd->tqad', DN, g); W = abs(np.linalg.det(J))[:, None]/2*WQ; X = np.einsum('qa,tad->tqd', LAM, e)
        x, y = G[..., 0], G[..., 1]; op = lambda p, r: np.einsum('tq,tqa,tqb->tab', W, p, r, optimize=True); M = np.einsum('tq,qa,qb->tab', a*W, N, N, optimize=True); xx, yy, yx = op(x, x), op(y, y), op(y, x); r = np.repeat(D, 6, 1).ravel(); c = np.tile(D, (1, 6)).ravel()
        A = sp.csr_matrix((np.concatenate([(2*xx+yy+M).ravel(), yx.ravel(), yx.transpose(0, 2, 1).ravel(), (2*yy+xx+M).ravel()]), (np.r_[r, r, r+nv, r+nv], np.r_[c, c+nv, c, c+nv])), (2*nv, 2*nv)); r = np.repeat(E, 6, 1).ravel(); c = np.tile(D, (1, 3)).ravel(); Bd = sp.csr_matrix((np.concatenate([np.einsum('tq,qa,tqb->tab', W, LAM, z, optimize=True).ravel() for z in (x, y)]), (np.r_[r, r], np.r_[c, c+nv])), (n, 2*nv))
        own = np.full(nv, -1); own0 = [ms.segd(Y, p) < 1e-9 for p in [room]+B]
        for k, o in enumerate(own0): own[o] = k
        H = np.zeros((2*nv, 3*nb))
        for b in range(nb): i = np.flatnonzero(own == b+1); H[i, 3*b] = 1; H[i+nv, 3*b+1] = 1; H[i, 3*b+2] = -(Y[i, 1]-s.ref[b][1]); H[i+nv, 3*b+2] = Y[i, 0]-s.ref[b][0]
        m = 3*nb+1; U = np.zeros((2*nv, m)); U[:, :-1] = H; f = np.zeros((2*nv, m)); s.c0 = 0.
        if w is not None and a:
            vo = w(X.reshape(-1, 2)).reshape(*W.shape, 2); s.c0 = .5*a*float((W[..., None]*vo**2).sum())
            for d in (0, 1): np.add.at(f[:, -1], D+d*nv, np.einsum('tq,tq,qa->ta', vo[..., d], a*W, N))
        i = np.flatnonzero(np.tile(own < 0, 2)); d = 1/np.sqrt(A.diagonal()[i]); S = sp.diags(d); Af = S@A[i][:, i]@S; Bf = Bd[:, i]@S; t = 1/np.sqrt(np.asarray(Bf.multiply(Bf).sum(1)).ravel()); Bf = sp.diags(t)@Bf; K0 = sp.bmat([[Af, Bf.T], [Bf, None]], format='csr'); K = sp.bmat([[Af, Bf.T], [Bf, -1e-10*sp.eye(n)]], format='csr'); K.sort_indices(); b = np.vstack([d[:, None]*(f-A@U)[i], -t[:, None]*(Bd@U)]); lu = PyPardisoSolver(mtype=11); lu.factorize(K); z = lu.solve(K, np.asfortranarray(b)).reshape(b.shape)
        for _ in range(4): r = b-K0@z; r[len(i):] -= 0; z += lu.solve(K, np.asfortranarray(r)).reshape(b.shape)
        r = b-K0@z; s.res = float(abs(r[:len(i)]).max()/abs(b).max()); lu.free_memory(everything=True); U[i] += d[:, None]*z[:len(i)]; p = t[:, None]*z[len(i):]; s.U = U; s.F = H.T@(A@U+Bd.T@p-f); s.R = s.F[:, :-1]; s.f0 = s.F[:, -1]; s.tri = len(E); s.a = a
    def at(s, X):
        """(points, columns, 2) in the fluid; nearest triangle if a point falls just outside"""
        X = np.asarray(X, float); e = s.P[s.E]
        if not hasattr(s, 'tree'): s.tree = cKDTree(e.mean(1))
        o = np.zeros((len(X), s.U.shape[1], 2)); U = s.U.reshape(2, s.nv, -1); todo = np.arange(len(X))
        for k in (6, 30, 200, 2000):
            k = min(k, len(e)); nx = []
            for q in np.array_split(todo, len(todo)*k//200000+1):
                I = s.tree.query(X[q], k)[1].reshape(len(q), -1); l = np.einsum('nkab,nkb->nka', s.g[I][:, :, 1:], X[q][:, None]-e[I][:, :, 0]); l = np.concatenate([1-l.sum(2, keepdims=True), l], 2); b = l.min(2); j = b.argmax(1); r = np.arange(len(q)); ok = (b[r, j] > -1e-9) | (k == min(2000, len(e))); M = mref.p2(l[r, j][ok]); o[q[ok]] = np.einsum('dnaj,na->njd', U[:, s.D[I[r, j][ok]]], M); nx.append(q[~ok])
            todo = np.concatenate(nx)
            if not len(todo): break
        return o
    def flow(s, q):
        """q: speeds of the bodies -> function of points, bodies filled with their own motion, 0 outside the room"""
        q = np.asarray(q, float).ravel(); c = np.r_[q, 1.]
        def f(X):
            X = np.asarray(X, float); o = np.zeros((len(X), 2)); todo = ms.inpoly(X, s.room)
            for b, p in enumerate(s.B): i = ms.inpoly(X, p); y = X[i]-s.ref[b]; o[i] = np.stack([q[3*b]-q[3*b+2]*y[:, 1], q[3*b+1]+q[3*b+2]*y[:, 0]], 1); todo &= ~i
            if todo.any(): o[todo] = np.einsum('njd,j->nd', s.at(X[todo]), c)
            return o
        return f
if __name__ == '__main__':
    import sys
    from scipy.special import iv, kv
    out = open(sys.argv[1], 'a') if len(sys.argv) > 1 else sys.stdout
    r1, r2 = .7, 2.
    def ring(r, n=720): t = 2*np.pi*(np.arange(n)+.5)/n; r = r/math.sqrt(math.sin(2*math.pi/n)/(2*math.pi/n)); return np.stack([r*np.cos(t), r*np.sin(t)], 1)
    for a in (0., 1000.):
        k = math.sqrt(a)
        # spin: u_t = A r + B / r, or A I1 + B K1; torque on fluid = -2 pi r1^2 (du/dr - u/r). push: psi = f(r) sin, f = A r + B/r + C (r ln r or K1) + D (r^3 or I1)
        if a == 0: tq = 4*math.pi*r1**2*r2**2/(r2**2-r1**2); dr = 4*math.pi/(math.log(r2/r1)-(r2**2-r1**2)/(r2**2+r1**2))
        else:
            I = lambda n, r: iv(n, k*r)/iv(1, k*r2); Kk = lambda n, r: kv(n, k*r)/kv(1, k*r1); A, B = np.linalg.solve([[I(1, r1), Kk(1, r1)], [I(1, r2), Kk(1, r2)]], [r1, 0]); du = A*(k*I(0, r1)-I(1, r1)/r1)+B*(-k*Kk(0, r1)-Kk(1, r1)/r1); tq = -2*math.pi*r1**2*(du-1.)
            F = lambda r: [r, 1/r, Kk(1, r), I(1, r)]; dF = lambda r: [1, -1/r**2, -k*Kk(0, r)-Kk(1, r)/r, k*I(0, r)-I(1, r)/r]; c = np.linalg.solve([F(r1), dF(r1), F(r2), dF(r2)], [r1, 1, 0, 0])
            # pressure from the harmonic part: grad p = -a curl(psi_h); force on fluid by the disc = -int(stress.n) with n into the fluid
            # psi_h = (A r + B/r) sin t -> u_h = (A, 0) + dipole; p = -a (A r - B / r) cos t; viscous part from f
            f2 = c[2]*(k*k*Kk(1, r1)+k*Kk(0, r1)/r1+2*Kk(1, r1)/r1**2)+c[3]*(k*k*I(1, r1)-k*I(0, r1)/r1+2*I(1, r1)/r1**2)+2*c[1]/r1**3   # f''
            p = -a*(c[0]*r1-c[1]/r1); om = -(f2+1/r1-1/r1)        # on a no-slip rigid wall in pure translation: traction = -p n + omega x n part, omega = -(f'' + f'/r - f/r^2) sin t
            dr = math.pi*r1*(p-f2)
        for q in (1., .6):
            t = T(ring(r2), [ring(r1)], [[0, 0]], a, q); print(dict(case='ring', a=a, q=q, tri=t.tri, res=t.res, torque_err=100*(t.R[2, 2]/tq-1), drag_err=100*(t.R[0, 0]/dr-1), asym=float(abs(t.R-t.R.T).max()/abs(t.R).max())), file=out, flush=True)
            if a: s0 = T(ring(r2), [ring(r1)], [[0, 0]], 0., q); s1 = T(ring(r2), [ring(r1)], [[0, 0]], a, q, s0.flow([1., 0, 1.])); F = s1.F@np.r_[1., 0, 1., 1]; print(dict(case='steady old flow: slow forces back', err=[100*(F[0]/s0.R[0, 0]-1), 100*(F[2]/s0.R[2, 2]-1)]), file=out, flush=True)
