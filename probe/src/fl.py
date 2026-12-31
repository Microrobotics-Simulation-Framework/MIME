"""E5, E6, E8: Stokes flows with a known answer, three potentials of split cubics, u = curl A, energy 2 D(u):D(u), exact sums.
Truth: push f at the point c (a Stokeslet), outside the box ('smooth') or inside a told cube ('cube': force on the cube = f exactly)."""
import numpy as np, sys, time, json
import scipy.sparse as sp, scipy.linalg as la
from wfj import *
try: from pypardiso import PyPardisoSolver
except Exception: PyPardisoSolver = None
class Push:
    def __init__(s, f, c): s.f, s.c = np.array(f, float), np.array(c, float)
    def A(s, x):
        y = x - s.c; r = np.linalg.norm(y, axis=-1)[..., None]; return np.cross(s.f, y)/r/8/np.pi
    def dA(s, x):
        y = x - s.c; r = np.linalg.norm(y, axis=-1)[..., None, None]; K = np.einsum('ikj,k->ij', EPS, s.f)     # (f x y)_i = K_ij y_j
        return (K/r - (y@K.T)[..., :, None]*y[..., None, :]/r**3)/8/np.pi
    def u(s, x):
        y = x - s.c; r = np.linalg.norm(y, axis=-1)[..., None]; return (s.f/r + y*(y@s.f)[..., None]/r**3)/8/np.pi
    def G(s, x):
        y = x - s.c; r = np.linalg.norm(y, axis=-1)[..., None, None]; q = (y@s.f)[..., None, None]; Y = y[..., :, None]*y[..., None, :]
        return (-s.f[:, None]*y[..., None, :]/r**3 + np.eye(3)*q/r**3 + y[..., :, None]*s.f/r**3 - 3*Y*q/r**5)/8/np.pi
class Wall:
    """slow flow at rest on z=0: stream function z sin(kz) exp(k x'), x' turned in the plane"""
    def __init__(s, k=2., a=.4): s.k, s.d, s.n = k, np.array([np.cos(a), np.sin(a), 0]), np.array([np.sin(a), -np.cos(a), 0.])
    def ps(s, x):
        k, z = s.k, x[..., 2]; e = np.exp(k*(x@s.d)); f = [z*np.sin(k*z), np.sin(k*z) + k*z*np.cos(k*z), 2*k*np.cos(k*z) - k*k*z*np.sin(k*z)]; E = np.eye(3)[2]
        g = (e*k*f[0])[..., None]*s.d + (e*f[1])[..., None]*E; o = lambda a, b: a[:, None]*b; h = (e*k*k*f[0])[..., None, None]*o(s.d, s.d) + (e*k*f[1])[..., None, None]*(o(s.d, E) + o(E, s.d)) + (e*f[2])[..., None, None]*o(E, E); return e*f[0], g, h
    def A(s, x): return s.ps(x)[0][..., None]*s.n
    def dA(s, x): return s.n[:, None]*s.ps(x)[1][..., None, :]
    def u(s, x): return np.cross(s.ps(x)[1], s.n)
    def G(s, x): return np.einsum('ijk,...jl,k->...il', EPS, s.ps(x)[2], s.n)
import os; PACK = float(os.environ.get('PACK', 1))
CUR = EPS                                                   # u_i = CUR[i,j,k] d_j A_k
def grads(he):
    """second slopes (...,k,j,l) of scalar functions -> d_l u_i for A = (function) e_c: (..., k, c, i, l)"""
    return np.einsum('ijc,...kjl->...kcil', CUR, he)
def assemble(M, deg=2, chunk=100):
    L, w = rule(deg); r, c, v = [], [], []
    for t in range(0, len(M.T), chunk):
        sl = slice(t, t + chunk); he = M.tab(L, sl)[3]; g = grads(he); nt = len(he); W = M.vol[sl][:, :, None]*w
        S = (g + g.swapaxes(-1, -2))/2; S = S.transpose(0, 3, 4, 1, 2, 5, 6).reshape(nt, 84, -1, 9); WW = np.sqrt(2*W).reshape(nt, 1, -1, 1)
        S = (S*WW).reshape(nt, 84, -1); K = S@S.transpose(0, 2, 1); I = (3*M.I[sl][:, :, None] + np.arange(3)).reshape(nt, 84)
        r.append(np.repeat(I, 84, 1).ravel()); c.append(np.tile(I, (1, 84)).ravel()); v.append(K.ravel())
    return sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), (3*M.nd,)*2)
def solve(K, b, tol=0):
    d = 1/np.sqrt(K.diagonal()); K = sp.diags(d)@K@sp.diags(d)
    if PyPardisoSolver and K.shape[0] > 2000:
        U = sp.triu(K, format='csr'); p = PyPardisoSolver(mtype=2); p.factorize(U); y = p.solve(U, d*b); y += p.solve(U, d*b - K@y); p.free_memory(everything=True); return d*y
    y = la.solve(K.toarray(), d*b, assume_a='pos'); return d*y
def errors(M, q, tr, deg=8, chunk=50):
    """q (nd,3): integrals of error"""
    L, w = rule(deg); e1 = e0 = E = n0 = vol = 0
    for t in range(0, len(M.T), chunk):
        sl = slice(t, t + chunk); x, va, gr, he = M.tab(L, sl); Q = q[M.I[sl]]; W = M.vol[sl][:, :, None]*w
        G = np.einsum('ijc,teqkjl,tkc->teqil', CUR, he, Q, optimize=True); u = np.einsum('ijc,teqkj,tkc->teqi', CUR, gr, Q, optimize=True)
        T = tr.G(x); D = lambda g: ((g + g.swapaxes(-1, -2))**2).sum((-1, -2))/2
        e1 += (W*D(G - T)).sum(); E += (W*D(T)).sum(); e0 += (W*((u - tr.u(x))**2).sum(-1)).sum(); n0 += (W*(tr.u(x)**2).sum(-1)).sum(); vol = max(vol, np.abs(np.trace(G, axis1=-1, axis2=-2)).max())
    return np.sqrt(e1/E), np.sqrt(e0/n0), E, vol
def ramp(x, a, b):
    """1 below a, 0 above b, slope and bend nil at both"""
    t = np.clip((x - a)/(b - a), 0, 1); return 1 - t**3*(10 - 15*t + 6*t*t), -30*t*t*(1 - t)**2/(b - a)
def carry(M, e, a, b):
    """numbers of a potential whose flow is e on the cube |x|<a and nought beyond b"""
    e = np.array(e, float); B = np.einsum('ikj,k->ij', EPS, e)/2                            # A0 = e x x /2, curl = e
    def pr(x):
        v = [ramp(np.abs(x[:, i]), a, b) for i in range(3)]; p = v[0][0]*v[1][0]*v[2][0]; g = np.stack([v[i][1]*np.sign(x[:, i])*v[(i + 1) % 3][0]*v[(i + 2) % 3][0] for i in range(3)], 1); return p, g
    return M.told(lambda x: (x@B.T)*pr(x)[0][:, None], lambda x: B*pr(x)[0][:, None, None] + (x@B.T)[:, :, None]*pr(x)[1][:, None, :])
def case(kind, n, jit, thin=1., eig=False, extra=None, seed=3):
    rng = np.random.default_rng(seed); t0 = time.time(); f = np.array([.7, -.5, 1.1])
    if kind in ('layer', 'wall'):                       # cells of one height, the lowest layer thin times thinner
        V0, T = kuhn(n, 0, 1); V, T = kuhn(n, 0, 1, jit=jit, rng=rng); a, t = 1/n, thin/n; V[:, 2] = np.where(np.abs(V0[:, 2] - a) < 1e-9, a, V[:, 2]); V[:, 2] = np.where(V[:, 2] < a, V[:, 2]*thin, t + (V[:, 2] - a)*(1 - t)/(1 - a)); tr = Push(f, (.4, 1.6, 1.3)); skin = lambda x: (np.minimum(np.abs(x), np.abs(x - 1)) < 1e-9).any(1)
    elif kind == 'edge':                      # three quarters of a box round a sharp edge along y, packed to it
        V, T = kuhn(n, -1, 1, keep=lambda c: not (c[0] > 0 and c[2] > 0), jit=jit, rng=rng); tr = Push(f, (.8, 1.9, .9)); P0 = V.copy(); ix = np.abs(V) > 1 - 1e-9; w_ = PACK
        V[:, 0] = np.sign(V[:, 0])*np.abs(V[:, 0])**w_; V[:, 2] = np.sign(V[:, 2])*np.abs(V[:, 2])**w_; skin = lambda x: (np.abs(np.abs(x) - 1) < 1e-9).any(1) | ((np.abs(x[:, 0]) < 1e-12) & (x[:, 2] > -1e-12)) | ((np.abs(x[:, 2]) < 1e-12) & (x[:, 0] > -1e-12))
    elif kind == 'smooth': V, T = kuhn(n, 0, 1, jit=jit, rng=rng, scale=np.array([1, 1, thin])); tr = Push(f, (.4, 1.6, 1.3*thin if thin == 1 else .6)); skin = lambda x: (np.minimum(np.abs(x/[1, 1, thin]), np.abs(x/[1, 1, thin] - 1)) < 1e-9).any(1)
    else: V, T = kuhn(n, -1.5, 1.5, keep=lambda c: np.abs(c).max() > .5, jit=jit, rng=rng); tr = Push(f, (.06, -.04, .09)); skin = lambda x: (np.abs(np.abs(x) - 1.5) < 1e-9).any(1) | (np.abs(x).max(1) < .5 + 1e-9)
    X_ = V[T]; dt = np.linalg.det(X_[:, 1:] - X_[:, :1]); dt0 = 0
    if PACK > 1 and kind != 'edge': V[:, 0] = V[:, 0]**PACK; V[:, 2] = V[:, 2]**PACK          # packed to one edge
    if kind == 'wall': tr = Wall()
    M = Mesh(V, T); assert M.share > 0, 'cells turned over'; K = assemble(M); K = (K + K.T)/2; told = np.repeat(M.onplane(skin), 3); g = M.told(tr.A, tr.dA).ravel(); q = np.where(told, g, 0.); F = np.where(~told)[0]
    A = K[F][:, F]; q[F] = solve(A, -(K@q)[F]); r = dict(kind=kind, n=n, jit=jit, thin=thin, cells=len(T), unknowns=len(F), share=M.share, bad=M.bad)
    r['slope_err'], r['speed_err'], E, r['volume'] = errors(M, q.reshape(-1, 3), tr); r['energy_err'] = (q@K@q)/E - 1
    r['interp_err'] = errors(M, g.reshape(-1, 3), tr)[0]
    if kind == 'cube':
        w = np.stack([carry(M, e, .5, 1.45).ravel() for e in np.eye(3)]); r['force'] = (-(w@(K@q))*-1).tolist(); r['force_err'] = float(np.linalg.norm(np.array(r['force']) - f)/np.linalg.norm(f))
        w = np.stack([carry(M, e, .5, 1.1).ravel() for e in np.eye(3)]); r['force_err2'] = float(np.linalg.norm(w@(K@q) - f)/np.linalg.norm(f))
    if eig:
        import scipy.sparse.linalg as sla
        D = sp.diags(1/np.sqrt(A.diagonal())); C = (D@A@D).tocsr()
        if len(F) < 7000: s = la.eigvalsh(C.toarray()); r['eig'] = s[[0, 1, 2, -1]].tolist(); r['cond'] = s[-1]/s[0]
        else:
            U = sp.triu(C, format='csr'); p = PyPardisoSolver(mtype=2); p.factorize(U); op = sla.LinearOperator(C.shape, matvec=lambda b: p.solve(U, b), dtype=float)
            r['cond'] = float(sla.eigsh(op, k=1, which='LM', tol=1e-3, return_eigenvectors=False)[0]*sla.eigsh(C, k=1, which='LM', tol=1e-3, return_eigenvectors=False)[0])
        z = [0]; y, _ = sla.cg(C, D@(-(K@np.where(told, g, 0.))[F]), rtol=1e-8, maxiter=30000, callback=lambda x: z.__setitem__(0, z[0] + 1)); r['steps'] = z[0]
    r['sec'] = time.time() - t0; print(json.dumps({k: (float('%.4g' % v) if isinstance(v, float) else v) for k, v in r.items()}), flush=True); return M, K, q, F, r
if __name__ == '__main__':
    k = sys.argv[1]
    for n in sys.argv[2].split(','): case(k, int(n), float(sys.argv[3]), float(sys.argv[4]), eig=len(sys.argv) > 5)
