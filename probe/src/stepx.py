"""one implicit step of the plane flow code for any variant; path() = the frozen path with the time term written through step()"""
import numpy as np, scipy.sparse as sp, presentx as px, prx as pr
from iface import pose, rate, nbody
def start(S, q):
    """steady field at the first pose; z: the potential that takes its sources out (0 if not used)"""
    S.resist(); u = S.u[:, :S.nm]@q.ravel(); z = None
    if pr.LP:
        import scipy.sparse.linalg as sl
        z = sl.splu((S.L+1e-12*sp.eye(S.nd)).tocsc()); b = -(S.DP@u); y = z.solve(b); y += z.solve(b-S.L@y); z = y
    return u, z
def old(S, u, z, X): c = S.at(X, [u])[0]; return c if z is None else c-S.gradat(X, z)
def step(T, S, u, z, q, qo, dt):
    N = 2*T.ns; X = T.X; W = T.W*T.rho; c = old(S, u, z, X); r = np.zeros(T.N); r[:] = T.V[0].T@(W*c[:, 0])+T.V[1].T@(W*c[:, 1]); r[N:] += T.mb[N:]*qo
    if pr.MD: r += sp.vstack(T.DV, 'csr').T@(W*pr.MD*T.tree.H[T.a]**2*S.divat(X, u))
    v = np.zeros(T.N); v[N:] = q; f = np.arange(N)
    if pr.LP:
        gx, gy = [sp.vstack(g, 'csr') for g in T.GR]; r = np.r_[r, -(gx.T@(W*c[:, 0])+gy.T@(W*c[:, 1]))]; K = T.withpot(dt); v = np.r_[v, np.zeros(T.nd)]; f = np.r_[f, np.arange(T.N, T.N+T.nd)]
    else: K = T.MM/dt+T.A
    b = r/dt; x, p = T.kkt(K, f)((b-K@v)[f][:, None], -(T.B@v)[:, None]); v[f] = x[:, 0]; p = p[:, 0]
    F = (K@v-b+T.B.T@p)[N:T.N]; w, zn = v[:T.N], (v[T.N:] if pr.LP else None); a = np.stack([T.V[0]@w, T.V[1]@w], 1)
    if pr.LP: a -= np.stack([gx@zn, gy@zn], 1)
    e = dict(K=.5*W@(a**2).sum(1), Kw=.5*W@(c**2).sum(1), Kd=.5*W@((a-c)**2).sum(1), D=float(w@(T.A@w)), tied=float(p@(T.C@p)), Kr=.5*float(w@(T.MM@w)), res=T.res)
    return w, zn, F, e
def path(sc, h=1., off=(0., 0.), dt=.01, steps=10, t0=0., watch=None):
    n = nbody(sc); rho = sc['rho']; S = px.space(sc, pose(sc, t0), h, off, rho); q = rate(sc, t0).ravel(); u, z = start(S, q); o = {}
    for k in range(1, steps+1):
        t = t0+k*dt; q1 = rate(sc, t).ravel(); T = px.space(sc, pose(sc, t), h, off, rho, old=S, dt=dt); u, z, F, e = step(T, S, u, z, q1, q, dt); q = q1; S = T
        for a, b in dict(e, t=t, q=q.reshape(-1, 3), F=F.reshape(-1, 3), pose=pose(sc, t)).items(): o.setdefault(a, []).append(b)
    return {a: np.array(b, float) for a, b in o.items()}
