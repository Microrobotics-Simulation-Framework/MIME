"""a patch whose corners move as a soft body bends and twists: slope, volume, force, condition; planted: split and face points carried along by the straight map of each tetrahedron; hand-over of the old potential to the new split"""
import sys, numpy as np, time, os
from fade import *
import t1
def bend(X, amt, b, half=.5):
    m = abs(X).max(1); chi = np.clip((b - m) / (b - half), 0, 1)[:, None]; z = X[:, 2]; th = .9 * amt * z; c, s = np.cos(th), np.sin(th)
    Y = np.stack([c * X[:, 0] - s * X[:, 1] + .6 * amt * z ** 2, s * X[:, 0] + c * X[:, 1], z], 1); return X + chi * (Y - X)
def carried(M0, X1):
    """same numbers of split and face points on the moved corners"""
    M = Mesh(X1, M0.T); M.mu = M0.mu; M.c = np.einsum('ta,tai->ti', M.mu, M.P); M.fp = np.einsum('fa,fai->fi', M0.flam, X1[M.F]); M.setface(); return M
def skinof(M, X0, half=.5):
    """numbers on the body's skin: outer faces whose corners lay on the cube before the bend"""
    f = np.where(M.bf & (abs(abs(X0[M.F]).max(-1) - half) < 1e-9).all(1))[0]; X = M.X; M.X = np.zeros_like(X); M.X[np.unique(M.F[f])] = 1; r = M.skin(lambda P: P[..., 0] > .5); M.X = X; return r
if __name__ == "__main__":
    ns = [int(v) for v in sys.argv[2].split(',')]
    if sys.argv[1] == 'jump':
        rng = np.random.default_rng(0)
        for n in ns:
            X, T, h = patch(n, 1.22, .15); M0 = Mesh(X, T); r = rng.standard_normal(M0.ndof())
            sm = Waves([[1, .5j, .3], [.4j, 1, -.2]], [[2j, 1.5j, -1], [1j, -2.5j, .7]])
            for a in (0, .001, .01, .1, .5, 1.):
                X1 = bend(X, a, 1.22); M1 = Mesh(X1, T); Mc = carried(M0, X1); o = [t1.jump(M, r)[1] for M in (M1, Mc)] + [t1.jump(M, M.interp(sm.A, sm.dA))[1] for M in (M1, Mc)]
                print(f"bend n {n} amount {a}: least/most volume change {(M1.vol/M0.vol).min():.2f} {(M1.vol/M0.vol).max():.2f} least face share {M1.flam[~M1.bf].min():.3f}; slope jump, points anew {o[0]:.1e}, CARRIED {o[1]:.1e}; for a smooth flow {o[2]:.1e}, CARRIED {o[3]:.1e}", flush=True)
    if sys.argv[1] == 'hand':      # old potential, new split
        sm = Waves([[1, .5j, .3], [.4j, 1, -.2]], [[2j, 1.5j, -1], [1j, -2.5j, .7]]); rng = np.random.default_rng(1)
        for n in ns:
            X, T, h = patch(n, 1.22, .15); M0 = Mesh(X, T); x0 = M0.interp(sm.A, sm.dA)
            for a in (.003, .03, .3):
                M1 = Mesh(bend(X, a, 1.22), T); mv = np.linalg.norm(M1.X - X, axis=1).max()
                def look(P):       # old function at places P
                    from scipy.spatial import cKDTree
                    c = M0.P.mean(1); k = cKDTree(c).query(P, 40)[1]; Ji = np.linalg.inv(M0.P[:, 1:] - M0.P[:, :1]); l = np.einsum('nki,nkij->nkj', P[:, None] - M0.P[k, 0], Ji[k]); l = np.concatenate([1 - l.sum(-1, keepdims=True), l], -1); b = l.min(-1).argmax(1); ok = l.min(-1).max(1) > -1e-10
                    return k[np.arange(len(P)), b], ok
                def f(P, w): t, ok = look(P); v = t1.at(M0, x0, t, P); v[0][~ok], v[1][~ok] = sm.A(P[~ok]), sm.dA(P[~ok]); return v[w]
                x1 = M1.interp(lambda P: f(P, 0), lambda P: f(P, 1)); t = rng.integers(0, M1.nt, 6000); p = np.einsum('na,nai->ni', rng.dirichlet(np.ones(4), 6000), M1.P[t]); q, ok = look(p); t, p, q = t[ok], p[ok], q[ok]
                cu = lambda g: np.einsum('ijk,nkj->ni', EPS, g); u0, u1, ue = cu(t1.at(M0, x0, q, p)[1]), cu(t1.at(M1, x1, t, p)[1]), sm.u(p); R = lambda d: np.sqrt((d ** 2).sum(1).mean() / (ue ** 2).sum(1).mean())
                print(f"bend n {n} amount {a} (corners move {mv/h:.3f} cells): speed error old {R(u0-ue):.2e} new {R(u1-ue):.2e}, hand-over by reading the numbers off {R(u1-u0):.2e}, energy change {((u1**2).sum()-(u0**2).sum())/(u0**2).sum():.1e}", flush=True)
    if sys.argv[1] == 'flow':
        for n in ns:
            for a in [float(v) for v in sys.argv[3].split(',')]:
                t0 = time.time(); b, c, L = 1.22, .72, 1.6; X, T, h = patch(n, b, .15); off = np.array([.05, .08, -.04]); M = Mesh(bend(X, a, b) + off, T); assert (np.sign(M.vol) == np.sign(Mesh(X, T).vol)).all(), "turned over"
                g = setgauge(h); S = Faded(M, L, round(2 * L / h), off, c, b, 3); F = np.array([1., .5, -.7]); fl = Stokeslet(F, off + [.1, .05, -.08]); K = S.matrix(); sk = skinof(M, X); wt, wv = S.told(fl); assert abs(M.X[M.F[M.bf]] - off).max() <= b + 1e-9
                x = np.zeros(S.n); x[sk] = M.interp(fl.A, fl.dA)[sk]; x[wt] = wv; d = K.diagonal(); hid = np.setdiff1d(np.flatnonzero(d <= 1e-8 * np.median(d[M.ndof():])), np.r_[wt, np.arange(M.ndof())]); x, o = solve(K, np.unique(np.r_[sk, wt, hid]), x, nv=M.nv, its=False); r = K @ x
                f = np.array([r[sk] @ M.interp(*rigid(np.eye(3)[i]))[sk] for i in range(3)]); e, dv = S.errors(x, fl, 3)
                print(f"bend n {n} amount {a} gauge {g:.1e} tets {M.nt} skin moved {np.linalg.norm(bend(X,a,b)-X,axis=1).max():.3f} share {M.flam[~M.bf].min():.3f} force err {np.linalg.norm(f-F)/np.linalg.norm(F):.3e} speed {e[0]/e[2]:.3e} strain {e[1]/e[3]:.3e} div/slope {dv[0]/dv[1]:.0e} planted {dv[2]/dv[1]:.0e} | {fmt(o)} | {time.time()-t0:.0f} s", flush=True)
        import resource; print("peak GiB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20)
