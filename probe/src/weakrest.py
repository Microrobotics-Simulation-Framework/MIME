"""weakrest.py MODE NAME GAP LEVEL [N STEP X0]: slow flow of a sharp body beside a disc with a weak law on every grid instead of leaving functions out. MODE: at (dx 0) | slide. EPSL = list of strengths ('old' = left-out rules by place, 1e-9)."""
import os, sys, json, time; os.environ['TAU'] = '0'
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as sl
import rule; from rule import *
def ownmat(s):
    """stretching and moving energy matrices of the unweighted functions of A, B and the room, each over its whole grid"""
    out = [0, 0]; N = s.n + 8
    for b, off in ((s.A, s.off[0]), (s.B, s.off[1]), (s.R, s.off[2])):
        if isinstance(b, Room): X, w = b.points(5)
        elif isinstance(b, Tri): X, w = b.points(None, 5)
        else: r, wr = gauss(b.kr, 5); t, wt = gauss(np.linspace(0, 2 * np.pi, b.nth + 1) + b.ang, 5); r, t = [v.ravel() for v in np.meshgrid(r, t, indexing='ij')]; X = b.c + np.stack([r * np.cos(t), r * np.sin(t)], 1); w = np.outer(wr, wt).ravel() * r
        for c in range(0, len(X), 40000):
            I, V = b.funcs(X[c:c + 40000]); r, k = np.nonzero(I >= 0); E = lambda q: sp.csr_matrix((q[r, k], (r, I[r, k] + off)), shape=(len(I), N)); W = sp.diags(w[c:c + 40000])
            for m, qs in ((0, (V[3] - V[5], 2 * V[4])), (1, (V[1], V[2]))):
                for q in qs: e = E(q); out[m] = out[m] + e.T @ (W @ e)
    return out
def solve(s, a, eps, O, cond=False, f0=None):
    K = (s.K[0] + a * s.K[1]).tocsc(); seen = K; free = np.r_[np.arange(s.n), s.n + 3, s.n + 7]; d = K.diagonal()
    if eps == 'old': al = (O[0] + a * O[1]).diagonal(); keep = d > 1e-9 * np.where(al > 0, al, 1); free = free[keep[free]]
    elif float(eps): K = (K + float(eps) * (O[0] + a * O[1])).tocsc()
    d = K.diagonal(); free = free[d[free] > 0]; mo = s.n + np.array([0, 1, 2, 4, 5, 6]); q = 1 / np.sqrt(d[free]); Kf = K[free][:, free].multiply(q[:, None]).multiply(q[None, :]).tocsc(); F = -(K[free][:, mo].toarray() * q[:, None])
    lu = sl.splu(Kf, permc_spec='MMD_AT_PLUS_A', options=dict(SymmetricMode=True), diag_pivot_thresh=0.0); c = lu.solve(F); c += lu.solve(F - Kf @ c); U = np.zeros((s.n + 8, 6)); U[free] = c * q[:, None]; U[mo, range(6)] = 1; o = dict(eps=eps, n=len(free), R=np.diag(U.T @ (K @ U)), seen=np.diag(U.T @ (seen @ U)), own=np.diag(U.T @ (O[0] @ U)), res=abs(Kf @ c - F).max(), least=float(lu.U.diagonal().min()))
    if cond:                                              # largest and smallest eigenvalue: a power walk with and without the factors
        o['cond'] = float(sl.eigsh(Kf, 1, return_eigenvectors=False, tol=1e-2)[0]); x = np.random.default_rng(1).normal(size=len(free))
        for _ in range(60): x /= np.linalg.norm(x); y = lu.solve(x); l = x @ y; x = y
        o['cond'] *= abs(l)
    return o
if __name__ == '__main__':
    mode, name, gap, lev = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]); E = os.environ.get('EPSL', 'old,0,1e-10,1e-8,1e-6,1e-5,1e-4,1e-3').split(','); A = [float(v) for v in os.environ.get('AL', '0,1280').split(',')]
    N, st, x0 = (int(sys.argv[5]), float(sys.argv[6]), float(sys.argv[7])) if mode == 'slide' else (0, 0., 0.); T0 = time.time()
    for k in range(-N, N + 1):
        dx = x0 + k * st; p = Pair(*scene(name, gap, dx, lev), lev); O = ownmat(p)
        for a in A:
            base = None
            for e in E:
                o = solve(p, a, e, O, cond=mode == 'at'); base = o['R'] if base is None else base
                print(json.dumps(dict(name=name, gap=gap, lev=lev, dx=round(dx, 6), a=a, eps=e, n=o['n'], R=np.round(o['R'], 7).tolist(), off=np.round(100 * (o['R'] / base - 1), 5).tolist(), seen=np.round(100 * (o['seen'] / base - 1), 5).tolist(), C=np.round(o['own'] / o['R'], 2).tolist(), res=float('%.1e' % o['res']), cond=float('%.2e' % o.get('cond', 0)), t=round(time.time() - T0, 1))), flush=True)
