"""weak.py EPS HIST SCRIPT args: runs SCRIPT (run9.py or long.py) with a weak law on every grid in place of the rules that switch functions on and off.
EPS: 'old' = the switching rules; a number = every function on, plus EPS x (mass and viscous matrix of each grid's own functions, unweighted, over its whole grid). HIST: keep = the weak mass is carried from step to step; forget = stage 2 leaves it out of its right side."""
import sys, runpy, numpy as np, scipy.sparse as sp
src = open('two.py').read(); a = 'r = M1 @ b;'; assert src.count(a) == 1
src = src.replace(a, "r = M1 @ b - (s.weakm @ b if getattr(s, 'forget', 0) else 0);"); import types; two = types.ModuleType('two'); exec(compile(src, 'two.py', 'exec'), two.__dict__); sys.modules['two'] = two
def own(s):
    """mass (density 1) and viscous matrix of the unweighted functions: room, and ring with the body's motions"""
    N = s.N; M = K = 0
    def add(i, F, w):
        nonlocal M, K
        mk = lambda d: sp.csr_matrix((d.ravel(), i.ravel(), np.arange(0, i.size + 1, i.shape[1])), (i.shape[0], N)); fx, fy, xx, xy, yy = F; w = w[:, None]
        M = M + mk(w * fx).T @ mk(fx) + mk(w * fy).T @ mk(fy); K = K + s.nu * (mk(w * (xx - yy)).T @ mk(xx - yy) + 4 * mk(w * xy).T @ mk(xy))
    g, q = two.GX[4]; ax = lambda b: ((b[:-1, None] + np.diff(b)[:, None] * (g + 1) / 2).ravel(), (np.diff(b)[:, None] * q / 2).ravel())
    (x, wx), (y, wy) = ax(s.X.b), ax(s.Y.b); x, y = [v.ravel() for v in np.meshgrid(x, y, indexing='ij')]; X = s.room(x, y); add(X[0], X[2], np.outer(wx, wy).ravel())
    c = np.zeros(3)
    if isinstance(s, two.Box): P, w = two.fill(s.cells, np.full(len(s.cells), 4), 5); ring = (P[:, 0], P[:, 1], w)
    else: (r, wr), (t, wt) = ax(s.rk), ax(s.T.b); r, t = [v.ravel() for v in np.meshgrid(r, t, indexing='ij')]; ring = (r * np.cos(t), r * np.sin(t), np.outer(wr, wt).ravel() * r, r, t)
    ip, it, a0, a, *_ = s.shape(c, ring); x, y, w = ring[:3]; dx, dy = x[:, None], y[:, None]; o = 1 + 0 * dx; z = 0 * dx; cat = lambda *q: np.concatenate(q, 1)
    l = [cat(z, -o, -dx, z), cat(o, z, -dy, z), cat(z, z, -o, z), cat(z, z, z, z), cat(z, z, -o, z)]; ib = 4 + (ip[:, :, None] * s.T.n + it[:, None, :]).reshape(len(x), 16)
    add(cat(np.tile(np.arange(4), (len(x), 1)), ib), [cat(p, q) for p, q in zip(l, a)], w); return M.tocsr(), K.tocsr()
def weak(B, eps, hist):
    class W(B):
        def lists(s, c): on = ~s.wall; return np.r_[np.arange(4), s.body, 4 + s.nb + np.flatnonzero(on)], 4 + s.nb + np.flatnonzero(~on)
        def mats(s, *a, **k):
            o = B.mats(s, *a, **k)
            if not hasattr(s, 'own_'): s.own_ = own(s)
            s.weakm = eps * s.rho * s.own_[0]; s.forget = hist == 'forget'; return (o[0] + s.weakm, o[1] + eps * s.own_[1]) + tuple(o[2:])
    return W
if __name__ == '__main__':
    e, hist, f = sys.argv[1:4]
    if e != 'old': two.Two, two.Box = weak(two.Two, float(e), hist), weak(two.Box, float(e), hist)
    sys.argv = [f] + sys.argv[4:]; print('weak', e, hist, *sys.argv, flush=True); runpy.run_path(f, run_name='__main__')
