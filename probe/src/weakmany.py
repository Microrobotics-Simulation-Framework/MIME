"""weakmany.py EPS SCRIPT args: go.py or props.py with a weak law on every grid in place of the on/off number. Bodies must keep their turn (told poses with a fixed angle)."""
import sys, os, runpy, numpy as np, multi as m
GX = m.GX
def own(s, th):
    M, K = np.zeros((s.N, s.N)), np.zeros((s.N, s.N)); ax = lambda b, n: ((b[:-1, None] + np.diff(b)[:, None] * (GX[n][0] + 1) / 2).ravel(), (np.diff(b)[:, None] * GX[n][1] / 2).ravel())
    def add(I, F, w):
        import scipy.sparse as sp
        E = lambda q: sp.csr_matrix((q.ravel(), I.ravel(), np.arange(0, I.size + 1, I.shape[1])), (len(I), s.N)); W = sp.diags(w)
        for A, qs, c in ((M, (F[1], F[2]), 1.), (K, (F[3] - F[5], 2 * F[4]), s.nu)):
            for q in qs: e = E(q); A += c * (e.T @ (W @ e)).toarray()
    (x, wx), (y, wy) = ax(s.X.b, 4), ax(s.Y.b, 4); X, Y = [v.ravel() for v in np.meshgrid(x, y, indexing='ij')]; i, a, a1, a2 = s.X(X); j, b, b1, b2 = s.Y(Y); g = lambda p, q: (p[:, :, None] * q[:, None, :]).reshape(len(X), 16)
    add(s.r0 + (i[:, :, None] * s.Y.n + j[:, None, :]).reshape(len(X), 16), [g(a, b), g(a1, b), g(a, b1), g(a2, b), g(a1, b1), g(a, b2)], np.outer(wx, wy).ravel())
    for o, q, t in zip(s.o, s.B, th):
        c = np.array([0, 0, t])
        if isinstance(q, m.Disc): (r, wr), (z, wt) = ax(q.R + q.sb, 5), ax(q.T.b, 5); r, z = [v.ravel() for v in np.meshgrid(r, z, indexing='ij')]; X, Y, w = r * np.cos(z), r * np.sin(z), np.outer(wr, wt).ravel() * r
        elif hasattr(q, 't'): assert t == 0; q.t.c = np.zeros(2); q.t.Q = np.eye(2); xy, w = q.t.points(None, 5); X, Y = xy.T
        else: (x, wx), (y, wy) = ax(q.P.b, 5), ax(q.T.b, 5); x, y = [v.ravel() for v in np.meshgrid(x, y, indexing='ij')]; w = np.outer(wx, wy).ravel(); k = (abs(x) > q.box[0]) | (abs(y) > q.box[1]); x, y, w = x[k], y[k], w[k]; X, Y = np.cos(t) * x - np.sin(t) * y, np.sin(t) * x + np.cos(t) * y
        ii, a = q.own(c, X, Y); dx, dy = X[:, None], Y[:, None]; e, z = 1 + 0 * dx, 0 * dx; cat = lambda *v: np.concatenate(v, 1); l = [cat(dy, -dx, -(dx * dx + dy * dy) / 2, e), cat(z, -e, -dx, z), cat(e, z, -dy, z), cat(z, z, -e, z), cat(z, z, z, z), cat(z, z, -e, z)]
        for k in range(0, len(X), 20000): kk = slice(k, k + 20000); add(np.c_[np.tile(o + np.arange(4), (len(X[kk]), 1)), o + 4 + ii[kk]], [cat(p[kk], v[kk]) for p, v in zip(l, a)], w[kk])
    return M, K
def weak(B, eps):
    class W(B):
        def assemble(s, C, visc=True):
            if not hasattr(s, 'own_'): s.own_ = own(s, np.real(np.asarray(C))[:, 2])
            return B.assemble(s, C, visc)
        def mass(s, R, visc=True): o = B.mass(s, R, visc); return (o[0] + eps * s.rho * s.own_[0], o[1] + (eps * s.own_[1] if visc else 0)) + tuple(o[2:])
        def carry(s, *a): M, N = B.carry(s, *a); return M + eps * s.rho * s.own_[0], N
        def on(s, M): return np.flatnonzero(s.may) if eps else B.on(s, M)
    return W
if __name__ == '__main__':
    e, f = sys.argv[1:3]
    if e != 'old': m.Many = weak(m.Many, float(e))
    sys.argv = [f] + sys.argv[3:]; print('weak', e, 'WAY', os.environ.get('WAY'), *sys.argv, flush=True)
    src = open(f).read()
    if os.environ.get('WAY'):                             # the slope term read from the smooth way function at the point, no fade at corners
        a = "if __name__ == '__main__':"; assert src.count(a) == 1; src = src.replace(a, '''def wayslopes(s, c, x, y, D):
    u, v, C, S = s.loc(c, x, y); U, V = txy(u, v); W = s.z.dist(U, V); p, q = W.dx(), W.dy(); return [s.lab(C, S, *f.d2()) for f in (p * S + q * C, p * (-C) + q * S, -(U * p + V * q))]
TriB.slopes = wayslopes
''' + a)
    exec(compile(src, f, 'exec'), dict(__name__='__main__'))
