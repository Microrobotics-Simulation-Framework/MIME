"""read2c.py: the design's preconditioner (each grid's own block of the UNWEIGHTED M/dt + K) on discs and a strand, FLAGSHIP and rest: is the block regular, how many conjugate-gradient steps"""
import numpy as np, scipy.linalg as la, weakmany as wm, multi as m
def cg(A, b, P, tol, most=20000):
    x = 0 * b; r = b.copy(); z = P(r); p = z.copy(); q = r @ z; n0 = q
    for k in range(1, most + 1):
        Ap = A @ p; a = q / (p @ Ap); x += a * p; r -= a * Ap; z = P(r); q1 = r @ z
        if q1 < tol**2 * n0: return k
        p = z + q1 / q * p; q = q1
    return most
def run(nm, B, C, H, a, s=None):
    s = s or wm.weak(m.Many, 1e-5)((8, 6), H, B, rho=max(a, 1.), rb=0., gs=8, gt=8, gr=8); M, K = s.assemble(C); A = K + (M if a else 0); Mw, Kw = s.own_; W = Kw + (s.rho * Mw if a else 0); f = np.setdiff1d(s.on(M), s.told); con = s.o[:-1] + 3
    o = []
    for b, q in enumerate(s.B):
        i = np.arange(s.o[b], s.o[b + 1]); i = i[np.isin(i, s.on(M))]; j = np.setdiff1d(i, s.o[b] + np.arange(4)); e = lambda I: (lambda G: np.linalg.eigvalsh(G / np.sqrt(np.outer(G.diagonal(), G.diagonal())))[0])(W[np.ix_(I, I)] + 1e-300 * np.eye(len(I))) if W[I, I].min() > 0 else 0.; o.append((e(i), e(j)))
    def pre(full):                            # 0: the design's; 1: the matrix's own block; 2: the design's block with every function brought to its size in the matrix
        blocks = []; used = []
        for b in range(len(s.B)): j = np.setdiff1d(np.intersect1d(np.arange(s.o[b], s.o[b + 1]), f), con); blocks.append(j)
        blocks.append(f[f >= s.r0]); u = (A.diagonal() / np.where(W.diagonal() > 0, W.diagonal(), 1))**.5; G = A if full == 1 else W * np.outer(u, u) if full == 2 else W; L = [(j, la.cho_factor(G[np.ix_(j, j)])) for j in blocks]; d = 1 / A.diagonal()[con]
        def P(r): R = np.zeros(s.N); R[f] = r; z = 0 * R; z[con] = d * R[con]; [z.__setitem__(j, la.cho_solve(c, R[j])) for j, c in L]; return z[f]
        return P
    G = A[np.ix_(f, f)]; r = -A[np.ix_(f, s.told)] @ np.ones(len(s.told)); dg = 1 / G.diagonal(); print(nm, 'a', a, 'n', len(f), '| own block with the four potentials: least scaled eigenvalue', ['%.0e' % v[0] for v in o], 'without them', ['%.0e' % v[1] for v in o], '| steps to 1e-10: diagonal', cg(G, r, lambda q: dg * q, 1e-10), 'design block', cg(G, r, pre(False), 1e-10), "matrix's own block", cg(G, r, pre(1), 1e-10), 'design block brought to size', cg(G, r, pre(2), 1e-10), flush=True)
if len(__import__('sys').argv) > 1:
    import mtri; mtri.ManyT = wm.weak(mtri.ManyT, 1e-5)
    for nm in ('glide-box', 'corner'):
        s, pose, rate, T_ = mtri.scene(nm, dict(H='.5', h0='.25', **(dict(lay='1.2') if nm == 'corner' else {}))); s.rho = 2000.; run(nm + ', split triangles', None, pose(.4), .5, 2000., s)
    raise SystemExit
d = lambda R, h=.015: m.Disc(R, 1. if R > .1 else .75, .5, .25, h0=h, g=.6)
for a in (2000., 0.):
    run('one disc, mid room', [d(.8)], np.array([[3.9, 3.05, 0]]), .25, a); run('two discs, gap .01', [d(.8), d(.8)], np.array([[3.1, 3.05, 0], [4.71, 3.05, 0]]), .25, a); run('disc and strand, gap .001', [d(.8), d(.05, .005)], np.array([[3.1, 3.05, 0], [3.951, 3.05, 0]]), .25, a)
