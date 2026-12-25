"""The disc's mesh carried by the lattice velocity: x -> x + V(x) a, V the lattice space at the nodes (wall weights, shares, ridge functions, levels), re-placed on the moved body every step.  Fluid left out (still, no volume rows): what is minimised over a in a step is
the mesh's elastic energy + the closing-gap law - the body force + kappa/2 |move|^2 (lumped mass).  Rest: V(x)' (force) = 0.   python hold.py OUT.json key=value ..."""
import numpy as np, scipy.sparse as sp, json, sys, time
import scipy.linalg as sl
import law as La, ref as Re, cases25 as C, motion as Mo, space as Sp, soft as So
DEF = dict(Re.DEF, R=6., K=4, wide=3., ox=.37, oy=.21, th=0., kappa=.1, steps=40, stop=1e-4, nit=60, tol=1e-10, log=0, half=1.6, rot=0., start=0, tieh=0.)
def scene(o):
    R = o['R']; bx = C.box(-3 * R, 3 * R, 0., 4 * R, left='t', right='t', top='t'); case = dict(eq='ns', rho=1., box=bx, bodies=[C.soft(C.disc((0., R), R), o['nu'], o['G'])]); return Mo.Moving(case, (o['ox'], o['oy'], o['rot']), dict(Mo.OPT, h=1., K_max=0))
def cells(s, o, x, b):
    """nested patches: a cell of level k is halved when it lies within `wide` of its own sizes of the contact strip |x| <= 1.3 b of the wall"""
    lo, hi = x.min(0) - 1.2, x.max(0) + 1.2; I = np.stack(np.meshgrid(*[np.arange(int(np.floor(a)), int(np.ceil(c))) for a, c in zip(lo, hi)], indexing='ij'), -1).reshape(-1, 2); C_ = [I]; f = s.f; t = np.linspace(-1.3 * b, 1.3 * b, 201); Y = f.X(np.stack([t, 0 * t], 1))
    for k in range(1, int(o['K']) + 1):
        H = 2. ** -(k - 1); m = (C_[-1] + .5) * H; d = np.array([np.maximum(np.abs(Y - q) - H / 2, 0).max(1).min() for q in m]); c = C_[-1][d < o['wide'] * H * .5]; C_.append((2 * c[:, None] + np.array([(0, 0), (0, 1), (1, 0), (1, 1)])[None]).reshape(-1, 2))
    return C_
RES = []
def basis(V, rel=1e-12):
    """orthonormal basis of the moves the lattice can give the nodes (one component), by pivoted QR; its rank, the ratio of the last kept to the first pivot"""
    Q, R, p = sl.qr(V.toarray(), mode='economic', pivoting=True, overwrite_a=True); d = np.abs(np.diag(R)); r = int((d > rel * d[0]).sum()); return Q[:, :r], r, float(d[r - 1] / d[0])
def move(H, U, r, S):
    """the move in the span of U (both components) that minimises 1/2 q H q - r q"""
    n = len(U)
    if U.shape[1] == n: return S(H, r)
    H = H.tocsr(); B = [[H[a * n:a * n + n, b * n:b * n + n] @ U for b in (0, 1)] for a in (0, 1)]; A = np.block([[U.T @ B[a][b] for b in (0, 1)] for a in (0, 1)]); f = np.r_[U.T @ r[:n], U.T @ r[n:]]; d = 1 / np.sqrt(np.diag(A)); A *= d[:, None]; A *= d; c = sl.cho_factor(A, overwrite_a=False); z = sl.cho_solve(c, d * f); e = d * f - A @ z; z = z + sl.cho_solve(c, e); RES.append(float(np.abs(d * f - A @ z).max() / np.abs(d * f).max())); z = d * z; k = U.shape[1]; return np.r_[U @ z[:k], U @ z[k:]]
def run(o, log=True, x0=None):
    b, P, pm, dep, s_, p0 = Re.params(o); B, E = Re.body(o); X = B.X; n = len(X); s = scene(o); f = s.f; wall = [(np.zeros(2), np.array([0., 1.]))]; L = La.Law(X, E, wall, p0, s_, o['nq'], o['mode']); m = np.bincount(B.T.ravel(), np.repeat(B.A0 / 3, 3), n); mm = np.r_[m, m] / m.sum(); fb = np.r_[0 * m, -P * m / m.sum()]; x = X + [0, o['g0'] * s_] if x0 is None else x0; tie = o['tieh'] * o['G'] * np.r_[m, 0 * m] / m.sum(); X0 = X.T.ravel()
    if o['start']: x = Re.solve3(dict(o, tie=o['tieh']))[0]
    g = s.geom(); Q = np.kron(f.Q, np.eye(1)); H_ = []; out = dict(opt=o); stop = 'steps'
    en = lambda y, mv: B.energy(B.F(y)) + L.energy(y) - fb @ y.T.ravel() + .5 * float(tie @ (y.T.ravel() - X0) ** 2) + .5 * o['kappa'] * o['G'] * float(mm @ (mv * mv))
    for k in range(int(o['steps'])):
        t0 = time.time(); tr = Sp.Tree(cells(s, o, f.X(x), b), 1.); cv = np.array([[0, 0, *p, *q, 0, 0] for p, q in zip(f.X(x)[B.loops[0]], np.roll(f.X(x)[B.loops[0]], -1, 0))]); tr.add_ridge(So.soft_sd([cv])); op = s.ops(tr, g, f.X(x), mat=np.zeros(n, int)); iv = np.argsort(op.order); V, _ = Mo.sparse(op, False); assert o['rot'] == 0; V = V[0][iv][:, :tr.n].tocsc(); V = V[:, np.flatnonzero(np.diff(V.indptr))]; w0 = np.asarray(abs(V).max(1).todense()).ravel(); U, rk, cond = basis(V); y = x; mv = np.zeros(2 * n); e0 = e = en(x, mv); nit = 0; DEC = []; RES.clear(); S = Re.Solver(); e1 = e
        for it in range(int(o['nit'])):
            ge, Rm = Re.elastic(B, y); gl, Rl = L.deriv(y); r = fb - ge - gl - o['kappa'] * o['G'] * mm * mv - tie * (y.T.ravel() - X0); H = (Rm.T @ Rm).tocsr() + sp.diags(o['kappa'] * o['G'] * mm + tie) + (0 if Rl is None else Rl.T @ Rl)
            q = move(H, U, r, S); dec = float(r @ q); w = q.reshape(2, -1).T; st = L.reach(y, w)
            while st > 1e-12:
                e1 = en(y + st * w, mv + st * q)
                if e1 <= e - 1e-4 * st * dec + 1e-13 * abs(e) + 1e-16 * P * o['R']: break
                st /= 2
            if st <= 1e-12: break
            y = y + st * w; mv = mv + st * q; e = e1; nit += 1; DEC.append(dec / (P * dep))
            if (st > .99 and dec < o['tol'] * P * dep) or st <= 1e-12: break
        dx = float(np.abs(y - x).max()); x = y; res = fb - Re.elastic(B, x, False)[0] - L.deriv(x)[0] - tie * (x.T.ravel() - X0); gm = float(L.gaps(x)[0].min()); st_ = La.stats(X, x, L, P, b, pm) if o['mode'] != 'off' and gm > 0 else dict(gmin=gm / s_)
        H_.append(dict(st_, its=nit, dec=DEC[-1], lres=max(RES + [0.]), rank=rk, short=n - rk, last=cond, rises=bool(e > e0 * (1 if e0 < 0 else 1) + 1e-10 * P * dep), dx=dx / s_, xc_=float(m @ x[:, 0] / m.sum()), sink=float(m @ x[:, 1] / m.sum()) / dep, rest=float(np.abs(np.r_[U.T @ res[:n], U.T @ res[n:]]).max() / P), meshres=float(np.abs(res).sum() / P)))
        if log and o['log']: print(' '.join('%.0e' % z for z in DEC))
        if log: print(k, {a_: float('%.4g' % v) for a_, v in H_[-1].items()}, '%.1f s' % (time.time() - t0), flush=True)
        if gm <= 0: stop = 'through the wall'; break
        if dx < o['stop'] * s_: stop = 'rest'; break
    out.update(H_[-1], stop=stop, nsteps=len(H_), hist=H_, nodes=n, faces=len(E), cells=int(tr.leaf.sum())); return x, B, L, out
if __name__ == '__main__':
    o = Re.args(sys.argv[2:], DEF); t = time.time(); x, B, L, r = run(o); r['secs'] = time.time() - t; json.dump(r, open(sys.argv[1], 'w'), default=float); print(r['stop'], {k: v for k, v in r.items() if k not in ('hist', 'opt')})
