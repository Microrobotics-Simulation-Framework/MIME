"""A soft block in the two-grid form. The block's lattice runs through block and coat; its map is place = pose[X + d(X)], d a spline on the same lattice: in the block the matter's own, in the coat
its least-bending continuation, nought before the fade begins. Room, fade, cut sums: two.py (Box). Strain at the block's own sum points, moved by the slope the solve paid for at the true middle of the step.
python sob.py CASE OUT cell=.5 dt=.05 [e=.25] [store=mid|book|grid] [G=] [Gx=1.1] [mub=0] [T=] [h0= g= coat=]"""
import sys, json, time, resource, numpy as np, scipy.sparse as sp, scipy.linalg as la
from two import Box, Two, GX, factor, march, turn
I2 = np.eye(2); rot = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
S_ = np.array([[1., .2], [0., 1.]])
CASE = dict(release=dict(G=1000., th=0., F0=S_, T=2.), dense=dict(G=1000., th=.3, F0=I2, T=1., f0=250.), stiff=dict(G=1e5, th=.3, F0=I2, T=1., f0=250.))
C0, PA, PB = np.array([3.87, 3.06]), np.array([1., .3]), np.array([[0, .5], [.5, 0]]); gt = lambda t: np.sin(np.pi * t / .6)**2 if 0 < t < .6 else 0.
class Soft(Box):
    def __init__(s, mub=0., **k):
        Box.__init__(s, rb=0., **k); n = s.near; x, y = s.P.b, s.T.b; e = 1e-9; s.b1 = np.array([S.b[S.b <= b + e].max() for S, b in ((s.P, s.b0[0]), (s.T, s.b0[1]))])     # last lines before the fade
        s.cells, s.near = s.cells[~n], np.zeros((~n).sum(), bool); s.body = 4 + np.arange(s.nb); s.mub = mub
        i, j = np.meshgrid(np.arange(s.P.n), np.arange(s.T.n), indexing='ij'); i, j = i.ravel(), j.ravel(); a, b = s.box
        blk = (s.P.lo[i] < a - e) & (s.P.hi[i] > -a + e) & (s.T.lo[j] < b - e) & (s.T.hi[j] > -b + e); mov = (s.P.lo[i] > -s.b1[0] - e) & (s.P.hi[i] < s.b1[0] + e) & (s.T.lo[j] > -s.b1[1] - e) & (s.T.hi[j] < s.b1[1] + e)
        assert not (blk & ~mov).any(), 'the coat is too thin for the lattice'
        s.blk, s.coat = np.flatnonzero(blk), np.flatnonzero(mov & ~blk); g, gw = GX[s.gp]
        def pts(S, b): z = S.b[(S.b > -b - e) & (S.b < b + e)]; d = np.diff(z)[:, None]; return (z[:-1, None] + d * (g + 1) / 2).ravel(), (d * gw / 2).ravel()
        (u, wu), (v, wv) = pts(s.P, s.b1[0]), pts(s.T, s.b1[1]); u, v = [q.ravel() for q in np.meshgrid(u, v, indexing='ij')]; s.w = np.outer(wu, wv).ravel(); s.X_ = np.c_[u, v]; s.inn = (abs(u) < a) & (abs(v) < b); s.ix, s.t = s.table(s.X_)
        s.m = s.w[s.inn]; q = s.inn; mk = lambda d, q=slice(None): sp.csr_matrix((d[q].ravel(), (np.repeat(np.arange(len(d[q])), 16), s.ix[q].ravel())), (len(d[q]), s.nb)); s.mk = mk
        s.Bb = mk(s.t[0], q)[:, s.blk]; s.D1 = [mk(s.t[k], q)[:, s.blk] for k in (1, 2)]; W = sp.diags(s.m); s.fitA = la.cho_factor((s.Bb.T @ W @ s.Bb).toarray()); s.fit = lambda f: la.cho_solve(s.fitA, s.Bb.T @ (s.m[:, None] * f)); s.gr = s.fit(s.X_[q])
        o = s.Bb.T @ s.m; s.latA = la.cho_factor((s.D1[0].T @ W @ s.D1[0] + s.D1[1].T @ W @ s.D1[1]).toarray() + np.outer(o, o)); s.lattice = lambda F, c: la.cho_solve(s.latA, s.D1[0].T @ (s.m[:, None] * F[:, :, 0]) + s.D1[1].T @ (s.m[:, None] * F[:, :, 1]) + o[:, None] * c * s.m.sum())      # the map whose slopes fit F best, mean place c
        A = sum(c * (mk(s.t[k], ~q).T @ sp.diags(s.w[~q]) @ mk(s.t[k], ~q)) for k, c in ((3, 1), (4, 2), (5, 1))).tocsr(); s.ext = -la.solve(A[s.coat][:, s.coat].toarray(), A[s.coat][:, s.blk].toarray(), assume_a='pos'); s.act_ = None
        s.cor = s.table(np.array([[-a, -b], [a, -b], [a, b], [-a, b]]) * (1 - 1e-12))
    def films(s, c): return []
    def table(s, X):
        i, p, p1, p2 = s.P(X[:, 0]); j, t, t1, t2 = s.T(X[:, 1]); f = lambda a, b: (a[:, :, None] * b[:, None, :]).reshape(len(X), 16); return (i[:, :, None] * s.T.n + j[:, None, :]).reshape(len(X), 16), [f(p, t), f(p1, t), f(p, t1), f(p2, t), f(p1, t1), f(p, t2)]
    def full(s, db): d = np.zeros((s.nb, 2)); d[s.blk] = db; d[s.coat] = s.ext @ db; return d
    def frame(s, xb, th):
        """lab places of the block's numbers -> pose (middle, turn) and what is left, in the frame"""
        x = s.Bb @ xb; c = s.m @ x / s.m.sum(); H = (s.m[:, None] * (x - c)).T @ s.X_[s.inn]; a = np.arctan2(H[1, 0] - H[0, 1], H[0, 0] + H[1, 1]); a = th + (a - th + np.pi) % (2 * np.pi) - np.pi; return np.r_[c, a], s.full((xb - c) @ rot(a) - s.gr)
    def near_(s, c, d, v=None, dd=None):
        """at the points of block and inner coat: lab slopes of the functions (first two, three second), weight; with v, dd (speeds of pose and d): the lattice's speed and its slopes"""
        q = d[s.ix]; g = lambda k, z=q: np.einsum('pi,pic->pc', s.t[k], z); Y = np.stack([g(1), g(2)], 2) + I2; y = s.X_ + g(0); J = Y[:, 0, 0] * Y[:, 1, 1] - Y[:, 0, 1] * Y[:, 1, 0]
        A = np.empty_like(Y); A[:, 0, 0], A[:, 1, 1], A[:, 0, 1], A[:, 1, 0] = Y[:, 1, 1] / J, Y[:, 0, 0] / J, -Y[:, 0, 1] / J, -Y[:, 1, 0] / J; R = rot(c[2]); Q = A @ R.T        # d(lattice)/d(lab)
        f = np.stack([s.t[1], s.t[2]], 1); G = np.einsum('pka,pki->pai', Q, f); Gf = np.einsum('pka,pki->pai', A, f); H = np.stack([s.t[3], s.t[4], s.t[4], s.t[5]], 1).reshape(-1, 2, 2, 16) - np.einsum('pci,pckl->pkli', Gf, np.stack([g(3), g(4), g(4), g(5)], 2).reshape(-1, 2, 2, 2)); H = np.einsum('pka,plb,pkli->pabi', Q, Q, H, optimize=True)
        w = np.where(s.inn, s.w, s.w * J); o = [G[:, 0], G[:, 1], H[:, 0, 0], H[:, 0, 1], H[:, 1, 1]], w, J
        if v is None: return o
        q = dd[s.ix]; r = y @ R.T; V = np.array(v[:2]) + v[2] * np.c_[-r[:, 1], r[:, 0]] + g(0, q) @ R.T; dV = v[2] * np.array([[0, -1.], [1, 0]]) + R @ np.stack([g(1, q), g(2, q)], 2) @ Q; return o + (V, dV)
    def all(s, c, d, x=None, v=None, dd=None):
        """mass, viscous (and, with a state x: rate + transport) of everything; at the end pose also the slopes of the speed at the block's points"""
        Z = Two.mats(s, c, x, v if v is not None else (0, 0, 0)); o = s.near_(c, d, v, dd); (fx, fy, xx, xy, yy), w = o[0], o[1]; n = len(w); pad = lambda a, q=slice(None): sp.csr_matrix((a[q].ravel(), 4 + s.ix[q].ravel(), np.arange(0, a[q].size + 1, 16)), (len(a[q]), s.N)); w = w[:, None]
        nu = np.where(s.inn, s.mub, s.nu)[:, None]; Wx, Wy = pad(s.rho * w * fx).T, pad(s.rho * w * fy).T; M = Z[0] + Wx @ pad(fx) + Wy @ pad(fy)
        if x is not None:
            V, dV = o[3], o[4]; q = x[4:][s.ix]; ux, uy = (q * fy).sum(1), -(q * fx).sum(1); ux, uy = [np.where(s.inn, a, b)[:, None] for a, b in ((V[:, 0], ux), (V[:, 1], uy))]; V0, V1 = V[:, :1], V[:, 1:]; e = lambda i, j: dV[:, i, j][:, None]
            return M, Z[2] + Wy @ pad((ux - V0) * xy + (uy - V1) * yy - e(0, 1) * fx - e(1, 1) * fy) + Wx @ pad((ux - V0) * xx + (uy - V1) * xy - e(0, 0) * fx - e(1, 0) * fy)
        K = Z[1] + pad(nu * w * (xx - yy)).T @ pad(xx - yy) + 4 * pad(nu * w * xy).T @ pad(xy); k = s.inn; return M, K, [[pad(xy, k), pad(yy, k)], [pad(-xx, k), pad(-xy, k)]], [pad(fy, k), pad(-fx, k)], o[2]
sq = lambda F: (F**2).sum((1, 2)); det = lambda F: F[:, 0, 0] * F[:, 1, 1] - F[:, 0, 1] * F[:, 1, 0]
def middle(L, t): return np.linalg.inv(I2 - t / 2 * L)
def run(case, out, cell=.5, dt=.05, e=.25, store='mid', G=None, Gx=1., mub=0., T=None, h0=.03, g=.4, coat=.5, rho=100., tol=1e-6, most=20, sums=0, gp=5, L=(8, 6), say=1):
    o = CASE[case]; G = float(G or o['G']) * Gx; T = float(T or o['T']); t0 = time.time(); s = Soft(mub=mub, L=L, H=cell, D=2 * cell + coat, h0=h0, g=g, rho=rho, gp=int(gp)); k = s.inn; m, X = s.m, s.X_[k]; F = np.tile(rot(o['th']) @ o['F0'], (len(m), 1, 1)); xm = s.fit(X @ F[0].T + C0); th = o['th']
    lat = lambda xb: np.stack([s.D1[0] @ xb, s.D1[1] @ xb], 2); c, d = s.frame(xm, th); x = xo = np.zeros(s.N); M0, K, Ls, U, J = s.all(c, d); act = s.lists(c)[0][4:]; vb = np.zeros_like(xm); El = lambda F: G / 2 * float(m @ (sq(F) - 2)); q2 = lambda M, a: float(a @ (M @ a)) / 2; E = E0 = El(F); rows = []; tot = 0.; Lv = np.zeros_like(F); mean = lambda xb: s.m @ (s.Bb @ xb) / s.m.sum()
    slope = lambda y: np.stack([np.stack([Ls[a][b] @ y for b in (0, 1)], 1) for a in (0, 1)], 1); speed = lambda y: np.stack([U[0] @ y, U[1] @ y], 1); push = lambda t: o.get('f0', 0.) * gt(t) * (PA + X @ PB.T)
    print('N', s.N, 'body', s.nb, 'block', len(s.blk), 'coat', len(s.coat), 'points', len(s.w), len(m), 'lines', len(s.P.b), len(s.T.b), 'E0', E0, 'sec', round(time.time() - t0, 1), flush=True)
    for n in range(1, round(T / dt) + 1):
        t = n * dt; xg = xm + dt * vb if sums or store == 'grid' else s.lattice(2 * middle(Lv, dt) @ F - F, mean(xm) + dt * mean(vb)); c1, d1 = s.frame(xg, c[2]); v, dd = (c1 - c) / dt, (d1 - d) / dt; new = s.lists(c1)[0][4:]; both = np.union1d(act, new); M1, K, Ls, U, J = s.all(c1, d1); A = [[M0 / 2, 0], [0, M1 / 2]]
        for u in (.5 - 12**-.5, .5 + 12**-.5):         # stage 1: moving and carrying (two.py's march, final form)
            Mq, N = s.all(c + u * (c1 - c), d + u * (d1 - d), x + u * (x - xo), v, dd); S = dt / 2 * (N - N.T) / 2; p = (1 - u, u)
            for i in (0, 1):
                for j in (0, 1): A[i][j] = A[i][j] + p[i] * p[j] * S + (j - i) * Mq / 4
        f = np.r_[both, both + s.N]; A = sp.bmat(A, format='csr'); y = np.zeros(2 * s.N); y[f] = factor(A[f][:, f], False)(np.r_[M0 @ x, np.zeros(s.N)][f]); a, b = y[:s.N], y[s.N:]; l1 = q2(M0, a - x); K0 = q2(M0, x); Kb = q2(M1, b); hand1 = Kb + l1 - K0
        # stage 2: the symmetric positive solve, a middle part and a backward part
        A2 = M1[new][:, new]; K2 = K[new][:, new]; B = [[Ls[i][j][:, new] for j in (0, 1)] for i in (0, 1)]; D = W = l2 = lE = handE = 0.; P = []; xn = xm; un = b; tn = t - dt; Fo = lat(xm) if store == 'grid' else F; Eo = El(Fo)
        for tau, mid in ((1 - e) * dt, True), (e * dt, False):
            if tau <= 0: continue
            al, z = (tau / 2, 2 / tau) if mid else (tau, 1 / tau); Fs = Fo if store == 'mid' else Fo + tau / 2 * slope(un) @ Fo; ld = push(tn + tau / 2 if mid else tn + tau) * m[:, None]; base = z * (M1 @ un)[new] + U[0][:, new].T @ ld[:, 0] + U[1][:, new].T @ ld[:, 1]
            Xs, Rs = [], []
            for it in range(1, int(most) + 1):
                R = [sp.diags(Fs[:, 0, j]) @ B[i][0] + sp.diags(Fs[:, 1, j]) @ B[i][1] for i in (0, 1) for j in (0, 1)]; Q = z * A2 + K2 + G * al * sum(r.T @ sp.diags(m) @ r for r in R); r = base - G * sum(q.T @ (m * Fo[:, i // 2, i % 2]) for i, q in enumerate(R)); y = np.zeros(s.N); y[new] = factor(Q)(r); Lp = slope(y)
                if store != 'mid': break
                Fn = middle(Lp, tau) @ Fo; err = abs(Fn - Fs).max()
                if err < tol or it == most: break
                Xs.append(Fs.ravel()); Rs.append((Fn - Fs).ravel()); Xs, Rs = Xs[-5:], Rs[-5:]; Fs = Fn
                if len(Xs) > 1: dR, dX = np.diff(Rs, axis=0).T, np.diff(Xs, axis=0).T; Fs = (Fn.ravel() - (dX + dR) @ np.linalg.lstsq(dR, Rs[-1], rcond=1e-10)[0]).reshape(Fn.shape)      # mix the last passes
            inc = tau * Lp @ Fs; F1 = 2 * middle(Lp, tau) @ Fo - Fo if store == 'mid' else Fo + inc; paid = G * float(m @ ((Fo + (al / tau) * inc) * inc).sum((1, 2))); E1 = El(F1); le = 0. if mid else G / 2 * float(m @ sq(inc)); handE += E1 - Eo - paid + le; lE += le
            D += tau * float(y @ (K @ y)); W += tau * float((ld * speed(y)).sum()); nx = 2 * y - un if mid else y; l2 += 0. if mid else q2(M1, y - un); xn = xn + tau * s.fit(speed(y)); un, Fo, Eo = nx, F1, E1; tn += tau; P.append(it)
        if store == 'grid': E1 = El(lat(xn)); handE += E1 - Eo; Eo = E1
        off = abs(s.Bb @ (xn - xg)).max(); F = Fo; xm = xn if sums or store == 'grid' else s.lattice(F, mean(xn)); Lv = slope(un); Kn = q2(M1, un); tot += Kn + Eo - K0 - E + D - W; vb = s.fit(speed(un)); jac = det(F); cor = np.einsum('pi,pic->pc', s.cor[1][0], s_put(s, xm)[s.cor[0]]); pc, _ = s.frame(xm, c1[2])
        rows.append(dict(t=t, E=Eo, K=Kn, D=D, W=W, step=Kn + Eo - K0 - E + D - W, total=tot, hand1=hand1, loss1=l1, loss2=l2, lossE=lE, handE=handE, vol=[jac.min(), jac.max()], where=X[jac.argmin()].tolist(), latJ=[J.min(), J.max()], area=float(m @ det(lat(xm)) / m.sum()), off=off, strain_off=float(np.sqrt(m @ sq(lat(xm) - F) / m.sum())), pose=pc.tolist(), corners=cor.ravel().tolist(), passes=P, n=len(new), rim=float((np.minimum(c1[:2], np.array(L) - c1[:2]) - abs(rot(c1[2])) @ s.R1).min()), born=len(np.setdiff1d(new, act)), pts=len(s.w) + sum(s.npt)))
        r = rows[-1]; xo, x, c, d, act, M0, E = x, un, c1, d1, new, M1, Eo
        if say: print('%.3f E %.4f K %.4f step %+.1e | hand1 %+.0e loss1 %.1e loss2 %.1e lossE %.1e handE %+.1e | vol %.4f %.4f lat %.3f %.3f area %.5f off %.1e strain off %.1e pass %s n %d c %.4f %.4f %.4f %ds' % (t, Eo, Kn, r['step'], hand1, l1, l2, lE, handE, *r['vol'], *r['latJ'], r['area'], off, r['strain_off'], P, len(new), *pc, time.time() - t0), flush=True)
        json.dump(dict(case=case, args=sys.argv[1:], E0=E0, N=s.N, rows=rows), open(out, 'w'))
        if not np.isfinite(Eo + Kn) or Eo + Kn > 5e3 or J.min() <= 0: print('broken'); break
    print('sec %.0f, GB %.2f' % (time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20))
def s_put(s, xb): z = np.zeros((s.nb, 2)); z[s.blk] = xb; return z
def rigid(out, cell=.5, dt=.05, h0=.03, g=.4, coat=.5, T=1.):
    """the rigid box of two.py under the same push (total force, total torque of the pushed block)"""
    s = Box(L=(8, 6), H=cell, D=2 * cell + coat, h0=h0, g=g, rho=100., rb=100.); a, b = s.box; tq = .5 * (4 * a**3 * b / 3 - 4 * a * b**3 / 3); th = [.3]
    O = march(s, dt, T, c0=(*C0, .3), push=lambda t: 250. * gt(t) * np.array([s.area * PA[0], s.area * PA[1], tq * np.cos(th[-1])])); json.dump(dict(rows=[dict(t=r['t'], pose=r['c'].tolist(), q=r['q'].tolist(), E=r['E']) for r in O]), open(out, 'w'))
    for r in O: print('%.3f' % r['t'], r['c'].round(5), r['q'].round(5), round(r['E'], 4))
if __name__ == '__main__':
    kv = dict(z.split('=') for z in sys.argv[3:]); kv = {a: b if a == 'store' else float(b) for a, b in kv.items()}; rigid(sys.argv[2], **kv) if sys.argv[1] == 'rigid' else run(sys.argv[1], sys.argv[2], **kv)
