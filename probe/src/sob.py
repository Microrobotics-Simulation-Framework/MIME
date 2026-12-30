"""A soft block in the two-grid form. The block's lattice runs through block and coat; its map is place = frame[X + d(X)], frame = the block's best straight map, d a spline on the same lattice: in the block the matter's own, in the coat
its least-bending continuation, nought before the fade begins. Room, fade, cut sums: two.py (Box). Strain at the block's own sum points, moved by the slope the solve paid for at the true middle of the step.
python sob.py CASE OUT cell=.5 dt=.05 [e=.25] [store=mid|book|grid] [G=] [Gx=1.1] [mub=0] [T=] [h0= g= coat=]"""
import sys, json, time, resource, numpy as np, scipy.sparse as sp, scipy.linalg as la
from two import Box, Two, GX, factor, march, split, fill, smooth
I2 = np.eye(2); rot = lambda a: np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
S_ = np.array([[1., .2], [0., 1.]])
CASE = dict(release=dict(G=1000., th=0., F0=S_, T=2.), dense=dict(G=1000., th=.3, F0=I2, T=1., f0=250.), stiff=dict(G=1e5, th=.3, F0=I2, T=1., f0=250.),
            hard=dict(G=1e4, th=.3, F0=I2, T=1., f0=2500., rho=1000.), softer=dict(G=100., th=.3, F0=I2, T=1., f0=250.))
C0, PA, PB = np.array([3.87, 3.06]), np.array([1., .3]), np.array([[0, .5], [.5, 0]]); gt = lambda t: np.sin(np.pi * t / .6)**2 if 0 < t < .6 else 0.
class Soft(Box):
    def __init__(s, mub=0., turn_only=0, **k):
        Box.__init__(s, rb=0., **k); n = s.near; x, y = s.P.b, s.T.b; e = 1e-9; s.b1 = np.array([S.b[S.b <= b + e].max() for S, b in ((s.P, s.b0[0]), (s.T, s.b0[1]))])     # last lines before the fade
        s.cells, s.near = s.cells[~n], np.zeros((~n).sum(), bool); s.body = 4 + np.arange(s.nb); s.mub = mub; s.turn_only = turn_only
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
        s.i2 = s.m @ s.X_[q]**2; s.cor = s.table(np.array([[-a, -b], [a, -b], [a, b], [-a, b]]) * (1 - 1e-12))
    def films(s, c): return []
    def table(s, X):
        i, p, p1, p2 = s.P(X[:, 0]); j, t, t1, t2 = s.T(X[:, 1]); f = lambda a, b: (a[:, :, None] * b[:, None, :]).reshape(len(X), 16); return (i[:, :, None] * s.T.n + j[:, None, :]).reshape(len(X), 16), [f(p, t), f(p1, t), f(p, t1), f(p2, t), f(p1, t1), f(p, t2)]
    def full(s, db): d = np.zeros((s.nb, 2)); d[s.blk] = db; d[s.coat] = s.ext @ db; return d
    def frame(s, xb):
        """lab places of the block's numbers -> frame (middle, best straight map A: turn and mean stretch) and what is left, in the frame"""
        x = s.Bb @ xb; X = s.X_[s.inn]; c = s.m @ x / s.m.sum(); A = (s.m[:, None] * (x - c)).T @ X @ np.linalg.inv((s.m[:, None] * X).T @ X)
        if s.turn_only: a = np.arctan2(A[1, 0] * s.i2[0] - A[0, 1] * s.i2[1], A[0, 0] * s.i2[0] + A[1, 1] * s.i2[1]); A = rot(a)
        return np.r_[c, A.ravel()], s.full((xb - c) @ np.linalg.inv(A).T - s.gr)
    def alive(s, c):                       # room functions are off only where the weight is one on their whole support
        Q = np.linalg.inv(c[2:].reshape(2, 2)); on = False
        for p in (s.X.lo[s.ri], s.X.hi[s.ri]):
            for q in (s.Y.lo[s.rj], s.Y.hi[s.rj]): y = np.c_[p - c[0], q - c[1]] @ Q.T; on = on | (abs(y[:, 0]) > s.b0[0] + s.tip) | (abs(y[:, 1]) > s.b0[1] + s.tip)
        return on
    def points(s, c):
        """outer coat: its cells (straight in the lab) cut by the room's lines; water beyond: the room's cells cut by the lattice's rim"""
        A = c[2:].reshape(2, 2); Q = np.linalg.inv(A); P, n = s.cells @ A.T + c[:2], np.full(len(s.cells), 4); pad = lambda a, w: np.concatenate([a, np.repeat(a[:, -1:], w - a.shape[1], 1)], 1)
        for p, d in [(np.array([v, 0]), np.array([1., 0])) for v in s.X.b] + [(np.array([0, v]), np.array([0, 1.])) for v in s.Y.b]:
            g = (P - p) @ d; hit = (g.min(1) < -1e-14) & (g.max(1) > 1e-14)
            if not hit.any(): continue
            R = [(P[~hit], n[~hit])] + [q[:2] for q in split(P[hit], n[hit], p, d)]; w = max(q[0].shape[1] for q in R); P = np.concatenate([pad(q[0], w) for q in R]); n = np.concatenate([q[1] for q in R])
        q = P.mean(1); k = (q > 0).all(1) & (q < s.L).all(1); P, n = P[k], n[k]; s.pieces = len(P); ring = fill(P, n, s.gp)
        i, j = [q.ravel() for q in np.meshgrid(np.arange(len(s.X.b) - 1), np.arange(len(s.Y.b) - 1), indexing='ij')]; X, Y = s.X.b, s.Y.b; G = np.stack([np.c_[X[i], Y[j]], np.c_[X[i + 1], Y[j]], np.c_[X[i + 1], Y[j + 1]], np.c_[X[i], Y[j + 1]]], 1); U = (G - c[:2]) @ Q.T
        far = (U[..., 0].min(1) >= s.R1[0]) | (U[..., 0].max(1) <= -s.R1[0]) | (U[..., 1].min(1) >= s.R1[1]) | (U[..., 1].max(1) <= -s.R1[1]); out = [fill(G[far], np.full(far.sum(), 4), 4)]; R, n = G[~far], np.full((~far).sum(), 4)
        for k, sg in ((0, 1), (0, -1), (1, 1), (1, -1)):
            (a, na, _), (R, n, _) = split(R, n, c[:2] + sg * s.R1[k] * A[:, k], sg * Q[k])
            if len(a): out.append(fill(a, na, 4))
        return ring, tuple(np.concatenate([q[i] for q in out]) for i in (0, 1))
    def rows(s, c, v=None):
        """per point set: function numbers; d/dx, d/dy, xx, xy, yy and the rate of the first two; weight. psi = W x lattice + (1 - W) x room"""
        A = c[2:].reshape(2, 2); Q = np.linalg.inv(A); (x, w), (xo, wo) = s.points(c); y = (x - c[:2]) @ Q.T; i, t = s.table(y); one = lambda z, b: (lambda sg, q: (q[0], sg * q[1] / s.Bw, q[2] / s.Bw**2))(np.sign(z), smooth((abs(z) - b) / s.Bw))
        def lab(g1, g2, h11, h12, h22): (a, b), (e, f) = Q; return [a * g1 + e * g2, b * g1 + f * g2, a * a * h11 + 2 * a * e * h12 + e * e * h22, a * b * h11 + (a * f + b * e) * h12 + e * f * h22, b * b * h11 + 2 * b * f * h12 + f * f * h22]
        (a, a1, a2), (b, b1, b2) = one(y[:, 0], s.b0[0]), one(y[:, 1], s.b0[1]); W = (a * b)[:, None]; dW = [q[:, None] for q in lab(a1 * b, a * b1, a2 * b, a1 * b1, a * b2)]; f0, f = t[0], lab(*t[1:]); j, r0, r = s.room(x[:, 0], x[:, 1])
        mul = lambda w0, dw, g0, g: [w0 * g[0] + dw[0] * g0, w0 * g[1] + dw[1] * g0, w0 * g[2] + 2 * dw[0] * g[0] + dw[2] * g0, w0 * g[3] + dw[0] * g[1] + dw[1] * g[0] + dw[3] * g0, w0 * g[4] + 2 * dw[1] * g[1] + dw[4] * g0]; ride, stay = mul(W, dW, f0, f), mul(1 - W, [-q for q in dW], r0, r); s.npt = (len(x), len(xo))
        jo, _, ro = s.room(xo[:, 0], xo[:, 1]); z = 0 * ro[0]
        if v is None: v = np.zeros(6)
        dA = v[2:].reshape(2, 2); V = v[:2] + y @ dA.T; g = dA @ Q; vx, vy = V[:, :1], V[:, 1:]; carried = lambda q: [-(vx * q[0] + vy * q[1]), -(vx * q[2] + vy * q[3]) - g[0, 0] * q[0] - g[1, 0] * q[1], -(vx * q[3] + vy * q[4]) - g[0, 1] * q[0] - g[1, 1] * q[1]]
        wr = carried(dW); F = [np.concatenate(q, 1) for q in zip(ride + carried(ride)[1:], stay + [-wr[1] * r0 - wr[0] * r[0], -wr[2] * r0 - wr[0] * r[1]])]; return [(np.concatenate([4 + i, j], 1), F, w), (jo, ro + [z, z], wo)]
    def near_(s, c, d, v=None, dd=None):
        """at the points of block and inner coat: lab slopes of the functions (first two, three second), weight; with v, dd (speeds of pose and d): the lattice's speed and its slopes"""
        q = d[s.ix]; g = lambda k, z=q: np.einsum('pi,pic->pc', s.t[k], z); Y = np.stack([g(1), g(2)], 2) + I2; y = s.X_ + g(0); J = Y[:, 0, 0] * Y[:, 1, 1] - Y[:, 0, 1] * Y[:, 1, 0]
        A = np.empty_like(Y); A[:, 0, 0], A[:, 1, 1], A[:, 0, 1], A[:, 1, 0] = Y[:, 1, 1] / J, Y[:, 0, 0] / J, -Y[:, 0, 1] / J, -Y[:, 1, 0] / J; R = c[2:].reshape(2, 2); Q = A @ np.linalg.inv(R); J = J * np.linalg.det(R)        # Q = d(lattice)/d(lab)
        f = np.stack([s.t[1], s.t[2]], 1); G = np.einsum('pka,pki->pai', Q, f); Gf = np.einsum('pka,pki->pai', A, f); H = np.stack([s.t[3], s.t[4], s.t[4], s.t[5]], 1).reshape(-1, 2, 2, 16) - np.einsum('pci,pckl->pkli', Gf, np.stack([g(3), g(4), g(4), g(5)], 2).reshape(-1, 2, 2, 2)); H = np.einsum('pka,plb,pkli->pabi', Q, Q, H, optimize=True)
        w = np.where(s.inn, s.w, s.w * J); o = [G[:, 0], G[:, 1], H[:, 0, 0], H[:, 0, 1], H[:, 1, 1]], w, J
        if v is None: return o
        q = dd[s.ix]; dR = v[2:].reshape(2, 2); V = v[:2] + y @ dR.T + g(0, q) @ R.T; dV = (dR @ Y + R @ np.stack([g(1, q), g(2, q)], 2)) @ Q; return o + (V, dV)
    def all(s, c, d, x=None, v=None, dd=None):
        """mass, viscous (and, with a state x: rate + transport) of everything; at the end pose also the slopes of the speed at the block's points"""
        Z = Two.mats(s, c, x, v if v is not None else np.zeros(6)); o = s.near_(c, d, v, dd); (fx, fy, xx, xy, yy), w = o[0], o[1]; n = len(w); pad = lambda a, q=slice(None): sp.csr_matrix((a[q].ravel(), 4 + s.ix[q].ravel(), np.arange(0, a[q].size + 1, 16)), (len(a[q]), s.N)); w = w[:, None]
        nu = np.where(s.inn, s.mub, s.nu)[:, None]; Wx, Wy = pad(s.rho * w * fx).T, pad(s.rho * w * fy).T; M = Z[0] + Wx @ pad(fx) + Wy @ pad(fy)
        if x is not None:
            V, dV = o[3], o[4]; q = x[4:][s.ix]; ux, uy = (q * fy).sum(1), -(q * fx).sum(1); ux, uy = [np.where(s.inn, a, b)[:, None] for a, b in ((V[:, 0], ux), (V[:, 1], uy))]; V0, V1 = V[:, :1], V[:, 1:]; e = lambda i, j: dV[:, i, j][:, None]
            return M, Z[2] + Wy @ pad((ux - V0) * xy + (uy - V1) * yy - e(0, 1) * fx - e(1, 1) * fy) + Wx @ pad((ux - V0) * xx + (uy - V1) * xy - e(0, 0) * fx - e(1, 0) * fy)
        K = Z[1] + pad(nu * w * (xx - yy)).T @ pad(xx - yy) + 4 * pad(nu * w * xy).T @ pad(xy); k = s.inn; return M, K, [[pad(xy, k), pad(yy, k)], [pad(-xx, k), pad(-xy, k)]], [pad(fy, k), pad(-fx, k)], o[2]
sq = lambda F: (F**2).sum((1, 2)); det = lambda F: F[:, 0, 0] * F[:, 1, 1] - F[:, 0, 1] * F[:, 1, 0]
def middle(L, t): return np.linalg.inv(I2 - t / 2 * L)
def run(case, out, cell=.5, dt=.05, e=.25, store='mid', G=None, Gx=1., mub=0., T=None, h0=.03, g=.4, coat=.5, tol=1e-6, most=20, sums=0, turn_only=0, gp=5, L=(8, 6), say=1):
    o = CASE[case]; G = float(G or o['G']) * Gx; T = float(T or o['T']); rho = o.get('rho', 100.); t0 = time.time(); s = Soft(mub=mub, turn_only=turn_only, L=L, H=cell, D=2 * cell + coat, h0=h0, g=g, rho=rho, gp=int(gp)); k = s.inn; m, X = s.m, s.X_[k]; F = np.tile(rot(o['th']) @ o['F0'], (len(m), 1, 1)); xm = s.fit(X @ F[0].T + C0)
    lat = lambda xb: np.stack([s.D1[0] @ xb, s.D1[1] @ xb], 2); c, d = s.frame(xm); x = xo = np.zeros(s.N); M0, K, Ls, U, J = s.all(c, d); act = s.lists(c)[0][4:]; vb = np.zeros_like(xm); El = lambda F: G / 2 * float(m @ (sq(F) - 2)); q2 = lambda M, a: float(a @ (M @ a)) / 2; E = E0 = El(F); rows = []; tot = 0.; Lv = np.zeros_like(F); mean = lambda xb: s.m @ (s.Bb @ xb) / s.m.sum()
    slope = lambda y: np.stack([np.stack([Ls[a][b] @ y for b in (0, 1)], 1) for a in (0, 1)], 1); speed = lambda y: np.stack([U[0] @ y, U[1] @ y], 1); push = lambda t: o.get('f0', 0.) * gt(t) * (PA + X @ PB.T)
    print('N', s.N, 'body', s.nb, 'block', len(s.blk), 'coat', len(s.coat), 'points', len(s.w), len(m), 'lines', len(s.P.b), len(s.T.b), 'E0', E0, 'sec', round(time.time() - t0, 1), flush=True)
    for n in range(1, round(T / dt) + 1):
        t = n * dt; xg = xm + dt * vb if sums or store == 'grid' else s.lattice(2 * middle(Lv, dt) @ F - F, mean(xm) + dt * mean(vb)); c1, d1 = s.frame(xg); v, dd = (c1 - c) / dt, (d1 - d) / dt; new = s.lists(c1)[0][4:]; both = np.union1d(act, new); M1, K, Ls, U, J = s.all(c1, d1); A = [[M0 / 2, 0], [0, M1 / 2]]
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
        off = abs(s.Bb @ (xn - xg)).max(); F = Fo; xm = xn if sums or store == 'grid' else s.lattice(F, mean(xn)); Lv = slope(un); Kn = q2(M1, un); tot += Kn + Eo - K0 - E + D - W; vb = s.fit(speed(un)); jac = det(F); cor = np.einsum('pi,pic->pc', s.cor[1][0], s_put(s, xm)[s.cor[0]]); fr, _ = s.frame(xm); fr = np.r_[fr[:2], np.arctan2(fr[4] - fr[3], fr[2] + fr[5])]; pc = fr
        rows.append(dict(t=t, E=Eo, K=Kn, D=D, W=W, step=Kn + Eo - K0 - E + D - W, total=tot, hand1=hand1, loss1=l1, loss2=l2, lossE=lE, handE=handE, vol=[jac.min(), jac.max()], where=X[jac.argmin()].tolist(), latJ=[J.min(), J.max()], area=float(m @ det(lat(xm)) / m.sum()), off=off, strain_off=float(np.sqrt(m @ sq(lat(xm) - F) / m.sum())), pose=pc.tolist(), corners=cor.ravel().tolist(), passes=P, n=len(new), rim=float((np.minimum(c1[:2], np.array(L) - c1[:2]) - abs(c1[2:].reshape(2, 2)) @ s.R1).min()), born=len(np.setdiff1d(new, act)), pts=len(s.w) + sum(s.npt)))
        r = rows[-1]; xo, x, c, d, act, M0, E = x, un, c1, d1, new, M1, Eo
        if say: print('%.3f E %.4f K %.4f step %+.1e | hand1 %+.0e loss1 %.1e loss2 %.1e lossE %.1e handE %+.1e | vol %.4f %.4f lat %.3f %.3f area %.5f off %.1e strain off %.1e pass %s n %d c %.4f %.4f %.4f %ds' % (t, Eo, Kn, r['step'], hand1, l1, l2, lE, handE, *r['vol'], *r['latJ'], r['area'], off, r['strain_off'], P, len(new), *pc, time.time() - t0), flush=True)
        json.dump(dict(case=case, args=sys.argv[1:], E0=E0, N=s.N, rows=rows), open(out, 'w'))
        if not np.isfinite(Eo + Kn) or Eo + Kn > 5e4 or J.min() <= 0: print('broken'); break
    print('sec %.0f, GB %.2f' % (time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20))
def s_put(s, xb): z = np.zeros((s.nb, 2)); z[s.blk] = xb; return z
def rigid(out, cell=.5, dt=.05, h0=.03, g=.4, coat=.5, T=1.):
    """the rigid box of two.py under the same push (total force, total torque of the pushed block)"""
    s = Box(L=(8, 6), H=cell, D=2 * cell + coat, h0=h0, g=g, rho=100., rb=100.); a, b = s.box; tq = .5 * (4 * a**3 * b / 3 - 4 * a * b**3 / 3); th = [.3]
    O = march(s, dt, T, c0=(*C0, .3), push=lambda t: 250. * gt(t) * np.array([s.area * PA[0], s.area * PA[1], tq * np.cos(th[-1])])); json.dump(dict(rows=[dict(t=r['t'], pose=r['c'].tolist(), q=r['q'].tolist(), E=r['E']) for r in O]), open(out, 'w'))
    for r in O: print('%.3f' % r['t'], r['c'].round(5), r['q'].round(5), round(r['E'], 4))
if __name__ == '__main__':
    kv = dict(z.split('=') for z in sys.argv[3:]); kv = {a: b if a == 'store' else float(b) for a, b in kv.items()}; rigid(sys.argv[2], **kv) if sys.argv[1] == 'rigid' else run(sys.argv[1], sys.argv[2], **kv)
