"""jm.py: one step of multi.march2 taken apart, so that the same step can be solved with other sets of functions at the same place.
prep: every matrix of the step (no set in it). fin: the two solves for given sets. ridge > 0: nobody is left out, every function carries ridge x (its mass alone) as a mass of its own."""
import sys, json, os, time, resource, numpy as np, scipy.sparse as sp, multi as m, sc
from multi import EPS, lin
dot = lambda M, a: a @ (M @ a) / 2
def gram(S, w, i, j):                          # integral of w f^(i) f^(j) over the whole spline
    g, q = m.GX[8]; h = np.diff(S.b); x = (S.b[:-1, None] + h[:, None] * (g + 1) / 2).ravel(); q = (h[:, None] * q / 2).ravel() * w(x); k, *v = S(x); n = len(x); B = [sp.csr_matrix((np.ravel(v[l]), (np.repeat(np.arange(n), 4), k.ravel())), (n, S.n)) for l in (i, j)]; return B[0].T @ sp.diags(q) @ B[1]
def ghost(f, wk):                               # every potential's own energy over its WHOLE grid, as if the others weren't there: rho (|grad psi|^2 + wk h^2 (lap psi)^2), h the grid's plain cell. Constant in time
    one = lambda x: 1 + 0 * x; k = lambda A, B: sp.kron(A, B, format='csr'); L = []
    for b in [*f.B, f]:
        if b is not f: L.append(sp.csr_matrix((4, 4)))
        if b is not f and not hasattr(b, 'T'):  # split triangles: the same energy over every triangle, h each triangle's own size
            t = b.t; c = t.c, t.Q if hasattr(t, 'Q') else None; t.c, t.Q = np.zeros(2), np.eye(2); X, w = t.points(None, 5); I, V = t.funcs(X); h = t.h[t.find(X)]; r = np.repeat(np.arange(len(X)), I.shape[1]); k_ = np.where(I >= 0, I, t.n).ravel(); B = [sp.csr_matrix((np.ravel(v), (r, k_)), (len(X), t.n + 1))[:, :t.n] for v in (V[1], V[2], V[3] + V[5])]; L.append(sum((q.T @ sp.diags(w * z) @ q for q, z in zip(B, (1, 1, wk * h * h))))); t.c, t.Q = c; continue
        P, T, h = (f.X, f.Y, f.H) if b is f else (b.P, b.T, b.H)
        if isinstance(b, m.Disc):
            R = b.R; w = lambda p: (lambda x: (R + x)**float(p)); G = lambda p, i, j: gram(P, w(p), i, j); A = [[gram(T, one, i, j) for j in range(3)] for i in range(3)]; M = k(G(1, 1, 1), A[0][0]) + k(G(-1, 0, 0), A[1][1])
            if wk: X = [(0, 2, 0), (-1, 1, 0), (-2, 0, 2)]; M = M + wk * h * h * sum(k(G(1 + a[0] + c[0], a[1], c[1]), A[a[2]][c[2]]) for a in X for c in X)
        else:
            A, B = [[[gram(S, one, i, j) for j in range(3)] for i in range(3)] for S in (P, T)]; M = k(A[1][1], B[0][0]) + k(A[0][0], B[1][1])
            if wk: M = M + wk * h * h * (k(A[2][2], B[0][0]) + k(A[0][0], B[2][2]) + k(A[2][0], B[0][2]) + k(A[0][2], B[2][0]))
        L.append(M)
    D = f.rho * sp.block_diag(L, format='csr'); z = np.zeros(f.N); z[np.setdiff1d(np.flatnonzero(f.may), f.told)] = 1; return sp.csr_matrix(sp.diags(z) @ D @ sp.diags(z))
def wlaw(f):                                    # the water's own mass and loss of every grid's own potential (rigid motion, constant, functions), UNWEIGHTED, over its whole grid in the water, in the grid's frame
    I, J, VM, VK = [], [], [], []; g, q = m.GX[6]; ln = lambda b: ((b[:-1, None] + np.diff(b)[:, None] * (g + 1) / 2).ravel(), (np.diff(b)[:, None] * q / 2).ravel())
    def put(ix, V, w): n = ix.shape[1]; A = np.stack([V[1], V[2]]); B = np.stack([V[3] - V[5], 2 * V[4]]); I.append(np.repeat(ix, n, 1).ravel()); J.append(np.tile(ix, (1, n)).ravel()); VM.append(np.einsum('dpi,dpj,p->pij', A, A, f.rho * w).ravel()); VK.append(np.einsum('dpi,dpj,p->pij', B, B, f.nu * w).ravel())
    for k, b in enumerate(f.B):
        if isinstance(b, m.Disc): r, w = ln(b.sb); t, v = ln(b.T.b); X = np.stack([np.outer(b.R + r, np.cos(t)).ravel(), np.outer(b.R + r, np.sin(t)).ravel()], 1); W = np.outer(w * (b.R + r), v).ravel()
        elif hasattr(b, 'T'): x, w = ln(b.P.b); y, v = ln(b.T.b); X = np.stack([np.repeat(x, len(y)), np.tile(y, len(x))], 1); W = np.outer(w, v).ravel(); o = (abs(X[:, 0]) > b.box[0]) | (abs(X[:, 1]) > b.box[1]); X, W = X[o], W[o]
        else: c = b.t.c, b.t.Q; b.t.c, b.t.Q = np.zeros(2), np.eye(2); X, W = b.t.points(None, 6); b.t.c, b.t.Q = c
        i, a = b.own(np.zeros(3), X[:, 0], X[:, 1]); x, y = X[:, :1], X[:, 1:]; z, e = 0 * x, 1 + 0 * x; P = [np.concatenate(u, 1) for u in ((y, -x, -(x * x + y * y) / 2, e, a[0]), (z, -e, -x, z, a[1]), (e, z, -y, z, a[2]), (z, z, -e, z, a[3]), (z, z, z, z, a[4]), (z, z, -e, z, a[5]))]; put(np.concatenate([np.tile(f.o[k] + np.arange(4), (len(X), 1)), f.o[k] + 4 + i], 1), P, W)
    x, w = ln(f.X.b); y, v = ln(f.Y.b); i, a, a1, a2 = f.X(np.repeat(x, len(y))); j, b, b1, b2 = f.Y(np.tile(y, len(x))); p = lambda u, v: (u[:, :, None] * v[:, None, :]).reshape(len(u), 16); put(f.r0 + (i[:, :, None] * f.Y.n + j[:, None, :]).reshape(-1, 16), [None, p(a1, b), p(a, b1), p(a2, b), p(a1, b1), p(a, b2)], np.outer(w, v).ravel())
    I, J = np.concatenate(I), np.concatenate(J); return [sp.csr_matrix((np.concatenate(V), (I, J)), (f.N, f.N)) for V in (VM, VK)]
class Go:
    def __init__(s, form, dt, pose, rate, ridge=0., nuf=None, kind='diag', wk=1., carry='old', agree=0.):
        m.AGREE = agree
        s.carry = carry; s.eps = ridge if kind == 'law' else 0.
        if s.eps: s.W = [s.eps * A for A in wlaw(form)]
        s.s, s.dt, s.pose, s.rate, s.ridge = form, dt, pose, rate, ridge; f = form; s.o = f.told; s.may = np.setdiff1d(np.flatnonzero(f.may), f.told); s.alone = np.maximum(f.rho, 1e-300) * f.alone; d = ridge * s.alone; d[~f.may] = 0; d[f.told] = 0; s.D = sp.csr_matrix((f.N, f.N)) if kind == 'law' else sp.diags(d) if kind == 'diag' or not ridge else ridge * ghost(f, wk if kind == 'bend' else 0.); s.nuf = nuf
        c = np.array(pose(0.), float); M0 = f.assemble(c, False)[0]; s.act = s.set(np.diag(M0)); x = np.zeros(f.N); x[s.o] = np.array(rate(0.), float).ravel(); M0 = sp.csr_matrix(M0) + s.weak(c)
        if abs(x).max() > 0: x = lin(M0, 0 * x, s.act, x)[0]
        s.st = dict(x=x, xo=x, c=c, co=c, act=s.act, M0=M0, q=x[s.o], n=0, x0=0.)
    def weak(s, c, k=0):                        # the weak law at the places c: its speeds are along the body's axes
        if not s.eps: return s.D if k == 0 else 0 * s.D
        T = sp.lil_matrix(sp.eye(s.s.N))
        for o, q in zip(s.s.o, np.real(c)): T[o:o + 2, o:o + 2] = m.rot(q[2]).T
        T = sp.csr_matrix(T); return sp.csr_matrix(T.T @ s.W[k] @ T)
    def set(s, d, tau=None):
        if s.ridge: return s.may
        return s.may[d[s.may] > (tau or s.s.tau) * s.alone[s.may]]
    def read(s, c0, cu, X, W, x):               # the flow x as it was at the places c0, read where each point came from: points move with the bodies by the bodies' own weights, so a surface goes to the same surface
        Y = X.copy()
        for i, (a, b) in enumerate(zip(c0, cu)): Y += W[:, i, None] * (a[:2] + (X - b[:2]) @ m.rot(a[2] - b[2]).T - X)
        g = m.AGREE; m.AGREE = 0.; v = m.flow(s.s, c0, Y, x); m.AGREE = g; return v
    def prep(s, st, way=None, ab=None):                  # way: extra move of the places, smooth in the step, ends with speed nought; the old flow and place stay
        f, dt = s.s, s.dt; n = st['n'] + 1; t = n * dt; w = np.zeros((f.nbod, 3)) if way is None else np.asarray(way, float); z = lambda u: u * u * (3 - 2 * u); z1 = lambda u: 6 * u * (1 - u) / dt
        c1 = np.array(s.pose(t), float) + w; M1, K1 = f.assemble(c1); d = np.diag(M1).copy(); M1, K1 = sp.csr_matrix(M1) + s.weak(c1), sp.csr_matrix(K1) + s.weak(c1, 1); K1 = K1 * (s.nuf(w) if s.nuf else 1.); npt = sum(f.npt); A = [[st['M0'] / 2, 0], [0, M1 / 2]]
        for u in (.5 - 12**-.5, .5 + 12**-.5):
            cu = np.array(s.pose(t - dt + u * dt), float) + z(u) * w; vu = np.array(s.rate(t - dt + u * dt), float) + z1(u) * w; px, pw = f.points(cu); R = f.rows(cu + 1j * EPS * vu, px, pw); wind = None
            if s.carry == 'read': W = f.wts; v0 = s.read(st['c'], cu, px, W, st['x']); wind = v0 + u * (v0 - s.read(st['co'], cu, px, W, st['xo'])) if st['n'] else v0
            Mq, N = f.carry(R, vu, st['x'] + u * (st['x'] - st['xo']) if ab is None and s.carry != 'flat' else st['x'] if ab is None else (1 - u) * ab[0] + u * ab[1], wind); S = sp.csr_matrix(dt / 2 * ((N - N.T) / 2)); Mq = sp.csr_matrix(Mq) + s.weak(cu); p = (1 - u, u); del N
            for i in (0, 1):
                for j in (0, 1): A[i][j] = A[i][j] + p[i] * p[j] * S + (j - i) * Mq / 4
        return dict(A=sp.bmat(A, format='csr'), M1=M1, K1=K1, d=d, c1=c1, t=t, n=n, q1=np.array(s.rate(t), float).ravel(), npt=npt)
    def fin(s, st, P, new=None, act=None):
        N, dt, o = s.s.N, s.dt, s.o; M0, M1, K1, x = st['M0'], P['M1'], P['K1'], st['x']; new = s.set(P['d']) if new is None else new; act = st['act'] if act is None else act; f = np.union1d(act, new); fa = f[M0.diagonal()[f] > 0]
        y = np.zeros(2 * N); y[o] = y[N + o] = st['q']; y, R = lin(P['A'], np.r_[M0 @ x, np.zeros(N)], np.r_[fa, f[P['M1'].diagonal()[f] > 0] + N], y, False); a, b = y[:N], y[N:]; Ra, Rb = R[o], R[N + o]; W1 = Ra @ a[o] + Rb @ b[o]
        y = np.zeros(N); y[o] = P['q1']; x1, R2 = lin(M1 + dt * K1, M1 @ b, new, y); R2 = R2[o]; Di = dt * (x1 @ (K1 @ x1)); E0, E1 = dot(M0, x), dot(M1, x1); W = W1 + R2 @ x1[o]
        w = lambda x, c, k: x @ (s.weak(c, k) @ x); Eo = E1 - w(x1, P['c1'], 0) / 2 - E0 + w(x, st['c'], 0) / 2 + Di - dt * w(x1, P['c1'], 1) - W        # the ordinary energy's own line, without the weak law's
        r = dict(rise=Eo, F=((Ra + Rb + R2) / dt), F1=(Ra + Rb) / dt, E=E1, false=E1 - E0 + Di - W, W=W, l1=dot(M0, a - x), l2=dot(M1, x1 - b), n=len(new), ab=(a, b)); return r, dict(x=x1, xo=x, c=P['c1'], co=st['c'], act=new, M0=M1, q=P['q1'], n=P['n'])
    def adv(s, st, way=None):                   # carry='two': the first stage once more, carried by the flow it found itself
        P = s.prep(st, way); q = s.fin(st, P)
        if s.carry == 'two': P = s.prep(st, way, q[0]['ab']); q = s.fin(st, P)
        return P, *q
    def run(s, T, say=None):
        out = []
        while s.st['n'] < round(T / s.dt): P, r, new = s.adv(s.st); r['t'] = P['t']; out.append(r); say and say(r, P); s.st = new
        return out
def size(F, hold): F = np.asarray(F).reshape(-1, 3); return np.hypot(F[:, 0], F[:, 1]) / hold     # a body's force error, share of its holding force
def who(f, i):                                  # which function: ('b', body, along, around) or ('r', ix, iy)
    if i >= f.r0: a, b = divmod(int(i - f.r0), f.Y.n); return ['r', a, b]
    k = int(np.searchsorted(f.o, i, 'right') - 1); q = int(i - f.o[k]) - 4
    if q >= 0 and not hasattr(f.B[k], 'T'): return ['b%d' % k, q, 0]
    return ['b%d' % k, *divmod(q, f.B[k].T.n)] if q >= 0 else ['c%d' % k, q, 0]
def gb(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
