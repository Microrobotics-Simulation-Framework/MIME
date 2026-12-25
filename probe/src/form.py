"""Plane slow flow as the curl of one stream function: shares of the wall potentials, gap functions times lattice splines."""
import time
import numpy as np, scipy.sparse as sp
from jets import mul, rec, dx, dy, potentials
from geom import Quad

VEC = 3000


def splines(P, h, i, j):
    """9 quadratic splines of the lattice box (i, j) as order-2 jets: (6, 9, npts)."""
    out = []
    for a, k in ((0, i), (1, j)):
        t = P[:, a] / h - k; o = np.ones_like(t)
        out.append((np.stack([(1 - t) ** 2 / 2, (1 + 2 * t - 2 * t * t) / 2, t * t / 2]),
                    np.stack([t - 1, 1 - 2 * t, t]) / h, np.stack([o, -2 * o, o]) / (2 * h * h)))
    (a0, a1, a2), (b0, b1, b2) = out; f = lambda a, b: (a[:, None] * b[None]).reshape(9, -1)
    return np.stack([f(a0, b0), f(a1, b0), f(a0, b1), f(a2, b0), f(a1, b1), f(a0, b2)])


def rigid(P, c):
    x = P[:, 0] - c[0]; y = P[:, 1] - c[1]; o = np.ones(len(P)); z = 0 * o
    return np.stack([np.stack([y, z, o, z, z, z]), np.stack([-x, -o, z, z, z, z]), np.stack([-(x * x + y * y) / 2, -x, -y, -o / 2, z, -o / 2])], 1)


class Form:
    """kind 'Z': functions per moving body; 'A': per solid; 'S': one share function s1 s2 for all pairs.
    k: order; norm: lifts divided by their sum; unit: the normal has length one."""
    def __init__(s, sc, h, k=2, kind='Z', norm=False, unit=False, wallrigid=False, plain=False, power=2):
        s.power = power
        s.sc, s.h, s.k, s.kind, s.norm, s.unit, s.wr, s.plain = sc, h, k, kind, norm, unit, wallrigid, plain
        s.nb = max(q.body for q in sc.solids) + 1; s.ns = len(sc.solids)
        s.mov = [i for i, q in enumerate(sc.solids) if q.body >= 0]
        s.set = s.mov if kind == 'Z' else list(range(s.ns)) if kind == 'A' else [0]
        s.ne = 1 if plain else k * (k + 1) // 2; s.nf = 3 * s.ne * len(s.set) if not plain else len(s.set)
        s.nl = 3 * s.nb + s.ns + (3 if wallrigid else 0)

    def local(s, P):
        """lifts (6, nl, n) and lattice factors (6, nf, n)."""
        ph = potentials(s.sc, P, s.power); n = len(P); tot = sum(ph); w = rec(tot)
        sh = [mul(p, w) for p in ph]
        co = [mul(sum((ph[j] for j in range(s.ns) if j != i), np.zeros_like(tot)), w) for i in range(s.ns)]
        g = mul(sum(mul(a, b) for a, b in zip(sh, co)), .5 * tot); G = rec(g)
        H = []
        for a, b in zip(sh, co):         # 3 s^2 - 2 s^3 = s^2 (1 + 2 (1 - s))
            t = 2 * b[:6]; t[0] += 1; H.append(mul(mul(a, a, 6), t, 6))
        if s.norm:
            q = rec(sum(H), 6); H = [mul(a, q, 6) for a in H]
        L = np.zeros((6, s.nl, n))
        for i, q in enumerate(s.sc.solids):
            L[:, 3 * s.nb + i] += H[i]
            if q.body >= 0: L[:, 3 * q.body:3 * q.body + 3] += mul(rigid(P, s.sc.centres[q.body]), H[i][:, None], 6)
            elif s.wr: L[:, -3:] += mul(rigid(P, (0., 0.)), H[i][:, None], 6)
        gx, gy = dx(G), dy(G); q = mul(gx, gx, 6) + mul(gy, gy, 6); q1 = q.copy(); q1[0] += 1; T = mul(q, rec(q1, 6), 6)
        F = []
        one = np.zeros((6, n)); one[0] = 1
        for i in s.set:
            b = mul(sh[i], co[i], 6) if s.kind != 'S' else sum(mul(a, c, 6) for a, c in zip(sh, co)) / 2
            B = mul(b, b, 6)
            if s.plain: F.append(B); continue
            r = rec(ph[i]); nx, ny = dx(r), dy(r)
            if s.unit:
                m2 = mul(nx, nx, 6) + mul(ny, ny, 6); a0 = m2[0]; e = m2 / a0; e[0] = 0
                rt = -.5 * e + .375 * mul(e, e, 6); rt[0] += 1; rt /= np.sqrt(a0); nx, ny = mul(nx, rt, 6), mul(ny, rt, 6)
            z = 2 * sh[i][:6]; z[0] = sh[i][0] - co[i][0]
            Q = [one, mul(G[:6], nx, 6), mul(G[:6], ny, 6)]
            za = [one]; Ta = [one]
            for _ in range(s.k - 1): za.append(mul(za[-1], z, 6)); Ta.append(mul(Ta[-1], T, 6))
            for a in range(s.k):
                for c in range(s.k - a):
                    E = mul(B, mul(za[a], Ta[c], 6), 6)
                    F += [mul(E, q, 6) for q in Q]
        return L, np.stack(F, 1)

    def columns(s, P, i, j):
        L, F = s.local(P); N = splines(P, s.h, i, j)
        X = mul(N[:, :, None], F[:, None], 6).reshape(6, 9 * s.nf, -1)
        return np.concatenate([L, X], 1)

    def node(s, i, j):
        return (i + 1 - s.lo[0]) * s.ny + (j + 1 - s.lo[1])

    def dofs(s, i, j):
        nd = np.array([s.node(i + a - 1, j + b - 1) for a in range(3) for b in range(3)])
        return np.concatenate([np.arange(s.nl), s.nl + (nd[:, None] * s.nf + np.arange(s.nf)).ravel()])

    def build(s, n=8, mass=False, load=None, **kw):
        """stiffness (viscosity 1), and on request mass and the loads of given velocity fields load(P) -> (2, m, npts)."""
        q = s.quad = Quad(s.sc, s.h, n, **kw); s.lo, s.hi = q.lo, q.hi; s.ny = s.hi[1] - s.lo[1] + 2; s.nx = s.hi[0] - s.lo[0] + 2
        N = s.nl + s.nx * s.ny * s.nf; I = []; J = []; V = []; W = []; s.np = 0; b = None; s.e0 = 0.
        for (i, j) in q.cells():
            P, w = q.cell(i, j)
            if not len(w): continue
            s.np += len(w); d = s.dofs(i, j); K = np.zeros((len(d),) * 2); M = np.zeros_like(K); ff = 0
            for a in range(0, len(w), VEC):
                p = P[a:a + VEC]; r = np.sqrt(np.abs(w[a:a + VEC])); sg = np.sign(w[a:a + VEC]); C = s.columns(p, i, j)
                D = np.concatenate([2 * C[4] * r, (2 * C[5] - 2 * C[3]) * r], 1); K += D @ D.T
                if mass:
                    D = np.concatenate([C[2] * r, -C[1] * r], 1); M += D @ D.T
                    if load is not None:
                        u = load(p) * r; u = np.concatenate([u[0], u[1]], -1); ff = ff + D @ u.T; s.e0 = s.e0 + (u @ u.T)
            I.append(np.repeat(d, len(d))); J.append(np.tile(d, len(d))); V.append(K.ravel()); W.append(M.ravel())
            if load is not None and mass:
                if b is None: b = np.zeros((N,) + ff.shape[1:])
                b[d] += ff
        I = np.concatenate(I); J = np.concatenate(J); m = lambda v: sp.csr_matrix((np.concatenate(v), (I, J)), (N, N))
        s.K = m(V); s.M = m(W) if mass else None; s.b = b; s.N = N
        return s


OPT = dict(ridge=1e-14, it=6, dense=2500, drop=1e-30)


def solve(A, free, B, info=None):
    """least energy over the free unknowns: A_ff x = B_f; diagonal scaling, factor, then refined by conjugate steps."""
    ridge, it = OPT['ridge'], OPT['it']; d = A.diagonal()[free]; ok = d > OPT['drop'] * d.max(); f = free[ok]; D = 1 / np.sqrt(d[ok])
    S = sp.diags(D) @ A[f][:, f] @ sp.diags(D); S = (S + S.T) / 2; R = D[:, None] * B[f]
    n = len(f)
    if n < OPT['dense']:
        import scipy.linalg as sl
        M = S.toarray(); M[np.diag_indices(n)] += ridge; r = ridge
        while True:
            try: c = sl.cho_factor(M, lower=True, check_finite=False); break
            except sl.LinAlgError: M[np.diag_indices(n)] += 9 * r; r *= 10
        app = lambda y: sl.cho_solve(c, y, check_finite=False)
    else:
        try:
            from pypardiso import PyPardisoSolver
            ps = PyPardisoSolver(mtype=-2); U = sp.triu(S + ridge * sp.eye(n), format='csr'); U.sort_indices(); ps.factorize(U)
            app = lambda y: ps.solve(U, np.asfortranarray(y)).reshape(y.shape)
        except ImportError:
            import scipy.sparse.linalg as sla
            lu = sla.splu((S + ridge * sp.eye(n)).tocsc(), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0., options=dict(SymmetricMode=True)); app = lu.solve; r = ridge
        r = ridge
    X = app(R); 
    for _ in range(it):
        X = X + app(R - S @ X)
    if info is not None: info.update(n=n, ridge=r, res=float((np.abs(R - S @ X).max(0) / np.maximum(np.abs(R).max(0), 1e-300)).max()), S=S, f=f, D=D)
    x = np.zeros((A.shape[0], B.shape[1])); x[f] = D[:, None] * X
    return x


def resist(F, info=None, keep=False):
    """resistance matrix of the moving bodies (and, if asked, of the wall as a rigid body): the least energy itself."""
    A = F.K; t = np.arange(3 * F.nb); t = np.concatenate([t, np.arange(F.nl - 3, F.nl)]) if F.wr else t
    free = np.setdiff1d(np.arange(F.N), t); E = np.zeros((F.N, len(t))); E[t, np.arange(len(t))] = 1
    B = -(A @ E); x = solve(A, free, B, info=info) + E; R = x.T @ (A @ x)
    return (R, x) if keep else R


def back(R, ang):
    """turn a resistance matrix of a scene turned by ang back to the body's own axes (three numbers a body)."""
    n = len(R) // 3; Q = np.eye(3); c, s = np.cos(ang), np.sin(ang); Q[:2, :2] = [[c, -s], [s, c]]; Q = np.kron(np.eye(n), Q)
    return Q.T @ R @ Q


def worst(R, R0):
    """least and greatest relative error over all rigid motions."""
    import scipy.linalg as sl
    d = np.sqrt(np.diag(R0)); e = sl.eigvalsh(R / d / d[:, None], R0 / d / d[:, None]); return e[0] - 1, e[-1] - 1
