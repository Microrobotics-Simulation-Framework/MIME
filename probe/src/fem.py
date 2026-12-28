"""Fitted finite elements for one rigid body in a closed room, marched with first-order implicit steps: Q2 velocity, Q1 pressure.
The mesh: the surface of a cube cut into 6 n^2 squares, blown up in nr layers from the body's surface to the room's surface; it moves with the body. The old speed is read at the same point of the room.
python fem.py SCENE nt nr [out.npz] [steps]"""
import sys, time, json, numpy as np, scipy.sparse as sp, pypardiso
from scenes import *


def grade(N, a0, a1, top=1.):
    """N cells on [0, 1]; first cell about a0, last about a1, growing geometrically between (equal shares of a smooth size)"""
    x = np.linspace(0, 1, 20001)
    def cnt(c): y = 1 / np.minimum(np.minimum(a0 + c * x, a1 + c * (1 - x)), top); q = np.r_[0, np.cumsum((y[1:] + y[:-1]) / 2 * np.diff(x))]; return q
    lo, hi = 0., 50.
    if cnt(hi)[-1] > N: raise SystemExit('too few cells for the first size')
    for _ in range(60):
        c = (lo + hi) / 2
        if cnt(c)[-1] > N: lo = c
        else: hi = c
    q = cnt(hi); return np.interp(np.linspace(0, q[-1], N + 1), q, x), hi


FR = [np.array(f, float) for f in (((0, 1, 0), (0, 0, 1), (1, 0, 0)), ((0, 0, 1), (0, 1, 0), (-1, 0, 0)), ((0, 0, 1), (1, 0, 0), (0, 1, 0)), ((1, 0, 0), (0, 0, 1), (0, -1, 0)), ((1, 0, 0), (0, 1, 0), (0, 0, 1)), ((0, 1, 0), (1, 0, 0), (0, 0, -1)))]
FM = np.array(FR)                                                                                    # face, (s axis, t axis, normal), xyz; s x t = normal


def surf(shape, C):
    """cube point C (n, 3) and dC/ds, dC/dt (n, 2, 3) -> body-frame point and derivatives; shape: ('box', half) or ('ball', rad)"""
    P, D = C
    if shape[0] == 'box': h = np.asarray(shape[1]); return P * h, D * h
    # ball: equal-angle map per axis then normalised
    k = np.pi / 4; T = np.tan(k * P); dT = k * (1 + T * T); G = D * dT[:, None]; n2 = (T * T).sum(1); n = np.sqrt(n2); a = shape[1]
    return a * T / n[:, None], a * (G / n[:, None, None] - np.einsum('ni,nj->nji', T, np.einsum('nji,ni->nj', G, T)) / (n * n2)[:, None, None])


P0 = 8.                                                                                              # room edges are rounded on the shells between body and room, not on the room itself; any value gives the same answer as cells shrink


class Geo:
    """x = c + m(b, dir) p: p on the body's surface, straight lines from the body's centre; m = 1 on the body, = lam on the room. Never folds."""
    def __init__(s, sc, t):
        b, r = sc['body'], sc['room']; s.c, s.Q = pose(sc, t); s.V, s.w = rate(sc, t); s.inn = ('box', np.array(b['half'], float)) if b['kind'] == 'box' else ('ball', b['rad']); s.out = r['kind']
        if s.inn[0] == 'ball': s.Q = np.eye(3)
        if s.out == 'box': s.D = np.r_[np.array(r['hi']) - s.c, s.c - np.array(r['lo'])]
        else: s.o = s.c - np.array(r['cen'], float); s.R = r['rad']
    def lam(s, p, dp, b):
        """p (n, 3) room frame, dp (n, k, 3): scale to the (rounded) room, its derivatives along dp and by b"""
        if s.out == 'ball':
            a = (p * p).sum(1); h = p @ s.o; k = s.o @ s.o - s.R ** 2; q = np.sqrt(h * h - a * k); l = (q - h) / a; w = 2 * (a * l + h); return l, -(2 * (l * l)[:, None] * np.einsum('nkj,nj->nk', dp, p) + 2 * l[:, None] * (dp @ s.o)) / w[:, None], 0 * l
        P = P0 / (1.01 - b); dP = P * P / P0; A = np.concatenate([p, -p], 1) / s.D; A = np.maximum(A, 0); dA = np.concatenate([dp, -dp], 2) / s.D; M = A.max(1); X = A / M[:, None]; Y = X ** P[:, None]; S = Y.sum(1); i = M * S ** (1 / P); l = 1 / i
        di = (S ** (1 / P - 1))[:, None] * np.einsum('ni,nki->nk', X ** (P[:, None] - 1), dA); ib = i * (-np.log(S) / P ** 2 + (Y * np.log(np.maximum(X, 1e-300))).sum(1) / (S * P)) * dP; return l, -l[:, None] ** 2 * di, -l * l * ib
    def map(s, f, u, v, b, jac=True):
        F = FM[f]; C = F[:, 2] + u[:, None] * F[:, 0] + v[:, None] * F[:, 1]; p, dp = surf(s.inn, (C, F[:, :2])); p = p @ s.Q.T; dp = dp @ s.Q.T; l, dl, lb = s.lam(p, dp, b); m = 1 + b * (l - 1); X = s.c + m[:, None] * p
        if not jac: return X
        return X, np.concatenate([m[:, None, None] * dp + (b[:, None] * dl)[..., None] * p[:, None], ((l - 1 + b * lb)[:, None] * p)[:, None]], 1)       # J[n, param, xyz]
    def rigid(s, X): return s.V + np.cross(s.w, X - s.c)
    def inside(s, X):
        y = (X - s.c) @ s.Q
        return (np.abs(y) <= s.inn[1] + 1e-13).all(1) if s.inn[0] == 'box' else (y * y).sum(1) <= s.inn[1] ** 2 * (1 + 1e-13)
    def find(s, X):
        """parameters of the points X"""
        y = (X - s.c) @ s.Q; T = y / s.inn[1]; n = np.abs(T).max(1); T = T / n[:, None]; C = T if s.inn[0] == 'box' else np.arctan(T) * 4 / np.pi; f = np.einsum('kj,nj->nk', FM[:, 2], C).argmax(1); u = np.einsum('nj,nj->n', FM[f, 0], C); v = np.einsum('nj,nj->n', FM[f, 1], C)
        p = surf(s.inn, (C, FM[f, :2]))[0] @ s.Q.T; m = np.sqrt((y * y).sum(1) / (p * p).sum(1)); lo = np.zeros(len(X)); hi = np.ones(len(X)); z = p[:, None] * 0; b = np.full(len(X), .3)
        for it in range(60):
            l, _, lb = s.lam(p, z, b); r = 1 + b * (l - 1) - m; lo = np.where(r <= 0, b, lo); hi = np.where(r > 0, b, hi); c = b - r / (l - 1 + b * lb); c = np.where((c < lo) | (c > hi), (lo + hi) / 2, c)
            if np.abs(c - b).max() < 1e-14: break
            b = c
        return f, u, v, b


def shp2(x): return np.stack([2 * (x - .5) * (x - 1), 4 * x * (1 - x), 2 * x * (x - .5)], -1), np.stack([4 * x - 3, 4 - 8 * x, 4 * x - 1], -1)


class Mesh:
    def __init__(s, nt, nr, s0, b0, b1, nq=4):
        """s0: first cell at an edge (of the face's width 2), b0, b1: first layers at the body and the room (of the way across)"""
        half, s.cs = grade(nt // 2, .999, s0 / 1. if s0 else 2 / nt) if nt > 2 else (np.array([0., 1.]), 0); s.gs = np.r_[-half[::-1], half[1:]]; s.gb, s.cb = grade(nr, b0, b1); s.nt, s.nr = nt, nr; n2 = 2 * nt
        g = np.empty(n2 + 1); g[::2] = s.gs; g[1::2] = (s.gs[1:] + s.gs[:-1]) / 2; s.g2 = g; h = np.empty(2 * nr + 1); h[::2] = s.gb; h[1::2] = (s.gb[1:] + s.gb[:-1]) / 2; s.h2 = h
        I, J = np.meshgrid(np.arange(n2 + 1), np.arange(n2 + 1), indexing='ij'); key = []
        for f in range(6): c = np.rint(FM[f, 2] * nt + (I.ravel()[:, None] - nt) * FM[f, 0] + (J.ravel()[:, None] - nt) * FM[f, 1]).astype(int) + nt; key.append(c @ np.array([1, n2 + 1, (n2 + 1) ** 2]))
        key = np.concatenate(key); un, first, inv = np.unique(key, return_index=True, return_inverse=True); s.ns = len(un); s.sid = inv.reshape(6, n2 + 1, n2 + 1); s.sf = (first // (n2 + 1) ** 2, g[I.ravel()[first % (n2 + 1) ** 2]], g[J.ravel()[first % (n2 + 1) ** 2]])
        s.nl = 2 * nr + 1; s.N = s.ns * s.nl                                                              # node = layer * ns + surface
        ev = (s.sid[:, ::2, ::2]).ravel(); vu, vi = np.unique(ev, return_inverse=True); s.nv = len(vu); s.vid = vi.reshape(6, nt + 1, nt + 1); s.vs = vu; s.P = s.nv * (nr + 1)
        F, A, B, R = [z.ravel() for z in np.meshgrid(np.arange(6), np.arange(nt), np.arange(nt), np.arange(nr), indexing='ij')]; s.e = (F, A, B, R); s.ne = len(F)
        a, b, c = [z.ravel() for z in np.meshgrid(range(3), range(3), range(3), indexing='ij')]; s.en = s.sid[F[:, None], 2 * A[:, None] + a, 2 * B[:, None] + b] + (2 * R[:, None] + c) * s.ns
        a1, b_, c1 = [z.ravel() for z in np.meshgrid(range(2), range(2), range(2), indexing='ij')]; s.ep = s.vid[F[:, None], A[:, None] + a1, B[:, None] + b_] + (R[:, None] + c1) * s.nv
        x, w = np.polynomial.legendre.leggauss(nq); x = (x + 1) / 2; w = w / 2; S, dS = shp2(x); L = np.stack([1 - x, x], -1); q = [z.ravel() for z in np.meshgrid(range(nq), range(nq), range(nq), indexing='ij')]; s.nq = nq ** 3
        s.w = w[q[0]] * w[q[1]] * w[q[2]]; s.phi = (S[q[0]][:, a] * S[q[1]][:, b] * S[q[2]][:, c]); s.dphi = np.stack([dS[q[0]][:, a] * S[q[1]][:, b] * S[q[2]][:, c], S[q[0]][:, a] * dS[q[1]][:, b] * S[q[2]][:, c], S[q[0]][:, a] * S[q[1]][:, b] * dS[q[2]][:, c]], 1); s.psi = L[q[0]][:, a1] * L[q[1]][:, b_] * L[q[2]][:, c1]
        d = np.array([-1., 1.]); s.dpsi = np.stack([np.broadcast_to(d[a1], s.psi.shape) * L[q[1]][:, b_] * L[q[2]][:, c1], L[q[0]][:, a1] * d[b_] * L[q[2]][:, c1], L[q[0]][:, a1] * L[q[1]][:, b_] * d[c1]], 1)
        s.hs = np.stack([np.diff(s.gs)[A], np.diff(s.gs)[B], np.diff(s.gb)[R]], 1); s.qp = (np.repeat(F, s.nq), (s.gs[A][:, None] + s.hs[:, :1] * x[q[0]]).ravel(), (s.gs[B][:, None] + s.hs[:, 1:2] * x[q[1]]).ravel(), (s.gb[R][:, None] + s.hs[:, 2:] * x[q[2]]).ravel())
        fr = np.arange(s.ns, s.N - s.ns); s.fr = fr; pos = -np.ones(s.N, int); pos[fr] = np.arange(len(fr))
        i = np.repeat(s.en, 27, 1).ravel(); j = np.tile(s.en, (1, 27)).ravel(); s.pat = Pattern(i, j, (s.N, s.N)); i = np.repeat(s.ep, 27, 1).ravel(); j = np.tile(s.en, (1, 8)).ravel(); s.patb = Pattern(i, j, (s.P, s.N)); i = np.repeat(s.ep, 8, 1).ravel(); j = np.tile(s.ep, (1, 8)).ravel(); s.patp = Pattern(i, j, (s.P, s.P))
    def field(s, U, f, u, v, b):
        """U (N, 3) at parameters"""
        o = np.empty((len(f), 3)); i = np.clip(np.searchsorted(s.gs, u, 'right') - 1, 0, s.nt - 1); j = np.clip(np.searchsorted(s.gs, v, 'right') - 1, 0, s.nt - 1); k = np.clip(np.searchsorted(s.gb, b, 'right') - 1, 0, s.nr - 1)
        A, B, C = [shp2((z - g[n]) / (g[n + 1] - g[n]))[0] for z, g, n in ((u, s.gs, i), (v, s.gs, j), (b, s.gb, k))]; o = 0
        for a in range(3):
            for e in range(3):
                n = s.sid[f, 2 * i + a, 2 * j + e]
                for c in range(3): o = o + (A[:, a] * B[:, e] * C[:, c])[:, None] * U[n + (2 * k + c) * s.ns]
        return o


class Pattern:
    """sums element entries into a fixed sparse pattern"""
    def __init__(s, i, j, sh): k = i.astype(np.int64) * sh[1] + j; u, s.inv = np.unique(k, return_inverse=True); s.idx = (u % sh[1]).astype(np.int32); s.ptr = np.searchsorted(u, np.arange(sh[0] + 1, dtype=np.int64) * sh[1]).astype(np.int32); s.sh = sh; s.n = len(u)
    def __call__(s, v): return sp.csr_matrix((np.bincount(s.inv, v.ravel(), s.n), s.idx, s.ptr), shape=s.sh)


class Chol:
    """factor of a positive symmetric matrix, kept"""
    def __init__(s): s.s = pypardiso.PyPardisoSolver(mtype=2); s.first = True
    def factor(s, A): s.A = sp.triu(A, format='csr'); s.A.sort_indices(); s.s.set_phase(12 if s.first else 22); s.s._call_pardiso(s.A, np.zeros((A.shape[0], 1))); s.first = False
    def __call__(s, b): s.s.set_phase(33); return s.s._call_pardiso(s.A, np.asfortranarray(b.reshape(len(b), -1))).reshape(b.shape)
    def gb(s): return s.s.get_iparm(17) if False else s.s.iparm[17] * 8 / 1e9


class Step:
    """matrices at one pose; al = density/step"""
    def __init__(s, M, G, al, fac=None):
        s.M, s.G, s.al = M, G, al; q3 = M.nq; s.X = np.empty((M.ne * q3, 3)); s.W = np.empty((M.ne, q3)); Ke = np.empty((M.ne, 27, 27)); Me = np.empty_like(Ke); Be = np.empty((3, M.ne, 8, 27)); Le = np.empty((M.ne, 8, 8)); Pe = np.empty_like(Le)
        for a in range(0, M.ne, 1000):
            c = slice(a, min(a + 1000, M.ne)); n = c.stop - a; k = slice(a * q3, c.stop * q3); X, J = G.map(*[z[k] for z in M.qp]); s.X[k] = X; J = J * np.repeat(M.hs[c], q3, 0)[..., None]; det = np.linalg.det(J); assert (det > 0).all(), 'mesh folded'; Ji = np.linalg.inv(J).reshape(n, q3, 3, 3); s.W[c] = w = det.reshape(n, q3) * M.w                 # Ji[xyz, param]
            g = np.einsum('eqxk,qki->eqxi', Ji, M.dphi, optimize=True); gp = np.einsum('eqxk,qki->eqxi', Ji, M.dpsi, optimize=True); W = w[..., None]; ga = g.reshape(n, -1, 27) * np.sqrt(np.repeat(w, 3, 1))[..., None]; Ke[c] = np.matmul(ga.transpose(0, 2, 1), ga); ph = M.phi[None] * np.sqrt(W); Me[c] = np.matmul(ph.transpose(0, 2, 1), ph); pw = (M.psi[None] * W).transpose(0, 2, 1)
            for x in range(3): Be[x, c] = -np.matmul(pw, g[:, :, x])
            Le[c] = np.matmul(gp.reshape(n, -1, 8).transpose(0, 2, 1), (gp * W[..., None]).reshape(n, -1, 8)); pp = M.psi[None] * np.sqrt(W); Pe[c] = np.matmul(pp.transpose(0, 2, 1), pp)
        s.Kf = M.pat(Ke); s.Mf = M.pat(Me); del Ke, Me; s.A = (s.Kf + al * s.Mf).tocsr(); s.B = [M.patb(b) for b in Be]; Lp = M.patp(Le); Mp = M.patp(Pe)
        s.mp = np.asarray(Mp.sum(1)).ravel(); s.vol = s.W.sum(); s.fac = fac or (Chol(), Chol(), Chol()); f = M.fr; s.Af = s.A[f][:, f]; s.fac[0].factor(s.Af); s.fac[1].factor(Mp)
        if al: s.fac[2].factor(Lp + 1e-8 * Mp)
        s.Bf = [b[:, f] for b in s.B]; s.Bt = [b.T.tocsr() for b in s.Bf]
    def pre(s, r):
        z = s.fac[1](r)
        if s.al: q = s.fac[2](r - s.mp * (r.sum() / s.vol)); z = z + s.al * q
        return z - (s.mp @ z) / s.vol
    def solve(s, ub, L, p=None, tol=1e-9):
        """ub: (ns, 3) speed on the body's nodes; L: (N, 3) load. Returns U (N, 3), p, steps"""
        M = s.M; f = M.fr; U = np.zeros((M.N, 3)); U[:M.ns] = ub; b = (L - s.A @ U)[f]; g = -sum(s.B[x] @ U[:, x] for x in range(3)); u0 = s.fac[0](b)          # B u = 0 with B = - int psi div
        S = lambda q: s.fac[0](np.stack([s.Bt[x] @ q for x in range(3)], 1)); div = lambda v: sum(s.Bf[x] @ v[:, x] for x in range(3)); p = np.zeros(M.P) if p is None else p - (s.mp @ p) / s.vol; u = u0 - S(p); r = div(u) - g; r -= r.mean() * 0; z = s.pre(r); d = z; rz = r @ z; r0 = None; n = 0
        rr = div(u0) - g; ref = rr @ s.pre(rr)
        while rz > tol ** 2 * ref and n < 200: q = S(d); Sd = div(q); a = rz / (d @ Sd); p = p + a * d; u = u - a * q; r = r - a * Sd; z = s.pre(r); rn = r @ z; d = z + rn / rz * d; rz = rn; n += 1
        U[f] = u; return U, p, n
    def load(s, uo):
        """uo at the quadrature points (ne nq, 3)"""
        M = s.M; o = np.empty((M.N, 3)); uo = uo.reshape(M.ne, M.nq, 3) * s.W[..., None]; v = np.einsum('eqx,qi->eix', uo, M.phi, optimize=True)
        for x in range(3): o[:, x] = np.bincount(M.en.ravel(), v[..., x].ravel(), M.N)
        return o
    def force(s, U, p, L):
        """residual on the body's nodes, tested with rigid motions; true stress"""
        M = s.M; r = s.A @ U - L; r = r[:M.ns] + np.stack([(s.B[x].T @ p)[:M.ns] for x in range(3)], 1); X = s.Xb - s.G.c; F = r.sum(0); b = s.G.inn; vb = 8 * np.prod(b[1]) if b[0] == 'box' else 4 / 3 * np.pi * b[1] ** 3
        return F, np.cross(X, r).sum(0) + 2 * vb * s.G.w
    @property
    def Xb(s): f, u, v = s.M.sf; return s.G.map(f, u, v, 0 * u, False)
    def at(s, U): return np.einsum('qi,eix->eqx', s.M.phi, U[s.M.en], optimize=True).reshape(-1, 3)


def mesh(sc, nt, nr, al, sharp=1.):
    """first layer: about half a boundary-layer thickness, not over .15"""
    n = nt / 12; gap = 2.; d = min(.15, .6 / np.sqrt(max(al, 1e-9))) / n * sharp; box = sc['body']['kind'] == 'box'; b0 = max(d / gap, .0015 / n); return Mesh(nt, nr, (.06 / n if box else 0), b0, max(3 * b0, .06 / n))


def march(sc, nt, nr, steps=None, out=None, verbose=True, sharp=1., tol=1e-8):
    rho, dt = sc['rho'], sc['dt']; al = rho / dt; M = mesh(sc, nt, nr, al, sharp); fac = (Chol(), Chol(), Chol()); G = Geo(sc, 0.); steps = steps or sc['steps']; t0 = time.time(); keys = 't F T K Kold Kdiff D u iters sec'.split(); R = {k: [] for k in keys}; P = probes(sc)
    if sc['start'] == 'slow': S = Step(M, G, 0.); U, p, n = S.solve(G.rigid(S.Xb), np.zeros((M.N, 3)), tol=tol); R['F0'], R['T0'] = S.force(U, p, np.zeros((M.N, 3))); R['K0'] = rho / 2 * float((U * (S.Mf @ U)).sum()); print('start', n, R['F0'], time.time() - t0, flush=True)
    else: U = np.zeros((M.N, 3))
    still = sc['start'] != 'slow'; p = None
    for k in range(1, steps + 1):
        t1 = time.time(); H = Geo(sc, k * dt); S = Step(M, H, al, fac); X = S.X; uo = np.zeros_like(X)
        if not (still and k == 1):
            i = G.inside(X); uo[i] = G.rigid(X[i]); o = ~i; q = G.find(X[o]); uo[o] = M.field(U, *q)
        L = al * S.load(uo); U, p, n = S.solve(H.rigid(S.Xb), L, p, tol); F, T = S.force(U, p, L); un = S.at(U); W = S.W.ravel(); wd = 2 * volume(sc) * (H.w @ H.w)
        e = [rho / 2 * (W @ (v ** 2).sum(1)) for v in (un, uo, un - uo)]; D = float((U * (S.Kf @ U)).sum()) + wd; i = H.inside(P); pr = np.full((len(P), 3), np.nan)
        q = H.find(P[~i]); pr[~i] = M.field(U, *q)
        for a, v in zip(keys, (k * dt, F, T, *e, D, pr, n, time.time() - t1)): R[a].append(v)
        if verbose: print(k, 'F', np.round(F, 5), 'T', np.round(T, 5), 'K', round(e[0], 6), 'its', n, 'bal %.1e' % ((F @ H.V + T @ H.w - (e[0] - e[1] + e[2]) / dt - D) / max(abs(F @ H.V + T @ H.w), e[0] / dt)), 's', round(time.time() - t1, 1), flush=True)
        G = H; still = False
        if out and (k % 4 == 0 or k == steps): np.savez(out, **{a: np.array(v) for a, v in R.items()}, nodes=M.N, nt=nt, nr=nr, factor_gb=fac[0].gb())
    return R


if __name__ == '__main__':
    a = sys.argv; sc = scene(a[1]); nt, nr = int(a[2]), int(a[3]); march(sc, nt, nr, int(a[5]) if len(a) > 5 else None, a[4] if len(a) > 4 else None, sharp=float(a[6]) if len(a) > 6 else 1.)
