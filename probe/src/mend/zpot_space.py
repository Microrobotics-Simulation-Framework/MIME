"""Plane flow as the curl of one potential: lift + numbers of the wall curves + shapes of the gap on overlapping flat-topped cells.
One problem for each connected bit of fluid. Square-root assembly, conjugate steps with one V cycle of cell patches."""
import math, time
import numpy as np, scipy.linalg as sl, scipy.sparse as sp
import zpot_kern as kn
from iface import Refused

POW = 'wgbkqrs'; ANG = ['', 'X', 'Y', 'T', 'XX', 'XY', 'YY', 'TX', 'TY']     # W^2 K^power x factor; the digit is the degree of the cell's own polynomial
SETS = {'S8': 'b2 bX1 bY1 bT0 g0 gX0 gY0 w0 k0 kX0 kY0 kT0 kTX0 kTY0 q0 qX0 qY0', 'A16': 'b2 bX1 bY1 g0 w0 k0 bT0'}      # the form's set; the mark's smaller one
OPT = dict(set='S8', sub='A16', tell=.1, nq=10, nqo=7, nlow=6, slope=1., beta=1., cq=1., small=.02, wmin=1e-7, ridge=1e-13, ell=2., pan=1., patch=2, chain=.02, stop=1e-9, coarse=20, way=1, mid=1, soft=0)


def terms(name):
    f, a, b = [], [], []
    for q in SETS.get(name, name).split():
        d = int(q[-1]); k = 9 * POW.index(q[0]) + ANG.index(q[1:-1])
        for i in range(d + 1):
            for j in range(d + 1 - i): f.append(k); a.append(i); b.append(j)
    sel = sorted(set(f)); return np.array(sel), np.array([sel.index(k) for k in f]), np.array(a), np.array(b)


def sub_terms(full, part):
    A = [f'{q[:-1]}|{i}|{j}' for q in SETS.get(full, full).split() for i in range(int(q[-1]) + 1) for j in range(int(q[-1]) + 1 - i)]; B = [f'{q[:-1]}|{i}|{j}' for q in SETS.get(part, part).split() for i in range(int(q[-1]) + 1) for j in range(int(q[-1]) + 1 - i)]
    return np.array([A.index(b) for b in B if b in A])


def gauss(m=24):
    G = np.zeros((m + 1, m)); W = np.zeros((m + 1, m))
    for n in range(1, m + 1): x, w = np.polynomial.legendre.leggauss(n); G[n, :n] = (x + 1) / 2; W[n, :n] = w / 2
    return G, W
GL = gauss()


class Bit:
    """one connected bit of fluid. curves: dict(p (n, 2) or None, open flags of its sides, disc, body); fluid on the left of every side"""
    def __init__(s, curves, nb, ends): s.curves, s.nb, s.ends = curves, nb, ends


def bits(sc):
    """which outlines bound which bit of fluid (fixed for a whole path)"""
    W = sc['wall']; from_ = []; inp = lambda p, x: bool(__import__('iface').inpoly(p, [x])[0]); S = sc['solids']; out = []
    pt = lambda q: q['disc'][:2] if q['disc'] else q['rim'][0][0]
    holes = [(i, j) for i, q in enumerate(S) for j in range(1, len(q['rim']))]; home = {}
    for k, q in enumerate(S):
        c = [(abs(np.asarray(__import__('iface').area(S[i]['rim'][j]))), i, j) for i, j in holes if i != k and inp(S[i]['rim'][j], pt(q))]
        home[k] = ('h',) + min(c)[1:] if c else ('r', [r for r, p in enumerate(W['rooms']) if inp(p, pt(q))][0])
    for r, p in enumerate(W['rooms']): out.append((('r', r), [k for k in home if home[k] == ('r', r)]))
    for i, j in holes: out.append((('h', i, j), [k for k in home if home[k] == ('h', i, j)]))
    return out


def on_end(a, b, e):
    e = np.asarray(e, float).reshape(2, 2); t = e[1] - e[0]; L = np.hypot(*t); f = lambda p: abs((t[0] * (p[1] - e[0, 1]) - t[1] * (p[0] - e[0, 0])) / L) < 1e-9 and -1e-9 < (p - e[0]) @ t / L / L < 1 + 1e-9
    return f(a) and f(b)


class Geo:
    """walls of one bit in one pose: sides, discs, nodes of the wall potentials, matrix of who counts as another wall"""
    def __init__(s, sc, bit, S, h):
        """S: solids in their pose"""
        key, inn = bit; W = sc['wall']; seg = []; wall = []; nbr = []; circ = []; s.chain = []; s.bod = []; s.num = []; s.endc = [None] * len(W['ends']); s.kinds = []; o = kn.np; C = []; s.h = h
        poly = []
        if key[0] == 'r': poly.append((np.asarray(W['rooms'][key[1]], float), -1, True))
        else: poly.append((np.asarray(S[key[1]]['rim'][key[2]], float)[::-1], S[key[1]]['body'], True))
        dis = []
        for k in inn:
            q = S[k]
            if q['disc']: dis.append((q['disc'], q['body']))
            else: poly.append((np.asarray(q['rim'][0], float)[::-1], q['body'], False))
        chains = []                                  # (vertices, closed, body, first)
        for p, b, outer in poly:
            n = len(p); base = len(seg); fl = []
            for i in range(n):
                a, c = p[i], p[(i + 1) % n]; seg.append([*a, *c]); nbr.append((base + (i - 1) % n, base + (i + 1) % n)); e = [j for j, z in enumerate(W['ends']) if key[0] == 'r' and outer and on_end(a, c, z)]; fl.append(e[0] if e else -1); wall.append(not e)
            if max(fl) < 0: chains.append((np.vstack([p, p[:1]]), True, b, outer, None)); continue
            st = [i for i in range(n) if fl[i] >= 0]
            for q, i in enumerate(st):               # chain after open side i up to the next open side
                j = st[(q + 1) % len(st)]; m = (j - i - 1) % n
                chains.append((np.array([p[(i + 1 + t) % n] for t in range(m + 1)]), False, b, outer and q == 0, (fl[i], fl[j])))
        s.seg = np.array(seg, float).reshape(-1, 4); s.wall = np.array(wall, bool); s.nbr = np.array(nbr, np.int64).reshape(-1, 2); s.circ = np.array([d for d, _ in dis], float).reshape(-1, 3)
        # curves in order: chains, then discs
        nn = 0; Fa = []; n0 = []; nq = []; Tn = []; s.cur = []; nz = 0; ell = OPT['ell'] * h; s.qend = np.zeros((len(W['ends']), 0)); se = []; ee = []
        for V, closed, b, gauge, ends in chains:
            k = len(s.cur); m = len(V) - 1; X = [(V[i], V[i + 1]) for i in range(m)]
            if ends:                                 # straight on beyond an open side, for the potential only
                for w, e in ((0, ends[0]), (1, ends[1])):
                    z = np.asarray(W['ends'][e], float).reshape(2, 2); t = z[1] - z[0]; t = t / np.hypot(*t); nrm = np.array([t[1], -t[0]]) * 6.
                    if w == 0: X.insert(0, (V[0] + nrm, V[0]))
                    else: X.append((V[-1], V[-1] + nrm))
                se.append((ends[0], k)); ee.append((ends[1], k))      # the open side ends[0] stops where this chain starts
            a0 = nn; arc = 0.; T = []; 
            for a, c in X:
                L = np.hypot(*(c - a)); d = (c - a) / L; nr = np.array([-d[1], d[0]]); w_ = OPT['pan'] * h
                if OPT['mid']:                           # places counted from the middle of the side: a new pair comes in at the ends, with panels of no length
                    z = [(j + .5) * w_ for j in range(int(L / w_) + 2) if (j + .5) * w_ < L / 2]; pl = [0.] + [L / 2 - v for v in z[::-1]] + [L / 2 + v for v in z] + [L]; pl = [v for i, v in enumerate(pl) if i == 0 or v > pl[i - 1]]; q = len(pl) - 1
                else: q = max(1, math.ceil(L / w_ - 1e-9)); pl = [L * i / q for i in range(q + 1)]
                Fa.append([*a, *d]); n0.append(nn); nq.append(q); Tn += pl
                for i, u in enumerate(pl): T.append((arc + u, a + d * pl[max(0, i - 1)], a + d * pl[min(q, i + 1)], nr, a, c, pl[max(0, i - 1)] / L, pl[min(q, i + 1)] / L))
                nn += q + 1; arc += L; s.panels = getattr(s, 'panels', 0) + q
            A = np.array([t[0] for t in T]); lo = np.array([t[1] for t in T]); hi = np.array([t[2] for t in T]); N = np.array([t[3] for t in T]); d = abs(A[:, None] - A[None])
            if closed: d = np.minimum(d, arc - d)
            f = lambda E: np.einsum('ijk,ik->ij', E[None] - lo[:, None], N); p, q = f(lo), f(hi); hi_, lo_ = np.maximum(p, q), np.minimum(p, q); fr = np.where(hi_ < 1e-12, 0., np.where(lo_ > -1e-12, 1., hi_ / np.maximum(hi_ - lo_, 1e-300)))
            if OPT['mid'] == 2:                          # the visible share from the ends of the whole side: right for supports of any shortness
                Sa, Se, v0, v1 = (np.array([t[i] for t in T]) for i in (4, 5, 6, 7)); g = lambda E: np.einsum('ijk,ik->ij', E[None] - Sa[:, None], N); z0, z1 = g(Sa), g(Se); z0[abs(z0) < 1e-12] = 0.; z1[abs(z1) < 1e-12] = 0.; p, q = z0 + (z1 - z0) * v0, z0 + (z1 - z0) * v1; hi_, lo_ = np.maximum(p, q), np.minimum(p, q); fr = np.where(hi_ <= 0, 0., np.where(lo_ >= 0, 1., hi_ / np.maximum(hi_ - lo_, 1e-300)))
            s.cur.append((a0, nn, fr * fr.T * d * d / (d * d + ell * ell))); s.bod.append(b); s.num.append(-1 if gauge else nz); nz += not gauge
        for d, b in dis: s.cur.append(None); s.bod.append(b); s.num.append(nz); nz += 1
        s.nn = nn; s.Fa = np.array(Fa, float).reshape(-1, 4); s.n0 = np.array(n0, np.int64); s.nq = np.array(nq, np.int64); s.Tn = np.array(Tn, float); s.bod = np.array(s.bod, np.int64); s.num = np.array(s.num, np.int64); s.nz = nz
        s.Qz = np.zeros((len(W['ends']), nz))        # flow in through an open side = potential at its start - at its end
        for e, k in se:
            if s.num[k] >= 0: s.Qz[e, s.num[k]] -= 1
        for e, k in ee:
            if s.num[k] >= 0: s.Qz[e, s.num[k]] += 1
        s.has = [e for e, _ in se]
        s.cen = np.array([next((q['ref'] for q in S if q['body'] == b), (0., 0.)) for b in range(len(sc['paths']))], float).reshape(-1, 2)
        s.gaps()
        x = np.r_[s.seg[:, :2], s.circ[:, :2] - s.circ[:, 2:]]; y = np.r_[s.seg[:, :2], s.circ[:, :2] + s.circ[:, 2:]]; s.lo = x.min(0); s.hi = y.max(0)
        s.segT = s.seg[:, [1, 0, 3, 2]]; s.circT = s.circ[:, [1, 0, 2]]

    def gaps(s):
        """corners with the size of the gap beside them; nearest points of discs; the smallest gap"""
        nf = len(s.seg); C = []; least = 1e300
        for k in range(nf):
            p = s.seg[k, :2]; o = s.h
            for j in range(nf):
                if j == k or j == s.nbr[k, 0] or not s.wall[j]: continue
                o = min(o, kn._d(p[0], p[1], s.seg[j])[0])
            for c in s.circ: o = min(o, abs(np.hypot(*(p - c[:2])) - c[2]))
            C.append((*p, o)); least = min(least, o)
        for i, c in enumerate(s.circ):
            for j in range(nf):
                if s.wall[j]: least = min(least, kn._d(c[0], c[1], s.seg[j])[0] - c[2])
            for d in s.circ[:i]: least = min(least, np.hypot(*(c[:2] - d[:2])) - c[2] - d[2])
        s.corn = np.array(C, float).reshape(-1, 3); s.least = least
        if least < 1e-7: raise Refused('two walls closer than 1e-7: a closed gap has no finite force')

    def shapes(s, P, sel):
        F = kn.faces(P, s.Fa, s.n0, s.nq, s.Tn, s.nn); n = len(P); Pc = np.empty((len(s.cur), 10, n)); M = np.zeros((10, n)); q = np.empty((10, n)); tot = np.zeros((10, n)); d = 0
        for k, c in enumerate(s.cur):
            if c is None: Pc[k] = kn.disc(P, s.circ[d]); d += 1
            else:
                a, b, Cc = c; X = F[a:b]; Pc[k] = X.sum(0); D = np.tensordot(Cc, X, (1, 0)); half(X, D, M)
            if k: kn.mul(tot, Pc[k], q, 10); M += q
            tot += Pc[k]
        return kn.shapes(Pc, M, s.bod, s.cen, sel)


@kn.njit(cache=True, fastmath=True)
def half(X, D, M):
    q = np.empty(M.shape)
    for i in range(len(X)): kn.mul(X[i], D[i], q, 10); M += .5 * q


def step(t, h, up):
    """smooth step (value, slope, half curvature); t = 2 x / h + const"""
    if OPT['soft']: S = t ** 3 * (10 - 15 * t + 6 * t * t); a = 30 * t * t * (1 - t) ** 2 * 2 / h; b = 30 * t * (1 - t) * (1 - 2 * t) * 4 / h ** 2; return (S, a, b) if up else (1 - S, -a, -b)
    S = 3 * t ** 2 - 2 * t ** 3; a = (6 * t - 6 * t * t) * 2 / h; b = (6 - 12 * t) * 2 / h ** 2; return (S, a, b) if up else (1 - S, -a, -b)


def weights(X, h, i):
    """cells alive in quarter box i of a line and their weights; X from the lattice's corner"""
    I, a = divmod(i, 4); o = np.ones_like(X); z = 0 * o
    if a in (1, 2): return [(I, (o, z, z))]
    e = I + (a == 3); t = (X / h - e + .25) * 2; return [(e - 1, step(t, h, False)), (e, step(t, h, True))]


def alive(P, h, i, j):
    A = weights(P[:, 0], h, i); B = weights(P[:, 1], h, j); c = []; N = []
    for I, u in A:
        for J, v in B: c.append((I, J)); N.append(np.stack([u[0] * v[0], u[1] * v[0], u[0] * v[1], u[2] * v[0], u[1] * v[1], u[0] * v[2]]))
    return c, np.array(N)


def tri(A): return A if A.shape[0] <= A.shape[1] else np.linalg.qr(A, mode='r')


class Space:
    """functions, points and square-root rows of one bit in one pose"""
    def __init__(s, sc, bit, S, h, off, rho_dt=0., old=None, keep=False):
        s.G = G = Geo(sc, bit, S, h); s.h = h; s.off = np.asarray(off, float); s.sel, s.tf, s.ta, s.tb = terms(OPT['set']); s.nt = len(s.tf); s.nz = G.nz; s.nm = 3 * len(G.cen); s.box = []; s.np = 0; s.work = 0.; s.memo = []; vel = math.sqrt(rho_dt)
        q = h / 4; lo = np.floor((G.lo - s.off) / q + 1e-9).astype(int); hi = np.ceil((G.hi - s.off) / q - 1e-9).astype(int); cid = {}; s.rho_dt = rho_dt; VEC = 1200; acc = {}
        for i in range(lo[0], hi[0]):
            for j in range(lo[1], hi[1]):
                x0 = s.off + q * np.array([i, j]); X = kn.fill_box(x0[0], x0[1], q, G.seg, G.wall, G.nbr, G.circ, G.corn, G.segT, G.circT, OPT['beta'], OPT['cq'], OPT['small'], OPT['wmin'], 40, *GL, OPT['nq'], OPT['nqo'], OPT['nlow'], OPT['slope'], q, OPT['way'])
                if not len(X): continue
                s.np += len(X); uo = old(X[:, :2]) if old is not None else None
                for a in range(0, len(X), VEC):
                    P = X[a:a + VEC, :2]; r = np.sqrt(X[a:a + VEC, 2]); H, B, _, _ = G.shapes(P, s.sel); c, N = alive(P - s.off, h, i, j); cc = s.off + h * (np.array(c, float) + .5)
                    A = kn.columns(H, B, G.bod, G.cen, G.num, s.nz + s.nm, N, P, cc, h, s.tf, s.ta, s.tb, vel, r)
                    if keep: s.memo.append((H, B, N, cc, c, P, X[a:a + VEC, 2], uo[a:a + VEC] if uo is not None else None))
                    if uo is not None:
                        l = np.zeros((len(A), 1)); n = len(P)
                        if vel: l[2 * n:, 0] = -vel * np.concatenate([uo[a:a + VEC, 0] * r, uo[a:a + VEC, 1] * r])
                        A = np.hstack([A, l])
                    e = acc.setdefault(tuple(c), [None, [], 0, i]); e[1].append(A); e[2] += len(A); e[3] = i
                    if e[2] > 4000: e[0] = tri(np.vstack(e[1] + ([] if e[0] is None else [e[0]]))); e[1] = []; e[2] = 0
                s.work += len(X) * float(len(c) * s.nt + s.nz + s.nm) ** 2
            for e in acc.values():                  # sets of cells the sweep has left: keep the triangle only
                if e[1] and e[3] < i: e[0] = tri(np.vstack(e[1] + ([] if e[0] is None else [e[0]]))); e[1] = []; e[2] = 0
        for c, (R, L, _, _) in acc.items(): s.box.append((None, None, [cid.setdefault(z, len(cid)) for z in c], tri(np.vstack(L + ([] if R is None else [R]))) if L else R))
        s.cell = list(cid)

    def level(s): return Level(s.cell, s.box, s.nt, s.nz)

    def less(s):
        """the same problem with fewer functions a cell (a space inside this one), for the mark"""
        k = sub_terms(OPT['set'], OPT['sub']); nt = s.nt; o = lambda m, w: np.concatenate([q * nt + k for q in range(m)] + [np.arange(m * nt, w)]); return Level(s.cell, [(None, None, c, tri(R[:, o(len(c), R.shape[1])])) for _, _, c, R in s.box], len(k), s.nz), k


class Level:
    """cells with orthonormal functions of their own. box: (i, j, cells, R = [cells x terms | numbers | driven])"""
    def __init__(s, cell, box, nt, nz):
        s.cell, s.nt, s.nz, s.raw = cell, nt, nz, box; s.nc = len(cell); s.n = s.nc * nt + nz; at = [[] for _ in cell]
        for k, (_, _, c, R) in enumerate(box):
            for m, z in enumerate(c): at[z].append((k, m))
        s.B = np.zeros((s.nc, nt, nt)); s.Bi = np.zeros((s.nc, nt, nt)); s.Q = np.zeros((s.nc, nt, nt)); rho = OPT['ridge']; I = np.eye(nt)
        for z in range(s.nc):
            A = np.vstack([box[k][3][:, m * nt:(m + 1) * nt] for k, m in at[z]]); d = np.sqrt((A * A).sum(0)); d[d == 0] = 1.; T = np.linalg.qr(np.vstack([A / d, math.sqrt(rho) * I]), mode='r'); Ti = sl.solve_triangular(T, I, check_finite=False); s.B[z] = Ti / d[:, None]; s.Bi[z] = T * d; s.Q[z] = rho * (Ti.T @ Ti + I)
        z2 = np.zeros(nz); s.R = []; s.T = []; s.ix = []; lift = np.arange(s.nc * nt, s.n)
        for _, _, c, R in box:
            m = len(c); X = R[:, :m * nt + nz].copy()
            for q, z in enumerate(c): X[:, q * nt:(q + 1) * nt] = X[:, q * nt:(q + 1) * nt] @ s.B[z]
            s.R.append(X); s.T.append(R[:, m * nt + nz:]); s.ix.append(np.concatenate([np.arange(z * nt, (z + 1) * nt) for z in c] + [lift]))
        for X, ix in zip(s.R, s.ix): z2 += (X[:, X.shape[1] - nz:] ** 2).sum(0)
        s.dz = np.sqrt(np.where(z2 > 0, z2, 1.)); 
        for X in s.R: X[:, X.shape[1] - nz:] /= s.dz
        # gathered matrix
        k = (np.arange(s.nc)[:, None] * nt + np.arange(nt)[None]); s.S = sp.csr_matrix((s.Q.ravel(), (np.repeat(k, nt, 1).ravel(), np.tile(k, (1, nt)).ravel())), (s.n, s.n))
        for a in range(0, len(s.R), 300):           # in lots, for memory
            L = range(a, min(a + 300, len(s.R))); s.S = s.S + sp.csr_matrix((np.concatenate([(s.R[i].T @ s.R[i]).ravel() for i in L]), (np.concatenate([np.repeat(s.ix[i], len(s.ix[i])) for i in L]), np.concatenate([np.tile(s.ix[i], len(s.ix[i])) for i in L]))), (s.n, s.n))
        s.S.sum_duplicates(); s.S.sort_indices()

    def apply(s, X):
        """through the triangles, ridge included"""
        Y = np.zeros_like(X); n = s.nc * s.nt; Y[:n] = np.einsum('zij,zj...->zi...', s.Q, X[:n].reshape((s.nc, s.nt) + X.shape[1:])).reshape(X[:n].shape)
        for R, ix in zip(s.R, s.ix): Y[ix] += R.T @ (R @ X[ix])
        return Y

    def resid(s, X, U):
        """- gradient at unknowns X with driven values U (each a column)"""
        Y = np.zeros_like(X); n = s.nc * s.nt; Y[:n] = -np.einsum('zij,zjk->zik', s.Q, X[:n].reshape(s.nc, s.nt, -1)).reshape(n, -1)
        for R, T, ix in zip(s.R, s.T, s.ix): Y[ix] -= R.T @ (R @ X[ix] + T @ U)
        return Y

    def pair(s, X, U):
        """gradient with respect to the driven values, and the energy"""
        g = 0.; e = 0.
        for R, T, ix in zip(s.R, s.T, s.ix): f = R @ X[ix] + T @ U; g = g + T.T @ f; e = e + (f * f).sum(0)
        return g, e

    def factor(s):
        n = s.n; A = s.S
        if n <= 2500: c = sl.cho_factor(A.toarray() + 1e-14 * np.eye(n), lower=True, check_finite=False); s.solve = lambda b: sl.cho_solve(c, b, check_finite=False); return s
        try:
            from pypardiso import PyPardisoSolver
            ps = PyPardisoSolver(mtype=2); U = sp.triu(A + 1e-14 * sp.eye(n), format='csr'); U.sort_indices(); ps.factorize(U); s.solve = lambda b: ps.solve(U, np.asfortranarray(b)).reshape(b.shape); s.ps = ps
        except ImportError:
            import scipy.sparse.linalg as sla
            lu = sla.splu((A + 1e-14 * sp.eye(n)).tocsc(), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0., options=dict(SymmetricMode=True)); s.solve = lu.solve
        return s

    def patches(s, w):
        """groups of w x w cells, factored, with the columns of the matrix they move"""
        id_ = {c: k for k, c in enumerate(s.cell)}; xs = [c[0] for c in s.cell]; ys = [c[1] for c in s.cell]; seen = set()
        for a in range(min(xs) - w + 1, max(xs) + 1):
            for b in range(min(ys) - w + 1, max(ys) + 1):
                c = frozenset(id_[(a + i, b + j)] for i in range(w) for j in range(w) if (a + i, b + j) in id_)
                if c: seen.add(c)
        # runs of cells that copy each other (their own ground is dry) go into one patch whatever their length; a rule of the solver only
        s.link = []; up = list(range(s.nc)); nt = s.nt; Sr = s.S
        def root(z):
            while up[z] != z: z = up[z]
            return z
        if OPT['chain'] > 0:
            for (i, j), z in id_.items():
                for d in ((1, 0), (0, 1), (1, 1), (1, -1)):
                    y = id_.get((i + d[0], j + d[1]))
                    if y is None: continue
                    M = Sr[z * nt:(z + 1) * nt, y * nt:(y + 1) * nt].toarray(); v = np.linalg.norm(M, 2) if M.any() else 0.; s.link.append(v)
                    if v > 1 - OPT['chain']: up[root(z)] = root(y)
            co = {}
            for z in range(s.nc): co.setdefault(root(z), []).append(z)
            for c in co.values():
                if len(c) > 1: seen.add(frozenset(c))
        seen = sorted([sorted(c) for c in seen if not any(c < d for d in seen)], key=lambda c: min(s.cell[z] for z in c)); A = s.S.tocsc(); s.pat = []; s.pstore = 0; s.pwork = 0.
        for c in seen:
            e = np.concatenate([np.arange(z * s.nt, (z + 1) * s.nt) for z in c]); C = A[:, e].tocsr(); q = np.flatnonzero(np.diff(C.indptr)); F = sl.cholesky(C[e].toarray() + 1e-13 * np.eye(len(e)), lower=True, check_finite=False); s.pat.append((e, F, q, C[q].toarray())); s.pstore += len(e) * (len(e) + 1) // 2; s.pwork += len(e) ** 3 / 3; s.big = max(getattr(s, 'big', 0), len(c))
        return s

    def sweep(s, z, r, back):
        for e, F, q, C in (s.pat[::-1] if back else s.pat):
            d = sl.solve_triangular(F, sl.solve_triangular(F, r[e], lower=True, check_finite=False), lower=True, trans='T', check_finite=False); z[e] += d; r[q] -= C @ d


def glue(ta, tb, tf, cx, cy):
    """coefficients of a fine cell's terms from those of its coarse cell (own length twice as large); (cx, cy) = the fine centre in coarse units"""
    n = len(tf); ix = {(tf[i], ta[i], tb[i]): i for i in range(n)}; M = np.zeros((n, n))
    for i in range(n):
        a, b = ta[i], tb[i]
        for p in range(a + 1):
            for q in range(b + 1): M[ix[tf[i], p, q], i] = math.comb(a, p) * math.comb(b, q) * .5 ** (p + q) * cx ** (a - p) * cy ** (b - q)
    return M


def ladder(sp_, nlev=9):
    """glued levels, 2 x 2 cells at a time, until few are left"""
    L = [sp_.level()]; Ps = []; nt = sp_.nt; cell, box = sp_.cell, sp_.box; GM = {(a, b): glue(sp_.ta, sp_.tb, sp_.tf, (a - .5) / 2, (b - .5) / 2) for a in range(2) for b in range(2)}
    while len(cell) > OPT['coarse'] and len(L) < nlev:
        cid = {}; up = [(cid.setdefault((c[0] // 2, c[1] // 2), len(cid)), GM[c[0] % 2, c[1] % 2]) for c in cell]; gr = {}
        for b in box: gr.setdefault(tuple(sorted({up[z][0] for z in b[2]})), []).append(b)
        new = []
        for cs, bs in gr.items():
            cs = list(cs); nd = bs[0][3].shape[1] - len(bs[0][2]) * nt; A = np.zeros((sum(len(b[3]) for b in bs), len(cs) * nt + nd)); a = 0
            for _, _, c, R in bs:
                e = a + len(R)
                for m, z in enumerate(c): q = cs.index(up[z][0]); A[a:e, q * nt:(q + 1) * nt] += R[:, m * nt:(m + 1) * nt] @ up[z][1]
                A[a:e, len(cs) * nt:] = R[:, len(c) * nt:]; a = e
            new.append((None, None, cs, tri(A)))
        f = L[-1]; g = Level(list(cid), new, nt, sp_.nz); I = []; J = []; V = []
        for z, (q, M) in enumerate(up): I.append(np.repeat(np.arange(z * nt, (z + 1) * nt), nt)); J.append(np.tile(np.arange(q * nt, (q + 1) * nt), nt)); V.append((f.Bi[z] @ M @ g.B[q]).ravel())
        k = np.arange(sp_.nz); I.append(f.nc * nt + k); J.append(g.nc * nt + k); V.append(f.dz / g.dz); Ps.append(sp.csr_matrix((np.concatenate(V), (np.concatenate(I), np.concatenate(J))), (f.n, g.n))); L.append(g); cell, box = list(cid), new
    return L, Ps


class Solver:
    def __init__(s, sp_):
        s.L, s.P = ladder(sp_)
        for l in s.L[:-1]: l.patches(OPT['patch'])
        s.L[-1].factor(); s.A = s.L[0]

    def cycle(s, r, i=0):
        l = s.L[i]
        if i == len(s.L) - 1: return l.solve(r)
        z = np.zeros_like(r); q = r.copy(); l.sweep(z, q, False); c = s.P[i] @ s.cycle(s.P[i].T @ q, i + 1); z += c; q -= l.S @ c; l.sweep(z, q, True); return z

    def solve(s, U, load=None, stop=None, mx=200, ref=None):
        """conjugate steps, one V cycle each; stops when the step's own energy says the field is right to `stop`. ref: exact answers, to count steps to 1e-8."""
        A = s.A; X = np.zeros((A.n, U.shape[1])); stop = stop or OPT['stop']; s.count = []; s.true = []
        for m in range(U.shape[1]):
            u = U[:, m:m + 1]; x = X[:, m]; b = np.zeros(A.n) if load is None else load[:, m]; r = b + A.resid(x[:, None], u)[:, 0]; e2 = 0.; n8 = None
            if not np.abs(r).max() > 0: s.count.append(0); s.true.append(0); continue
            for it in range(1, mx + 1):
                z = s.cycle(r); rn = r @ z; p = z if it == 1 else z + rn / rz * p; rz = rn; y = A.apply(p); al = rn / (p @ y); x += al * p; r -= al * y; e2 += al * rn
                if it % 8 == 0: r = b + A.resid(x[:, None], u)[:, 0]
                if ref is not None and n8 is None:
                    d = x - ref[:, m]; t = np.sqrt(abs(d @ A.apply(d)) / max(s.scale[m], 1e-300))
                    if t < 1e-8: n8 = it
                if al * rn < stop ** 2 * max(e2, 0) and (ref is None or n8): break
            s.count.append(it); s.true.append(n8)
        return X


def direct(A, U, load=None):
    """exact answers: factor of the gathered matrix, corrected twice through the triangles"""
    if not hasattr(A, 'solve'): A.factor()
    X = np.zeros((A.n, U.shape[1])); b = 0. if load is None else load
    for _ in range(4): X = X + A.solve(b + A.resid(X, U))
    return X
