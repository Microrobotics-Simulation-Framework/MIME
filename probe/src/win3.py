"""One rigid body in a closed room of viscous fluid with inertia. Flow = curl of [ W (lift of the body's motion + rich functions of overlapping cells) + (1 - W) f (plain quadratic splines) ].
W: smooth window of width (win) round the body (and the room's walls if kind A); f: zero with its slope at the room's walls (kinds B, C). kind: F full list, no splines; A, B; C = B with the rich cells carried and turned by the body; H control: rich cells chosen by distance."""
import os, time, math, itertools, resource, threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np, scipy.sparse as sp, scipy.linalg as sl
import kern as kn
from kern import mul, comp, rec, grad

NT = int(os.environ.get('NT', '1'))
OPT = dict(n=7, nlay=6, lay=6., beta=1., eps=.13, ridge=1e-13, cg=8, chunk=400, no=3, m=1, few=1)                         # m: splines m times finer than the rich cells
NL, NL2 = [int(v) for v in os.environ.get('NL', '4,4').split(',')]; MON = kn.EX
SF = np.array([0] * 10 + [f for f in (1, 2, 3) for _ in range(4)] + [4, 5, 6, 7, 8, 9, 10, 11] + [12] * NL + [13] * NL2 + [14] * NL2); SE = np.array(list(range(10)) + list(range(4)) * 3 + [0] * 8 + list(range(NL)) + 2 * list(range(NL2))); VE = np.array(MON, np.int64)
NS = len(SF); NF = 3 * NS + 20
OFF = [o for o in itertools.product((-1, 0, 1), repeat=3) if o >= (0, 0, 0)]; OI = {o: i for i, o in enumerate(OFF)}
O27 = np.array(list(itertools.product((-1, 0, 1), repeat=3))); O125 = np.array(list(itertools.product(range(-2, 3), repeat=3)))
peak = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6
S3 = math.sqrt(3.)


def turn(w):
    w = np.asarray(w, float); a = np.linalg.norm(w); K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    return np.eye(3) + (K if a < 1e-12 else np.sin(a) / a * K + (1 - np.cos(a)) / a ** 2 * K @ K)


def rowturn(R):
    """8 x 8: strain rows and velocity rows of a flow given in axes R (columns) -> room axes"""
    Q = np.zeros((8, 8)); s = [np.diag([.5, -.5, 0]), np.diag([1, 1, -2]) / (2 * S3)] + [np.zeros((3, 3)) for _ in range(3)]
    for m, (i, j) in zip(s[2:], ((0, 1), (0, 2), (1, 2))): m[i, j] = m[j, i] = .5
    for c, m in enumerate(s): e = R @ m @ R.T; Q[:5, c] = [e[0, 0] - e[1, 1], -S3 * e[2, 2], 2 * e[0, 1], 2 * e[0, 2], 2 * e[1, 2]]
    Q[5:, 5:] = R; return Q


def lengths(rho_dt, h): k = 1 / math.sqrt(rho_dt) if rho_dt else 1e3; return tuple(k ** (1 - j / 3) * h ** (j / 3) for j in range(3))


def layer(d, k):
    x = d[0] / k; e = np.exp(-x); v = np.where(x < 1e-2, k * x * x * (.5 - x / 6 + x * x / 24), d[0] + k * np.expm1(-x)); return comp(d, [v, -np.expm1(-x), e / (2 * k)], 10)


def quint(d):
    """step 0 -> 1 on d = 0..1, twice smooth; series of d (10 terms)"""
    x = np.clip(d[0], 0, 1); return comp(d, [x ** 3 * (10 - 15 * x + 6 * x * x), 30 * x * x * (1 - x) ** 2, 30 * x * (1 - x) * (1 - 2 * x)], 10)


def wall(d):
    """x x (6 - 8x + 3x x) up to 1"""
    x = np.clip(d[0], 0, 1); return comp(d, [x * x * (6 - 8 * x + 3 * x * x), 12 * x * (1 - x) ** 2, 6 * (1 - x) * (1 - 3 * x)], 10)


class Scene:
    """room: ('box', widths) with one corner at 0, or ('ball', centre, radius); body: ('box', half widths) or ('ball', radius); win: width of the window (a length)"""
    def __init__(s, room, body, kind='B', win=2.):
        s.room, s.body, s.kind, s.win = room, body, kind, win; s.lo, s.hi = (np.zeros(3), np.array(room[1], float)) if room[0] == 'box' else (np.array(room[1]) - room[2], np.array(room[1], float) + room[2])
        s.vol = (np.prod(s.hi) if room[0] == 'box' else 4 / 3 * np.pi * room[2] ** 3) - (8 * np.prod(body[1]) if body[0] == 'box' else 4 / 3 * np.pi * body[1] ** 3); s.rich_room = kind in 'AFH'; s.plain = kind != 'F'; s.Hb = np.array(body[1], float) if body[0] == 'box' else np.full(3, float(body[1]))

    def frame(s, c, R): return (np.array(c, float), np.array(R, float) if s.body[0] == 'box' else np.eye(3)) if s.kind == 'C' else (np.zeros(3), np.eye(3))
    def inside(s, X, c, R): return (abs((X - c) @ R) < s.body[1]).all(1) if s.body[0] == 'box' else ((X - c) ** 2).sum(1) < s.body[1] ** 2

    def geo(s, X, c, R, fr):
        """points in the frame, and series makers"""
        cF, RF = fr; Y = (X - cF) @ RF; g = lambda v, a: (lambda r: (r.__setitem__(0, v), r.__setitem__(slice(1, 4), a[:, None]), r)[2])(np.zeros((20, len(X))))
        lin = lambda p, a: g((X - p) @ a, RF.T @ a)                              # a . (x - p), a in room axes
        return Y, lin

    def dist2(s, lin, p): q = [lin(p, e) for e in np.eye(3)]; return sum(mul(v, v) for v in q)

    def windows(s, X, c, R, fr):
        """W and the plain factor (1 - W) f, series (10)"""
        N = len(X); Y, lin = s.geo(X, c, R, fr); one = np.zeros((10, N)); one[0] = 1; l = s.win; root = lambda q: (lambda r: comp(q, [r, .5 / r, -.125 / r ** 3], 10))(np.sqrt(q[0]))
        if s.body[0] == 'box':
            inn = one.copy()
            for a in range(3):
                v = lin(np.array(c), R[:, a]); sg = np.where(v[0] > 0, 1., -1.); d = v[:10] * sg; d[0] -= s.body[1][a]; inn = mul(inn, one - quint(d / l), 10)
        else: d = root(s.dist2(lin, c)[:10]); d[0] -= s.body[1]; inn = one - quint(d / l)
        out = one - inn; f = one.copy()                                          # out: 1 - window of the body
        if s.room[0] == 'box':
            ds = []
            for a in range(3):
                e = np.eye(3)[a]; v = lin(np.zeros(3), e)[:10]; ds.append(v); v = -v; v[0] = s.hi[a] + v[0]; ds.append(v)
        else: v = -root(s.dist2(lin, np.array(s.room[1]))[:10]); v[0] += s.room[2]; ds = [v]
        for v in ds:
            if (v[0] < l).any(): f = mul(f, (quint if s.rich_room else wall)(v / l), 10)
        Z = mul(out, f, 10); return (one - Z if s.rich_room else inn), Z

    def fields(s, X, c, R, thick, fr, W=None):
        """series (10, ...) in the frame's axes: lifts (3, 6: motions along the frame's axes), factors, film vectors (3), all times W"""
        Y, lin = s.geo(X, c, R, fr); N = len(X); RF = fr[1]
        if s.body[0] == 'box': Rr = RF.T @ R; P = np.empty((20, N)); kn.boxpot(np.ascontiguousarray((X - c) @ R), np.array(s.body[1], float), np.ascontiguousarray(Rr), kn.PR[20], kn.P11, kn.P12, 64, P)
        else: q = s.dist2(lin, c); q[0] -= s.body[1] ** 2; P = 2 * s.body[1] * rec(q)
        if s.room[0] == 'box':
            w = 0
            for a in range(3): e = np.eye(3)[a]; w = w + rec(lin(np.zeros(3), e)) + rec(lin(s.hi, -e))
        else: q = -s.dist2(lin, np.array(s.room[1])); q[0] += s.room[2] ** 2; w = 2 * s.room[2] * rec(q)
        tot = w + P; it = rec(tot); sh = mul(P, it); sw = mul(w, it); L = np.zeros((10, 3, 6, N)); s2 = mul(sh, sh); H3 = 3 * s2 - 2 * mul(s2, sh); H = H3[:10]
        x = [lin(np.array(c), RF[:, d])[:10] for d in range(3)]; R2 = sum(mul(q, q, 10) for q in x)
        for k in range(3): i, j = (k + 1) % 3, (k + 2) % 3; L[:, i, k] = -.5 * mul(H, x[j], 10); L[:, j, k] = .5 * mul(H, x[i], 10); L[:, k, 3 + k] = -.5 * mul(H, R2, 10)
        V = np.stack(grad(H3), 1); bb = mul(sh, sw); B = mul(bb, bb, 10); G = rec(mul(tot, bb)); g = G[:10]; gg = sum(mul(q, q, 10) for q in grad(G)); q1 = gg.copy(); q1[0] += 1; T = mul(gg, rec(q1, 10), 10)
        BG, BT = mul(B, g, 10), mul(B, T, 10); n = grad(rec(P)); z = 2 * sh[:10]; z[0] -= 1; f = [mul(BG, q, 10) for q in n]; f = [B] + f + [mul(B, z, 10)] + [mul(z, q, 10) for q in f] + [BT] + [mul(T, q, 10) for q in f] + ([layer(it[:10], v) for v in thick[:3 if NL2 else 1]] if NL else [])
        if W is not None:
            f = [mul(W, q, 10) for q in f]; V = np.stack([mul(W, V[:, k], 10) for k in range(3)], 1); K = np.zeros_like(L)
            for i in range(3):
                for j in range(6):
                    if L[0, i, j].any(): K[:, i, j] = mul(W, L[:, i, j], 10)
            L = K
        return np.ascontiguousarray(L), np.array(f).transpose(1, 0, 2).copy(), np.ascontiguousarray(V), B

    def points(s, lo, hi, c, R, n, buf, thick, ref, planes):
        """points of a room box outside the body. planes: positions along the body's axes that must be cut (carried cells)"""
        lay = [OPT['lay'] * v for v in thick[:2] if NL and OPT['lay'] * v < .4]; rl = sorted(set((lay if s.rich_room else []) + ([s.win] if s.plain else [])))
        if s.room[0] == 'box':
            lo, hi = np.maximum(lo, 0), np.minimum(hi, s.hi)
            if (hi - lo).min() <= 1e-12: return 0
        cut = [[lo[d]] + [p for p in sorted([v for v in rl] + [s.hi[d] - v for v in rl]) if s.room[0] == 'box' and lo[d] + 1e-12 < p < hi[d] - 1e-12] + [hi[d]] for d in range(3)]
        if s.body[0] == 'box':
            ext = max(lay + ([s.win] if s.plain else []) + [0.]); pl = np.zeros((3, 60)); th = np.zeros((3, 60), np.int64); npl = np.zeros(3, np.int64)
            for l in range(3):
                a = [s.Hb[l] + v for v in [0.] + lay + ([s.win] if s.plain and OPT['few'] < 2 else [])]; p = np.unique(np.round(np.array(sorted(a + [-v for v in a] + list(planes[l] if planes is not None else []))), 13)); npl[l] = len(p); pl[l, :len(p)] = p; mid = abs(p[1:] + p[:-1]) / 2; th[l, :len(p) - 1] = (mid > s.Hb[l]) & (mid < s.Hb[l] + (max(lay) if lay else 0.))
            k = 0
            for i in itertools.product(*[range(len(q) - 1) for q in cut]): k += kn.boxrule(np.array([cut[d][i[d]] for d in range(3)]), np.array([cut[d][i[d] + 1] for d in range(3)]), c, np.ascontiguousarray(R), s.Hb, s.hi, n, OPT['beta'], OPT['eps'], pl, npl, th, ext, ref, bool(OPT['few']), buf[k:])
            return k
        if planes is not None: cut = [[cut[d][0]] + sorted(set(cut[d][1:-1]) | {p + c[d] for p in planes[d] if lo[d] + 1e-9 < p + c[d] < hi[d] - 1e-9 and abs(p) < s.body[1] + s.win}) + [cut[d][-1]] for d in range(3)]
        S = np.zeros((2, 4)); S[0] = [*c, s.body[1]]; k = 0
        if s.room[0] == 'ball': S[1] = [*s.room[1], s.room[2]]
        for i in itertools.product(*[range(len(q) - 1) for q in cut]): k += kn.ballrule(np.array([cut[d][i[d]] for d in range(3)]), np.array([cut[d][i[d] + 1] for d in range(3)]), S, n, np.array(lay + ([s.win] if s.plain else []) + [0.]), buf[k:])
        return k

    def reach(s, lo, hi, c, R):
        """can the box meet the body's window; the room's window"""
        m, e = (lo + hi) / 2, (hi - lo) / 2; rad = np.sqrt((e ** 2).sum())
        if s.body[0] == 'box': q = abs((m - c) @ R) - np.abs(R).T @ e; b = (q < s.Hb + s.win).all()
        else: b = np.sqrt((np.maximum(abs(m - c) - e, 0) ** 2).sum()) < s.body[1] + s.win
        w = (lo < s.win).any() or (hi > s.hi - s.win).any() if s.room[0] == 'box' else np.sqrt(((abs(m - s.room[1]) + e) ** 2).sum()) > s.room[2] - s.win
        return b, w


def alive(q): return list(itertools.product(*[(v // 2,) if v % 2 == 0 else (v // 2, v // 2 + 1) for v in q]))


class Flow:
    """a solved field: pose, motion, coefficients of the rich cells and of the splines"""
    def __init__(s, sc, h, org, c, R, U, C, P, thick): s.sc, s.h, s.org, s.c, s.R, s.U, s.C, s.P, s.thick = sc, h, org, c, R, U, C, P, thick; s.zero = np.zeros(NF); s.fr = sc.frame(c, R); s.Q = rowturn(s.fr[1])[[5, 6, 7, 0, 1, 2, 3, 4]][:, [5, 6, 7, 0, 1, 2, 3, 4]]

    def at(s, X, k):
        """velocity (3) and strain rows (5) at points of the spline interval k; inside the body its own motion"""
        o = np.zeros((len(X), 8)); ins = s.sc.inside(X, s.c, s.R); o[ins, :3] = s.U[:3] + np.cross(s.U[3:], X[ins] - s.c); m = np.flatnonzero(~ins)
        if not len(m) or s.C is None: return o
        Y = np.ascontiguousarray(X[m]); G = np.zeros((len(m), 8)); sc = s.sc; b, w = sc.reach(Y.min(0), Y.max(0), s.c, s.R)
        if sc.kind == 'F': W, Z = None, None
        elif sc.kind == 'H': W = np.ones((10, len(m))); Z = None
        elif not b and not w: W, Z = np.zeros((10, len(m))), np.zeros((10, len(m))); Z[0] = 1
        else: W, Z = sc.windows(Y, s.c, s.R, s.fr)
        r = np.arange(len(m)) if W is None else np.flatnonzero(W[0] > 0)
        if len(r):
            Xr = Y[r]; L, F, V, B = sc.fields(Xr, s.c, s.R, s.thick, s.fr, None if sc.kind in 'FH' else W[:, r]); y = np.ascontiguousarray((Xr - s.fr[0]) @ s.fr[1]); q = np.floor((y - s.org * (sc.kind != 'C')) / s.h * 2 - .5).astype(np.int64); U = np.concatenate([s.fr[1].T @ s.U[:3], s.fr[1].T @ s.U[3:]])
            if sc.kind == 'H': Z = B * 16
            u, iv = np.unique(q, axis=0, return_inverse=True); iv = iv.ravel(); g = np.zeros((len(r), 8))
            for i, qq in enumerate(u):
                j = np.flatnonzero(iv == i); a = alive(qq); t = np.zeros((len(j), 8)); kn.values(np.ascontiguousarray(y[j]), np.ascontiguousarray(L[..., j]), np.ascontiguousarray(F[..., j]), np.ascontiguousarray(V[..., j]), s.org * (sc.kind != 'C') + s.h * (np.array(a, float) + .5), s.h, SF, SE, VE, np.array([s.C.get(v, s.zero) for v in a]), U, t); g[j] = t
            G[r] = g @ s.Q.T
        if sc.plain and Z[0].any():
            Zr = Z
            if s.fr[1] is not None and sc.kind == 'C': Zr = Z.copy(); room_axes(Zr, s.fr[1])
            kn.valsp(Y, np.ascontiguousarray(Zr), s.P.org + s.P.h * (np.array(k) + .25), s.P.h, s.P.get(k), G)
        o[m] = G; return o


def room_axes(Z, R):
    """series coefficients (10, n) from the axes R to the room's"""
    if np.allclose(R, np.eye(3)): return Z
    Z[1:4] = R @ Z[1:4]; H = np.empty((3, 3, Z.shape[1])); H[0, 0], H[1, 1], H[2, 2] = Z[4], Z[7], Z[9]; H[0, 1] = H[1, 0] = Z[5] / 2; H[0, 2] = H[2, 0] = Z[6] / 2; H[1, 2] = H[2, 1] = Z[8] / 2
    H = np.einsum('ia,abn,jb->ijn', R, H, R); Z[4], Z[5], Z[6], Z[7], Z[8], Z[9] = H[0, 0], 2 * H[0, 1], 2 * H[0, 2], H[1, 1], 2 * H[1, 2], H[2, 2]; return Z


class Splines:
    def __init__(s, k0, n, h, org): s.h, s.org = h, org; s.k0, s.n = np.array(k0), np.array(n); s.a = None      # first interval, number of intervals; n + 2 splines a direction
    def ids(s, k): i = np.array(k) - s.k0 + 1 + O27; return np.ravel_multi_index(i.T, s.n + 2)
    def get(s, k): return s.a[s.ids(k)]


class Direct:
    """sparse Cholesky (MKL Pardiso), upper half by rows"""
    def __init__(s, a, ia, ja):
        import pypardiso, ctypes as ct
        s.f = pypardiso.PyPardisoSolver(mtype=2)._mkl_pardiso; s.ct = ct; s.a, s.ia, s.ja = a, ia.astype(np.int32), ja; s.ip = np.zeros(64, np.int32); s.ip[[0, 1, 17, 18, 34]] = 1, 3, -1, -1, 1; s.pt = np.zeros(64, np.int64); s.perm = np.zeros(len(ia), np.int32)
        z = np.zeros(1); s.call(12, z, z, 1); s.gflop = int(s.ip[18]); s.fill = int(s.ip[17]); s.mem = [int(s.ip[k]) / 1e6 for k in (14, 15, 16)]
        if s.fill < 0: s.fill = int(s.ip[16]) * 128

    def call(s, phase, b, x, m):
        ct = s.ct; P = ct.POINTER(ct.c_int32); I = lambda v: ct.byref(ct.c_int32(v)); v = lambda a: a.ctypes.data_as(ct.c_void_p); e = ct.c_int32(0)
        s.f(s.pt.ctypes.data_as(ct.POINTER(ct.c_int64)), I(1), I(1), I(2), I(phase), I(len(s.ia) - 1), v(s.a), s.ia.ctypes.data_as(P), s.ja.ctypes.data_as(P), s.perm.ctypes.data_as(P), I(m), s.ip.ctypes.data_as(P), I(0), v(b), v(x), ct.byref(e))
        if e.value: raise RuntimeError('direct solve failed: %d' % e.value)

    def __call__(s, r): b = np.ascontiguousarray(r.T); x = np.empty_like(b); s.call(33, b, x, r.shape[1]); return x.T.copy()
    def free(s): z = np.zeros(1); s.call(-1, z, z, 1); s.a = None


class System:
    """one pose: matrix, right sides (six motions of the body and the old flow), solution"""
    def __init__(s, sc, h, org, c, R, rho_dt=0., old=None, n=None):
        t0 = time.time(); s.sc, s.h, s.org, s.c, s.R, s.rho_dt = sc, h, np.array(org, float), np.array(c, float), np.array(R, float), rho_dt; n = n or (OPT['n'] if OPT['lay'] * lengths(rho_dt, h)[0] >= .4 else OPT['nlay']); s.n = n; vel = math.sqrt(rho_dt); s.thick = lengths(rho_dt, h); s.lock = threading.Lock(); tl = threading.local(); s.fr = sc.frame(s.c, s.R); C = sc.kind == 'C'; s.co = np.zeros(3) if C else s.org
        hs = h / OPT['m']; os_ = s.org + (h - hs) / 4; k0 = np.floor((sc.lo - os_) / hs - .25 + 1e-9).astype(int); k1 = np.ceil((sc.hi - os_) / hs - .25 - 1e-9).astype(int); s.spl = Splines(k0, k1 - k0, hs, os_); Q8 = rowturn(s.fr[1]); M6 = np.zeros((6, 6)); M6[:3, :3] = M6[3:, 3:] = s.fr[1].T
        planes = [np.array([(j / 2 + .25) * h for j in range(int(-(sc.Hb[l] + sc.win) / h * 2) - 2, int((sc.Hb[l] + sc.win) / h * 2) + 2) if abs((j / 2 + .25) * h) < sc.Hb[l] + sc.win]) for l in range(3)] if C else None

        def rich_cell(a):
            if sc.kind != 'H': return True
            x = abs((s.org + h * (np.array(a) + .5) - s.c) @ s.R); return (np.sqrt((np.maximum(x - sc.Hb, 0) ** 2).sum()) if sc.body[0] == 'box' else np.linalg.norm(x) - sc.body[1]) < sc.win

        def geo(k):
            """points of one spline interval, in groups with the same rich cells"""
            if not hasattr(tl, 'b'): tl.b = np.empty((4000000, 4))
            lo = os_ + hs * (np.array(k) + .25); hi = lo + hs; b, w = sc.reach(lo, hi, s.c, s.R); out = []; one = sc.kind in 'FH' or b or (w and sc.rich_room)
            if one and not C and OPT['m'] == 1: boxes = [(lo + h / 2 * np.array(e), lo + h / 2 * (np.array(e) + 1)) for e in itertools.product((0, 1), repeat=3)]
            else: boxes = [(lo, hi)]
            open_ = not one and not w; m = n if not open_ else OPT['no']; p = []
            for a, e in boxes: j = sc.points(a, e, s.c, s.R, m, tl.b, s.thick, hs if open_ else h / 2, planes if b else None); p.append(tl.b[:j].copy())
            p = np.concatenate(p)
            if not len(p): return out
            if not one: return [(k, None, p, open_)]
            if sc.kind in 'FH': inn = np.ones(len(p), bool)
            else: inn = sc.windows(p[:, :3], s.c, s.R, s.fr)[0][0] > 0
            if (~inn).any(): out.append((k, None, p[~inn], False))
            q = np.floor(((p[:, :3] - s.fr[0]) @ s.fr[1] - s.co) / h * 2 - .5).astype(int); u, iv = np.unique(q, axis=0, return_inverse=True); iv = iv.ravel()
            for i, qq in enumerate(u):
                j = inn & (iv == i)
                if j.any(): out.append((k, tuple(int(v) for v in qq), p[j], False))
            return out
        with ThreadPoolExecutor(NT) as ex: P = [g for a in ex.map(geo, list(itertools.product(*[range(a, b) for a, b in zip(k0, k1)]))) for g in a]
        s.t_geo = time.time() - t0; act = {g[1]: [a for a in alive(g[1]) if rich_cell(a)] for g in P if g[1] is not None}; s.cells = sorted({a for v in act.values() for a in v}); s.ix = {a: i for i, a in enumerate(s.cells)}; nc = len(s.cells); s.np = sum(len(g[2]) for g in P); s.np_rich = sum(len(g[2]) for g in P if g[1] is not None); s.np_open = sum(len(g[2]) for g in P if g[3]); s.vol = sum(g[2][:, 3].sum() for g in P); ns = int(np.prod(s.spl.n + 2)) if sc.plain else 0; s.ns = ns
        s.nbr = np.array([[s.ix.get(tuple(np.add(a, o)), -1) for o in OFF] for a in s.cells]).reshape(nc, 14); s.at = np.full((nc, 14), -1); s.at[s.nbr >= 0] = np.arange((s.nbr >= 0).sum()); s.K = np.zeros((int((s.nbr >= 0).sum()), NF, NF)); s.b = np.zeros((nc * NF + 3 * ns, 7)); s.e0 = np.zeros((7, 7))
        tie = [set() for _ in range(nc)]
        if ns:
            for g in P:
                if g[1] is not None:
                    i = s.spl.ids(g[0]).tolist()
                    for a in act[g[1]]: tie[s.ix[a]].update(i)
        s.tie = [np.array(sorted(t), int) for t in tie]; s.Kx = [np.zeros((NF, len(t), 3)) for t in s.tie]; s.Kp = np.zeros((ns, 3, 125, 3)); s.table = {}; off = np.array([[np.ravel_multi_index(tuple(b - a + 2), (5, 5, 5)) for b in O27] for a in O27]); s.seen = np.zeros(ns, bool)

        def one(g):
            k, q, p, open_ = g; a = act[q] if q is not None else []; m1 = len(a) * NF; m = m1 + (81 if ns else 0); X0 = os_ + hs * (np.array(k) + .25); full = open_ and abs(p[:, 3].sum() - hs ** 3) < 1e-12; KK = np.zeros((m, m), order='F'); bb = np.zeros((m, 7)); ee = np.zeros((7, 7)); cen = s.co + h * (np.array(a, float).reshape(-1, 3) + .5); tab = full and 'K' in s.table
            for i in range(0, len(p), OPT['chunk']):
                X = np.ascontiguousarray(p[i:i + OPT['chunk'], :3]); r = np.sqrt(p[i:i + OPT['chunk'], 3]); N = len(X); D = np.zeros((8 * N, m)); D0 = np.zeros((8 * N, 7)); Z = None
                if open_: Z = np.zeros((10, N)); Z[0] = 1
                elif sc.kind in 'AB' or sc.kind == 'C': W, Z = sc.windows(X, s.c, s.R, s.fr)
                if q is not None:
                    L, F, V, B = sc.fields(X, s.c, s.R, s.thick, s.fr, None if sc.kind in 'FH' else W); Y = np.ascontiguousarray((X - s.fr[0]) @ s.fr[1]); Dr = np.zeros((8 * N, m1)); D0r = np.zeros((8 * N, 7)); kn.rows(Y, r, vel, L, F, V, cen, h, SF, SE, VE, Dr, D0r)
                    if sc.kind == 'H': Z = np.ascontiguousarray(B * 16)
                    if C: Dr = np.einsum('ab,nbm->nam', Q8, Dr.reshape(N, 8, m1), optimize=True).reshape(8 * N, m1) if not np.allclose(Q8, np.eye(8)) else Dr; D0r[:, :6] = np.einsum('ab,nbm->nam', Q8, D0r.reshape(N, 8, 7)).reshape(8 * N, 7)[:, :6] @ M6
                    D[:, :m1] = Dr; D0[:, :6] = D0r[:, :6]
                if ns:
                    if C and not open_: Z = Z.copy(); room_axes(Z, s.fr[1])
                    kn.rowsp(X, r, vel, np.ascontiguousarray(Z), X0, hs, D[:, m1:])
                if old is not None: D0.reshape(-1, 8, 7)[:, 5:, 6] = -vel * r[:, None] * old.at(X, k)[:, :3]
                if not vel: D = D.reshape(-1, 8, m)[:, :5].reshape(-1, m); D0 = D0.reshape(-1, 8, 7)[:, :5].reshape(-1, 7)
                if not tab: KK = sl.blas.dsyrk(1., D.T, 1., KK, trans=0, lower=1, overwrite_c=1)
                bb += D.T @ D0; ee += D0.T @ D0
            if tab: KK = s.table['K']
            else: KK = np.tril(KK) + np.tril(KK, -1).T
            if full: s.table['K'] = KK
            if ns: ids = s.spl.ids(k); k4 = KK[m1:, m1:].reshape(27, 3, 27, 3)
            with s.lock:
                s.e0 += ee
                for u, i in enumerate(a):
                    iu = s.ix[i]; s.b[iu * NF:(iu + 1) * NF] += bb[u * NF:(u + 1) * NF]
                    for v, j in enumerate(a):
                        e = OI.get(tuple(np.subtract(j, i)))
                        if e is not None: s.K[s.at[iu, e]] += KK[u * NF:(u + 1) * NF, v * NF:(v + 1) * NF]
                    if ns: s.Kx[iu][:, np.searchsorted(s.tie[iu], ids)] += KK[u * NF:(u + 1) * NF, m1:].reshape(NF, 27, 3)
                if ns:
                    s.seen[ids] = True; j = nc * NF + 3 * ids[:, None] + np.arange(3); s.b[j] += bb[m1:].reshape(27, 3, 7)
                    for a_ in range(27): s.Kp[ids[a_]][:, off[a_]] += k4[a_]
        with ThreadPoolExecutor(NT) as ex: list(ex.map(one, sorted(P, key=lambda g: -len(g[2]) * (1 if g[1] is None else 100))))
        s.P = P if OPT.get('keep') else None; s.t_asm = time.time() - t0

    def csr(s):
        """upper half of the scaled matrix by rows, dead functions left out"""
        nc, ns = len(s.cells), s.ns; n0 = nc * NF; d = np.concatenate([np.diag(s.K[s.at[i, 0]]) for i in range(nc)] + [np.einsum('ikk->ik', s.Kp[:, :, 62]).ravel()]) if nc else np.einsum('ikk->ik', s.Kp[:, :, 62]).ravel(); live = d > 1e-28 * d.max(); s.live = live; num = np.full(len(d), -1, np.int64); s.N = N = int(live.sum()); num[live] = np.arange(N); s.sca = np.where(live, 1 / np.sqrt(np.maximum(d, 1e-300)), 0.); t = s.sca; cnt = np.zeros(N, np.int64); A, J = [], []
        for i in range(nc):
            js = s.nbr[i][s.nbr[i] >= 0]; ks = s.at[i][s.nbr[i] >= 0]; o = np.argsort(js); cols = np.concatenate([(js[o][:, None] * NF + np.arange(NF)).ravel(), (n0 + 3 * s.tie[i][:, None] + np.arange(3)).ravel()]); M = np.concatenate([s.K[k] for k in ks[o]] + [s.Kx[i].reshape(NF, -1)], 1); s.Kx[i] = None
            r = np.arange(i * NF, (i + 1) * NF); lr = live[r]; lc = live[cols]; M = M[lr][:, lc] * t[r[lr]][:, None] * t[cols[lc]]; m = cols[lc][None] >= r[lr][:, None]; cnt[num[r[lr]]] = m.sum(1); A.append(M[m]); J.append(np.broadcast_to(num[cols[lc]].astype(np.int32), M.shape)[m])
        if ns:
            g = np.array(np.unravel_index(np.arange(ns), s.spl.n + 2)).T; jj = (g[:, None] + O125); ok = ((jj >= 0) & (jj < s.spl.n + 2)).all(2); w = np.ravel_multi_index(np.clip(jj, 0, s.spl.n + 1).transpose(2, 0, 1), s.spl.n + 2); row = n0 + 3 * np.arange(ns)[:, None, None, None] + np.arange(3)[None, :, None, None]; col = n0 + 3 * w[:, None, :, None] + np.arange(3); row, col, okk = np.broadcast_arrays(row, col, ok[:, None, :, None]); m = okk & (col >= row) & live[row] & live[col]; r, c_ = row[m], col[m]; cnt[num[n0:][live[n0:]]] = np.bincount(num[r], minlength=N)[num[n0:][live[n0:]]]; A.append(s.Kp[m] * t[r] * t[c_]); J.append(num[c_].astype(np.int32))
        s.K = s.Kx = s.Kp = None; a = np.concatenate(A); A = None; j = np.concatenate(J); J = None; ptr = np.concatenate([[0], np.cumsum(cnt)]); a[ptr[:-1]] += OPT['ridge']; assert (j[ptr[:-1]] == np.arange(N)).all(); s.rich_n = int(live[:n0].sum()); return a, ptr, j

    def solve(s):
        """direct solve of the scaled matrix with a small ridge, refined by conjugate steps on the same matrix"""
        t0 = time.time(); a, ptr, j = s.csr(); N = s.N; s.nnz = len(a); U = sp.csr_matrix((a, j, ptr), (N, N), copy=False); dg = a[ptr[:-1]]; UT = U.T.tocsr() if N < 0 else None; A = lambda x: U @ x + (x.T @ U).T - dg[:, None] * x
        P = Direct(a, ptr, j); s.fill, s.gflop, s.mem = P.fill, P.gflop, P.mem; s.t_fac = time.time() - t0; f = s.b[s.live] * s.sca[s.live][:, None]; x = np.zeros_like(f); r = f.copy(); z = P(r); p = z.copy(); dot = lambda a, b: np.einsum('ij,ij->j', a, b); rz = dot(r, z); g = []
        for _ in range(OPT['cg']):
            Kp = A(p); al = rz / np.maximum(dot(p, Kp), 1e-300); x += al * p; r -= al * Kp; g.append(al * rz); z = P(r); rn = dot(r, z); p = z + rn / np.maximum(rz, 1e-300) * p; rz = rn
            if (abs(rz) <= 1e-20 * np.maximum(sum(g), 1e-300)).all(): break
        P.free(); s.cg = np.array(g); s.left = np.sqrt(np.abs(rz) / np.maximum(s.cg.sum(0), 1e-300)); fx = f.T @ x; s.S = s.e0 - fx - fx.T + x.T @ A(x) - OPT['ridge'] * x.T @ x; s.S = (s.S + s.S.T) / 2; s.Dr = OPT['ridge'] * dot(x, x); s.X = np.zeros_like(s.b); s.X[s.live] = -x * s.sca[s.live][:, None]; s.t_sol = time.time() - t0
        if OPT.get('matrix'): s.A, s.f, s.x = U, f, x
        return s.S

    def flow(s, U):
        v = np.append(U, 1.); X = s.X @ v; nc = len(s.cells); s.spl.a = X[nc * NF:].reshape(-1, 3); C = X[:nc * NF].reshape(nc, NF); return Flow(s.sc, s.h, s.org, s.c, s.R, np.array(U, float), {a: C[i] for i, a in enumerate(s.cells)}, s.spl, s.thick)

    def info(s): return dict(kind=s.sc.kind, win=s.sc.win, k2=s.rho_dt, cells=len(s.cells), rich=s.rich_n, plain=s.N - s.rich_n, N=s.N, nnz=s.nnz, fill=s.fill, gflop=s.gflop, points=s.np, rich_points=s.np_rich, open_points=s.np_open, vol=s.vol - s.sc.vol, left=float(s.left.max()), Dr=float(s.Dr.max()), secs=[round(v, 1) for v in (s.t_geo, s.t_asm, s.t_fac, s.t_sol)], peak=peak())


def march(sc, h, org, move, rho, dt, steps, start='slow', n=None, log=None):
    """move.pose(t) -> c, R; move(t) -> motion (6)"""
    c, R = move.pose(0.); U = np.array(move(0.), float); org = np.array(org, float); old = Flow(sc, h, org, np.array(c), np.array(R), U, None, None, lengths(0., h)); out = []
    if start == 'slow': s = System(sc, h, org, c, R, 0., None, n); s.solve(); s.X[:, 6] = 0; old = s.flow(U); log and log(dict(t=0., F=(s.S[:6, :6] @ U).tolist(), **s.info()))
    for k in range(1, steps + 1):
        t = k * dt; Un = np.array(move(t), float); c, R = move.pose(t); s = System(sc, h, org, c, R, rho / dt, None if start != 'slow' and k == 1 else old, n); S = s.solve(); o = dict(t=t, F=(S[:6, :6] @ Un + S[:6, 6]).tolist(), S=S.tolist(), **s.info()); old = s.flow(Un); log and log(o)
    return old
