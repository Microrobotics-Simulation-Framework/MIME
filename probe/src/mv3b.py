"""One rigid body moving in a closed room of viscous fluid with inertia (no convection). Flow = curl of a potential = rigid motion fading with the body's share of the walls + wall factor x functions of overlapping cells. The same functions in every cell. Implicit steps, direct solve."""
import os, time, math, itertools, resource, threading
from concurrent.futures import ThreadPoolExecutor
import numpy as np, scipy.sparse as sp, scipy.linalg as sl
import kern as kn
from kern import mul, comp, rec, lin, grad

NT = int(os.environ.get('NT', '1'))
OPT = dict(n=7, nlay=6, lay=6., beta=1., eps=.13, ridge=1e-13, cg=8, chunk=400)
NL, NL2, ND = [int(v) for v in os.environ.get('NL', '4,1,1').split(',')]; MON = kn.EX                                                       # monomials to degree 3
SF = np.array([0] * 10 + [f for f in (1, 2, 3) for _ in range(4)] + [4, 5, 6, 7, 8, 9, 10, 11] + [12] * NL + [13] * NL2 + [14] * NL2 + [15, 16, 17] * ND); SE = np.array(list(range(10)) + list(range(4)) * 3 + [0] * 8 + list(range(NL)) + 2 * list(range(NL2)) + [0] * (3 * ND)); VE = np.array(MON, np.int64)
NS = len(SF); NF = 3 * NS + 20                                    # functions of a cell: 110
OFF = [o for o in itertools.product((-1, 0, 1), repeat=3) if o >= (0, 0, 0)]; OI = {o: i for i, o in enumerate(OFF)}
peak = lambda: resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6


def turn(w):
    """rotation matrix of a rotation vector"""
    w = np.asarray(w, float); a = np.linalg.norm(w); K = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    return np.eye(3) + (K if a < 1e-12 else np.sin(a) / a * K + (1 - np.cos(a)) / a ** 2 * K @ K)


def lengths(rho_dt, h):
    """the step's own length k and two between it and the cell: k, k^(2/3) h^(1/3), k^(1/3) h^(2/3); k = 1000 without inertia"""
    k = 1 / math.sqrt(rho_dt) if rho_dt else 1e3; return tuple(k ** (1 - j / 3) * h ** (j / 3) for j in range(3))


def layer(d, k):
    """d - k (1 - exp(-d / k)): zero with its slope at a wall, a free slip beyond a layer of width k (the step's own length); d = distance near a wall"""
    x = d[0] / k; e = np.exp(-x); v = np.where(x < 1e-2, k * x * x * (.5 - x / 6 + x * x / 24), d[0] + k * np.expm1(-x)); return comp(d, [v, -np.expm1(-x), e / (2 * k)], 10)


class Scene:
    """room: ('box', widths) with one corner at 0, or ('ball', centre, radius); body: ('box', half widths) or ('ball', radius)"""
    def __init__(s, room, body):
        s.room, s.body = room, body; s.lo, s.hi = (np.zeros(3), np.array(room[1], float)) if room[0] == 'box' else (np.array(room[1]) - room[2], np.array(room[1], float) + room[2])
        s.vol = (np.prod(s.hi) if room[0] == 'box' else 4 / 3 * np.pi * room[2] ** 3) - (8 * np.prod(body[1]) if body[0] == 'box' else 4 / 3 * np.pi * body[1] ** 3)
        assert body[0] == 'box' or room[0] == 'ball' or True

    def pots(s, X, c, R):
        """wall potentials (body, room): near a wall 1 / distance"""
        if s.body[0] == 'box': P = np.empty((20, len(X))); kn.boxpot(np.ascontiguousarray((X - c) @ R), np.array(s.body[1], float), np.ascontiguousarray(R), kn.PR[20], kn.P11, kn.P12, 64, P)
        else: P = s.sph(X, c, s.body[1], 1.)
        w = sum(rec(lin(X, d, 0.)) + rec(lin(X, d, s.hi[d], -1.)) for d in range(3)) if s.room[0] == 'box' else s.sph(X, np.array(s.room[1]), s.room[2], -1.)
        return P, w

    def sph(s, X, c, r, sg): q = sum(mul(p, p) for p in [lin(X, d, c[d]) for d in range(3)]); q[0] -= r * r; return 2 * r * rec(sg * q)

    def inside(s, X, c, R):
        return (abs((X - c) @ R) < s.body[1]).all(1) if s.body[0] == 'box' else ((X - c) ** 2).sum(1) < s.body[1] ** 2

    def points(s, lo, hi, c, R, n, buf, thick=(0., 0., 0.)):
        """thick: lengths of the layers; 6 x the first two get their own points"""
        lay = np.array([OPT['lay'] * v if NL and OPT['lay'] * v < .4 else 0. for v in thick[:2]])
        if s.room[0] == 'box' and s.body[0] == 'box':
            lo, hi = np.maximum(lo, 0), np.minimum(hi, s.hi)
            if (hi - lo).min() <= 1e-12: return 0
            k = 0; cut = [[lo[d]] + [p for p in sorted((lay[0], lay[1], s.hi[d] - lay[0], s.hi[d] - lay[1])) if lay[0] and 0 < p < s.hi[d] and lo[d] + 1e-12 < p < hi[d] - 1e-12] + [hi[d]] for d in range(3)]
            for i in itertools.product(*[range(len(q) - 1) for q in cut]): k += kn.boxrule(np.array([cut[d][i[d]] for d in range(3)]), np.array([cut[d][i[d] + 1] for d in range(3)]), c, np.ascontiguousarray(R), np.array(s.body[1], float), s.hi, n, OPT['beta'], OPT['eps'], lay, buf[k:])
            return k
        S = np.zeros((2, 4))
        if s.room[0] == 'box':
            lo, hi = np.maximum(lo, 0), np.minimum(hi, s.hi)
            if (hi - lo).min() <= 1e-12: return 0
        else: S[1] = [*s.room[1], s.room[2]]
        S[0] = [*c, s.body[1]]; return kn.ballrule(lo, hi, S, n, lay, buf)

    def fields(s, X, c, R, thick=(1e3, 1e3, 1e3)):
        """series (10, ...) of: lifts (3, 6), factors (12 + 1), film vectors (3)"""
        P, w = s.pots(X, c, R); tot = w + P; it = rec(tot); sh = mul(P, it); sw = mul(w, it); N = len(X); L = np.zeros((10, 3, 6, N)); s2 = mul(sh, sh); H3 = 3 * s2 - 2 * mul(s2, sh); H = H3[:10]
        x = [lin(X, d, c[d], n=10) for d in range(3)]; R2 = sum(mul(q, q, 10) for q in x)
        for k in range(3): i, j = (k + 1) % 3, (k + 2) % 3; L[:, i, k] = -.5 * mul(H, x[j], 10); L[:, j, k] = .5 * mul(H, x[i], 10); L[:, k, 3 + k] = -.5 * mul(H, R2, 10)
        V = np.stack(grad(H3), 1); bb = mul(sh, sw); B = mul(bb, bb, 10); G = rec(mul(tot, bb)); g = G[:10]; gg = sum(mul(q, q, 10) for q in grad(G)); q1 = gg.copy(); q1[0] += 1; T = mul(gg, rec(q1, 10), 10)
        BG, BT = mul(B, g, 10), mul(B, T, 10); n = grad(rec(P)); z = 2 * sh[:10]; z[0] -= 1; f = [mul(BG, q, 10) for q in n]; f = [B] + f + [mul(B, z, 10)] + [mul(z, q, 10) for q in f] + [BT] + [mul(T, q, 10) for q in f] 
        if NL: d = it[:10]; y = [layer(d, v) for v in thick]; f += y + [mul(d, v, 10) for v in y]
        return np.ascontiguousarray(L), np.array(f).transpose(1, 0, 2).copy(), np.ascontiguousarray(V)


def half_boxes(sc, h, org):
    """half cells: number q even = middle half of cell q / 2, odd = overlap of two cells"""
    r = [range(int(np.floor((sc.lo[d] - org[d]) / h * 2 - .5 + 1e-9)), int(np.ceil((sc.hi[d] - org[d]) / h * 2 - .5 - 1e-9))) for d in range(3)]
    return list(itertools.product(*r))


def alive(q): return list(itertools.product(*[(v // 2,) if v % 2 == 0 else (v // 2, v // 2 + 1) for v in q]))


class Flow:
    """a solved field: pose, motion, coefficients of the cells"""
    def __init__(s, sc, h, org, c, R, U, C, thick): s.sc, s.h, s.org, s.c, s.R, s.U, s.C, s.thick = sc, h, org, c, R, U, C, thick; s.zero = np.zeros(NF)

    def at(s, X, q, fld=None):
        """velocity and strain rows at points of half cell q (all in the fluid of this pose unless fld is None: then the body's own motion inside it)"""
        o = np.zeros((len(X), 8)); m = np.arange(len(X)) if fld else np.flatnonzero(~s.sc.inside(X, s.c, s.R))
        if len(m) < len(X): j = np.ones(len(X), bool); j[m] = False; o[j, :3] = s.U[:3] + np.cross(s.U[3:], X[j] - s.c)
        if len(m):
            Y = X[m]; a = alive(q); G = np.zeros((len(m), 8)); L, F, V = fld or s.sc.fields(Y, s.c, s.R, s.thick); kn.values(np.ascontiguousarray(Y), L, F, V, s.org + s.h * (np.array(a, float) + .5), s.h, SF, SE, VE, np.array([s.C.get(k, s.zero) for k in a]), s.U, G); o[m] = G
        return o


class Direct:
    """sparse Cholesky (MKL Pardiso) of a symmetric matrix kept as full blocks, upper half, rows sorted"""
    def __init__(s, K, ptr, col):
        import pypardiso, ctypes as ct
        s.f = pypardiso.PyPardisoSolver(mtype=2)._mkl_pardiso; s.ct = ct; s.a, s.ia, s.ja = K, ptr.astype(np.int32), col.astype(np.int32); s.ip = np.zeros(64, np.int32); s.ip[[0, 1, 17, 18, 34, 36]] = 1, 3, -1, -1, 1, K.shape[1]; s.pt = np.zeros(64, np.int64); s.perm = np.zeros(len(ptr), np.int32)
        z = np.zeros(1); s.call(12, z, z, 1); s.gflop = int(s.ip[18]); s.fill = 0; n = K.shape[1]; s.mem = [int(s.ip[k]) / 1e6 for k in (14, 15, 16)]; s.fill = int(s.ip[16]) * 128          # numbers kept, from the memory of the factor

    def call(s, phase, b, x, m):
        ct = s.ct; P = ct.POINTER(ct.c_int32); I = lambda v: ct.byref(ct.c_int32(v)); v = lambda a: a.ctypes.data_as(ct.c_void_p); e = ct.c_int32(0)
        s.f(s.pt.ctypes.data_as(ct.POINTER(ct.c_int64)), I(1), I(1), I(2), I(phase), I(len(s.ia) - 1), v(s.a), s.ia.ctypes.data_as(P), s.ja.ctypes.data_as(P), s.perm.ctypes.data_as(P), I(m), s.ip.ctypes.data_as(P), I(0), v(b), v(x), ct.byref(e))
        if e.value: raise RuntimeError('direct solve failed: %d' % e.value)

    def __call__(s, r): m = r.shape[-1]; b = np.ascontiguousarray(r.reshape(-1, m).T); x = np.empty_like(b); s.call(33, b, x, m); return np.ascontiguousarray(x.T).reshape(r.shape)
    def free(s): z = np.zeros(1); s.call(-1, z, z, 1); s.a = None


class System:
    """one pose: matrix, right sides (six motions of the body and the old flow), solution"""
    def __init__(s, sc, h, org, c, R, rho_dt=0., old=None, n=None):
        t0 = time.time(); s.sc, s.h, s.org, s.c, s.R, s.rho_dt = sc, h, np.array(org, float), np.array(c, float), np.array(R, float), rho_dt; n = n or (OPT['n'] if OPT['lay'] * lengths(rho_dt, h)[0] >= .4 else OPT['nlay']); s.n = n; vel = math.sqrt(rho_dt); s.thick = lengths(rho_dt, h); s.lock = threading.Lock(); s.pts = {}; tl = threading.local()

        def geo(q):
            if not hasattr(tl, 'b'): tl.b = np.empty((3000000, 4))
            lo = s.org + h * (np.array(q) / 2 + .25); k = sc.points(lo, lo + h / 2, s.c, s.R, n, tl.b, s.thick); return q, tl.b[:k].copy()
        with ThreadPoolExecutor(NT) as ex: P = [(q, p) for q, p in ex.map(geo, half_boxes(sc, h, s.org)) if len(p)]
        s.t_geo = time.time() - t0; s.cells = sorted({a for q, _ in P for a in alive(q)}); s.ix = {a: i for i, a in enumerate(s.cells)}; nc = len(s.cells); s.np = sum(len(p) for _, p in P); s.vol = sum(p[:, 3].sum() for _, p in P)
        s.nbr = np.array([[s.ix.get(tuple(np.add(a, o)), -1) for o in OFF] for a in s.cells]); s.at = np.full((nc, 14), -1); s.at[s.nbr >= 0] = np.arange((s.nbr >= 0).sum()); s.K = np.zeros((int((s.nbr >= 0).sum()), NF, NF)); s.b = np.zeros((nc, NF, 7)); s.e0 = np.zeros((7, 7))

        def one(a):
            q, p = a; act = alive(q); m = len(act) * NF; KK = np.zeros((m, m), order='F'); bb = np.zeros((m, 7)); ee = np.zeros((7, 7)); cen = s.org + h * (np.array(act, float) + .5); W_ = np.zeros((len(p), 3))
            for i in range(0, len(p), OPT['chunk']):
                X = np.ascontiguousarray(p[i:i + OPT['chunk'], :3]); r = np.sqrt(p[i:i + OPT['chunk'], 3]); L, F, V = sc.fields(X, s.c, s.R, s.thick); D = np.zeros((8 * len(X), m)); D0 = np.zeros((8 * len(X), 7)); kn.rows(X, r, vel, L, F, V, cen, h, SF, SE, VE, D, D0)
                if old is not None: w = old.at(X, q)[:, :3]; W_[i:i + len(X)] = w; D0.reshape(-1, 8, 7)[:, 5:, 6] = -vel * r[:, None] * w
                if not vel: D = D.reshape(-1, 8, m)[:, :5].reshape(-1, m); D0 = D0.reshape(-1, 8, 7)[:, :5].reshape(-1, 7)
                KK = sl.blas.dsyrk(1., D.T, 1., KK, trans=0, lower=1, overwrite_c=1); bb += D.T @ D0; ee += D0.T @ D0
            KK = np.tril(KK) + np.tril(KK, -1).T
            with s.lock:
                s.e0 += ee; s.pts[q] = (p, W_)
                for u, a in enumerate(act):
                    s.b[s.ix[a]] += bb[u * NF:(u + 1) * NF]
                    for v, b in enumerate(act):
                        k = OI.get(tuple(np.subtract(b, a)))
                        if k is not None: s.K[s.at[s.ix[a], k]] += KK[u * NF:(u + 1) * NF, v * NF:(v + 1) * NF]
        with ThreadPoolExecutor(NT) as ex: list(ex.map(one, sorted(P, key=lambda a: -len(a[1]) * len(alive(a[0])) ** 2)))
        s.t_asm = time.time() - t0

    def times(s, x):
        """matrix x columns: (cells, NF, m)"""
        def part(r):
            y = np.zeros_like(x)
            for i in r: a, e = s.ptr[i], s.ptr[i + 1]; B = s.K[a:e]; j = s.col[a:e]; y[i] += np.matmul(B, x[j]).sum(0); y[j[1:]] += np.matmul(B[1:].transpose(0, 2, 1), x[i])
            return y
        with ThreadPoolExecutor(NT) as ex: return sum(ex.map(part, [range(k, len(s.cells), NT) for k in range(NT)]))

    def solve(s):
        """direct solve of the scaled matrix with a small ridge, refined by conjugate steps on the same matrix"""
        t0 = time.time(); nc = len(s.cells); s.N = N = nc * NF; d = np.array([np.diag(s.K[s.at[i, 0]]) for i in range(nc)]); top = d.max(); t = np.where(d > 1e-28 * top, 1 / np.sqrt(np.maximum(d, 1e-300)), 0.)
        s.ptr = np.concatenate([[0], np.cumsum((s.nbr >= 0).sum(1))]); s.col = s.nbr[s.nbr >= 0]; assert all((np.diff(s.col[a:e]) > 0).all() for a, e in zip(s.ptr, s.ptr[1:]))
        for i in range(nc): s.K[s.ptr[i]:s.ptr[i + 1]] *= t[i][:, None] * t[s.col[s.ptr[i]:s.ptr[i + 1]]][:, None, :]; B = s.K[s.ptr[i]]; B[np.diag_indices(NF)] += OPT['ridge'] + (t[i] == 0)
        P = Direct(s.K, s.ptr, s.col); s.nnz = nc * NF * (NF + 1) // 2 + (len(s.K) - nc) * NF * NF; s.fill, s.gflop, s.mem = P.fill, P.gflop, P.mem; s.t_fac = time.time() - t0; f = s.b * t[:, :, None]
        x = np.zeros_like(f); r = f.copy(); z = P(r); p = z.copy(); dot = lambda a, b: np.einsum('aij,aij->j', a, b); rz = dot(r, z); g = []
        for _ in range(OPT['cg']):
            Kp = s.times(p); al = rz / np.maximum(dot(p, Kp), 1e-300); x += al * p; r -= al * Kp; g.append(al * rz); z = P(r); rn = dot(r, z); p = z + rn / np.maximum(rz, 1e-300) * p; rz = rn
            if (abs(rz) <= 1e-20 * np.maximum(sum(g), 1e-300)).all(): break
        P.free(); s.cg = np.array(g); s.left = np.sqrt(np.abs(rz) / np.maximum(s.cg.sum(0), 1e-300)); q = lambda a, b: np.einsum('aij,aik->jk', a, b); fx = q(f, x); s.S = s.e0 - fx - fx.T + q(x, s.times(x)) - OPT['ridge'] * q(x, x); s.Dr = OPT['ridge'] * dot(x, x); s.S = (s.S + s.S.T) / 2; s.X = -(x * t[:, :, None]); s.big = float(abs(x).max()); s.K = None; s.t_sol = time.time() - t0; return s.S

    def flow(s, U):
        """the flow for the body's motion U (6)"""
        v = np.append(U, 1.); C = s.X @ v; return Flow(s.sc, s.h, s.org, s.c, s.R, np.array(U, float), {a: C[i] for i, a in enumerate(s.cells)}, s.thick)

    def energies(s, fl, rho, n=None):
        """integrals over the fluid: rho/2 u^2, rho/2 w^2 (old flow at the same points), rho/2 (u - w)^2, 2 e : e"""
        def one(a):
            q, (p, w) = a; e = np.zeros(4)
            for i in range(0, len(p), 400): X = np.ascontiguousarray(p[i:i + 400, :3]); W = p[i:i + 400, 3]; g = fl.at(X, q, s.sc.fields(X, s.c, s.R, s.thick)); u = g[:, :3]; o = w[i:i + 400]; e += [rho / 2 * W @ (u ** 2).sum(1), rho / 2 * W @ (o ** 2).sum(1), rho / 2 * W @ ((u - o) ** 2).sum(1), W @ (g[:, 3:] ** 2).sum(1)]
            return e
        with ThreadPoolExecutor(NT) as ex: return sum(ex.map(one, s.pts.items()))


def rest(sc, h, org, c, R=np.eye(3), rho_dt=0., n=None):
    """resistance (6 x 6) of the body at one pose; rho_dt: density over the time step, old flow at rest"""
    s = System(sc, h, org, c, R, rho_dt, None, n); return s.solve()[:6, :6], s


def march(sc, h, org, c, R, rho, dt, steps, move=None, mass=None, load=None, U0=None, start='rest', n=None, log=None, energy=True, probe=None):
    """move(t) -> velocity (3) and spin (3) at the end of a step (force out); or mass=(m, inertia in the body's frame 3 x 3), load(t) -> force and torque (6): free body (explicit pose, implicit speed).
    The pose of a given path: move.pose(t) if it exists, else speed x step. start: 'rest' fluid at rest, 'slow' the slow flow of the first speed."""
    c, R = np.array(c, float), np.array(R, float); org = np.array(org, float); U = np.zeros(6) if U0 is None else np.array(U0, float); out = []
    if start == 'slow': s = System(sc, h, org, c, R, 0., None, n); s.solve(); U = U if move is None else np.array(move(0.), float); s.X[:, :, 6] = 0; old = s.flow(U)
    else: old = Flow(sc, h, org, c, R, U, {}, lengths(0., h))                       # fluid at rest; a body that moves already gives only its own place
    for k in range(1, steps + 1):
        t = k * dt; t0 = time.time()
        if move is not None:
            Un = np.array(move(t), float)
            if hasattr(move, 'pose'): c, R = move.pose(t)
            else: c = c + dt * Un[:3]; R = turn(dt * Un[3:]) @ R
        else: c = c + dt * U[:3]; R = turn(dt * U[3:]) @ R
        zero = start == 'rest' and k == 1; s = System(sc, h, org, c, R, rho / dt, None if zero else old, n); S = s.solve(); Mb = np.zeros((6, 6)); Uo = U
        if move is None:
            I = R @ np.array(mass[1]) @ R.T; Mb[:3, :3] = mass[0] * np.eye(3); Mb[3:, 3:] = I; Fx = np.array(load(t), float); Un = np.linalg.solve(S[:6, :6] + Mb / dt, Fx + Mb @ U / dt - S[:6, 6])
        F = S[:6, :6] @ Un + S[:6, 6]; fl = s.flow(Un); v = np.append(Un, 1.); e = s.energies(fl, rho) if energy else np.full(4, np.nan); q = float(v @ S @ v)      # q: least value of the step's functional
        o = dict(t=t, c=c.tolist(), R=np.asarray(R).tolist(), U=Un.tolist(), F=F.tolist(), P=float(F @ Un), K=e[0], Kw=e[1], Kd=e[2], D=e[3], Kb=float(Un @ Mb @ Un / 2), Kb0=float(Uo @ Mb @ Uo / 2), val=q, vol=s.vol - sc.vol, S=S.tolist(), cells=len(s.cells), N=s.N, points=s.np, nnz=s.nnz, fill=s.fill, gflop=s.gflop, left=float(s.left.max()), big=s.big, Dr=s.Dr.tolist(), cg=len(s.cg), secs=[s.t_geo, s.t_asm, s.t_fac, s.t_sol, time.time() - t0], peak=peak())
        if probe is not None:
            u = np.full((len(probe), 3), np.nan); m = np.flatnonzero(~sc.inside(probe, c, R)); Q = np.floor((probe[m] - org) / h * 2 - .5).astype(int)
            for q in set(map(tuple, Q.tolist())): j = m[(Q == q).all(1)]; u[j] = fl.at(probe[j], q)[:, :3]
            o['u'] = u.tolist()
        out.append(o); old = fl; U = Un
        if log: log(o)
    return out
