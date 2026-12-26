"""the potential form's kernel (copied) with film scalars of several bodies, wall functions of boxes, balls and a round room, points of cut nested cells; assembly and solve as before"""
import itertools, time
import numpy as np, numba as nb, scipy.sparse as sp
import jets
from jets import J

EXP = [e for o in range(5) for e in itertools.product(range(o, -1, -1), repeat=3) if sum(e) == o]
jit = nb.njit(cache=False, fastmath=True)
PK = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))


@jit
def kernel(Y, r, L, F, V, G, cen, h, first, step, vt, st, ex, smooth, D, D0, speed):
    """strain rows (6 a point, scaled by the root of the weight) or speeds (3 a point). Y: lattice coordinates of the points a cell; L: lift potentials (3, motions, 10); F: factors (nf, n, 10); V: grad H (3, 10 -> uses 1 + 3); G: turns."""
    n = len(r); S2 = 2. ** .5; T = np.empty((3, 5, 3)); M = np.empty(10); q = np.empty(10); W = np.empty((3, 3)); P1 = np.array([0, 0, 0, 1, 1, 2]); P2 = np.array([0, 1, 2, 1, 2, 2]); IX = np.array([[4, 5, 6], [5, 7, 8], [6, 8, 9]])

    def put(D, p, c, W, r):
        D[6 * p, c] += S2 * r * W[0, 0]; D[6 * p + 1, c] += S2 * r * W[1, 1]; D[6 * p + 2, c] += S2 * r * W[2, 2]; D[6 * p + 3, c] += r * (W[0, 1] + W[1, 0]); D[6 * p + 4, c] += r * (W[0, 2] + W[2, 0]); D[6 * p + 5, c] += r * (W[1, 2] + W[2, 1])

    def curl(q, k, W):
        for l in range(3): W[k, l] = 0.; W[(k + 1) % 3, l] = q[IX[(k + 2) % 3, l]]; W[(k + 2) % 3, l] = -q[IX[(k + 1) % 3, l]]
    for p in range(n):
        for m in range(L.shape[1]):
            for k in range(3):
                if speed: D0[3 * p + (k + 1) % 3, m] += L[k, m, p, 1 + (k + 2) % 3]; D0[3 * p + (k + 2) % 3, m] -= L[k, m, p, 1 + (k + 1) % 3]
                else: curl(L[k, m, p], k, W); put(D0, p, m, W, r[p])
        for a in range(len(cen)):
            ih = 1 / h[a]
            for d in range(3):
                u = Y[a, p, d] - cen[a, d]; b = abs(u); t = min(max((.75 - b) * 2, 0.), 1.); s = -2. * np.sign(u) * (1. if .25 < b < .75 else 0.)
                if smooth: T[d, 0, 0] = t ** 3 * (10 - 15 * t + 6 * t * t); T[d, 0, 1] = 30 * t * t * (1 - t) ** 2 * s; T[d, 0, 2] = 60 * t * (1 - t) * (1 - 2 * t) * s * s
                else: T[d, 0, 0] = t * t * (3 - 2 * t); T[d, 0, 1] = 6 * t * (1 - t) * s; T[d, 0, 2] = (6 - 12 * t) * s * s
                for e in range(1, 5): T[d, e, 0] = u * T[d, e - 1, 0]; T[d, e, 1] = u * T[d, e - 1, 1] + T[d, e - 1, 0]; T[d, e, 2] = u * T[d, e - 1, 2] + 2 * T[d, e - 1, 1]
            for i in range(first[a, 1]):
                if i < first[a, 0]: e = ex[vt[step[a, 0] + i, 1]]
                else: e = ex[st[step[a, 1] + i - first[a, 0], 1]]
                x, y, z = T[0, e[0]], T[1, e[1]], T[2, e[2]]; M[0] = x[0] * y[0] * z[0]; M[1] = x[1] * y[0] * z[0]; M[2] = x[0] * y[1] * z[0]; M[3] = x[0] * y[0] * z[1]; M[4] = x[2] * y[0] * z[0]; M[5] = x[1] * y[1] * z[0]; M[6] = x[1] * y[0] * z[1]; M[7] = x[0] * y[2] * z[0]; M[8] = x[0] * y[1] * z[1]; M[9] = x[0] * y[0] * z[2]
                # to room coordinates
                q[0] = M[0]
                for j in range(3): q[1 + j] = ih * (G[a, j, 0] * M[1] + G[a, j, 1] * M[2] + G[a, j, 2] * M[3])
                for t_ in range(6):
                    j, l = P1[t_], P2[t_]; w_ = 0.
                    for c in range(3):
                        for d in range(3): w_ += G[a, j, c] * G[a, l, d] * M[IX[c, d]]
                    q[4 + t_] = ih * ih * w_
                if i < first[a, 0]:
                    f = F[vt[step[a, 0] + i, 0], p]; c0 = first[a, 2] + 3 * i
                    M[0] = f[0] * q[0]
                    for j in range(3): M[1 + j] = f[0] * q[1 + j] + q[0] * f[1 + j]
                    for t_ in range(6): j, l = P1[t_], P2[t_]; M[4 + t_] = f[0] * q[4 + t_] + q[0] * f[4 + t_] + f[1 + j] * q[1 + l] + f[1 + l] * q[1 + j]
                    for k in range(3):
                        if speed: D[3 * p + (k + 1) % 3, c0 + k] = M[1 + (k + 2) % 3]; D[3 * p + (k + 2) % 3, c0 + k] = -M[1 + (k + 1) % 3]
                        else: curl(M, k, W); put(D, p, c0 + k, W, r[p])
                else:                                                     # grad H x grad phi
                    c0 = first[a, 2] + 3 * first[a, 0] + i - first[a, 0]; g = V[st[step[a, 1] + i - first[a, 0], 0], p]
                    for k in range(3):
                        j, l = (k + 1) % 3, (k + 2) % 3
                        if speed: D[3 * p + k, c0] = g[1 + j] * q[1 + l] - g[1 + l] * q[1 + j]
                        else:
                            for d in range(3): W[k, d] = g[IX[j, d]] * q[1 + l] + g[1 + j] * q[IX[l, d]] - g[IX[l, d]] * q[1 + j] - g[1 + l] * q[IX[j, d]]
                    if not speed: put(D, p, c0, W, r[p])


def pack(f): return np.concatenate([f.v[:, None], f.g, np.stack([f.H[:, i, j] for i, j in PK], 1)], 1)


def around(X, c, a, inside):
    """(1 / 2 pi) x integral of 1 / distance^3 over a sphere, from outside or inside"""
    d = [jets.coord(X, k, c[k]) for k in range(3)]; q = d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
    if inside: return (q * -1. + a * a).inv() * (2 * a)
    return ((q + -a * a) * q.sqrt()).inv() * (2 * a * a)


class Scene:
    """walls: list a body of its parts, then the round room; film: the two walls (body numbers, -1 the room) with the least gap"""
    def __init__(s, bodies, cav, film): s.b, s.cav, s.film, s.nb = bodies, cav, film, len(bodies)
    def fields(s, X):
        o = []
        for b in s.b:
            t = None
            for p in b.parts: q = jets.box((X - p.c) @ p.R, p.hs).at(p.R.T) if type(p).__name__ == 'Box' else around(X, p.c, float(p.r[0]), False); t = q if t is None else t + q
            o.append(t)
        return o + [around(X, s.cav.c, float(s.cav.r[0]), True)]


def local(sc, X, nf):
    f = sc.fields(X); t = f[0]
    for q in f[1:]: t = t + q
    it = t.inv(); s = [q * it for q in f]; Hl = [(q * q * 3. - q * q * q * 2.).low() for q in s[:-1]]; B = None
    for a in range(len(f)):
        for b in range(a): q = (s[a] * s[b]).low(); q = q * q; B = q if B is None else B + q
    F = [B]
    if nf > 1:
        a, b = sc.film; ip = f[a].inv(); G = ip + f[b].inv(); g = [ip.d(k) * G.low() for k in range(3)]; F += [B * q for q in g]
        if nf > 4: z = s[a].low() - s[b].low(); c = [G.d(k) for k in range(3)]; gg = c[0] * c[0] + c[1] * c[1] + c[2] * c[2]; T = gg * (gg + 1.).inv(); bz, bt = B * z, B * T; F += [bz] + [bz * q for q in g] + [bt] + [bt * q for q in g]
    L = np.zeros((3, 6 * sc.nb, len(X), 10))
    for m, b in enumerate(sc.b):
        x = [jets.coord(X, d, b.centre[d]).low() for d in range(3)]; R = x[0] * x[0] + x[1] * x[1] + x[2] * x[2]
        for k in range(3): i, j = (k + 1) % 3, (k + 2) % 3; L[i, 6 * m + k] = pack(Hl[m] * x[j]) * -.5; L[j, 6 * m + k] = pack(Hl[m] * x[i]) * .5; L[k, 6 * m + 3 + k] = pack(Hl[m] * R) * (-.5 / b.length)
    return L, np.stack([pack(q) for q in F]), np.stack([pack(q) for q in Hl])


class Lattice:
    def __init__(s, h, org, at): s.h, s.org, s.Q, s.at = h, np.array(org, float), np.eye(3), at


class Room:
    """q: list of (corner, side, X, W) of the integration cells; every break plane of the functions lies on their faces"""
    def __init__(s, scene, lats, kinds, cells):
        t0 = time.time(); s.sc, s.nt, s.lats, s.kinds, s.smooth = scene, 6 * scene.nb, lats, kinds, False; s.q = [(X, W) for _, _, X, W in cells]; id_, sets = {}, {}
        for i, (x0, h, _, _) in enumerate(cells):
            c = x0 + .5 * h; act = s.alive(c, id_, True); sets.setdefault(act, []).append(i)
        s.id = id_; s.cells = list(id_); s.sets = sets; s.prep(); s.assemble(0); s.tass = time.time() - t0; s.q = None

    def alive(s, c, id_, new):
        o = []
        for q, l in enumerate(s.lats):
            y = (c - l.org) / l.h; a, b = np.floor(y - 1.25).astype(int) + 1, np.ceil(y + .25).astype(int)
            for i in itertools.product(*[range(a[d], b[d]) for d in range(3)]):
                if l.at(l.org + l.h * (np.array(i) + .5)):
                    k = (q, i)
                    if new: id_.setdefault(k, len(id_))
                    if k in id_: o.append(id_[k])
        return tuple(sorted(o))

    def prep(s):
        vt, st, info = [], [], []
        for deg, sc in s.kinds:
            a = len(vt), len(st); vt += [(f, i) for f in range(len(deg)) for i, e in enumerate(EXP) if sum(e) <= deg[f]]; st += [(b, i) for b in range(s.sc.nb) for i, e in enumerate(EXP) if sum(e) <= sc]; info.append(a + (len(vt) - a[0], len(st) - a[1]))
        s.vt, s.st, s.info = np.array(vt, int).reshape(-1, 2), np.array(st, int).reshape(-1, 2), info; s.nf = max(len(k[0]) for k in s.kinds); s.m = np.array([3 * info[q][2] + info[q][3] for q, _ in s.cells]); s.off = np.concatenate([[0], np.cumsum(s.m)]); s.N = s.off[-1]; s.cen = np.array([i for _, i in s.cells]) + .5; s.of = np.array([q for q, _ in s.cells])

    def rows(s, X, r, act, speed=False):
        L, F, V = local(s.sc, X, s.nf); q = s.of[list(act)] if len(act) else np.zeros(0, int); inf = np.array(s.info).reshape(-1, 4)[q]; m = s.m[list(act)]; o = np.concatenate([[0], np.cumsum(m)]).astype(int); k = 3 if speed else 6; D = np.zeros((k * len(X), o[-1])); D0 = np.zeros((k * len(X), s.nt))
        Y = np.array([(X - s.lats[j].org) @ s.lats[j].Q / s.lats[j].h for j in q]).reshape(len(q), len(X), 3); first = np.stack([inf[:, 2], inf[:, 2] + inf[:, 3], o[:-1]], 1); kernel(Y, r, L, F, V, np.array([s.lats[j].Q for j in q]).reshape(-1, 3, 3), s.cen[list(act)].reshape(-1, 3), np.array([s.lats[j].h for j in q], float), first, inf[:, :2], s.vt, s.st, np.array(EXP), s.smooth, D, D0, speed); return D, D0

    def assemble(s, n):
        s.K = {}; nt = s.nt; s.b = np.zeros((s.N, nt)); s.E0 = np.zeros((nt, nt)); s.np = 0; s.vol = 0.
        for act, bx in s.sets.items():
            m = int(s.m[list(act)].sum()); KK = np.zeros((m, m)); bb = np.zeros((m, nt)); XX = np.concatenate([s.q[i][0] for i in bx]); WW = np.concatenate([s.q[i][1] for i in bx]); ch = 600
            for i in range(0, len(WW), ch):
                X, W = XX[i:i + ch], WW[i:i + ch]; s.np += len(W); s.vol += W.sum(); D, D0 = s.rows(X, np.sqrt(W), act); s.E0 += D0.T @ D0
                if m: KK += D.T @ D; bb += D.T @ D0
            o = np.concatenate([[0], np.cumsum(s.m[list(act)])]).astype(int)
            for a, i in enumerate(act):
                s.b[s.off[i]:s.off[i + 1]] += bb[o[a]:o[a + 1]]
                for b, j in enumerate(act):
                    if i <= j:
                        B = KK[o[a]:o[a + 1], o[b]:o[b + 1]]
                        if (i, j) in s.K: s.K[i, j] += B
                        else: s.K[i, j] = B.copy()

    def pick(s, kinds):
        """columns kept a lattice when each cell uses the shorter lists `kinds` (None: none)"""
        out = []
        for q, (k, (a, b, nv, ns)) in enumerate(zip(kinds, s.info)):
            if k is None: out.append(np.zeros(0, int)); continue
            v = [i for i in range(nv) if s.vt[a + i, 0] < len(k[0]) and sum(EXP[s.vt[a + i, 1]]) <= k[0][s.vt[a + i, 0]]]; out.append(np.array([3 * i + c for i in v for c in range(3)] + [3 * nv + i for i in range(ns) if sum(EXP[s.st[b + i, 1]]) <= k[1]], int))
        return out

    def solve(s, kinds=None, rho=1e-10, cells=None, full=False):
        """least energy with the lists `kinds`; cells: mask of cells whose functions are used. The 6 x 6 resistance."""
        import pypardiso
        P = s.pick(kinds or s.kinds); use = [P[q] if cells is None or cells[i] else P[q][:0] for i, q in enumerate(s.of)]; T = []; o = [0]
        for i, u in enumerate(use):
            A = s.K.get((i, i)); 
            if A is None: u = u[:0]
            else: d = np.diag(A)[u]; u = u[d > 1e-30]
            use[i] = u
            if len(u): d = 1 / np.sqrt(np.diag(A)[u]); A = A[np.ix_(u, u)] * d * d[:, None]; T.append(d)
            else: T.append(np.zeros(0))
            o.append(o[-1] + len(u))
        o = np.array(o); nb_ = {}
        for i, j in s.K: nb_.setdefault(i, []).append(j)
        dat, idx, ptr = [], [], [np.zeros(1, np.int64)]; last = 0
        for i in range(len(use)):
            m = len(use[i])
            if not m: continue
            js = [j for j in sorted(nb_[i]) if len(use[j])]; R = np.concatenate([s.K[i, j][np.ix_(use[i], use[j])] * T[j] for j in js], 1) * T[i][:, None]; c = np.concatenate([np.arange(o[j], o[j + 1]) for j in js]); R[np.arange(m), np.arange(m)] += rho
            ii, jj = np.triu_indices(m, 0, R.shape[1]); dat.append(R[ii, jj]); idx.append(c[jj].astype(np.int32)); k = R.shape[1] - np.arange(m); ptr.append(last + np.cumsum(k)); last = ptr[-1][-1]
        n = o[-1]; dat = [np.concatenate(dat)]; idx = [np.concatenate(idx)]; A = sp.csr_matrix((dat[0], idx[0], np.concatenate(ptr).astype(np.int32)), (n, n)); del dat, idx; f = np.concatenate([s.b[s.off[i] + u] * t[:, None] for i, (u, t) in enumerate(zip(use, T))]); ps = pypardiso.PyPardisoSolver(mtype=2); ps.factorize(A); x = -ps.solve(A, f)
        dg = A.diagonal()[:, None]; S = lambda x: A @ x + A.T @ x - dg * x
        for _ in range(2): x += ps.solve(A, -f - S(x))
        s.res = float(np.linalg.norm(-f - S(x)) / np.linalg.norm(f)); ps.free_memory(everything=True); s.used = n; E = s.E0 + f.T @ x; E = E + x.T @ (f + S(x))
        if full: s.x = [np.zeros((m, s.nt)) for m in s.m]
        if full:
            for i, (u, t) in enumerate(zip(use, T)): s.x[i][u] = x[o[i]:o[i + 1]] * t[:, None]
        return (E + E.T) / 2



    def speed(s, X):
        """velocity (points, 3, motions) of the last full solve"""
        o = np.zeros((len(X), 3, s.nt))
        for i, x in enumerate(X): act = s.alive(x, s.id, False); D, D0 = s.rows(x[None], np.ones(1), act, True); o[i] = D0 + D @ np.concatenate([s.x[j] for j in act])
        return o


L59, L110, L30, L50 = ((2, 0, 0, 0), 3), ((2, 1, 1, 1) + (0,) * 8, 3), ((2,), -1), ((2,), 3)
