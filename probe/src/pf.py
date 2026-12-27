"""Plate over the floor of a room of 8 by the curl form: any turn of plate and lattice, extra finer cells anywhere; lists of functions switched on and off after one assembly; direct solve."""
import itertools, time, resource
import numpy as np, numba as nb, scipy.sparse as sp
import jets
from jets import J

EXP = [e for o in range(5) for e in itertools.product(range(o, -1, -1), repeat=3) if sum(e) == o]
jit = nb.njit(cache=False, fastmath=True)
PK = ((0, 0), (0, 1), (0, 2), (1, 1), (1, 2), (2, 2))
HALF = np.array([1., 1., .25])


def turn(ax, ay, az):
    """rotation about x, then y, then z, degrees"""
    R = np.eye(3)
    for d, a in enumerate((ax, ay, az)): c, s = np.cos(np.radians(a)), np.sin(np.radians(a)); u, v = (d + 1) % 3, (d + 2) % 3; Q = np.eye(3); Q[u, u] = Q[v, v] = c; Q[u, v], Q[v, u] = -s, s; R = Q @ R
    return R


class Pose:
    def __init__(s, gap, tilt=(0, 0, 0), at=(4., 4.)):
        s.R = turn(*tilt); s.gap = gap; k = np.array(list(itertools.product((-1, 1), repeat=3))) * HALF @ s.R.T; s.c = np.array([at[0], at[1], gap - k[:, 2].min()]); s.flat = not any(tilt)
        x = np.empty((4, 4, 4, 3))                                      # corners of 27 blocks: the plate is the middle one
        for i in itertools.product(range(4), repeat=3): p = s.c + s.R @ (HALF * [(-1, -1, 1, 1)[k] for k in i]); x[i] = [0. if i[d] == 0 else 8. if i[d] == 3 else p[d] for d in range(3)]
        s.x = x; s.hex = np.array([[x[tuple(np.add(b, o))] for o in itertools.product((0, 1), repeat=3)] for b in itertools.product(range(3), repeat=3) if b != (1, 1, 1)])

    def share(s, X):
        """body field p and wall field w, room coordinates"""
        return jets.box((X - s.c) @ s.R, HALF).at(s.R.T), jets.room(X)


def shape(t):
    """trilinear functions (..., 8) at t (..., 3)"""
    a = np.stack([1 - t, t], -1); return np.einsum('...i,...j,...k->...ijk', a[..., 0, :], a[..., 1, :], a[..., 2, :]).reshape(t.shape[:-1] + (8,))


CUBE = np.array(list(itertools.product((0., 1.), repeat=3)))


class Lattice:
    """cells org + Q h (i + [0, 1]); at: predicate on the cell's centre (n, 3) -> bool"""
    def __init__(s, h, org, Q=np.eye(3), at=None): s.h, s.org, s.Q, s.at = h, np.array(org, float), Q, at


def cut(pose, lats, beta, eps, cap, kink, capn=9.):
    """boxes (hex, lo, hi) halved towards the plate's edges and, when kink, at the lattices' break planes."""
    H = np.arange(26); lo = np.zeros((26, 3)); hi = np.ones((26, 3)); out = []; e0 = eps * min(pose.gap, .5); ED = [(u, i, j) for u in range(3) for i in (-1, 1) for j in (-1, 1)]
    while len(H):
        P = np.einsum('nck,nkd->ncd', shape(lo[:, None] + (hi - lo)[:, None] * CUBE), pose.hex[H]); Q = P.reshape(-1, 2, 2, 2, 3); L = np.stack([np.linalg.norm(Q.take(1, d + 1) - Q.take(0, d + 1), axis=-1).reshape(len(H), -1).max(1) for d in range(3)], 1)
        B = (P - pose.c) @ pose.R; a, b = B.min(1), B.max(1); want = np.full(L.shape, cap); want[np.linalg.norm(np.maximum(np.maximum(a - HALF, -HALF - b), 0), axis=1) < .3] = min(cap, capn)
        for u, i, j in ED:
            v, w = (u + 1) % 3, (u + 2) % 3; gp = lambda d, p: np.maximum(np.maximum(a[:, d] - p, p - b[:, d]), 0); dv, dw = gp(v, i * HALF[v]), gp(w, j * HALF[w]); al = np.maximum(np.maximum(a[:, u] - HALF[u], -HALF[u] - b[:, u]), 0); t = np.maximum(np.sqrt(dv ** 2 + dw ** 2 + al ** 2), e0); want[:, v] = np.minimum(want[:, v], beta * t); want[:, w] = np.minimum(want[:, w], beta * t)
            for k in (-1, 1): want[:, u] = np.minimum(want[:, u], beta * np.maximum(np.sqrt(gp(u, k * HALF[u]) ** 2 + dv ** 2 + dw ** 2), e0))
        r = L / want; d = np.argmax(r, 1); at = np.full(len(H), .5); go = r[np.arange(len(H)), d] > 1.0001
        for l in lats:
            if l.at is not None:                                       # finer cells here?
                y = (P - l.org) @ l.Q / l.h; near = l.near(y.min(1), y.max(1)); m = near & ~go & (L.max(1) > (1.01 if kink else 1.01 * cap) * l.h); d[m] = np.argmax(L[m], 1); go |= m
            else: near = np.ones(len(H), bool)
            if kink:
                y0, y1 = P.min(1), P.max(1); q0, q1 = [2 * (y - l.org) / l.h - .5 for y in (y0, y1)]; f = np.floor(q0 + 1e-7) + 1; n = np.ceil(q1 - 1e-7) - f; e = np.argmax(n, 1); i = np.flatnonzero(near & ~go & (n.max(1) > 0)); k = e[i]; m = f[i, k] + (n[i, k].astype(int) - 1) // 2; x = l.org[k] + l.h * (m + .5) / 2; d[i] = k; at[i] = (x - y0[i, k]) / (y1[i, k] - y0[i, k]); go[i] = True
        k = ~go; out.append((H[k], lo[k], hi[k])); H, lo, hi, d, at = H[go], lo[go], hi[go], d[go], at[go]; i = np.arange(len(H)); m = lo[i, d] + at * (hi - lo)[i, d]; h1, l2 = hi.copy(), lo.copy(); h1[i, d] = m; l2[i, d] = m; H, lo, hi = np.concatenate([H, H]), np.concatenate([lo, l2]), np.concatenate([h1, hi])
    return [np.concatenate(q) for q in zip(*out)]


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
                else: e = ex[st[step[a, 1] + i - first[a, 0]]]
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
                    c0 = first[a, 2] + 3 * first[a, 0] + i - first[a, 0]; g = V[p]
                    for k in range(3):
                        j, l = (k + 1) % 3, (k + 2) % 3
                        if speed: D[3 * p + k, c0] = g[1 + j] * q[1 + l] - g[1 + l] * q[1 + j]
                        else:
                            for d in range(3): W[k, d] = g[IX[j, d]] * q[1 + l] + g[1 + j] * q[IX[l, d]] - g[IX[l, d]] * q[1 + j] - g[1 + l] * q[IX[j, d]]
                    if not speed: put(D, p, c0, W, r[p])


def pack(f): return np.concatenate([f.v[:, None], f.g, np.stack([f.H[:, i, j] for i, j in PK], 1)], 1)


FAC = ['1', 'Gx', 'Gy', 'Gz', 'z', 'zGx', 'zGy', 'zGz', 'T', 'TGx', 'TGy', 'TGz']


def local(pose, X, nf):
    p, w = pose.share(X); it = (p + w).inv(); s, t = p * it, w * it; s2 = s * s; H = s2 * 3. - s2 * s * 2.; Hl = H.low(); B = (s * t).low(); B = B * B; f = [B]
    if nf > 1:
        ip = p.inv(); G = ip + w.inv(); g = [ip.d(k) * G.low() for k in range(3)]; f += [B * q for q in g]
        if nf > 4:
            z = s.low() - t.low(); a = [G.d(k) for k in range(3)]; gg = a[0] * a[0] + a[1] * a[1] + a[2] * a[2]; T = gg * (gg + 1.).inv(); bz, bt = B * z, B * T; f += [bz] + [bz * q for q in g] + [bt] + [bt * q for q in g]
    x = [jets.coord(X, d, pose.c[d]).low() for d in range(3)]; R = x[0] * x[0] + x[1] * x[1] + x[2] * x[2]; L = np.zeros((3, 6, len(X), 10))
    for k in range(3): i, j = (k + 1) % 3, (k + 2) % 3; L[i, k] = pack(Hl * x[j]) * -.5; L[j, k] = pack(Hl * x[i]) * .5; L[k, 3 + k] = pack(Hl * R) * -.5
    return L, np.stack([pack(q) for q in f]), pack(Hl)


class Room:
    """kinds: for each lattice a pair (degrees of the gap factors, degree of the film scalar)"""
    def __init__(s, pose, lats, kinds, n=6, beta=2., eps=.3, cap=1., smooth=False, verbose=True, capn=9.):
        t0 = time.time(); s.pose, s.lats, s.kinds = pose, lats, kinds; kink = pose.flat and all(np.allclose(l.Q, np.eye(3)) for l in lats); s.kink = kink; cells = []
        for q, l in enumerate(lats):
            k = np.array(list(itertools.product((0., 8.), repeat=3))) - l.org; k = k @ l.Q / l.h; a, b = np.floor(k.min(0) - .3).astype(int), np.ceil(k.max(0) + .3).astype(int); I = np.array(list(itertools.product(*[range(a[d], b[d]) for d in range(3)]))); C = l.org + l.h * (I + .5) @ l.Q.T; k = np.ones(len(I), bool) if l.at is None else l.at(C)
            l.lo = a; l.map = -np.ones(b - a, int); l.map[tuple((I[k] - a).T)] = len(cells) + np.arange(k.sum()); cells += [(q, i) for i in I[k]]; on = (l.map >= 0).astype(int); l.sum = np.pad(on.cumsum(0).cumsum(1).cumsum(2), ((1, 0),) * 3)
            l.near = lambda y0, y1, l=l: near(l, y0, y1)
        hx, lo, hi = cut(pose, lats, beta, eps, cap, kink, capn); P = np.einsum('nck,nkd->ncd', shape(lo[:, None] + (hi - lo)[:, None] * CUBE), pose.hex[hx]); sets = {}
        sel = []
        for l in lats:
            y = (P - l.org) @ l.Q / l.h; sel.append((np.maximum(np.floor(y.min(1) - 1.25 + 1e-7).astype(int) + 1, l.lo), np.minimum(np.ceil(y.max(1) + .25 - 1e-7).astype(int), l.lo + np.array(l.map.shape))))
        for i in range(len(hx)):
            act = []
            for l, (a, b) in zip(lats, sel): v = l.map[tuple(slice(a[i, d] - l.lo[d], b[i, d] - l.lo[d]) for d in range(3))].ravel(); act += v[v >= 0].tolist()
            sets.setdefault(tuple(act), []).append(i)
        s.cells = cells; s.boxes = len(hx); s.hx, s.lo, s.hi, s.sets = hx, lo, hi, sets; s.n = n; s.smooth = smooth; s.prep(); s.assemble(n); s.tass = time.time() - t0
        if verbose: print('cells', len(cells), 'functions', s.N, 'boxes', s.boxes, 'points', s.np, 'volume', s.vol, 'lift', np.diag(s.E0).round(2), '%.0f s' % s.tass, flush=True)

    def prep(s):
        vt, st, info = [], [], []
        for deg, sc in s.kinds:
            a = len(vt), len(st); vt += [(f, i) for f in range(len(deg)) for i, e in enumerate(EXP) if sum(e) <= deg[f]]; st += [i for i, e in enumerate(EXP) if sum(e) <= sc]; info.append(a + (len(vt) - a[0], len(st) - a[1]))
        s.vt, s.st, s.info = np.array(vt, int).reshape(-1, 2), np.array(st, int), info; s.nf = max(len(k[0]) for k in s.kinds); s.m = np.array([3 * info[q][2] + info[q][3] for q, _ in s.cells]); s.off = np.concatenate([[0], np.cumsum(s.m)]); s.N = s.off[-1]; s.cen = np.array([i for _, i in s.cells]) + .5; s.of = np.array([q for q, _ in s.cells])

    def points(s, i, n):
        x, w = np.polynomial.legendre.leggauss(n); x = (x + 1) / 2; w = w / 2; g = np.stack(np.meshgrid(x, x, x, indexing='ij'), -1).reshape(-1, 3); w = np.einsum('i,j,k->ijk', w, w, w).ravel(); t = s.lo[i][:, None] + (s.hi - s.lo)[i][:, None] * g; V = s.pose.hex[s.hx[i]]; X = np.einsum('npk,nkd->npd', shape(t), V)
        a = np.stack([1 - t, t], -1); da = np.array([-1., 1.]); j = []
        for d in range(3): q = [a[..., e, :] if e != d else np.broadcast_to(da, a[..., e, :].shape) for e in range(3)]; j.append(np.einsum('npk,nkd->npd', np.einsum('...i,...j,...k->...ijk', *q).reshape(t.shape[:2] + (8,)), V))
        det = np.linalg.det(np.stack(j, -1)); assert (det > 0).all(), 'a folded block'; return X.reshape(-1, 3), (det * w * np.prod((s.hi - s.lo)[i], 1)[:, None]).ravel()

    def rows(s, X, r, act, speed=False):
        L, F, V = local(s.pose, X, s.nf); q = s.of[list(act)] if len(act) else np.zeros(0, int); inf = np.array(s.info).reshape(-1, 4)[q]; m = s.m[list(act)]; o = np.concatenate([[0], np.cumsum(m)]).astype(int); k = 3 if speed else 6; D = np.zeros((k * len(X), o[-1])); D0 = np.zeros((k * len(X), 6))
        Y = np.array([(X - s.lats[j].org) @ s.lats[j].Q / s.lats[j].h for j in q]).reshape(len(q), len(X), 3); first = np.stack([inf[:, 2], inf[:, 2] + inf[:, 3], o[:-1]], 1); kernel(Y, r, L, F, V, np.array([s.lats[j].Q for j in q]).reshape(-1, 3, 3), s.cen[list(act)].reshape(-1, 3), np.array([s.lats[j].h for j in q], float), first, inf[:, :2], s.vt, s.st, np.array(EXP), s.smooth, D, D0, speed); return D, D0

    def assemble(s, n):
        s.K = {}; s.b = np.zeros((s.N, 6)); s.E0 = np.zeros((6, 6)); s.np = 0; s.vol = 0.
        for act, bx in s.sets.items():
            m = int(s.m[list(act)].sum()); KK = np.zeros((m, m)); bb = np.zeros((m, 6)); ch = max(1, 600 // n ** 3)
            for i in range(0, len(bx), ch):
                X, W = s.points(np.array(bx[i:i + ch]), n); s.np += len(W); s.vol += W.sum(); D, D0 = s.rows(X, np.sqrt(W), act); s.E0 += D0.T @ D0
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
            v = [i for i in range(nv) if s.vt[a + i, 0] < len(k[0]) and sum(EXP[s.vt[a + i, 1]]) <= k[0][s.vt[a + i, 0]]]; out.append(np.array([3 * i + c for i in v for c in range(3)] + [3 * nv + i for i in range(ns) if sum(EXP[s.st[b + i]]) <= k[1]], int))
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
        if full: s.x = [np.zeros((m, 6)) for m in s.m]
        if full:
            for i, (u, t) in enumerate(zip(use, T)): s.x[i][u] = x[o[i]:o[i + 1]] * t[:, None]
        return (E + E.T) / 2


def near(l, y0, y1):
    """does any cell of l reach into the box (lattice coordinates)?"""
    sh = np.array(l.map.shape); a = np.clip(np.floor(y0 - 1.25 + 1e-7).astype(int) + 1 - l.lo, 0, sh); b = np.clip(np.ceil(y1 + .25 - 1e-7).astype(int) - l.lo, 0, sh); b = np.maximum(a, b); r = 0
    for c in itertools.product((0, 1), repeat=3): q = [np.where(c[d], b[:, d], a[:, d]) for d in range(3)]; r = r + (-1) ** (3 - sum(c)) * l.sum[q[0], q[1], q[2]]
    return r > 0


L59, L50, L110, L86 = ((2, 0, 0, 0), 3), ((2,), 3), ((2, 1, 1, 1) + (0,) * 8, 3), ((2, 1, 1, 1), 3)
def peak(): return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
