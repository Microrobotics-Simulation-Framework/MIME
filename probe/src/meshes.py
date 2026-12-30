"""Bricks fitted to a bent sheet of any angle under 180 degrees: plane O-shaped blocks times layers in y; upper half in y kept. Used by the fitted elements (softfe) and for laying points."""
import numpy as np, softfe as fe, rcscene as sc
from softfe import cells, join, MESH


class Roll:
    def __init__(s, S, lev, p=2, sym='y', edge=None, far=1.):
        assert sym == 'y'; b = S['bodies'][0]; R, th = b['Rad'], b['half'][0] / b['Rad']; t2 = b['half'][2]; c = np.array(b['c']); room = np.array(S['room']); al = S['al']; edge = fe.EDGE if edge is None else edge; s.S, s.p, s.sym, s.c0 = S, p, [1], c.copy(); s.c0[1] = room[1] / 2
        d = min(.04, MESH['first'] / np.sqrt(al) if al else 1.) / lev; H = dict(slope=MESH['slope'] / lev, top=MESH['top'] / lev * .5 * far, min=max(2, int(round(1.5 * lev)))); r1, r2 = R - t2, R + t2; C = np.array([c[0], c[2] + R]); K = lambda **k: dict(H, **k)
        marks = {0.: .3 / lev * R, th * R: d, np.pi * R: .3 / lev * R}
        for l in S['loads'].values():
            for q in l:
                for v in (q['box'][0][0], q['box'][1][0]):
                    if 1e-9 < v < b['half'][0] - 1e-9: marks[v] = edge / lev
        f = cells(sorted(marks.items()), K(top=.3 / lev * max(R, 1.), min=max(2, int(round(1.5 * lev))))) / R; n = len(f) - 1; ia = min(range(2, n // 2), key=lambda i: abs(f[i] - np.pi / 4) + abs(f[n - i] - .75 * np.pi)); g = np.r_[-f[:0:-1], f]; m = len(g) - 1          # corners of the core: half-grid places ia and n - ia
        def core(a):                               # rounded square inside, corners at places ia, n - ia
            rc = .55 * r1; k = [f[ia], f[n - ia]]; Z = np.array([k[0], k[1], 2 * np.pi - k[1], 2 * np.pi - k[0]]); a = np.mod(a + 1e-12, 2 * np.pi) - 1e-12; P = np.stack([np.sin(a), -np.cos(a)], -1); o = np.empty_like(P)
            for i, v in enumerate(a):
                z = v if v >= Z[0] - 1e-9 else v + 2 * np.pi; j = min(3, int(np.searchsorted(Z, z + 1e-9) - 1)); u, w = Z[j], (list(Z) + [Z[0] + 2 * np.pi])[j + 1]; t = (z - u) / (w - u); A, B = np.array([np.sin(u), -np.cos(u)]), np.array([np.sin(w), -np.cos(w)]); o[i] = .6 * (A + (B - A) * t) + .4 * P[i]
            return rc * o
        W = np.array([[0., 0.], [room[0], room[2]]]) - C; ang = lambda x, z: np.arctan2(abs(x), -z); near = lambda v: min(range(1, n), key=lambda i: abs(f[i] - v)); k1 = near((ang(W[1, 0], W[0, 1]) + ang(W[0, 0], W[0, 1])) / 2); k2 = near((ang(W[1, 0], W[1, 1]) + ang(W[0, 0], W[1, 1])) / 2)
        def rim(a):                                # room's rim, seen from the middle of the bend, corners moved to the nearest places k1, k2
            o = np.empty((len(a), 2)); T = np.tan
            for i, v in enumerate(a):
                sd = 1 if v >= 0 else -1; v = abs(v); X = W[1, 0] if sd > 0 else -W[0, 0]; zb, zt = W[0, 1], W[1, 1]; a1, a2 = f[k1], f[k2]
                if v <= a1 + 1e-12: x, z = -zb * T(v) * (1 + (X / (-zb * T(a1)) - 1) * (v / a1)**2), zb
                elif v >= a2 - 1e-12: q = np.pi - v; x, z = zt * T(q) * (X / (zt * T(np.pi - a2))), zt
                else: q = (-X / T(v) + X / T(a1)) / (-X / T(a2) + X / T(a1)); x, z = X, zb + (zt - zb) * q
                o[i] = sd * x, z
            return o
        Lo = room[2] / 2; A1 = cells([(0., .25 / lev * r1), (.45 * r1, d)], K()) / (.45 * r1); A2 = cells([(r1, d), (r2, d)], K()); A3 = cells([(0., d / Lo * 1.0), (1., (.25 / lev if not al else 2 * d) / Lo)], K(top=H['top'] / Lo * 1.0)); l = np.arange(p + 1) / p; ax = lambda v: (v[:-1, None] + np.diff(v)[:, None] * l)
        E = []; tag = []; G = ax(g); L2 = np.stack(np.meshgrid(l, l, indexing='ij'), -1).reshape(-1, 2); dirs = lambda a: np.stack([np.sin(a), -np.cos(a)], -1); gm = (g[:-1] + g[1:]) / 2
        core_, rim_ = core(G.ravel()).reshape(m, p + 1, 2), rim(G.ravel()).reshape(m, p + 1, 2); D = dirs(G)
        for r, kind in ((ax(A1), 0), (ax(A2), 1), (ax(A3), 2)):
            for a in range(m):
                for j in range(len(r)):
                    v = r[j][None, :, None]; Q = core_[a][:, None] + v * (r1 * D[a][:, None] - core_[a][:, None]) if kind == 0 else v * D[a][:, None] if kind == 1 else r2 * D[a][:, None] + v * (rim_[a][:, None] - r2 * D[a][:, None]); E.append(Q); tag.append(0 if kind == 1 and abs(gm[a]) < th else -1)
        # core: opposite sides have equal numbers; Coons patch
        kp = lambda i0, i1: np.concatenate([(np.r_[f, 2 * np.pi - f[-2::-1]][i0:i1][:, None] + np.diff(np.r_[f, 2 * np.pi - f[-2::-1]])[i0:i1][:, None] * l[:-1]).ravel(), [np.r_[f, 2 * np.pi - f[-2::-1]][i1]]]); N = 2 * n; ff = np.r_[f, 2 * np.pi - f[-2::-1]]
        right = core(kp(ia, n - ia)); top = core(kp(n - ia, n + ia)); left = core(kp(n + ia, N - ia)); bot = core(np.r_[kp(N - ia, N)[:-1], kp(0, ia)]); top, left = top[::-1], left[::-1]; al_ = lambda P: np.r_[0, np.cumsum(np.hypot(*np.diff(P, axis=0).T))]; ar = lambda P: al_(P) / al_(P)[-1]; u = (ar(bot) + ar(top)) / 2; v = (ar(left) + ar(right)) / 2; U, V = np.meshgrid(u, v, indexing='ij'); U, V = U[..., None], V[..., None]
        P = (1 - V) * bot[:, None] + V * top[:, None] + (1 - U) * left[None] + U * right[None] - (1 - U) * (1 - V) * bot[0] - U * (1 - V) * bot[-1] - (1 - U) * V * top[0] - U * V * top[-1]
        for i in range(2 * ia):
            for j in range(n - 2 * ia): E.append(P[i * p:i * p + p + 1, j * p:j * p + p + 1]); tag.append(-1)
        E = np.array(E).reshape(len(E), -1, 2) + C; tag = np.array(tag); y = cells([(room[1] / 2, .5 / lev), (room[1] / 2 + b['half'][1], d), (room[1], .25 / lev if not al else 2 * d)], K(top=2 * H['top'] if far <= 1 else H['top'])); Y = ax(y)
        s.plane2 = (E, tag); o = []; tg = []; l3 = np.stack(np.meshgrid(*[np.arange(p + 1)] * 3, indexing='ij'), -1).reshape(-1, 3)
        for k in range(len(y) - 1): x = E[:, l3[:, 0] * (p + 1) + l3[:, 2]]; o.append(np.stack([x[..., 0], np.broadcast_to(Y[k][l3[:, 1]], x.shape[:2]), x[..., 1]], -1)); tg.append(np.where((tag == 0) & (y[k] + 1e-9 < room[1] / 2 + b['half'][1]), 0, -1))
        o = np.concatenate(o); tg = np.concatenate(tg); X = o[:, 0]; J = np.linalg.det(np.stack([o[:, -(p + 1)**2] - X, o[:, (p + 1) * p] - X, o[:, p] - X], -1)); flip = J < 0
        if flip.any(): i = (l3 @ [(p + 1)**2, p + 1, 1]); r = ((p - l3[:, 0]) * (p + 1)**2 + l3[:, 1] * (p + 1) + l3[:, 2]); o[flip] = o[flip][:, r]
        join(s, o, tg, lambda X: ((X < 1e-9) | (X > room - 1e-9))[:, [0, 2]].any(1) | (X[:, 1] > room[1] - 1e-9)); s.plane = [(1, np.abs(s.X[:, 1] - room[1] / 2) < 1e-7)]; s.n = (m, len(A1) + len(A2) + len(A3) - 3, len(y) - 1); mid = o.mean(1); q = mid - c; ph = np.arctan2(q[:, 0], R - q[:, 2]); s.load = {}
        for k, L in S['loads'].items(): s.load[k] = [(np.nonzero((tg == 0) & (R * ph > t['box'][0][0]) & (R * ph < t['box'][1][0]))[0], t) for t in L]
    def opens(s): return []


def fitted(S, lev, p, edge=None, far=1.):
    b = S['bodies'][0]
    if b['kind'] == 'bent' and b['half'][0] / b['Rad'] > 1.05: return Roll(S, lev, p, edge=edge, far=far)
    old = fe.EDGE, dict(MESH)
    if edge: fe.EDGE = edge
    M = fe.Tensor(S, lev, p, 'y'); fe.EDGE = old[0]; return M


def points(M, n, p=3, ny=None):
    """Gauss points of every brick: groups (points (c, q, 3), weights, label); water, then body"""
    x, w = np.polynomial.legendre.leggauss(n); x = (x + 1) / 2; w = w / 2; V, D = fe.lag(p, x); q = np.stack(np.meshgrid(*[np.arange(n)] * 3, indexing='ij'), -1).reshape(-1, 3); l = np.stack(np.meshgrid(*[np.arange(p + 1)] * 3, indexing='ij'), -1).reshape(-1, 3); T = [np.prod([(D if a == b else V)[q[:, b]][:, l[:, b]] for b in range(3)], 0) for a in range(3)]; ph = np.prod([V[q[:, b]][:, l[:, b]] for b in range(3)], 0); X = M.X[M.EN]; J = np.stack([np.einsum('qa,eax->eqx', t, X) for t in T], -1); det = np.linalg.det(J)
    if not (det > 0).all(): raise SystemExit('points: bricks folded, %d' % (det <= 0).any(1).sum())
    Y = np.einsum('qa,eax->eqx', ph, X); W = det * w[q].prod(1); return [(Y[M.tag == t], W[M.tag == t], int(t == 0)) for t in (-1, 0)]
