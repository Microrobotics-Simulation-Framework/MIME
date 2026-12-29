"""What the scorer adds beside the unchanged form (round3.py on soft3.py, lay.py, kern.py): bodies (blob, thread wound to a helix, inner parts), each only distance + map + own points; and the LAW OF A LOAD ON SLOPES.
The law: a load declares S = its work for each slope of the speed (work = integral S : grad v). Its pull on the unknowns is the divergence of the speed S^T v, S held fixed at the point:
the form's own rows with the push P of the map replaced by S^T P; no line of the core changed."""
import numpy as np, numba as nb, round3 as r3, scene3 as sc, soft3 as s3, lay, spec
from soft3 import HI, boxes, columns, rows
opt = dict(cache=True, fastmath=False)
@nb.njit(**opt)
def surf(p, R, A, T, G, H):                        # g = |p| - R (1 + A:nn + T:nnn), slope G, second slope H
    r2 = p[0]**2 + p[1]**2 + p[2]**2; r = np.sqrt(r2); a = 0.; b = 0.; Ap = np.zeros(3); Tp = np.zeros(3); TP = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            Ap[i] += A[i, j] * p[j]
            for k in range(3): TP[i, j] += T[i, j, k] * p[k]
    for i in range(3):
        for j in range(3): Tp[i] += TP[i, j] * p[j]
        a += Ap[i] * p[i]
    for i in range(3): b += Tp[i] * p[i]
    r4 = r2 * r2; r5 = r4 * r; r3_ = r2 * r
    for i in range(3):
        G[i] = p[i] / r - R * (2 * Ap[i] / r2 - 2 * a * p[i] / r4 + 3 * Tp[i] / r3_ - 3 * b * p[i] / r5)
        for j in range(3):
            d = 1. if i == j else 0.
            H[i, j] = d / r - p[i] * p[j] / r3_ - R * (2 * A[i, j] / r2 - 4 * (Ap[i] * p[j] + Ap[j] * p[i]) / r4 - 2 * a * d / r4 + 8 * a * p[i] * p[j] / (r4 * r2) + 6 * TP[i, j] / r3_ - 9 * (Tp[i] * p[j] + Tp[j] * p[i]) / r5 - 3 * b * d / r5 + 15 * b * p[i] * p[j] / (r5 * r2))
    return r - R * (1 + a / r2 + b / r3_)
@nb.njit(**opt)
def near(X, R, A, T, D, N, S, full):               # nearest place on the surface: distance, normal, shape operator there; inside: -1. returns number of places not settled
    bad = 0; G = np.zeros(3); H = np.zeros((3, 3)); M = np.zeros((4, 4)); f = np.zeros(4); p = np.zeros(3)
    for q in range(len(X)):
        x = X[q]; r = np.sqrt((x**2).sum())
        if r < 1e-9: D[q] = -1.; continue
        g0 = surf(x, R, A, T, G, H)
        if g0 <= 0: D[q] = -1.; continue
        rh = r - g0; p[:] = x * rh / r; surf(p, R, A, T, G, H); n = max(1, int(np.ceil(g0 / .35))); nrm = np.sqrt((G**2).sum()); G /= nrm; p0 = p.copy(); lam = 0.; ok = True
        for st in range(1, n + 1):                 # walk outwards along the ray in short steps, the last answer as a start
            y = p0 + (x - p0) * st / n
            for it in range(30):
                g = surf(p, R, A, T, G, H)
                if st == 1 and it == 0: lam = ((y - p) * G).sum() / (G**2).sum()
                for i in range(3):
                    f[i] = -(p[i] - y[i] + lam * G[i]); M[i, 3] = M[3, i] = G[i]
                    for j in range(3): M[i, j] = (1. if i == j else 0.) + lam * H[i, j]
                M[3, 3] = 0.; f[3] = -g; z = np.linalg.solve(M, f); m = np.sqrt(z[0]**2 + z[1]**2 + z[2]**2); c = min(1., .3 / max(m, 1e-300))
                for i in range(3): p[i] += c * z[i]
                lam += c * z[3]
                if m < 1e-12: break
            if m > 1e-9: ok = False
        g = surf(p, R, A, T, G, H); nn = np.sqrt((G**2).sum()); d = np.sqrt(((x - p)**2).sum()); D[q] = d; N[q] = G / nn
        if not ok or d > g0 * (1 + 1e-9) + 1e-12: bad += 1
        if full:
            for i in range(3):
                for j in range(3):
                    v = 0.
                    for k in range(3):
                        for l in range(3): v += ((1. if i == k else 0.) - N[q, i] * N[q, k]) * H[k, l] * ((1. if j == l else 0.) - N[q, j] * N[q, l])
                    S[q, i, j] = v / nn
    return bad


def jets(d, g, H, Q):                              # own -> room, packed
    o = np.empty((10, len(d))); g = g @ Q.T; H = Q @ H @ Q.T; o[0] = d; o[1:4] = g.T
    for i in range(3):
        for j in range(i, 3): o[HI[i, j]] = H[:, i, j]
    return o


class Blob(r3.Round):
    bad = 0
    def __init__(s, b, *a, **k): s.R_, s.A, s.T = b['blob']; s.A, s.T = np.array(s.A, float), np.array(s.T, float); b = dict(b, round=(s.R_, s.R_, 0)); r3.Round.__init__(s, b, *a, **k)
    def near(s, y, full): n = len(y); D, N, S = np.zeros(n), np.zeros((n, 3)), np.zeros((n, 3, 3)); s.bad += near(np.ascontiguousarray(y), s.R_, s.A, s.T, D, N, S, full); return D, N, S
    def way0(s, x): y = s.inv(x); return np.maximum(s.near(y.reshape(-1, 3), False)[0], 0).reshape(y.shape[:-1])
    def dist(s, x): D, N, S = s.near((x - s.c) @ s.Q, True); H = np.linalg.solve(np.eye(3) + np.maximum(D, 0)[:, None, None] * S, S); return jets(D, N, H, s.Q)
    def own(s): return [np.linspace(0, np.pi, 5), np.linspace(-np.pi, np.pi, 9), np.array([0, .5, 1, 1.15, 1.5, 2, 2.35])]
    def lay(s, u):
        sh = u.shape[:-1]; th, f, t = u.reshape(-1, 3).T; n = np.stack([np.sin(th) * np.cos(f), np.sin(th) * np.sin(f), np.cos(th)], -1); ro = s.R_ * spec.rho(n, s.A, s.T); p = n * ro[:, None]; G, H = np.zeros((len(p), 3)), np.zeros((len(p), 3, 3)); surfs(p, s.R_, s.A, s.T, G, H); nn = np.linalg.norm(G, axis=1); N = G / nn[:, None]; q = np.where(t < 1, 0, (t - 1) * s.w)
        X = np.where((t < 1)[:, None], p * t[:, None], p + N * q[:, None]); return X.reshape(*sh, 3), (n, ro, N, H / nn[:, None, None], q, t, th), sh
    def jac(s, u): _, (n, ro, N, H, q, t, th), sh = s.lay(u); P = np.eye(3) - N[:, :, None] * N[:, None]; S = P @ H @ P; tr = np.trace(S, axis1=1, axis2=2); K = (tr**2 - np.einsum('nij,nji->n', S, S)) / 2; return np.where(t < 1, t**2 * ro**3 * np.sin(th), ro**2 * np.sin(th) / (N * n).sum(1) * (1 + q * tr + q * q * K) * s.w).reshape(sh)
@nb.njit(**opt)
def surfs(p, R, A, T, G, H):
    for q in range(len(p)): surf(p[q], R, A, T, G[q], H[q])


class Part(r3.Round):
    """a round body with an inner stiffer part: ball in the middle, rod on the same line, or everything before a plane"""
    def __init__(s, b, *a, **k): s.part = b['part']; r3.Round.__init__(s, b, *a, **k)
    def core(s, x):
        p = s.part; y = (x - s.c) @ s.Q
        if 'cut' in p: o = np.zeros((10, len(x))); o[0] = y[:, 0] - p['cut']; o[1:4] = s.Q[:, 0][:, None]; return o
        if 'ball' in p: return r3.Round.core(s, x)
        r1, r2 = s.r1, s.r2; s.r1 = s.r2 = p['rod']; o = r3.Round.dist(s, x); s.r1, s.r2 = r1, r2; return o
    def own(s):
        p = s.part; e, f, t = r3.Round.own(dict_core(s, .5 if 'cut' in p else p.get('ball', p.get('rod')) / s.r1))
        if 'cut' in p: e = s3.uniq(np.r_[e, 1 + (p['cut'] - s.x1) / s.L], 1e-7)
        return [e, f, t]
class dict_core:                                   # the body as its own() wants it, with the inner break at t
    def __init__(s, b, t): s.L, s.r1, s.b = b.L, b.r1, dict(core=(t * b.r1, 1))


class Helix(r3.Round):
    def __init__(s, b, *a, **k): s.a_, s.p_, s.N_, s.r = b['helix']; s.S = np.pi * s.N_; s.k = s.p_ / (2 * np.pi); s.g = np.hypot(s.a_, s.k); r3.Round.__init__(s, dict(b, round=(s.r, s.r, 0)), *a, **k)
    def line(s, v): c, z = np.cos(v), np.sin(v); return np.stack([s.k * v, s.a_ * c, s.a_ * z], -1), np.stack([s.k + 0 * v, -s.a_ * z, s.a_ * c], -1), np.stack([0 * v, -s.a_ * c, -s.a_ * z], -1)
    def nearest(s, y):
        n0 = np.arctan2(y[:, 2], y[:, 1]); best = np.full(len(y), np.inf); v = np.zeros(len(y)); c = np.linspace(-s.S, s.S, int(24 * s.N_) + 1)
        for q in np.array_split(np.arange(len(y)), max(1, len(y) // 20000)): d = ((y[q][:, None] - s.line(c)[0])**2).sum(-1); v[q] = c[d.argmin(1)]
        for _ in range(12): C, C1, C2 = s.line(v); w = y - C; f = -(w * C1).sum(1); h = (C1 * C1).sum(1) - (w * C2).sum(1); st = np.where(h > .1 * s.g**2, f / np.where(h > .1 * s.g**2, h, 1), f / s.g**2 * .5); v = np.clip(v - np.clip(st, -.2, .2), -s.S, s.S)
        return v
    def way0(s, x): y = s.inv(x); sh = y.shape[:-1]; y = y.reshape(-1, 3); return np.maximum(np.linalg.norm(y - s.line(s.nearest(y))[0], axis=1) - s.r, 0).reshape(sh)
    def dist(s, x):
        y = (x - s.c) @ s.Q; v = s.nearest(y); C, C1, C2 = s.line(v); w = y - C; q = np.maximum(np.linalg.norm(w, axis=1), 1e-9); e = w / q[:, None]; h = (C1 * C1).sum(1) - (w * C2).sum(1); m = np.abs(v) < s.S - 1e-12; H = (np.eye(3) - e[:, :, None] * e[:, None] - np.where(m, 1 / np.maximum(h, 1e-3), 0)[:, None, None] * C1[:, :, None] * C1[:, None]) / q[:, None, None]; return jets(q - s.r, e, H, s.Q)
    def own(s): n = int(8 * s.N_); return [np.r_[0, .5, 1 + np.arange(n + 1) / n, 2.5, 3], np.linspace(-np.pi, np.pi, 9), np.array([0, .5, 1, 1.15, 1.5, 2, 2.35])]
    def lay(s, u):
        v, f, t = u[..., 0], u[..., 1], u[..., 2]; z = np.clip(v - 1, 0, 1); a = (2 * z - 1) * s.S; C, C1, C2 = s.line(a); e1 = C1 / s.g; N = C2 / s.a_; B = np.cross(e1, N); way = np.where(t < 1, t * s.r, s.r + (t - 1) * s.w); th = np.where(v < 1, (np.minimum(v, 1) - 1) * np.pi / 2, np.where(v > 2, (v - 2) * np.pi / 2, 0)); o = np.cos(f)[..., None] * N + np.sin(f)[..., None] * B
        return C + (way * np.sin(th))[..., None] * e1 + (way * np.cos(th))[..., None] * o, way, th, v, f
    def jac(s, u): _, way, th, v, f = s.lay(u); dw = np.where(u[..., 2] < 1, s.r, s.w); m = (v > 1) & (v < 2); return dw * np.where(m, way * 2 * s.S * s.g * (1 - s.a_ / s.g**2 * way * np.cos(f)), way**2 * np.cos(th) * np.pi / 2)


def body(b, *a, **k): return (Blob if 'blob' in b else Helix if 'helix' in b else Part if 'part' in b else r3.Ring if 'ring' in b else r3.Round if 'round' in b else r3._Body)(b, *a, **k)
s3.Body = body; _d = lay.dist
def dist(b, x): return b.way0(x) if hasattr(b, 'way0') else _d(b, x)
lay.dist = dist
_f = r3._force
def force(p, x):
    f = _f(p, x)
    if 'sq' in p: a, m, d, e = p['sq']; q = (x - np.array(p['c'])) @ np.array(e); f = f + (a * q * q - m)[:, None] * np.array(d)
    return f
sc.force = force


class Model(r3.Model):
    def __init__(s, *a, **k): r3.Model.__init__(s, *a, **k); s.sl = [(j, p) for j, l in enumerate(s.sc['loads'].values()) for p in l if 'S0' in p or 'S1' in p]
    def _pieces(s, n, nr):
        b = s.bd[0]; cut = isinstance(b, Part) and 'cut' in b.part
        for x, w, lab in r3.Model._pieces(s, n, nr):
            if cut: m = lab == 1; X = b.inv(x)[..., 0].mean(1); lab = np.where(m & (X < b.part['cut']), 2, lab)
            yield x, w, lab
    def stress(s, p, x, lab):                      # S at points; nought off the part it is declared on
        if (lab == 2) < (p['S_on'] == 'core'): return np.zeros((len(x), 3, 3))
        S = np.zeros((len(x), 3, 3)) + p.get('S0', 0)
        if 'S1' in p: S = S + ((x - np.array(p['c'])) @ p['a'])[:, None, None] * p['S1']
        return S
    def slope(s, n, nr, w_of, use):
        """THE LAW: for every piece of a body, load and space: use(space, load, columns, pull)"""
        M = np.diag([1., -1, 1]); keep = s.pieces
        def only(n, nr):
            for x, w, lab in keep(n, nr):
                m = lab > 0
                if m.any(): yield x[m], w[m], lab[m]
        def do(X, P, Q, dP, phi, x, w, lab, r):
            b = np.zeros((len(s.F), 3, 3, 2), np.int64); m = boxes(X, phi, s.kn, s.nk, s.fb, b); I = np.empty(m, np.int64); columns(b, s.off, s.shp, I); y = x * [1, -1, 1] + [0, s.room[1], 0]; B = np.empty((3 * len(w), m)); z = np.zeros(len(w))
            for j, p in s.sl:
                S = s.stress(p, x, lab)
                for a in range(len(s.new)):
                    G = (S + (1 - 2 * a) * M @ s.stress(p, y, lab) @ M) / 2 if s.mir else S; G = G.transpose(0, 2, 1)
                    if not G.any(): continue
                    rows(X, phi, s.kn, s.nk, s.fb, b, G[None] @ P, Q, np.einsum('qab,kqbil->kqail', G, dP), w / 2**.5, z, 3, B); use(a, j, I, B.sum(0))
        s.pieces = only
        try: s.sweep(n, nr, do)
        finally: del s.pieces
    def build(s, n, nr):
        r3.Model.build(s, n, nr)
        def use(a, j, I, v): k, sg = s.new[a]; q = k[I]; m = q >= 0; np.add.at(s.b[:, j], q[m], (sg[I] * v)[m])
        if s.sl: s.slope(n, nr, None, use)
    def reading(s, n, nr, way=lay.OTHER, new=True):
        r = r3.Model.reading(s, n, nr, way, new)
        if not s.sl: return r
        w0, n0 = s.way, s.byrule; s.way, s.byrule = way, new; nl = s.c.shape[1]; B_ = np.zeros((nl, nl)); E = 2 * s.al * r['K'] + r['D'].sum(0)
        def do(X, P, Q, dP, phi, x, w, lab, _):    # pushes on places, read again
            if not lab: return
            b = np.zeros((len(s.F), 3, 3, 2), np.int64); m = boxes(X, phi, s.kn, s.nk, s.fb, b); I = np.empty(m, np.int64); columns(b, s.off, s.shp, I); B = np.empty((9 * len(w), m)); rows(X, phi, s.kn, s.nk, s.fb, b, P, Q, dP, 0 * w, np.ones(len(w)), 9, B); f = s.loads(x, lab, w); y = x * [1, -1, 1] + [0, s.room[1], 0]; g = s.loads(y, lab, w) * np.array([1, -1, 1])[None, :, None] if s.mir else 0 * f
            for a, c in enumerate(s.cs): B_[:] += np.einsum('idq,qdj->ij', (f + (1 - 2 * a) * g) / len(s.cs), (B @ c[I]).reshape(len(w), 9, nl)[:, 6:])
        s.sweep(n, nr, do); s.slope(n, nr, None, lambda a, j, I, v: B_.__setitem__(j, B_[j] + v @ s.cs[a][I])); s.way, s.byrule = w0, n0
        J = s.C - B_ - B_.T + E; d = np.sqrt(np.diag(s.C)); C1, J1 = s.C / d / d[:, None], J / d / d[:, None]; v, U = np.linalg.eigh(C1); U = U[:, v > 1e-9 * v.max()] / np.sqrt(v[v > 1e-9 * v.max()]); m = np.linalg.eigvalsh(U.T @ J1 @ U); r.update(one=100 * np.diag(J1), mix=100 * m[[0, -1]], load=100 * (np.diag(B_) / np.diag(s.C) - 1)); return r


def scene(name):
    s = spec.get(name); k = s['kind']; Q = spec.axes(s); g = {}
    if k == 'round': r1, r2, L = s['r1'], s['r2'], s['L']; half = ((L + r1 + r2) / 2, max(r1, r2), max(r1, r2)); g['round'] = (r1, r2, L)
    elif k == 'ring': R, r = s['R0'], s['r']; half = (R + r, R + r, r); g['ring'] = (R, r)
    elif k == 'block': half = s['half']
    elif k == 'helix': half = (s['p'] * s['turns'] / 2 + s['r'], s['a'] + s['r'], s['a'] + s['r']); g['helix'] = (s['a'], s['p'], s['turns'], s['r'])
    else:
        n = np.random.default_rng(0).normal(size=(200000, 3)); n /= np.linalg.norm(n, axis=1)[:, None]; half = np.abs(n * (s['R'] * spec.rho(n, np.array(s['A']), np.array(s['T'])))[:, None]).max(0).round(4); g['blob'] = (s['R'], s['A'], s['T'])
    b = sc.box('rod', s['ratio'], s['c'], half, Q.tolist()); b.update(g)
    if k == 'round' and min(r1, r2) < .5 * H0[0]: b['grade'] = min(r1, r2)
    c = s.get('core')
    if c: b['part'] = c; b['core'] = (c.get('ball', c.get('rod', 0)), c['ratio'])
    LO = {}
    for n, l in spec.loads(s).items():
        p = dict(on='rod', box=[(-np.array(half)).tolist(), list(half)], f0=np.array(l.get('f0', np.zeros(3))), A=np.array(l.get('A', np.zeros((3, 3)))), c=s['c'], S_on=l['part'])
        for q in ('sq', 'S0', 'S1', 'a'):
            if q in l: p[q] = l[q]
        LO[n] = [p]
    return dict(sc.fin(name, [b], LO, s['al']), V=spec.volume(s), Vc=spec.corevolume(s) if c else 0.)
H0 = [1.]
