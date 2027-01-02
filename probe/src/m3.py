"""One or two told balls (radius 1) moving in a closed box of water with inertia; viscosity 1. Each ball's free tables ride with it, the room's stay.
A step: old flow carried (skew, two inner times, `passes` passes, solved by GMRES), then one symmetric friction solve. Fields as in at3.py / march.py; sums and solves rewritten (groups of points, threads, sparse)."""
import os, glob, sys, time, json, ctypes, threading, resource
import numpy as np, scipy.sparse as sp
from concurrent.futures import ThreadPoolExecutor
from scipy.linalg.lapack import dpotrf, dpotrs
from at3 import J, I3, h3, h5, Body, Room, knots
try: import pypardiso
except ImportError: pypardiso = None
try: import numba; FAST = 1
except ImportError: FAST = 0
NT = int(os.environ.get('OMP_NUM_THREADS', '4'))
def blas(k):
    """threads of numpy's and scipy's own libraries (the compiled sums call scipy's from four threads already)"""
    for d in ('numpy.libs', 'scipy.libs'):
        for f in glob.glob(os.path.join(os.path.dirname(np.__file__), '..', d, '*openblas*')):
            L = ctypes.CDLL(f)
            for n in ('scipy_openblas_set_num_threads64_', 'scipy_openblas_set_num_threads'):
                if hasattr(L, n): getattr(L, n)(k)
RAMP = .25; STILL = [0]
def W(t):
    if STILL[0]: return 0. * t
    z = np.clip(t / RAMP, 0, 1); return RAMP * (z ** 3 - z ** 4 / 2) + np.maximum(t - RAMP, 0)
def V(t):
    if STILL[0]: return 1.
    z = np.clip(t / RAMP, 0, 1); return z * z * (3 - 2 * z)
SC = {'along': dict(box=[[-3, 3], [-3, 3], [0, 5]], c=[[-.4375, 0, 1.1]], d=[[1, 0, 0]], floor=1),
      'along03': dict(box=[[-3, 3], [-3, 3], [0, 5]], c=[[-.4375, 0, 1.03]], d=[[1, 0, 0]], floor=1),
      'to': dict(box=[[-3, 3], [-3, 3], [0, 5]], c=[[0, 0, 1.975]], d=[[0, 0, -1]], floor=1),
      'pass': dict(box=[[-3, 3], [-3, 3], [-3, 3]], c=[[-.4375, 0, -1.05], [.4375, 0, 1.05]], d=[[1, 0, 0], [-1, 0, 0]], floor=0),
      'old': dict(box=[[-5, 5], [-5, 5], [0, 5]], c=[[0, 0, 1.1]], d=[[1, 0, 0]], floor=1)}
TRI = {}
def tri(m):
    if m not in TRI: TRI[m] = np.triu_indices(m, 1)
    return TRI[m]
def half(A, upper):
    """the strict upper half (or the strict lower half, turned over) of a dense store as a sparse upper half"""
    n = len(A); out = []
    for p in range(0, n, 1500): q = min(n, p + 1500); B = A[p:q, p:] if upper else A[p:, p:q].T; B = np.triu(B, 1); c = sp.csr_matrix(B); out.append(sp.csr_matrix((c.data, c.indices + p, c.indptr), shape=(q - p, n)))
    return sp.vstack(out, format='csr')
class Half:
    """symmetric (sg 1) or skew (sg -1) matrix from its strict upper half and diagonal"""
    def __init__(s, U, d, sg): s.U, s.d, s.sg, s.Ut = U, np.array(d), sg, U.T
    def __matmul__(s, x): return s.U @ x + s.sg * (s.Ut @ x) + s.d * x
class March:
    def __init__(s, p):
        s.p = p; S = SC[p['scene']]; s.box = np.array(S['box'], float); s.floor = S['floor']; s.c0 = np.array(S['c'], float) + np.array(p.get('at', (0, 0, 0)), float); s.d = np.array(S['d'], float); s.nb = nb = len(s.c0); s.rho = p['rho']; s.vg = None; s.slide = 0.; s.sdir = None; s.t_ray = s.t_sum = 0.
        b = tuple(p.get('b', (.15, .6))); s.b = b; s.B = [Body((0, 0, 0), n=p.get('n', 2), layers=p.get('lay', [.05, .2]), b=b, turn=p.get('turn', 1) + i) for i in range(nb)]
        H = p.get('H', .6); K = []
        for a in range(3):
            lo, hi = s.box[a]
            if p.get('okn'): k = knots([-1.8, -1.8, 0][a], [1.8, 1.8, p['okn']][a], lo, hi, H, 1.7)
            else: n = max(1, round((hi - lo) / H)); k = np.linspace(lo, hi, n + 1)
            ks = p.get('kshift', (0, 0, 0))[a]
            if ks: k = k + ks * (k[1] - k[0]); h = k[1] - k[0]; k = np.concatenate([[lo], k[(k > lo + .55 * h) & (k < hi - .55 * h)], [hi]])      # the same box, the room's planes moved by a part of a cell
            if a == 2 and s.floor and p.get('zw'): zw = p['zw']; k = np.array([lo] + [lo + q for q in zw] + [q for q in k if q > lo + 1.4 * zw[-1]])
            elif p.get('ww'): zw = p['ww']; k = np.array([lo] + [lo + q for q in zw] + [q for q in k if lo + 1.4 * zw[-1] < q < hi - 1.4 * zw[-1]] + [hi - q for q in zw[::-1]] + [hi])
            if a == 2 and p.get('zm'): zm = p['zm']; k = np.array([q for q in k if q < -1.4 * zm[-1]] + [-q for q in zm[::-1]] + [0.] + zm + [q for q in k if q > 1.4 * zm[-1]])      # finer planes half way between two balls
            K.append(k)
        s.R = Room(K); s.off = []; o = 0
        for q in s.B: s.off.append(o); o += 4 * q.nT
        s.or_ = o; s.N = o + 3 * s.R.ndof; ok = np.zeros(s.N, bool)
        for i, q in enumerate(s.B):
            d = np.unique(q.w.dof)
            for k in range(4): ok[s.off[i] + k * q.nT + d] = True
        for k in range(3): ok[s.or_ + k * s.R.ndof:s.or_ + (k + 1) * s.R.ndof] = s.R.free
        s.cols = np.nonzero(ok)[0]; s.nf = len(s.cols); s.n = s.nf + 6 * nb; s.new = -np.ones(s.N + 6 * nb, int); s.new[s.cols] = np.arange(s.nf); s.new[s.N:] = s.nf + np.arange(6 * nb); s.own = int((s.cols < s.or_).sum()); s.nknots = [len(k) for k in K]
        s.lock = [threading.Lock() for _ in range(3)]; s.visits = 0; s.cnt = dict(MK=0, M=0, MN=0, N=0, T=0, chol=0, gm=0); s.ca = {}; s.rays()
    def place(s, t): return s.c0 + s.d * W(t) + (s.d if s.sdir is None else s.sdir) * s.slide
    # ---- points
    def rays(s):
        """directions laid once for the whole run, riding with each ball: facets in three, then in four until small enough for every moment of the run"""
        p = s.p; hm, k1, k2 = p.get('hm', .6), p.get('k1', .6), p.get('k2', .5); T = p['dt'] * p['steps']; a, b_, wa, wb = .445948490915965, .091576213509771, .223381589678011, .109951743655322
        tr = np.array([[a, a, 1 - 2 * a], [a, 1 - 2 * a, a], [1 - 2 * a, a, a], [b_, b_, 1 - 2 * b_], [b_, 1 - 2 * b_, b_], [1 - 2 * b_, b_, b_]]); tw = np.array([wa] * 3 + [wb] * 3); s.dirs = []; s.cut = []
        for i, b in enumerate(s.B):
            E = []
            for t in np.linspace(0, T, 21):
                c = s.place(t)
                if s.floor: E.append((np.array([0, 0, -1.]), c[i, 2] - 1))
                for j in range(s.nb):
                    if j != i: e = c[j] - c[i]; l = np.linalg.norm(e); E.append((e / l, l - 2))
            e = np.array([q[0] for q in E]); dl = np.sqrt(2 * np.maximum([q[1] for q in E], 1e-5)); Y = b.skin / np.linalg.norm(b.skin, axis=1)[:, None]; st = []; D = []; Wt = []
            for f in b.F: v = Y[f]; m = v.sum(0) / 3; st += [np.array([v[k], v[(k + 1) % 3], m]) for k in range(3)]
            while st:
                v = st.pop(); m = v.sum(0); m /= np.linalg.norm(m); u = v / np.linalg.norm(v, axis=1)[:, None]; h = max(np.linalg.norm(u[k] - u[(k + 1) % 3]) for k in range(3)); th = np.maximum(np.arccos(np.clip(e @ m, -1, 1)) - .4 * h, 0)
                if h > min(hm, np.maximum(k1 * dl, k2 * th).min()):
                    q = [.5 * (v[k] + v[(k + 1) % 3]) for k in range(3)]; st += [np.array([v[0], q[0], q[2]]), np.array([q[0], v[1], q[1]]), np.array([q[2], q[1], v[2]]), np.array(q)]; continue
                n = np.cross(v[1] - v[0], v[2] - v[0]) / 2; x = tr @ v; r = np.linalg.norm(x, axis=1); D.append(x / r[:, None]); Wt.append(tw * abs(x @ n) / r ** 3)
            D = np.concatenate(D); s.dirs.append((D, np.concatenate(Wt))); s.cut.append(s.cross(b, D, np.zeros(3)))
        s.nray = sum(len(q[0]) for q in s.dirs)
    def cross(s, b, D, o):
        """where rays o + y d cross the small tetrahedra of ball b (its own frame): ray, tetrahedron, from, to"""
        Ai = b.w.Ai.reshape(-1, 4, 4); A = Ai[:, :, :3] @ o + Ai[:, :, 3]; out = []
        for p in range(0, len(D), 400):
            Bq = np.einsum('tad,rd->rta', Ai[:, :, :3], D[p:p + 400]); fl = np.abs(Bq) < 1e-11; bad = (fl & (A[None] < -1e-11)).any(2); Bq[fl] = 1.; r = -A[None] / Bq
            lo = np.where(~fl & (Bq > 0), r, -np.inf).max(2); hi = np.where(~fl & (Bq < 0), r, np.inf).min(2); hi[bad] = -np.inf; k = np.nonzero(np.minimum(hi, 99.) > np.maximum(lo, 0.) + 1e-12); out.append((k[0] + p, k[1], lo[k], hi[k]))
        return [np.concatenate([q[i] for q in out]) for i in range(4)]
    def points(s, c):
        g0, w0 = np.polynomial.legendre.leggauss(s.p.get('nr', 3)); far = s.p.get('far', 1.6); PX, PW, PT = [], [], []
        for i, b in enumerate(s.B):
            D, w = s.dirs[i]; n = len(D); end = np.full(n, 1e9)
            for a in range(3):
                with np.errstate(divide='ignore', invalid='ignore'): r = (np.where(D[:, a] > 0, s.box[a, 1], s.box[a, 0]) - c[i, a]) / D[:, a]
                end = np.where(np.abs(D[:, a]) > 1e-14, np.minimum(end, r), end)
            Ro = s.p.get('rout', 1.2); lev = s.b + ((Ro,) if Ro else ())
            if Ro: end = np.minimum(end, 1 + Ro)
            br = [np.ones(n), np.full(n, 1 + s.b[0]), np.full(n, 1 + s.b[1])]; cr = []; x = 1.3
            while x < 12: br.append(np.full(n, x)); x *= far
            if s.p.get('planes', 1):
                for a in range(3):
                    for k in s.R.K[a][1:-1]:
                        with np.errstate(divide='ignore', invalid='ignore'): r = (k - c[i, a]) / D[:, a]
                        br.append(np.where(np.abs(D[:, a]) > 1e-12, r, 1.))
            for j, q in enumerate(s.B):
                if j == i: cr.append(s.cut[i]); continue
                e = c[j] - c[i]; l = np.linalg.norm(e); ce = D @ e / l
                with np.errstate(divide='ignore', invalid='ignore'): end = np.where(ce > 1e-14, np.minimum(end, l / 2 / ce), end)
                cr.append(s.cross(q, D, -e))
                for lv in lev: q0 = (1 + lv) ** 2 - l * l + (ce * l) ** 2; rt = np.sqrt(np.maximum(q0, 0)); br += [np.where(q0 > 0, ce * l - rt, 1.), np.where(q0 > 0, ce * l + rt, 1.)]
            th = np.ones(n, bool) if s.p.get('thirds') != 'old' else end < 2; br += [end, np.where(th, 1 + (end - 1) / 3, 1.), np.where(th, 1 + (end - 1) * 2 / 3, 1.)]; pad = []
            for r, t, lo, hi in cr:
                k = np.argsort(r, kind='stable'); r, t, lo, hi = r[k], t[k], lo[k], hi[k]; cn = np.bincount(r, minlength=n); pos = np.arange(len(r)) - np.repeat(np.cumsum(cn) - cn, cn); P = np.full((n, max(cn.max(), 1), 2), 1.); T = -np.ones(P.shape[:2], int); P[r, pos, 0] = lo; P[r, pos, 1] = hi; T[r, pos] = t; pad.append((P, T))
            M = np.concatenate([np.stack(br, 1)] + [q[0].reshape(n, -1) for q in pad], 1); M = np.sort(np.clip(np.nan_to_num(M, nan=1., posinf=1., neginf=1.), 1., end[:, None]), 1); lo, hi = M[:, :-1], M[:, 1:]; r, k = np.nonzero(hi - lo > 1e-11); lo, hi = lo[r, k], hi[r, k]; mid = .5 * (lo + hi); tt = -np.ones((len(r), s.nb), int)
            for j, (P, T) in enumerate(pad):
                for p in range(0, len(r), 20000): q = slice(p, p + 20000); m = np.maximum(P[r[q], :, 0] - mid[q, None], mid[q, None] - P[r[q], :, 1]); m[T[r[q]] < 0] = 1; a = m.argmin(1); z = np.arange(len(a)); tt[q, j] = np.where(m[z, a] < 1e-7, T[r[q], a], -1)
            y = mid[:, None] + .5 * (hi - lo)[:, None] * g0; PW.append((.5 * (hi - lo)[:, None] * w0 * y * y * w[r][:, None]).ravel()); PX.append((c[i] + y[:, :, None] * D[r][:, None]).reshape(-1, 3)); PT.append(np.repeat(tt, len(g0), 0))
        X, Wt, TT = np.concatenate(PX), np.concatenate(PW), np.concatenate(PT)
        if not s.p.get('rout', 1.2): return X, Wt, TT
        Wt = Wt * (1 - s.outer(X, c)); ok = Wt != 0; X, Wt, TT = X[ok], Wt[ok], TT[ok]
        # away from the balls: Gauss points of the room's own cells, weighted by a smooth share that is nought near a ball
        K = s.R.K; Ro = s.p.get('rout', 1.2); C = np.stack(np.meshgrid(*[np.arange(len(k) - 1) for k in K], indexing='ij'), -1).reshape(-1, 3); lo = np.stack([K[a][C[:, a]] for a in range(3)], 1); hi = np.stack([K[a][C[:, a] + 1] for a in range(3)], 1); plain = np.ones(len(C), bool); gone = np.zeros(len(C), bool)
        for q in c: d = np.maximum(np.maximum(lo - q, q - hi), 0); far = np.maximum(abs(lo - q), abs(hi - q)); plain &= np.linalg.norm(d, axis=1) >= 1 + Ro; gone |= np.linalg.norm(far, axis=1) <= 1 + s.b[1]
        ngc = s.p.get('ngc', 6) - (1 if 'plant' in s.p and s.slide > s.p['plant'] else 0)                # planted: one Gauss point fewer past a place
        for sel, k in ((plain, 4), (~plain & ~gone, ngc)):
            g, w = np.polynomial.legendre.leggauss(k); g = np.stack(np.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3); w = np.einsum('i,j,k->ijk', w, w, w).ravel(); L, H = lo[sel], hi[sel]; x = (.5 * (L + H)[:, None] + .5 * (H - L)[:, None] * g).reshape(-1, 3); u = ((H - L).prod(1)[:, None] / 8 * w).ravel()
            if k != 4 or not (sel is plain): u = u * s.outer(x, c)
            ok = u != 0; X = np.concatenate([X, x[ok]]); Wt = np.concatenate([Wt, u[ok]]); TT = np.concatenate([TT, -np.ones((ok.sum(), s.nb), int)])
        return X, Wt, TT
    def outer(s, x, c):
        r = 1.; Ro = s.p.get('rout', 1.2)
        for q in c: t = np.clip((np.linalg.norm(x - q, axis=1) - 1 - s.b[1]) / (Ro - s.b[1]), 0, 1); r = r * t ** 4 * (35 - 84 * t + 70 * t ** 2 - 20 * t ** 3)
        return np.minimum(r, 1.)
    # ---- fields: everything in x, y, z and time (slopes [..,4]; the fourth is the rate at a fixed place)
    def weights(s, x, c, v):
        n = len(x); one = J(np.ones(n), np.zeros((n, 4)), np.zeros((n, 4, 4))); D = []; f = []; b = s.b
        for i in range(s.nb):
            r = x - c[i]; R = np.linalg.norm(r, axis=1); m = r / R[:, None]; h = (I3 - m[:, :, None] * m[:, None, :]) / R[:, None, None]; E = np.concatenate([I3, -np.asarray(v[i], float)[None]], 0)
            d = J(R - 1, m @ E.T, np.einsum('ac,ncd,bd->nab', E, h, E)); D.append(d); t = (d + (-b[0])) * (1 / (b[1] - b[0])); ok = (t.v > 0) & (t.v < 1); f.append(1 - h5(J(np.clip(t.v, 0, 1), t.g * ok[:, None], t.h * ok[:, None, None])))
        oth0 = []
        if s.floor: g = np.zeros((n, 4)); g[:, 2] = 1; oth0 = [(J(x[:, 2], g, np.zeros((n, 4, 4))), one)]
        w, g = [], []; w0 = one
        for i in range(s.nb):
            wi = f[i]; q = one; S = None
            for dj, fj in [(D[j], f[j]) for j in range(s.nb) if j != i] + oth0: H = (D[i] + dj).inv(); t = D[i] * H; wi = wi * (1 - fj * h3(t)); q = q * (1 + 2 * t); S = H if S is None else S + H
            g.append(wi * D[i] * S / q if s.p.get('fault') == 'D' else wi * D[i] * D[i] * S / q); w.append(wi); w0 = w0 - wi
        return w, g, w0
    def block(s, x, tt, c, v):
        """U [n,3,m], dU [n,3,m,4] of the functions of a run of points; ids [n,m]"""
        n = len(x); w, g, w0 = s.weights(x, c, v)
        prod = lambda al, N, G, H: (al.v[:, None, None] * G + al.g[:, None, :] * N[:, :, None], al.v[:, None, None, None] * H + al.g[:, None, :3, None] * G[:, :, None, :] + al.g[:, None, None, :] * G[:, :, :3, None] + al.h[:, None, :3, :] * N[:, :, None, None])
        lift = lambda G, H, v: (np.concatenate([G, -(G @ v)[..., None]], 2), np.concatenate([H, -(H @ v)[..., None]], 3))
        def put(U, D, o, g1, h1):
            m = g1.shape[1]
            for k in range(3): i, j = (k + 1) % 3, (k + 2) % 3; q = slice(o + k * m, o + k * m + m); U[:, i, q] = g1[:, :, j]; U[:, j, q] = -g1[:, :, i]; D[:, i, q] = h1[:, :, j]; D[:, j, q] = -h1[:, :, i]
        m = 192 + 118 * s.nb; U = np.zeros((n, 3, m)); D = np.zeros((n, 3, m, 4)); ids = np.zeros((n, m), int); N, G, H, id = s.R.eval(x, s.R.cell(x)); G, H = lift(G, H, np.zeros(3)); put(U, D, 0, *prod(w0, N, G, H)); ids[:, :192] = np.concatenate([s.or_ + k * s.R.ndof + id for k in range(3)], 1); o = 192
        for i, b in enumerate(s.B):
            a = np.nonzero(tt[:, i] >= 0)[0]; assert np.abs(w[i].v[tt[:, i] < 0]).sum() == 0, 'fade outside the coat'
            if len(a):
                sub = lambda q: J(q.v[a], q.g[a], q.h[a]); u = tt[a, i]; xl = x[a] - c[i]; N, G, H = b.w.eval(u // 12, u % 12, xl); G, H = lift(G, H, v[i]); Ua = np.zeros((len(a), 3, 118)); Da = np.zeros((len(a), 3, 118, 4)); put(Ua, Da, 0, *prod(sub(g[i]), N, G, H)); wi = sub(w[i])
                for p in range(3): j, k = (p + 1) % 3, (p + 2) % 3; Ua[:, p, 84:112] = wi.g[:, None, j] * G[:, :, k] - wi.g[:, None, k] * G[:, :, j]; Da[:, p, 84:112] = wi.h[:, None, j] * G[:, :, k, None] - wi.h[:, None, k] * G[:, :, j, None] + wi.g[:, None, j, None] * H[:, :, k] - wi.g[:, None, k, None] * H[:, :, j]
                A = np.zeros((len(a), 6, 3)); GA = np.zeros((len(a), 6, 3, 3)); HA = np.zeros((len(a), 6, 3, 3, 3))                     # told: 3 pushes, 3 turns
                for h, (p, q, r) in enumerate(((0, 1, 2), (1, 2, 0), (2, 0, 1))): A[:, h, q] = -xl[:, r] / 2; A[:, h, r] = xl[:, q] / 2; GA[:, h, q, r] = -.5; GA[:, h, r, q] = .5; A[:, 3 + h, h] = -(xl * xl).sum(1) / 2; GA[:, 3 + h, h] = -xl; HA[:, 3 + h, h] = -I3
                for k in range(3): g1, h1 = prod(wi, A[:, :, k], *lift(GA[:, :, k], HA[:, :, k], v[i])); p, j = (k + 1) % 3, (k + 2) % 3; Ua[:, p, 112:] += g1[:, :, j]; Ua[:, j, 112:] -= g1[:, :, p]; Da[:, p, 112:] += h1[:, :, j]; Da[:, j, 112:] -= h1[:, :, p]
                U[a, :, o:o + 118] = Ua; D[a, :, o:o + 118] = Da; id = b.w.dof[u // 12]; ids[a, o:o + 118] = np.concatenate([s.off[i] + k * b.nT + id for k in range(4)] + [np.tile(s.N + 6 * i + np.arange(6), (len(a), 1))], 1)
            o += 118
        return U, D, ids
    def lay(s, c):
        """points of one moment in groups: same room cell, same tetrahedron of each ball"""
        X, Wt, TT = s.points(c); z = np.zeros(len(X), bool)
        for p in range(0, len(X), 50000): w0 = s.weights(X[p:p + 50000], c, 0 * c)[2]; z[p:p + 50000] = (np.abs(w0.v) + np.abs(w0.g[:, :3]).sum(1)) <= 0        # the room has no share here
        E = s.R.cell(X); k = (E[:, 0] * 1000 + E[:, 1]) * 1000 + E[:, 2]; k[z] = -1; k = [k] + [np.where(TT[:, i] >= 0, TT[:, i] // 12, -1) for i in range(s.nb)]; o = np.lexsort(k); k = np.stack(k)[:, o]; cut = np.concatenate([[0], np.nonzero((np.diff(k, axis=1) != 0).any(0))[0] + 1, [len(X)]]); return X[o], Wt[o], TT[o], cut, k
    def sums(s, t, want, amounts=None):
        """M, K, N (dense) at time t. N needs the amounts of the carrying flow"""
        t0 = time.time(); c = s.place(t); v = s.d * (V(t) if s.vg is None else s.vg); key = tuple(c.ravel())
        if key not in s.ca:
            while len(s.ca) > 1: s.ca.pop(next(iter(s.ca)))
            s.ca[key] = s.lay(c)
        X, Wt, TT, cut, kk = s.ca[key]; s.npt = len(X); A = np.zeros((s.n, s.n)); dg = np.zeros((2, s.n)); s.visits += len(X); s.cnt[want] += 1; s.ng = len(cut) - 1; s.t_ray += time.time() - t0; t0 = time.time(); jobs = []; a = 0
        while a < len(cut) - 1:
            b = a + 1
            while b < len(cut) - 1 and cut[b + 1] - cut[a] < 700: b += 1
            jobs.append((a, b)); a = b
        full = np.append(amounts, 0.) if amounts is not None else None; r2 = 2 ** .5
        def work(job):
            a, b = job; p, q = cut[a], cut[b]; U, D, ids = s.block(X[p:q], TT[p:q], c, v); r = np.sqrt(Wt[p:q])[:, None, None]
            if 'N' in want or 'T' in want: cv = np.einsum('nim,nm->ni', U, full[s.new[ids]]); DN = (np.einsum('niml,nl->nim', D[..., :3], cv) + D[..., 3]) * r
            U = U * r
            if 'K' in want: BE = np.stack([r2 * D[:, 0, :, 0], r2 * D[:, 1, :, 1], r2 * D[:, 2, :, 2], D[:, 1, :, 2] + D[:, 2, :, 1], D[:, 0, :, 2] + D[:, 2, :, 0], D[:, 0, :, 1] + D[:, 1, :, 0]], 1) * r
            for g in range(a, b):
                x, y = cut[g] - p, cut[g + 1] - p; on = np.zeros(ids.shape[1], bool); on[:192] = kk[0][cut[g]] >= 0
                for i in range(s.nb): on[192 + 118 * i:310 + 118 * i] = kk[1 + i][cut[g]] >= 0
                j = s.new[ids[x]]; on &= j >= 0; col = np.nonzero(on)[0]
                if not len(col): continue
                col = col[np.argsort(j[col])]; j = j[col]; m = len(j); u = U[x:y][:, :, col].reshape(-1, m); up = tri(m); B = np.zeros((m, m)); d0 = d1 = 0.
                if 'M' in want: q_ = s.rho * (u.T @ u); B[up] = q_[up]; d0 = np.diag(q_)
                if 'K' in want: e = BE[x:y][:, :, col].reshape(-1, m); q_ = e.T @ e; B[up[::-1]] = q_[up]; d1 = np.diag(q_)
                if 'N' in want: q_ = s.rho * (u.T @ DN[x:y][:, :, col].reshape(-1, m)); B[up[::-1]] = (q_ - q_.T)[up] * .5
                if 'T' in want: q_ = s.rho * (u.T @ DN[x:y][:, :, col].reshape(-1, m)); B[up[::-1]] = (q_ + q_.T)[up] * .5; d1 = np.diag(q_)      # planted fault only
                with s.lock[0]: A[np.ix_(j, j)] += B; dg[0, j] += d0; dg[1, j] += d1
        blas(1)
        if FAST and s.p.get('fault') != 'D': import fast; fast.fill(s, X, Wt, TT, cut, kk, c, v, want, amounts, A, dg, NT); jobs = []
        with ThreadPoolExecutor(NT) as ex: list(ex.map(work, jobs))
        blas(NT); s.vol = Wt.sum() - (np.diff(s.box).prod() - s.nb * 4 / 3 * np.pi)
        r = {}
        if 'M' in want: r['M'] = Half(half(A, 1), dg[0], 1)
        if 'K' in want: r['K'] = Half(half(A, 0), dg[1], 1)
        if 'N' in want: r['S'] = Half(half(A, 0), dg[1] * 0, -1)
        if 'T' in want: r['T'] = Half(half(A, 0), dg[1], 1)
        s.t_sum += time.time() - t0; return r
class Direct:
    """sparse elimination (MKL); kind 2: symmetric positive, upper half given; 1: unsymmetric with an even pattern"""
    def __init__(s, A, kind, single=False):
        A.sort_indices(); s.A = A; s.p = pypardiso.PyPardisoSolver(mtype=kind); s.p.set_statistical_info_off(); s.t = np.float32 if single else np.float64
        if single:
            A.data = A.data.astype(np.float32)
            for i, v in ((1, 1), (2, 3), (8, 2), (10, 13), (18, -1), (21, 1), (24, 1), (28, 1)): s.p.set_iparm(i, v)
        try: s.p.set_phase(12); s.p._call_pardiso(A, np.zeros((A.shape[0], 1), s.t, order='F'))
        except pypardiso.pardiso_wrapper.PyPardisoError as e: raise SystemExit('ALARM: elimination failed or not positive: %s' % e)
        s.nnz = s.p.get_iparm(18); s.gb = s.p.get_iparm(17) / 1e6; s.bent = s.p.get_iparm(14) if kind != 2 else 0
    def __call__(s, b): s.p.set_phase(33); x = s.p._call_pardiso(s.A, np.asfortranarray(b if b.ndim > 1 else b[:, None], dtype=s.t)).astype(float); return x if b.ndim > 1 else x[:, 0]
    def free(s): s.p.free_memory(everything=True); s.A = None
class Chol:
    """symmetric solve, unit diagonal, of a sum of sparse halves (free numbers only)"""
    def __init__(s, parts, nf):
        d = sum(f * P.d for f, P in parts)[:nf]; s.n = nf
        if not (d > 0).all(): raise SystemExit('ALARM: a number without weight')
        s.r = 1 / np.sqrt(d); U = sum(f * P.U[:nf, :nf] for f, P in parts).tocsr(); U.data *= np.repeat(s.r, np.diff(U.indptr)) * s.r[U.indices]
        if pypardiso: s.D = Direct((U + sp.identity(nf, format='csr')).tocsr(), 2); s.nnz = s.D.nnz; return
        s.D = None; A = np.zeros((nf, nf), order='F'); s.nnz = nf * nf / 2
        for p in range(0, nf, 1500): q = min(nf, p + 1500); A[p:q] = U[p:q].toarray()
        A[np.arange(nf), np.arange(nf)] = 1.; del U; s.L, info = dpotrf(A, lower=0, overwrite_a=1, clean=0)
        if info: raise SystemExit('ALARM: elimination not positive at %d of %d' % (info, s.n))
    def raw(s, b): return s.D(b) if s.D else dpotrs(s.L, b, lower=0)[0]
    def __call__(s, b): return (s.raw((b.T * s.r).T).T * s.r).T
    def free(s):
        if s.D: s.D.free()
class Stage:
    """the carrying stage's matrix of twice the size, scaled, eliminated"""
    def __init__(s, M0, M1, Mq, Sq, sq, dt, nf, single=False):
        full = lambda P: (P.U[:nf, :nf] + P.sg * P.Ut.tocsr()[:nf, :nf] + sp.diags(P.d[:nf], format='csr')).tocsr(); Q = .25 * (full(Mq[0]) + full(Mq[1])); S = [(.5 * dt) * sum(full(P) for P in q) for q in Sq]; c = lambda f: f(sq[0]) * S[0] + f(sq[1]) * S[1]; m = c(lambda q: q * (1 - q))
        Z = sp.bmat([[.5 * full(M0) + c(lambda q: (1 - q) ** 2), Q + m], [m - Q, .5 * full(M1) + c(lambda q: q * q)]], format='csr'); s.r = 1 / np.sqrt(np.concatenate([M0.d[:nf], M1.d[:nf]])); Z.data *= np.repeat(s.r, np.diff(Z.indptr)) * s.r[Z.indices]; del Q, S, m; s.D = Direct(Z, 1, single)
    def __call__(s, b): return s.r * s.D(s.r * b)
def gmres(A, P, b, x0, tol=1e-11, m=150):
    r = P(b - A(x0)); be = np.linalg.norm(r); ref = np.linalg.norm(P(b)); Q = [r / be]; H = np.zeros((m + 1, m))
    if be < tol * ref: return x0, 0, be / ref
    for k in range(m):
        w = P(A(Q[k]))
        for _ in range(2):
            for i in range(k + 1): h = Q[i] @ w; H[i, k] += h; w = w - h * Q[i]
        H[k + 1, k] = np.linalg.norm(w); Q.append(w / H[k + 1, k]); e = np.zeros(k + 2); e[0] = be; y = np.linalg.lstsq(H[:k + 2, :k + 1], e, rcond=None)[0]; res = np.linalg.norm(e - H[:k + 2, :k + 1] @ y)
        if res < tol * ref: break
    return x0 + np.array(Q[:k + 1]).T @ y, k + 1, res / ref
def checks(C, A, n, x, E):
    """condition (by power steps) and load factor: greatest scaled stiffness x sum of the numbers' own energies / energy"""
    r = C.r; v = np.random.default_rng(0).normal(size=C.n); u = v.copy(); z = np.zeros(n)
    for _ in range(25): z[:C.n] = r * v; v = r * A(z)[:C.n]; lm = np.linalg.norm(v); v /= lm
    for _ in range(25): u = C.raw(u); li = np.linalg.norm(u); u /= li
    return lm * li, lm * np.sum((x / r) ** 2) / E
def run(p, save=None, state=None):
    t0 = time.time(); STILL[0] = p.get('still', 0); S = March(p); dt, ns = p['dt'], p['steps']; eps = p.get('eps', 1e-7); n, nf = S.n, S.nf; fr = np.arange(nf); tl = np.arange(nf, n); passes = p.get('passes', 2); nu = p.get('mu', 1.); lin = p.get('lin', 0)
    A = S.sums(0., 'MK'); dM, dK = A['M'].d.copy(), A['K'].d.copy(); med = np.median(dM[:nf]); dM[dM < 1e-9 * med] = med * 1e-3; dM[nf:] = 0; dK[:nf] = np.maximum(dK[:nf], 1e-3 * np.median(dK[:nf])); dK[nf:] = 0; wM, wK = eps * dM, eps * dK
    M0 = A['M']; M0.d += wM; x0 = np.zeros(n); xm = None; res = []; sq = (.5 - 12 ** -.5, .5 + 12 ** -.5)
    print(json.dumps(dict(unknowns=nf, own=S.own, knots=S.nknots, rays=S.nray, points=S.npt, groups=S.ng, fill=2 * M0.U.nnz / n / n, vol=float('%.2g' % S.vol), ray_s=round(S.t_ray, 1), sum_s=round(S.t_sum, 1), sec=round(time.time() - t0, 1))), flush=True)
    told = lambda v: np.concatenate([np.concatenate([S.d[i] * v, np.zeros(3)]) for i in range(S.nb)]); k0 = 0; tg = tc = 0.
    if state:
        z = np.load(state); x0, xm, k0 = z['x0'], z['xm'], int(z['k']); xm = None if k0 < 2 else xm; M0 = S.sums(k0 * dt, 'M')['M']; M0.d += wM
        if save and os.path.exists(save): res = json.load(open(save))['rows'][:k0]
    def end(t): A = S.sums(t + dt, 'MK'); A['M'].d += wM; K = A['K']; K.d = (K.d + wK) * nu; K.U = K.U * nu; K.Ut = K.U.T; return A['M'], K
    for k in range(k0, ns):
        ts = time.time(); S.t_ray = S.t_sum = 0.; t = k * dt; Va, Vb = told(0. if STILL[0] else V(t)), told(V(t + dt)); r1 = np.zeros(6 * S.nb); st1 = 0.; a = b1 = x0; its = []; change = 0.; tg = tc = 0.; rs = lun = lug = 0.
        if k and p.get('carry', 1):
            Mq = []; y0, y1 = x0, x0 if xm is None else 2 * x0 - xm
            for ps in range(passes):
                Sq = []; Tq = []
                for i, q in enumerate(sq):
                    if lin: S.vg = (W(t + dt) - W(t)) / dt; S.slide = W(t) + q * (W(t + dt) - W(t)) - W(t + q * dt); vt = S.vg
                    else: vt = V(t + q * dt)
                    c = y0 + q * (y1 - y0); c[tl] = told(vt); o = S.sums(t + q * dt, 'MN' if ps == 0 else 'N', c); T = S.sums(t + q * dt, 'T', c)['T'] if p.get('fault') == 'skew' else None; S.vg = None; S.slide = 0.; Sq.append(o['S']); Tq.append(T)
                    if ps == 0: o['M'].d += wM; Mq.append(o['M'])
                if ps == 0: M1, K1 = end(t)
                if ps == 0 and not pypardiso: tt = time.time(); PC = Chol([(.5, Mq[0]), (.5, Mq[1])], nf); S.cnt['chol'] += 1; tc += time.time() - tt
                def Z(a, b):
                    """the carrying stage: rows of its start and its end"""
                    A0, B0 = .5 * (M0 @ a), .5 * (M1 @ b)
                    for q, M, Sk, T in zip(sq, Mq, Sq, Tq): y = a + q * (b - a); u = M @ (b - a); w = M @ y; z = Sk @ y if T is None else Sk @ y + T @ y; A0 += .25 * ((1 - q) * u + w) + .5 * dt * (1 - q) * z; B0 += .25 * (q * u - w) + .5 * dt * q * z
                    return A0, B0
                def Zf(v): a, b = np.zeros(n), np.zeros(n); a[:nf] = v[:nf]; b[:nf] = v[nf:]; A0, B0 = Z(a, b); return np.concatenate([A0[:nf], B0[:nf]])
                def P(r): u = PC(np.stack([r[:nf] - r[nf:], r[:nf] + r[nf:]], 1)); return np.concatenate([u[:, 0], u[:, 1]])
                tt = time.time(); rh = M0 @ x0; z = np.zeros(n); z[tl] = Va; A0, B0 = Z(z, z); bb = np.concatenate([(rh - A0)[:nf], -B0[:nf]])
                if pypardiso:
                    G = Stage(M0, M1, Mq, [[q] + ([] if T is None else [T]) for q, T in zip(Sq, Tq)], sq, dt, nf, p.get('single', 0)); sol = G(bb); it = 0; S.cnt['lu'] = S.cnt.get('lu', 0) + 1; lun, lug = G.D.nnz, G.D.gb
                    if p.get('single', 0): sol, it, rs = gmres(Zf, G, bb, sol, tol=p.get('gtol', 1e-10), m=40)
                    while it < 4 and not p.get('single', 0):
                        u = G(bb - Zf(sol)); sol = sol + u; it += 1; rs = np.linalg.norm(u / G.r) / np.linalg.norm(sol / G.r)
                        if rs < 1e-9: break
                    G.D.free(); del G
                else: sol, it, rs = gmres(Zf, P, bb, np.concatenate([y0[fr], y1[fr]]))
                its.append(it); a, b_ = z.copy(), z.copy(); a[:nf] = sol[:nf]; b_[:nf] = sol[nf:]; A0, B0 = Z(a, b_); r1 = (A0 - rh + B0)[tl]; S.cnt['gm'] += it; tg += time.time() - tt
                if ps: dd = b_ - b1; change = float((dd @ (M1 @ dd) / (b_ @ (M1 @ b_))) ** .5)
                b1 = b_; y0, y1 = a, b1; assert rs < 1e-6, rs
            if not pypardiso: del PC
            o = None; del Mq, Sq; da = a - x0; st1 = .5 * da @ (M0 @ da)
        else: M1, K1 = end(t)
        if p.get('dump') == k: np.savez(p['dump_to'], b1=b1, r1=r1, k=k, x0=x0, xm=x0 if xm is None else xm)
        tt = time.time(); C = Chol([(1., M1), (dt, K1)], nf); S.cnt['chol'] += 1; tc += time.time() - tt; Cs = lambda x: M1 @ x + dt * (K1 @ x); x1 = np.zeros(n); x1[tl] = Vb; m1 = M1 @ b1
        for _ in range(2): x1[fr] += C((m1 - Cs(x1))[fr])
        r2 = (Cs(x1) - m1)[tl]
        F = (r1 + r2) / dt; loss = dt * x1 @ (K1 @ x1); E0, E1 = .5 * x0 @ (M0 @ x0), .5 * x1 @ (M1 @ x1); dd = x1 - b1; st2 = .5 * dd @ (M1 @ dd); work = r1 @ Va + r2 @ Vb; weak = .5 * wM @ (x1 * x1); pl = S.place(t + dt)
        o = dict(t=t + dt, F=F.tolist(), F1=(r1 / dt).tolist(), hold=(K1 @ x1)[tl].tolist(), E=E1 - weak, Eweak=weak, loss=loss, weakloss=dt * wK @ (x1 * x1), st1=st1, st2=st2, work=work, shut=E1 - E0 + loss + st1 + st2 - work, false=E1 - E0 + loss - work, carried=.5 * b1 @ (M1 @ b1) - E0, gap=float(pl[0, 2] - 1 if S.floor else np.linalg.norm(pl[1] - pl[0]) - 2), its=its, stage_res=rs, lu_nnz=lun, lu_gb=lug, chol_nnz=C.nnz, change=change, npt=S.npt, vol=S.vol, size=float(np.abs(x1[fr] / C.r).max()))
        if k % p.get('chk', 4) == 0 or k == ns - 1: o['cond'], kl = checks(C, Cs, n, x1[fr], x1 @ Cs(x1)); o['load'] = 1.1e-16 * kl
        C.free(); del C; o.update(sec=time.time() - ts, s_ray=S.t_ray, s_sum=S.t_sum, s_gm=tg, s_ch=tc, mem=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20); res.append(o); print(json.dumps({a: ([float('%.6g' % q) for q in b] if isinstance(b, list) else float('%.6g' % b)) for a, b in o.items()}), flush=True)
        xm, x0, M0 = x0, x1, M1; assert np.isfinite(E1)
        if save: json.dump(dict(p, unk=nf, own=S.own, knots=S.nknots, rays=S.nray, rows=res, cnt=S.cnt, visits=S.visits), open(save, "w"), default=float)
        if p.get('keep'): np.savez(p['keep'], x0=x0, xm=xm, k=k + 1)
        if p.get('wall') and time.time() - t0 > p['wall']: print('STOP: time limit, state kept', flush=True); break
    return res
if __name__ == '__main__': run(json.loads(sys.argv[1]), sys.argv[2] if len(sys.argv) > 2 else None, sys.argv[3] if len(sys.argv) > 3 and os.path.exists(sys.argv[3]) else None)
