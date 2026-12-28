"""Flow = curl of a potential for one level box in a box room: rest and implicit steps. Dense symmetric solve.
All in units of viscosity 1. Kernel in kern.cpp, compiled on first use."""
import ctypes as ct, os, subprocess, sys, time
import numpy as np
from scipy.linalg import blas, lapack
HERE = os.path.dirname(os.path.abspath(__file__))
def lib():
    so = os.path.join(os.environ.get('KDIR', HERE), 'kern_%d.so' % os.getpid())
    subprocess.check_call(['g++', '-O3', '-march=native', '-fopenmp', '-shared', '-fPIC', '-o', so, os.path.join(HERE, 'kern.cpp')]); l = ct.CDLL(so); os.remove(so); return l
K = lib(); I64 = ct.c_int64; DB = ct.c_double
def ptr(a): return a.ctypes.data_as(ct.c_void_p)


class Set(ct.Structure):
    _fields_ = [('lo', DB * 3), ('hi', DB * 3), ('blo', DB * 3), ('bhi', DB * 3), ('c', DB * 3), ('D', DB), ('h', DB), ('nl', ct.c_int), ('copies', ct.c_int), ('L', DB * 12)]


def lengths(h, lam):
    L = [min(lam, h / 16)]
    while L[-1] * 4 < h / 2 * (1 - 1e-12): L.append(L[-1] * 4)
    return L


class Space:
    def __init__(s, room, half, c, h=1., D=3., L=(1 / 16, 1 / 4), copies=4, ext=3):
        lo, hi = (np.array(a, float) for a in room); s.lo, s.hi, s.c, s.half, s.h, s.copies = lo, hi, np.array(c, float), np.array(half, float), h, copies
        S = s.S = Set(); S.lo[:] = lo; S.hi[:] = hi; S.c[:] = s.c; S.blo[:] = s.c - s.half; S.bhi[:] = s.c + s.half; S.D = D * h; S.h = h; S.nl = len(L); S.copies = copies; S.L[:len(L)] = L; s.L = list(L)
        s.nr = np.round((hi - lo) / h).astype(np.int32) + 2; s.nb0 = np.full(3, -ext, np.int32); s.nb = np.full(3, 2 * ext + 2, np.int32); s.ext = ext
        s.NR, s.NB = int(np.prod(s.nr)), int(np.prod(s.nb)); s.kr, s.kb = 1 + len(L), (1 + len(L)) * copies; s.NF = int(np.prod(s.nr + 1)); s.offB = 3 * s.NR * s.kr; s.offF = s.offB + 3 * s.NB * s.kb; s.n = s.offF + s.NF
        s.kind = np.concatenate([np.repeat(np.arange(s.kr), 3 * s.NR), s.kr + np.repeat(np.arange(s.kb), 3 * s.NB), np.full(s.NF, s.kr + s.kb)])
        g = np.linspace(0, 1, 9); G = np.stack(np.meshgrid(g, g, g, indexing='ij'), -1).reshape(-1, 3); s.act = set(); on = np.zeros(s.n, bool); on[:s.offB] = True   # body cells its reach touches
        for i in np.ndindex(2 * ext, 2 * ext, 2 * ext):
            j = np.array(i) - ext; P = s.c + h * (j + G); P = np.ascontiguousarray(P[(np.abs(P - s.c) > s.half * (1 + 1e-9)).any(1)]); o = np.empty((len(P), 20)); P = P + 1e-6 * h * np.array([.31, .47, .59])
            if len(P): K.dists(I64(len(P)), ptr(P), ptr(np.array(S.blo[:])), ptr(np.array(S.bhi[:])), ptr(o))
            if not len(P) or o[:, 0].min() < S.D: s.act.add(tuple(j.tolist()))
        for cb in s.act:
            a = np.floor((s.c + h * np.array(cb) - lo) / h + 1e-9).astype(int); b = np.ceil((s.c + h * (np.array(cb) + 1) - lo) / h - 1e-9).astype(int)
            for cr in np.ndindex(*(b - a)):
                r = a + np.array(cr)
                if (r >= 0).all() and (r < s.nr - 2).all(): on[s.ids(r, cb)] = True
        s.on = np.flatnonzero(on); s.new = np.full(s.n, -1, np.int64); s.new[s.on] = np.arange(len(s.on)); s.N = len(s.on)

    def ids(s, cr, cb):
        def grid(c, n, p): a = [np.arange(p) + c[i] for i in range(3)]; return ((a[0][:, None, None] * n[1] + a[1][None, :, None]) * n[2] + a[2][None, None, :]).ravel()
        def three(g, N, k, off): return (off + 3 * (N * np.arange(k)[:, None, None] + g[None, :, None]) + np.arange(3)).ravel()
        o = three(grid(cr, s.nr, 3), s.NR, s.kr, 0)
        if cb is not None: o = np.concatenate([o, three(grid(np.array(cb) - s.nb0, s.nb, 3), s.NB, s.kb, s.offB), s.offF + grid(cr, s.nr + 1, 4)])
        return o.astype(np.int64)

    def flow(s, P, X, Q):
        P = np.ascontiguousarray(P, float); X = np.ascontiguousarray(X, float); Q = np.ascontiguousarray(Q, float); o = np.empty((len(P), 12)); K.flow(I64(len(P)), ptr(P), ct.byref(s.S), ptr(s.nr), ptr(s.nb0), ptr(s.nb), ptr(X), ptr(Q), ptr(o)); return o


def rule(a, b, n, rise): k = n + int(np.ceil(rise * (b - a) - 1e-9)); x, w = np.polynomial.legendre.leggauss(k); return (a + b) / 2 + (b - a) / 2 * x, (b - a) / 2 * w


def shells(h, lmin):
    o = [h / 4]
    while o[-1] > .6 * lmin: o.append(o[-1] / 4)
    return o


def blocks(sp, n, rise, old=None):
    """yield points, weights, room cell, body cell (None outside its grid)"""
    h = sp.h; sh = np.array(shells(h, sp.L[0])); eps = 1e-7 * h
    def merge(a): a = np.sort(np.array(a)); return a[np.concatenate([[True], np.diff(a) > eps])]
    ax = []
    for i in range(3):
        lo, hi, c, f = sp.lo[i], sp.hi[i], sp.c[i], [sp.c[i] - sp.half[i], sp.c[i] + sp.half[i]]
        fo = [] if old is None else [old.c[i] - old.half[i], old.c[i] + old.half[i]]
        base = merge([v for v in np.concatenate([lo + h * np.arange(sp.nr[i] - 1), c + h * np.arange(-sp.ext, sp.ext + 1), f, fo]) if lo <= v <= hi])
        room = np.concatenate([lo + sh, hi - sh]); fine = np.concatenate([[v + g * d for v in f for d in sh for g in (1, -1)], fo]); segs = []
        for a, b in zip(base[:-1], base[1:]):
            m = (a + b) / 2; cb = int(np.floor((m - c) / h)); cb = cb if -sp.ext <= cb < sp.ext else None; r = []
            for br in (room, np.concatenate([room, fine])):
                k = merge([a, b] + [v for v in br if a + eps < v < b - eps]); q = [rule(u, v, n, rise / h) for u, v in zip(k[:-1], k[1:])]; r.append((np.concatenate([x for x, _ in q]), np.concatenate([w for _, w in q])))
            segs.append((int(np.floor((m - lo) / h)), cb, f[0] < m < f[1], r))
        ax.append(segs)
    for A in ax[0]:
        for B in ax[1]:
            for C in ax[2]:
                if A[2] and B[2] and C[2]: continue
                body = (A[1], B[1], C[1]) in sp.act; q = [z[3][int(body)] for z in (A, B, C)]
                P = np.stack(np.meshgrid(*[z[0] for z in q], indexing='ij'), -1).reshape(-1, 3); W = (q[0][1][:, None, None] * q[1][1][None, :, None] * q[2][1][None, None, :]).ravel()
                yield P, W, (A[0], B[0], C[0]), (A[1], B[1], C[1]) if body else None


def assemble(sp, visc, mass, n=4, rise=4., old=None, chunk=500, log=False):
    """old: (space, X, Q) of the flow before; -> G (lower), C, R0, right side b, br, sum rho/dt |old|^2, points"""
    N = sp.N; G = np.zeros((N, N), order='F'); C = np.zeros((N, 6)); R0 = np.zeros((6, 6)); b = np.zeros(N); br = np.zeros(6); e0 = 0.; tot = 0; t = np.zeros(4)
    for P, W, cr, cb in blocks(sp, n, rise, old and old[0]):
        id = sp.new[sp.ids(cr, cb)]; m = len(id); M = m + (6 if cb is not None else 0); S = np.zeros((M, M), order='F'); r = np.zeros(M); tot += len(P)
        for i in range(0, len(P), chunk):
            p, w = np.ascontiguousarray(P[i:i + chunk]), np.ascontiguousarray(W[i:i + chunk]); t0 = time.time(); B = np.empty((8 * len(p), M), order='F'); K.block(I64(len(p)), ptr(p), ptr(w), ct.byref(sp.S), int(cb is not None), DB(visc), DB(mass), ptr(B)); t1 = time.time()
            if mass and old is not None: uo = old[0].flow(p, old[1], old[2])[:, :3]; g = np.zeros((len(p), 8)); g[:, 5:] = uo * np.sqrt(w * mass)[:, None]; r += B.T @ g.ravel(); e0 += float(np.sum(g * g))
            if not mass: B = np.asfortranarray(B.reshape(8, len(p), M, order='F')[:5].reshape(5 * len(p), M, order='F'))
            t2 = time.time(); S = blas.dsyrk(1., B, beta=1., c=S, trans=1, lower=1, overwrite_c=1); t3 = time.time(); t += (t1 - t0, t2 - t1, t3 - t2, 0)
        t0 = time.time(); K.addlow(ptr(G), I64(N), ptr(S), I64(M), I64(m), ptr(id)); b[id] += r[:m]
        if M > m: C[id] += S[m:, :m].T; q = S[m:, m:]; R0 += np.tril(q) + np.tril(q, -1).T; br += r[m:]
        t[3] += time.time() - t0
    if log: print('points', tot, 'unknowns', N, 'sec kernel, old, product, add', np.round(t, 1), flush=True)
    return G, C, R0, b, br, e0, tot


class Solver:
    def __init__(s, G, kind, ridge=1e-13):
        d = np.diagonal(G).copy(); top = np.zeros(kind.max() + 1); np.maximum.at(top, kind, d); s.d = d + ridge * top[kind]; s.ridge = ridge * top[kind]; n = len(d); G[np.arange(n), np.arange(n)] = s.d; K.upper(ptr(G), I64(n)); s.G, info = lapack.dpotrf(G, lower=1, clean=0, overwrite_a=1)
        if info: raise RuntimeError('not positive: %d' % info)
    def __call__(s, B, it=2):
        B = np.asfortranarray(B); X = lapack.dpotrs(s.G, B, lower=1)[0]; L = np.diagonal(s.G).copy(); n = len(L); i = np.arange(n)
        for _ in range(it):
            s.G[i, i] = s.d; R = B - np.column_stack([blas.dsymv(1., s.G, X[:, j], lower=0) for j in range(B.shape[1])]); s.G[i, i] = L; s.res = float(np.abs(R).max() / np.abs(B).max()); X = X + lapack.dpotrs(s.G, R, lower=1)[0]
        return X


def rest(sp, **k):
    G, C, R0, *_, tot = assemble(sp, 1., 0., **k); s = Solver(G, sp.kind[sp.on]); X = -s(C); F = np.zeros((sp.n, 6)); F[sp.on] = X; return R0 + C.T @ X, F, tot, s.res


def step(sp, old, q, rho, dt, **k):
    """-> force and torque, coefficients, R (six motions, one step from still fluid)"""
    G, C, R0, b, br, e0, tot = assemble(sp, 1., rho / dt, old=old, **k); s = Solver(G, sp.kind[sp.on]); X = s(np.column_stack([C, b])); Y = X[:, 6] - X[:, :6] @ q; F = np.zeros(sp.n); F[sp.on] = Y; return C.T @ Y + R0 @ q - br, F, R0 - C.T @ X[:, :6], tot, s.res
