import numpy as np, time, json, argparse, resource, sys
import core as c3
from core import *

def peak():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20

def dot(a, b):
    return float(np.vdot(a, b))

class MG:

    def __init__(s, lev0, pdtype, nmin=2, edtype=None):
        s.L = [lev0]
        n = lev0.n
        while n > nmin:
            f = s.L[-1]
            n //= 2
            cc = np.unique(f.cells // 2, axis=0)
            A = np.empty((len(cc), 81, 81), edtype or f.dt)
            coarsen(cc, f.cid, f.Ae, TC, A)
            s.L.append(Level(n, cc, A, pdtype))
        for l in s.L[:-1]:
            l.setup_patches()
        c = s.L[-1]
        m = np.flatnonzero(c.diag.ravel() > 0)
        s.cm = m
        inv = np.full(c.diag.size, -1)
        inv[m] = np.arange(len(m))
        H = np.zeros((len(m), len(m)))
        off = np.array([[i, j, k, d] for i in range(3) for j in range(3) for k in range(3) for d in range(3)])
        for e, (i, j, k) in enumerate(c.cells):
            g = inv[np.ravel_multi_index((2 * i + 1 + off[:, 0], 2 * j + 1 + off[:, 1], 2 * k + 1 + off[:, 2], off[:, 3]), c.shape)]
            o = g >= 0
            H[np.ix_(g[o], g[o])] += c.Ae[e][np.ix_(o, o)]
        dd = 1 / np.sqrt(np.diag(H))
        s.Hc = np.linalg.inv(H * np.outer(dd, dd)) * np.outer(dd, dd)
        s.Hc = (s.Hc + s.Hc.T) / 2
        s.P = []
        for f, c in zip(s.L[:-1], s.L[1:]):
            P = np.zeros((2 * f.n + 3, 2 * c.n + 3))
            for q in range(c.n):
                P[4 * q + 1:4 * q + 4, 2 * q + 1:2 * q + 4] = W0
                P[4 * q + 3:4 * q + 6, 2 * q + 1:2 * q + 4] = W1
            s.P.append(P.astype(f.dt))
        s.nc = len(s.L[0].cells)
        s.work = 0.0

    def ax(s, P, x):
        for _ in range(3):
            x = np.moveaxis(np.tensordot(P, x, (1, 0)), 0, 2)
        return x

    def prol(s, i, x):
        return s.ax(s.P[i], x)

    def rest(s, i, r):
        return s.ax(s.P[i].T, r)

    def cycle(s, b, i=0, gamma=1, nu=1):
        if i == len(s.L) - 1:
            x = np.zeros(b.size, b.dtype)
            x[s.cm] = s.Hc @ b.ravel()[s.cm]
            return x.reshape(b.shape)
        l = s.L[i]
        b = b.astype(l.dt, copy=False)
        x = np.zeros_like(b)
        for _ in range(nu):
            smooth(l.vp, l.vi, l.verts, l.cid, l.Ae, l.Pinv, b, x, False)
        for g in range(gamma if i + 1 < len(s.L) - 1 else 1):
            r = b - l.A(x)
            s.work += len(l.cells) / s.nc
            x += s.prol(i, s.cycle(s.rest(i, r), i + 1, gamma, nu)).astype(l.dt)
        for _ in range(nu):
            smooth(l.vp, l.vi, l.verts, l.cid, l.Ae, l.Pinv, b, x, True)
        s.work += 2 * nu * (len(l.cells) * 8 * 24 / 81 + len(l.verts)) / s.nc
        return x

    def mem(s):
        return sum((l.Ae.nbytes + (l.Pinv.nbytes if hasattr(l, 'Pinv') else 0) for l in s.L)) / 2 ** 30

def cg(A, M, b, tol=1e-08, maxit=300):
    x = np.zeros_like(b)
    r = b.copy()
    z = M(r)
    p = z.copy()
    rz = dot(r, z)
    nb = np.sqrt(dot(b, b))
    al = []
    be = []
    hist = []
    for k in range(maxit):
        q = A(p)
        a = rz / dot(p, q)
        x += a * p
        r -= a * q
        al.append(a)
        hist.append(np.sqrt(dot(r, r)) / nb)
        if hist[-1] < tol:
            break
        z = M(r)
        rn = dot(r, z)
        be.append(rn / rz)
        p = z + rn / rz * p
        rz = rn
    m = len(al)
    T = np.zeros((m, m))
    for i in range(m):
        T[i, i] = 1 / al[i] + (be[i - 1] / al[i - 1] if i else 0)
        if i + 1 < m:
            T[i, i + 1] = T[i + 1, i] = np.sqrt(be[i]) / al[i]
    ev = np.linalg.eigvalsh(T)
    return (x, k + 1, ev[-1] / ev[0], hist)

def minres(A, M, b, tol=1e-08, maxit=600, log=None):
    add = lambda a, x, c, y: [a * u + c * v for u, v in zip(x, y)]
    ip = lambda x, y: sum((dot(u, v) for u, v in zip(x, y)))
    x = [np.zeros_like(u) for u in b]
    v0 = [np.zeros_like(u) for u in b]
    w0 = v0
    w1 = v0
    v1 = b
    z = M(v1)
    g = np.sqrt(ip(z, v1))
    g0 = g
    eta = g
    s0 = s1 = 0.0
    c0 = c1 = 1.0
    gold = 1.0
    hist = []
    for k in range(maxit):
        z = [u / g for u in z]
        Az = A(z)
        d = ip(Az, z)
        v2 = add(1, Az, -d / g, v1)
        v2 = add(1, v2, -g / gold, v0)
        z2 = M(v2)
        g2 = np.sqrt(max(ip(z2, v2), 0))
        a0 = c1 * d - c0 * s1 * g
        a1 = np.hypot(a0, g2)
        a2 = s1 * d + c0 * c1 * g
        a3 = s0 * g
        c2 = a0 / a1
        s2 = g2 / a1
        w2 = [(p - a3 * q - a2 * t) / a1 for p, q, t in zip(z, w0, w1)]
        x = add(1, x, c2 * eta, w2)
        eta = -s2 * eta
        hist.append(abs(eta) / g0)
        if hist[-1] < tol:
            break
        v0, v1, z = (v1, v2, z2)
        gold, g = (g, g2)
        w0, w1 = (w1, w2)
        c0, c1, s0, s1 = (c1, c2, s1, s2)
    return (x, k + 1, hist)

def pardiso(lev):
    import scipy.sparse as sp
    from pypardiso import PyPardisoSolver
    mask = lev.diag.ravel() > 0
    inv = np.cumsum(mask) - 1
    off = np.array([[i, j, k, d] for i in range(3) for j in range(3) for k in range(3) for d in range(3)])
    G = inv[np.ravel_multi_index(tuple((2 * lev.cells[:, None, a] + 1 + off[None, :, a] for a in range(3))) + (np.broadcast_to(off[None, :, 3], (len(lev.cells), 81)),), lev.shape)].astype(np.int32)
    N = int(mask.sum())
    H = sp.csr_matrix((N, N))
    for q in np.array_split(np.arange(len(G)), max(1, len(G) // 2000)):
        I = np.repeat(G[q], 81, 1).ravel()
        J = np.tile(G[q], (1, 81)).ravel()
        V = lev.Ae[q].astype(float).ravel()
        o = J >= I
        H = H + sp.coo_matrix((V[o], (I[o], J[o])), (N, N)).tocsr()
    d = 1 / np.sqrt(H.diagonal())
    D = sp.diags(d)
    H = (D @ H @ D).tocsr()
    H.sort_indices()
    ps = PyPardisoSolver(mtype=2)
    t = time.time()
    ps.factorize(H)
    tf = time.time() - t
    info = dict(N=N, nnz_upper=int(H.nnz), t_factor=tf, nnz_L=int(ps.get_iparm(18)), analysis_kb=int(ps.get_iparm(15)), perm_kb=int(ps.get_iparm(16)), factor_kb=int(ps.get_iparm(17)))
    ps.set_iparm(8, 0)

    def solve(b):
        x = np.zeros(mask.size)
        x[mask] = d * ps._call_pardiso(H, (d * b.ravel()[mask])[:, None]).ravel()
        return x.reshape(b.shape)
    ps.set_phase(33)
    return (solve, info)
