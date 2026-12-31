"""Split tetrahedra (12 pieces, 28 numbers): cubics with a continuous slope, written out by rule. Own code."""
import numpy as np
from itertools import combinations_with_replacement as cwr
TRI = list(cwr(range(4), 3))                      # 20 triples of a cubic on one piece
MULT = np.array([6 // np.prod([[1, 1, 2, 6][t.count(a)] for a in range(4)]) for t in TRI])
EXP = np.array([[t.count(a) for a in range(4)] for t in TRI])
EDG = [(0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)]
FAC = [(1, 2, 3), (0, 2, 3), (0, 1, 3), (0, 1, 2)]
SUB = [(a, b, 4 + l, 8) for l in range(4) for a, b in ((FAC[l][0], FAC[l][1]), (FAC[l][0], FAC[l][2]), (FAC[l][1], FAC[l][2]))]

def bern(lam, d=2):
    """values (…,20), slopes by the four weights (…,20,4), second (…,20,4,4)"""
    P = [np.ones_like(lam), lam, lam ** 2, lam ** 3]
    D1 = [0 * lam, np.ones_like(lam), 2 * lam, 3 * lam ** 2]
    D2 = [0 * lam, 0 * lam, 2 * np.ones_like(lam), 6 * lam]
    def prod(o):
        r = MULT.astype(float)
        for a in range(4):
            T = np.stack([P, D1, D2][o[a]], -1)[..., a, :]
            r = r * T[..., EXP[:, a]]
        return r
    v = prod([0] * 4)
    g = np.stack([prod([int(a == b) for b in range(4)]) for a in range(4)], -1)
    if d == 1: return v, g
    h = np.stack([np.stack([prod([int(a == b) + int(c == b) for b in range(4)]) for a in range(4)], -1) for c in range(4)], -1)
    return v, g, h

class Mesh:
    def __init__(s, X, T, off=0.):
        s.X, s.T = X, np.sort(T, 1); s.off = off
        s.nv, s.nt = len(X), len(T)
        E = np.concatenate([s.T[:, e] for e in EDG]); s.E, inv = np.unique(E, axis=0, return_inverse=True)
        s.te = inv.ravel().reshape(6, -1).T; s.ne = len(s.E)
        F = np.concatenate([s.T[:, f] for f in FAC]); s.F, inv = np.unique(F, axis=0, return_inverse=True)
        s.tf = inv.ravel().reshape(4, -1).T; s.nf = len(s.F)
        s.nd = 4 * s.nv + 2 * s.ne
        P = X[s.T]
        ar = np.stack([np.linalg.norm(np.cross(P[:, f[1]] - P[:, f[0]], P[:, f[2]] - P[:, f[0]]), axis=1) for f in FAC], 1)
        s.C = (ar[..., None] * P).sum(1) / ar.sum(1)[:, None]                       # middle of the inscribed sphere
        own = -np.ones((s.nf, 2), int)
        for l in range(4):
            for c in (0, 1):
                m = (own[s.tf[:, l], c] < 0) & ((own[s.tf[:, l], 0] != np.arange(s.nt)))
                idx = s.tf[:, l][m]; t = np.arange(s.nt)[m]
                u, k = np.unique(idx, return_index=True); own[u, c] = t[k]
        s.own = own; s.bf = own[:, 1] < 0
        FX = X[s.F]; s.FP = FX.mean(1)
        i = ~s.bf; a, b = s.C[own[i, 0]], s.C[own[i, 1]]
        n = np.cross(FX[i, 1] - FX[i, 0], FX[i, 2] - FX[i, 0]); d = b - a
        t = ((FX[i, 0] - a) * n).sum(1) / (d * n).sum(1); s.FP[i] = a + t[:, None] * d
        if off: s.FP[i] += off * (FX[i, 0] - s.FP[i])                               # planted: off the line
        e = X[s.E[:, 1]] - X[s.E[:, 0]]; s.ev = e
        k = np.argmin(np.abs(e), 1); ek = np.eye(3)[k]                              # a frame that lies in axis planes
        n1 = np.cross(e, ek); n1 /= np.linalg.norm(n1, axis=1)[:, None]
        n2 = np.cross(n1, e); n2 /= np.linalg.norm(n2, axis=1)[:, None]
        s.n1, s.n2 = n1, n2
        s.emid = X[s.E].mean(1)
        s.ld = np.concatenate([(4 * s.T[:, :, None] + np.arange(4)).reshape(-1, 16), (4 * s.nv + 2 * s.te[:, :, None] + np.arange(2)).reshape(-1, 12)], 1)
        s.build()
    def build(s):
        nt = s.nt; V = s.X[s.T]; FP = s.FP[s.tf]; C = s.C
        Q = np.concatenate([V, FP, C[:, None]], 1); s.Q = Q                          # 9 points a cell
        M = np.concatenate([np.ones((nt, 1, 4)), V.transpose(0, 2, 1)], 1); Mi = np.linalg.inv(M)
        bary = lambda p: np.einsum('tij,tj->ti', Mi, np.concatenate([np.ones((nt, 1)), p], 1))
        lamF = [bary(FP[:, l]) for l in range(4)]; mu = bary(C); s.minlam = min(np.delete(lamF[l], l, 1).min() for l in range(4))
        I = np.eye(28); c = {}
        key = lambda *a: tuple(sorted(a))
        f = lambda i: np.broadcast_to(I[4 * i], (nt, 28)); g = lambda i: I[4 * i + 1:4 * i + 4]   # (3,28)
        for i in range(4):
            for X in range(9): c[key(i, i, X)] = f(i) + (Q[:, X] - Q[:, i]) @ g(i) / 3
        for q, (i, j) in enumerate(EDG):
            ge = s.te[:, q]; e = Q[:, j] - Q[:, i]
            D = 1.5 * (f(j) - f(i)) - .25 * e @ (g(i) + g(j))
            G = s.n1[ge][:, :, None] * I[16 + 2 * q] + s.n2[ge][:, :, None] * I[17 + 2 * q] + (e / (e ** 2).sum(1)[:, None])[:, :, None] * D[:, None]
            for X in [4 + l for l in range(4) if l not in (i, j)] + [8]:
                c[key(i, j, X)] = c[key(i, i, j)] + 2 / 3 * np.einsum('tk,tkm->tm', Q[:, X] - Q[:, i], G) - .5 * (c[key(i, i, X)] - c[key(i, i, i)]) - .5 * (c[key(j, j, X)] - c[key(i, j, j)])
        for l in range(4):
            F = 4 + l; L = lamF[l]
            for i in FAC[l]: c[key(i, F, F)] = sum(L[:, [m]] * c[key(i, m, F)] for m in FAC[l])
            c[key(F, F, F)] = sum(L[:, [m]] * c[key(m, F, F)] for m in FAC[l])
            for i in FAC[l]: c[key(i, F, 8)] = sum(L[:, [m]] * c[key(i, m, 8)] for m in FAC[l])
            c[key(F, F, 8)] = sum(L[:, [m]] * c[key(m, F, 8)] for m in FAC[l])
        for i in range(4): c[key(i, 8, 8)] = sum(mu[:, [m]] * c[key(i, m, 8)] for m in range(4))
        for l in range(4): c[key(4 + l, 8, 8)] = sum(lamF[l][:, [m]] * c[key(m, 8, 8)] for m in FAC[l])
        c[(8, 8, 8)] = sum(mu[:, [m]] * c[key(m, 8, 8)] for m in range(4))
        s.B = np.stack([np.stack([c[key(*[S[a] for a in t])] for t in TRI], 1) for S in SUB], 1)   # (nt,12,20,28)
        s.SV = Q[:, np.array(SUB)]                                                    # (nt,12,4,3)
        s.vol = np.abs(np.linalg.det(s.SV[:, :, 1:] - s.SV[:, :, :1])) / 6
        A = np.concatenate([np.ones((nt, 12, 1, 4)), s.SV.transpose(0, 1, 3, 2)], 2); Ai = np.linalg.inv(A)
        s.L0, s.GL = Ai[..., 0], Ai[..., 1:]                                          # weights = L0 + GL.x
    def nodal(s, fun, grad):
        """numbers of a given function"""
        G = grad(s.X); Ge = grad(s.emid); r = np.zeros(s.nd)
        r[:4 * s.nv:4] = fun(s.X)
        for k in range(3): r[k + 1:4 * s.nv:4] = G[:, k]
        r[4 * s.nv::2] = (Ge * s.n1).sum(1); r[4 * s.nv + 1::2] = (Ge * s.n2).sum(1); return r
    def table(s, t, sub, x, h=True):
        """t,sub (np,), x (np,nq,3): values (np,nq,28), slopes (..,3), second (..,6: xx yy zz xy xz yz)"""
        lam = s.L0[t, sub][:, None] + np.einsum('pqk,pak->pqa', x, s.GL[t, sub]); B = s.B[t, sub]; GL = s.GL[t, sub]
        r = bern(lam, 2 if h else 1)
        v = r[0] @ B; g = np.einsum('pqba,pak->pqkb', r[1], GL) @ B[:, None]
        if not h: return v, g.transpose(0, 1, 3, 2)
        H = np.einsum('pqbac,pak->pqbkc', r[2], GL); H = np.einsum('pqbkc,pcl->pqklb', H, GL)
        H = H[:, :, [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]] @ B[:, None]
        return v, g.transpose(0, 1, 3, 2), H.transpose(0, 1, 3, 2)

KUHN = []
from itertools import permutations
for p in permutations(range(3)):
    a = [0, 0, 0]; t = [tuple(a)]
    for k in p: a[k] = 1; t.append(tuple(a))
    KUHN.append(t)
def boxmesh(xs, ys, zs, keep, fix, shake=0., seed=0, off=0.):
    """bricks of lines cut in six; fix[k] = planes that corners don't leave; keep(mid) picks bricks"""
    L = [np.asarray(a, float) for a in (xs, ys, zs)]; n = [len(a) for a in L]
    I = np.stack(np.meshgrid(*[np.arange(m - 1) for m in n], indexing='ij'), -1).reshape(-1, 3)
    mid = np.stack([(L[k][I[:, k]] + L[k][I[:, k] + 1]) / 2 for k in range(3)], 1); I = I[keep(mid)]
    vid = lambda J: (J[:, 0] * n[1] + J[:, 1]) * n[2] + J[:, 2]
    T = np.concatenate([np.stack([vid(I + np.array(c)) for c in t], 1) for t in KUHN])
    G = np.stack(np.meshgrid(*L, indexing='ij'), -1).reshape(-1, 3)
    if shake:
        r = np.random.default_rng(seed).uniform(-1, 1, G.shape) * shake
        J = np.stack(np.meshgrid(*[np.arange(m) for m in n], indexing='ij'), -1).reshape(-1, 3)
        for k in range(3):
            d = np.diff(L[k]); lo = np.concatenate([[1e9], d]); hi = np.concatenate([d, [1e9]])
            r[:, k] *= np.minimum(lo, hi)[J[:, k]]
            for c in list(fix[k]) + [L[k][0], L[k][-1]]: r[np.abs(G[:, k] - c) < 1e-9, k] = 0
        G = G + r
    u, inv = np.unique(T, return_inverse=True)
    return Mesh(G[u], inv.reshape(T.shape), off)
