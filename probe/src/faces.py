"""faces.py: the wet parts of the leaves' faces in the first 3-D code: the flux functional of each part (made from its finer, or first, leaf) and the volume rows as their signed sums. Same points, weights and functions as the volume rows of bx.asm2."""
import numpy as np, scipy.sparse as sp
from numba import njit
import bx
from core import gauss
from fd import phis
from bx import scal, face_quad

@njit(cache=False)
def asmF(leaf, hk, org, C, R, lk, qx, qw, ownp, e, a, l, z, deg, N, ds, phi, out):
    Q = np.empty((60000, 3)); Y = np.empty(60000); S = np.empty(27); G = np.empty((27, 3)); e1 = np.empty(3); e2 = np.empty(3); x0 = np.empty(3)
    for c in range(len(leaf)):
        h = hk[c]; d = ds[c, 0]; sd = ds[c, 1]; out[c] = 0
        for i in range(3): x0[i] = org[i] + h * leaf[c, i]
        n = face_quad(d, x0[d] + h * sd, x0[(d + 1) % 3], x0[(d + 2) % 3], h, C, R, 0, qx, qw, Q, Y)
        for i in range(n):
            p1, d1, p2, d2 = phis(Q[i], C, R, phi, e1, e2); wh = 1 / (1 + lk * (p1 + p2)); scal(Q[i], x0, h, ownp[c], e[c], a[c], l[c], z[c], deg[c], N[c], S, G)
            for j in range(27):
                if ownp[c, j] < 0: out[c, 3 * j + d] += (2.0 * sd - 1) * Y[i] * wh * S[j]

def parts(S):
    """(leaf, axis, side, other leaf, area) of every wet part, the leaves as in mg.wet"""
    gx, gw = gauss(8); P = np.empty((60000, 3)); W = np.empty(60000); at = {(k,) + tuple(map(int, x)): i for i, (k, x) in enumerate(S.leaf)}; out = []; area = []; face_quad = bx.face_quad
    for i, (k, x) in enumerate(S.leaf):
        hh = S.h0 / 2.0**k; z = S.org + hh * np.array(x)
        for a in range(3):
            for sd in (0, 1):
                y = np.array(x, np.int64); y[a] += 1 if sd else -1
                for q in range(k, -1, -1):
                    j = at.get((q,) + tuple((y >> k - q).tolist()))
                    if j is not None: break
                if j is None or (q == k and not sd): continue
                n = face_quad(a, z[a] + (hh if sd else 0.0), z[(a + 1) % 3], z[(a + 2) % 3], hh, S.C, S.R, 0, gx, gw, P, W)
                if n and W[:n].sum() > 0: out.append((i, a, sd, j)); area.append(W[:n].sum())
    return np.array(out, np.int64), np.array(area)

class Roots:
    """the dense root of each leaf over its unknowns, made when asked for. get(i): that root"""
    def __init__(s, get, n): s.get, s.n = get, n
    def __len__(s): return s.n
    def __iter__(s): return (s.get(i) for i in range(s.n))

class Faces:
    """what the maps read. cols[i], get(i): unknowns and dense root of leaf i. Data and multiplier of the mean rows live on the parts, those of rows 1 to 3 on the leaves."""
    nr = 4
    def __init__(s, S, Lf, cols, get):
        X, hk, org, C, R, lk, gx, gw, hx, hw, qx, qw, ownp, ee, a, l, z, deg, N, refd, rows, phi = Lf.arg; pt, s.area = parts(S); i = pt[:, 0]; m = s.m = len(pt); nl = s.nl = len(hk); n = s.n = Lf.n; out = np.empty((m, 81))
        asmF(X[i], hk[i], org, C, R, lk, qx, qw, ownp[i], ee[i], a[i], l[i], z[i], deg[i], N[i], pt[:, 1:3].copy(), phi, out)
        r, c = np.nonzero(out); s.F = (sp.csr_matrix((out[r, c], (r, 81 * i[r] + c)), (m, 81 * nl)) @ Lf.Gact).tocsr(); s.ends = pt[:, [0, 3]]; s.F.sum_duplicates(); H = sp.csr_matrix((np.ones(sum(len(c) for c in cols)), (np.repeat(np.arange(nl), [len(c) for c in cols]), np.concatenate(cols))), (nl, n)).tocsr()
        both = (H[s.ends[:, 0]].multiply(H[s.ends[:, 1]])).tocsr(); F1 = s.F.multiply(both > 0).tocsr(); s.junk = float(abs(s.F - F1).max() / abs(s.F).max()); s.F = F1          # a function has a flux only through a face whose two leaves hold it: what quadrature leaves elsewhere is rounding
        s.F.eliminate_zeros(); s.F.sort_indices(); s.FT = s.F.T.tocsr(); s.FT.sort_indices(); s.ends = pt[:, [0, 3]]; s.axis = pt[:, 1]
        s.W = sp.csr_matrix((np.r_[np.ones(m), -np.ones(m)], (np.r_[s.ends[:, 0], s.ends[:, 1]], np.r_[np.arange(m), np.arange(m)])), (nl, m)); s.m00 = Lf.Mm[:, 0, 0].copy(); B = Lf.B.tocsr(); q = 4 * np.arange(nl); s.r0 = q; s.rm = np.setdiff1d(np.arange(4 * nl), q)
        E = sp.diags(s.m00) @ (s.W @ s.F) - B[q]; s.differ = float(abs(E).max() / abs(B[q]).max()); s.Bm = B[s.rm].tocsr(); s.BmT = s.Bm.T.tocsr(); s.own = np.zeros(n, bool)
        for u in Lf.ownu: s.own[u] = True
        s.diag = Lf.kdiag; s.di = 1 / Lf.kdiag; s.cols = cols; s.D = Roots(get, nl)

def from_sparse(K, nl):
    """cols and get from the root rows of the leaves (csr, 81 a leaf)"""
    cols = [np.unique(K.indices[K.indptr[81 * i]:K.indptr[81 * i + 81]]).astype(np.int64) for i in range(nl)]; return cols, lambda i: K[81 * i:81 * i + 81].toarray()[:, cols[i]]
