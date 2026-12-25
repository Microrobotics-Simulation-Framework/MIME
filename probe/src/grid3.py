"""Points of a graded rule beyond the mouth of a hole or slit, means over unit cells; the scenes' slabs and the refined boxes. Room LO..HI; slab |x| < T."""
import numpy as np
LO, HI = np.array([-2.6, -2.4, -2.7]), np.array([2.7, 2.6, 2.3]); A0 = .1


def SLABS(kind, w, T):
    a, b = A0, A0 + w; S = [((-T, -9, -9), (T, a, 9)), ((-T, b, -9), (T, 9, 9))]
    return S if kind == 'slit' else S + [((-T, a, -9), (T, b, a)), ((-T, a, b), (T, b, 9))]


def boxes_of(w, T, L, org):
    """level k: four cells of level k - 1 a direction round the vertex nearest to the mouth's middle"""
    c = np.array([T, A0 + w / 2, A0 + w / 2]); R = []
    for k in range(1, L + 1): h = 2.**(1 - k); R.append((tuple(int(z) for z in np.round((c - org) / h).astype(int) - 2), 4))
    return R


def lines(lo, hi, marks, w):
    p = [lo, hi] + list(range(int(np.ceil(lo)), int(np.floor(hi)) + 1))
    for m in marks: p += [m + s * w * 2.**k for k in range(-2, 30) for s in (-1, 1) if w * 2.**k < 1.5] + [m]
    p = np.unique(np.round([z for z in p if lo <= z <= hi], 14)); return p[np.r_[True, np.diff(p) > 1e-12]]


def grid(w, T, kind, ng=3):
    a, b = A0, A0 + w; L = [lines(T, HI[0], [T], w), lines(-1., 2., [a, b], w), lines(-1., 2., [a, b] if kind == 'hole' else [], w)]; x, v = np.polynomial.legendre.leggauss(ng); P, W = [], []
    for p in L: d = np.diff(p); P.append((p[:-1, None] + d[:, None] * .5 * (x + 1)).ravel()); W.append((d[:, None] * .5 * v).ravel())
    return np.stack(np.meshgrid(*P, indexing='ij'), -1).reshape(-1, 3), np.einsum('i,j,k->ijk', *W).ravel()


def table(X, W, V):
    I = np.floor(X).astype(int); o = {}
    for c in np.unique(I, axis=0): m = (I == c).all(1); s = W[m].sum(); o[','.join(map(str, c))] = [round(float(z), 9) for z in list((W[m] @ V[m]) / s) + [np.sqrt((W[m] @ (V[m]**2).sum(1)) / s), abs(V[m]).max(), s]]
    return o
