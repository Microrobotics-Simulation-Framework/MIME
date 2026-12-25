"""dd.py: double-double (about 32 digits) products for sparse matrices and small blocks: error-free sums (Knuth) and products (Dekker's split), in numba without fast-math. A number is a pair (hi, lo)."""
import numpy as np, numba as nb
J = nb.njit(cache=False, fastmath=False)
@J
def ts(a, b): s = a + b; t = s - a; return s, (a - (s - t)) + (b - t)
@J
def tp(a, b):
    p = a * b; c = 134217729. * a; ah = c - (c - a); al = a - ah; c = 134217729. * b; bh = c - (c - b); bl = b - bh; return p, ((ah * bh - p) + ah * bl + al * bh) + al * bl
@J
def add(ah, al, bh, bl):
    s, e = ts(ah, bh); t, f = ts(al, bl); e += t; s, e = ts(s, e); e += f; return ts(s, e)
@J
def mul(ah, al, bh, bl): p, e = tp(ah, bh); e += ah * bl + al * bh; return ts(p, e)
@J
def _mv(ip, ix, v, X, x, Y, y):
    for i in range(len(ip) - 1):
        for j in range(ip[i], ip[i + 1]):
            c = ix[j]; a = v[j]
            for k in range(X.shape[1]): p, e = mul(a, 0., X[c, k], x[c, k]); Y[i, k], y[i, k] = add(Y[i, k], y[i, k], p, e)
@J
def _tm(A, a, B, b, C, c):
    for i in range(A.shape[0]):
        for k in range(A.shape[1]):
            for l in range(B.shape[1]): p, e = mul(A[i, k], a[i, k], B[i, l], b[i, l]); C[k, l], c[k, l] = add(C[k, l], c[k, l], p, e)
@J
def _add(A, a, B, b, C, c):
    for i in range(A.shape[0]):
        for k in range(A.shape[1]): C[i, k], c[i, k] = add(A[i, k], a[i, k], B[i, k], b[i, k])
class DD:
    """a block (n, k) of pairs"""
    def __init__(s, h, l=None): s.h = np.ascontiguousarray(np.array(h, float)); s.l = np.zeros_like(s.h) if l is None else np.ascontiguousarray(l)
    def __add__(s, o): o = o if isinstance(o, DD) else DD(o); r = DD(np.zeros_like(s.h)); _add(s.h, s.l, o.h, o.l, r.h, r.l); return r
    def __neg__(s): return DD(-s.h, -s.l)
    def __sub__(s, o): return s + (-(o if isinstance(o, DD) else DD(o)))
    @property
    def T(s): return DD(s.h.T, s.l.T)
    def f(s): return s.h + s.l
    def scale(s, t): return DD(s.h * t, s.l * t)                          # t a power of two
def mv(A, X):
    """csr matrix of doubles (taken as exact) times a block"""
    X = X if isinstance(X, DD) else DD(X); r = DD(np.zeros((A.shape[0], X.h.shape[1]))); _mv(A.indptr.astype(np.int64), A.indices.astype(np.int64), A.data, X.h, X.l, r.h, r.l); return r
def tm(X, Y):
    """X' Y"""
    X = X if isinstance(X, DD) else DD(X); Y = Y if isinstance(Y, DD) else DD(Y); r = DD(np.zeros((X.h.shape[1], Y.h.shape[1]))); _tm(X.h, X.l, Y.h, Y.l, r.h, r.l); return r
class Proj:
    """v - one (one'v) / (one'one), with the double vector one taken as exact"""
    def __init__(s, one):
        from fractions import Fraction
        s.o = DD(one[:, None]); q = tm(s.o, s.o); r = 1 / (Fraction(float(q.h[0, 0])) + Fraction(float(q.l[0, 0]))); h = float(r); s.i = (h, float(r - Fraction(h)))
    def __call__(s, X):
        X = X if isinstance(X, DD) else DD(X); c = tm(s.o, X); Z = DD(np.zeros_like(c.h)); _add(Z.h, Z.l, *_sc(c.h, c.l, *s.i), Z.h, Z.l); return X - _outer(s.o, Z)
@J
def _sc(A, a, t, u):
    C = np.zeros_like(A); c = np.zeros_like(A)
    for i in range(A.shape[0]):
        for k in range(A.shape[1]): C[i, k], c[i, k] = mul(A[i, k], a[i, k], t, u)
    return C, c
@J
def _ou(A, a, B, b, C, c):
    for i in range(A.shape[0]):
        for k in range(B.shape[1]): C[i, k], c[i, k] = mul(A[i, 0], a[i, 0], B[0, k], b[0, k])
def _outer(o, Z): r = DD(np.zeros((o.h.shape[0], Z.h.shape[1]))); _ou(o.h, o.l, Z.h, Z.l, r.h, r.l); return r
