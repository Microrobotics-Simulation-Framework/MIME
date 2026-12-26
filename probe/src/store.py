"""Factor and Pool: the patch factor made 16 reflections at a time, and kept arrays laid end to end."""
import numpy as np
from slots import Echelon, Trap


class Factor(Echelon):
    """slots.EchelonLong (R of the QR of Y', in long doubles, rounded once), its reflections applied 16 at a time."""
    __slots__ = ()

    def __init__(s, Y, nb=16):
        A = np.array(Y, np.longdouble)
        n, m = A.shape
        for a in range(0, m, nb):
            e = min(a + nb, m)
            V, T = np.zeros((e - a, m - a), np.longdouble), np.zeros((e - a, e - a), np.longdouble)
            for k in range(a, e):
                i, v = k - a, A[k, k:].copy()
                d = np.sqrt(np.dot(v, v))
                if d == 0:
                    continue
                d = -d if v[0] > 0 else d
                v[0] -= d
                b = np.dot(v, v)
                if b > 0:
                    V[i, i:] = v
                    X = A[k + 1:e, k:]
                    X -= np.multiply.outer(np.dot(X, v) * (2 / b), v)
                    if i:
                        T[:i, i] = -(2 / b) * np.dot(T[:i, :i], np.dot(V[:i, i:], v))
                    T[i, i] = 2 / b
                A[k, k], A[k, k + 1:] = d, 0
            if e < n:
                B = A[e:, a:]
                B -= np.dot(np.dot(np.dot(B, V.T.copy()), T), V)
        Trap.__init__(s, A.T.astype(float))


class Pool:
    """what is kept for good, laid end to end in blocks of 512 KiB with pages of their own, so that scratch leaves no holes between."""

    def __init__(s, size=1 << 19):
        s.size, s.b = size, {}

    def __call__(s, a):
        b, at = s.b.get(a.dtype.char, (None, 0))
        if a.size * 8 > s.size:
            return a.copy(order='K')
        if b is None or at + a.size > len(b):
            b, at = np.empty(s.size // a.itemsize, a.dtype), 0
        s.b[a.dtype.char] = b, at + a.size
        out = b[at:at + a.size].reshape(a.shape, order='F')
        out[...] = a
        return out
