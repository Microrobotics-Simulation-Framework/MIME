"""The by-face map repeated to rounding. Data are pairs (one flux a wet part, three moments a leaf)."""
import numpy as np
from flowf import Face

nr = lambda x: np.linalg.norm(x, axis=0)


class FaceMap(Face):
    def __init__(s, Y):
        super().__init__(Y)
        s.used = 0
        s.wk = 1 / np.sqrt(Y.kd)[:, None]
        del s.big

    def start(s, d):
        """x with F x = y, Bm x = m: repeated while what is left falls to under half"""
        x = s.T(d)
        r = s.res(d, x)
        e = float(s.rows(r).max())
        s.used += 1
        while True:
            z = x + s.T(r)
            s.used += 1
            r2 = s.res(d, z)
            e2 = float(s.rows(r2).max())
            if not e2 < 0.5 * e:
                return z if e2 < e else x
            x, r, e = z, r2, e2

    def back(s, z):
        """z less the map of its own rows"""
        for _ in range(2):
            z = z - s.T((s.F @ z, s.Y.Bm @ z))
        s.used += 2
        return z

    def rest(s, f):
        """f less the rows' forces, repeated likewise"""
        p = s.Tt(f)
        r = f - s.Bt(p)
        last = np.inf
        while True:
            q = s.Tt(r)
            s.used += 1
            b = s.Bt(q)
            e = float(nr(s.wk * b).max())
            if not e < 0.5 * last:
                return r
            r, last = r - b, e

    def bytes_kept(s):
        m = lambda M: M.data.nbytes + M.indices.nbytes + M.indptr.nbytes
        fo = s.fo
        return dict(carriers=m(s.C), flux_rows=m(s.F), forest=m(fo.Z) // 2 + 8 * (3 * fo.nl + 2 * len(fo.a) + len(fo.t)), moments=m(s.Y.Bm), own=m(s.Q))
