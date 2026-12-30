"""The same solve in less memory (R7HLF): matrices not needed while the big factor is made wait on disk; no second copy of its pattern.
Not one number of the form changes: wrap(March) only changes when arrays are held."""
import os
import tempfile
import time

import numpy as np
import pypardiso
import scipy.sparse as sp


class Direct(pypardiso.PyPardisoSolver):
    """the library's solver with its column numbers shifted in place, and no copy or hash of the matrix."""

    def factorize(self, A):
        self._check_A(A)
        self.set_phase(12)
        self._call_pardiso(A, np.zeros((A.shape[0], 1)))

    def solve(self, A, b):
        self.set_phase(33)
        return self._call_pardiso(A, self._check_b(A, b))

    def _call_pardiso(self, A, b):
        if A.indices.dtype != np.int32 or not A.nnz:
            return super()._call_pardiso(A, b)

        class One:                                      # hands over the pattern already counted from one
            pass
        ix = A.indices

        class Shift(np.ndarray):
            def astype(self, *a, **k):
                return self

            def __add__(self, o):
                return self
        ix += 1
        try:
            z = One()
            z.data, z.indptr, z.indices, z.shape = A.data, A.indptr, ix.view(Shift), A.shape
            return super()._call_pardiso(z, b)
        finally:
            ix -= 1


def wrap(Base):
    class March(Base):
        def assemble(self, *a, **k):
            q = super().assemble(*a, **k)
            self.big = q[:2]
            return q

        def solve(self, new, A, B):
            nf = new.nf
            d = A.diagonal()[:nf]
            top = np.zeros(nf)
            cut = sorted(new.start.values()) + [nf]
            for u, v in zip(cut[:-1], cut[1:]):
                top[u:v] = d[u:v].max(initial=0)
            use = np.nonzero(d > 1e-14 * top)[0]
            s = 1 / np.sqrt(d[use])
            Q = A[use]
            hold = {id(z): z for z in [*self.big, A]}.values()
            os.makedirs("spill", exist_ok=True)
            back = []
            for z in hold:                              # to disk
                f = tempfile.mktemp(suffix=".npy", dir="spill")
                np.save(f, z.data)
                back.append((z, f))
                z.data = np.zeros(0)
            ix = [z.indices for z in hold]              # K and M share one pattern; it stays unless it is nobody's
            pat = {}
            for z in hold:
                a = z.indices if z.indices.base is None else z.indices.base
                if id(a) not in pat:
                    f = tempfile.mktemp(suffix=".npy", dir="spill")
                    np.save(f, z.indices)
                    pat[id(a)] = f
                back.append((z, pat[id(a)], "indices"))
            for z in hold:
                z.indices = np.zeros(0, np.int32)
            del ix, a
            if hasattr(self, "pattern_holder"):
                del self.pattern_holder
            Q = Q[:, use]
            Q.sort_indices()
            Q.data *= np.repeat(s, np.diff(Q.indptr))
            Q.data *= s[Q.indices]
            Q.data[Q.indptr[:-1]] += self.ridge * np.maximum(1, top[use] / d[use])
            t = time.time()
            ps = Direct(mtype=2)
            ps.factorize(Q)
            R = np.asfortranarray(s[:, None] * B[use])
            y = ps.solve(Q, R).reshape(len(use), -1)
            diag, QT = Q.diagonal()[:, None], Q.T
            for _ in range(self.refine):
                y = y + ps.solve(Q, np.asfortranarray(R - (Q @ y + QT @ y - diag * y))).reshape(len(use), -1)
            self.info["factor_GB"] = 8e-9 * ps.get_iparm(18)
            self.info.update(unknowns=len(use), nnz=Q.nnz, t_solve=time.time() - t)
            ps.free_memory(everything=True)
            del Q, QT, ps
            seen = {}
            for z, f, *w in back:
                if f not in seen:
                    seen[f] = np.load(f)
                    os.remove(f)
                setattr(z, w[0] if w else "data", seen[f])
            self.big = ()
            X = np.zeros((nf, B.shape[1]))
            X[use] = s[:, None] * y
            return X
    return March


def warm(Space):
    """The form makes its tables ready by asking at one point, centre + 3 x reach, and throws the answer away. When that point lies
    exactly on a wall the frozen code stops with a division by nought: here that one unused answer may fail."""
    ask = Space.scal

    def scal(self, X, *a, **k):
        try:
            return ask(self, X, *a, **k)
        except ZeroDivisionError:
            if len(X) == 1:
                return None
            raise
    Space.scal = scal
