"""The fast solver put into ANY March whose class has solve(new, A, B) (r6mv4 form 2, r6bld, seats/r7m3d): March = join.fit(March).
Nothing else changes: same matrix, ridge, unknowns and order; B may hold any loads (old flow, six motions, more).
Options are attributes: solver 'fast' / 'direct' / 'both', tol (own measure, over each load's own energy), most, how (see solver.Fast)."""
import time

import numpy as np
import scipy.sparse as sp

import solver as fs


def joint(K, R, y):
    """add to every answer the sum of all answers that takes the most energy out of its error. The push of load a on motion m is then
    wrong by (error of a) x (error of m), not by (error of a) x (size of m): in dense fluid the push is a small difference of large loads.
    Exact answers stay as they are."""
    Z = y[:, np.abs(y).max(0) > 0]
    if not Z.shape[1]:
        return y
    KZ = fs.mul(K, Z)
    G = Z.T @ KZ
    G = (G + G.T) / 2
    q = 1 / np.sqrt(np.diag(G))
    return y + Z @ (q[:, None] * np.linalg.solve(G * q[:, None] * q + 1e-13 * np.eye(len(q)), q[:, None] * (Z.T @ (R - fs.mul(K, y)))))


def fit(Base):
    class March(Base):
        solver, tol, most, how, nthread = "fast", 1e-6, 80, dict(wide=4), 4
        square = True                                              # last: the best sum of all the answers for each load (see joint)
        least = 1e-14
        before = None

        def solve(self, new, A, B):
            if self.solver == "direct":
                return super().solve(new, A, B)
            X0 = super().solve(new, A, B) if self.solver == "both" else None
            nf = new.nf
            d = A.diagonal()[:nf]
            kind = np.zeros(nf)
            edge = sorted(new.start.values()) + [nf]
            for u, v in zip(edge[:-1], edge[1:]):
                kind[u:v] = d[u:v].max(initial=0)
            use = np.nonzero(d > self.least * kind)[0]
            s = 1 / np.sqrt(d[use])
            Q = sp.diags(s) @ A[use][:, use] @ sp.diags(s)
            Q = sp.csr_matrix(Q + self.ridge * sp.diags(np.maximum(1, kind[use] / d[use])))
            self.info.update(unknowns=len(use), nnz=Q.nnz)
            fs.threads(self.nthread)
            K = fs.whole(Q)
            del Q
            R = s[:, None] * B[use]
            t = time.time()
            P = fs.Fast(new, K, use, s, **self.how)
            self.info.update(P.info, t_make=time.time() - t)
            y0 = None                                              # first guess: the last answers, number by number
            if self.before is not None and self.before[0] == nf and self.before[1].shape[1] == B.shape[1]:
                y0 = self.before[1][use] / s[:, None]
                y0[:, (R == 0).all(0)] = 0
            most = np.abs(R).max(0) > 0

            def scale(X):                                          # energy of each load's own answer, x'Ax; its own size, so no motion of a body is needed
                return np.where(most, np.maximum((X * (2 * R - fs.mul(K, X))).sum(0), 1e-300), 1.)
            t = time.time()
            y, done, H = fs.cg(P, R, scale, self.tol, self.most, X0=y0)
            if self.square:
                y = joint(K, R, y)
            P.close()
            fs.threads(1)
            X = np.zeros((nf, B.shape[1]))
            X[use] = s[:, None] * y
            self.before = (nf, X)
            self.info.update(t_solve=time.time() - t + P.info["t_patch"] + P.info["t_coarse"], took=len(H) - 1, steps=done.tolist(), measure=[float("%.1e" % v) for v in H[-1][0]])
            if (done < 0).any():
                print("SOLVER: not under the line after", self.most, "steps:", self.info["measure"], flush=True)
            if X0 is not None:                                     # both: force errors, load by load
                C = B[:, 1:]
                en = np.maximum(np.abs((C * X0[:, 1:]).sum(0)), 1e-300)
                e0 = np.r_[np.abs(B[:, 0] @ X0[:, 0]) + 1e-300, en]
                self.info["off"] = (np.abs(C.T @ (X - X0)) / np.sqrt(en[:, None] * e0[None])).max(0).tolist()
            return X
    return March
