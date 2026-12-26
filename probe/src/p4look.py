"""The mark by a second search. Every outline is turned into dense points with normals; which wall is near which is found from the points alone (nearest-point trees), never from the pieces.
Each point then asks for a size; a leaf of the finished tree that is larger than TOL times what is asked near it is marked.
A true cusp (two faces that meet at no angle) is marked always: there the solver's own weight loses its digits, whatever the cells."""
import numpy as np
from scipy.spatial import cKDTree
from p4geo import ends
from p4place import cellmin
TOL = 1.25


def at(p, u):
    """points, normals into the solid, curvature (+ convex) at the shares u along the outline"""
    if p[0] == 0:
        a, b = p[2:4], p[4:6]; d = (b - a) / np.hypot(*(b - a)); return a + u[:, None] * (b - a), np.tile([-d[1], d[0]], (len(u), 1)), np.zeros(len(u))
    a0, a1 = (p[5], p[6]) if p[7] > 0 else (p[6], p[5]); f = a0 + u * (a1 - a0); e = np.c_[np.cos(f), np.sin(f)]; return p[2:4] + p[4] * e, -p[7] * e, np.full(len(u), p[7] / p[4])


class Look:
    def __init__(s, curves, h, num, fine=.15, most=400000):
        rho, gam, kap, eps, s.beta = (num[k] for k in ('rho', 'gamma', 'kappa', 'eps', 'beta')); s.h = h; P = []; F = []; C = []; face = 0                       # F: face of each piece, C: corners (x, y, face before, face after)
        for L, _ in curves:
            L = [np.array(p, float) for p in L]; n = len(L); N0 = [at(p, np.array([0.]))[1][0] for p in L]; N1 = [at(p, np.array([1.]))[1][0] for p in L]; cut = [i for i in range(n) if N1[i - 1] @ N0[i] < 1 - 1e-9]
            k = cut[0] if cut else 0; L = L[k:] + L[:k]; cut = {(c - k) % n for c in cut}; f0 = face; own = []
            for i, p in enumerate(L):
                if i and i in cut: face += 1
                P.append(p); F.append(face); own.append(face)
            if cut:
                fs = sorted(set(own))
                for i, f in enumerate(fs): x = ends(L[own.index(f)])[:2]; C.append((*x, fs[i - 1], f))
            face += 1
        s.C = C; s.cusps = sum(float(at(P[F.index(g)], np.array([0.]))[1][0] @ at(P[len(F) - 1 - F[::-1].index(f)], np.array([1.]))[1][0]) < -1 + 1e-10 for _, _, f, g in C)      # tips of no angle at all; angle under 1.4e-5
        len_ = [np.hypot(*(p[4:6] - p[2:4])) if p[0] == 0 else p[4] * (p[6] - p[5]) for p in P]; F = np.array(F); st = np.zeros(len(P))                 # st: distance along its face where the piece starts
        for i in range(1, len(P)):
            if F[i] == F[i - 1]: st[i] = st[i - 1] + len_[i - 1]
        Lf = np.bincount(F, len_); U = [(np.arange(m) + .5) / m for m in [max(4, int(np.ceil(l * 16 / h))) for l in len_]]; D = [np.full(len(u), l / len(u)) for u, l in zip(U, len_)]; E = np.full(len(C), np.inf)
        for it in range(30):
            X, N, K = [np.concatenate(z) for z in zip(*[at(p, u) for p, u in zip(P, U)])]; d = np.concatenate(D); pc = np.repeat(np.arange(len(P)), [len(u) for u in U]); fc = F[pc]; pos = st[pc] + np.concatenate(U) * np.array(len_)[pc]
            sec = np.floor((np.arctan2(N[:, 1], N[:, 0]) + np.pi) / (np.pi / 6)).astype(int) % 12; near = np.full(len(X), np.inf)
            for a in range(12):                                        # nearest point of a wall that faces the other way
                I = np.flatnonzero(sec == a); J = np.flatnonzero(np.isin((sec - a) % 12, (4, 5, 6, 7, 8)))
                if len(I) and len(J): near[I] = cKDTree(X[J]).query(X[I])[0]
            for c, (x, y, f, g) in enumerate(C):
                r = np.hypot(X[:, 0] - x, X[:, 1] - y); m = (fc != f) & (fc != g); a = r[m].min() if m.any() else np.inf
                for q, o in ((f, 1), (g, 0)):                              # far end of each of its two faces
                    w = [z for z in C if (z[2] if not o else z[3]) == q]; a = min([a] + [np.hypot(z[0] - x, z[1] - y) for z in w if np.hypot(z[0] - x, z[1] - y) > 1e-12])
                E[c] = a
            lo = np.zeros(len(X)); dc = np.full(len(X), np.inf)
            for c, (x, y, f, g) in enumerate(C):
                m = (fc == f) | (fc == g); r = np.hypot(X[m, 0] - x, X[m, 1] - y); q = r < dc[m]; i = np.flatnonzero(m)[q]; dc[i] = r[q]; lo[i] = .1 * E[c] / eps
            big = d > np.maximum(fine * near, lo)
            if not big.any() or len(X) + 2 * big.sum() > most: break
            i = 0
            for k in range(len(P)):
                b = big[i:i + len(U[k])]; i += len(U[k])
                if b.any(): u, l = U[k], D[k]; w = l[b] / 3 / len_[k]; U[k] = np.r_[u[~b], np.repeat(u[b], 3) + np.tile([-1., 0, 1], b.sum()) * np.repeat(w, 3)]; D[k] = np.r_[l[~b], np.repeat(l[b] / 3, 3)]; q = np.argsort(U[k]); U[k], D[k] = U[k][q], D[k][q]
        s.rough = int((d > 1.5 * np.maximum(fine * near, lo)).sum()); T = cKDTree(X); s.X, s.N, s.n = X, N, len(X)
        def ball(Q, M, r0):
            r = np.full(len(Q), r0); j = np.full(len(Q), -1); live = np.arange(len(Q))
            for _ in range(80):
                c = Q[live] + r[live, None] * M[live]; _, i = T.query(c, k=2)
                best = np.full(len(live), np.inf); bi = np.full(len(live), -1)
                for q in (0, 1): w = X[i[:, q]] - Q[live]; a = (w * M[live]).sum(1); rr = np.hypot(*w.T); v = np.where((a > 1e-7 * rr) & (rr > 0), rr**2 / np.maximum(2 * a, 1e-300), np.inf); m = v < best; best[m] = v[m]; bi[m] = i[m, q]
                m = best < r[live] * (1 - 1e-6); r[live[m]] = best[m]; j[live[m]] = bi[m]; live = live[m]
                if not len(live): break
            return 2 * r, j
        big = 16 * h; adj = {(a, b) for _, _, a, b in C} | {(b, a) for _, _, a, b in C}; near_ = np.array([(a, b) in adj for a, b in zip(fc, fc)]); isadj = lambda a, b: np.array([(p, q) in adj for p, q in zip(a, b)], bool)
        end = np.zeros(len(X), bool)                                               # samples next to a corner
        for f in range(face): I = np.flatnonzero(fc == f); I = I[np.argsort(pos[I])]; end[I[[0, -1]]] = True
        t, j = ball(X, N, big); ok = j >= 0; f2 = np.where(ok, fc[j], -1); face_ = ok & ((N * N[j]).sum(1) < -1e-9); ad = face_ & isadj(fc, f2) & (f2 != fc); th = np.where(face_ & (~end[j] | ad), t, np.inf)
        for c, (x, y, f, g) in enumerate(C):                                     # nearer to a tip than the size the tip asks: the thickness at that distance
            r0 = E[c] / eps
            for me, other, sg in ((g, f, 1), (f, g, -1)):
                I = np.flatnonzero(fc == me); q = pos[I] if sg > 0 else Lf[me] - pos[I]; m = ad[I] & (f2[I] == other) & (q < r0)
                if m.any(): k = I[np.argmin(abs(q - r0))]; th[I[m]] = np.maximum(th[I[m]], th[k])
        th = np.minimum(th, 1 / np.maximum(abs(K), 1e-300)); s.t = th
        g, j = ball(X, -N, big); ok = j >= 0; f2 = np.where(ok, fc[j], -1); face_ = (N * N[j]).sum(1) < -1e-9
        ok &= ~end[j] & ~(isadj(fc, f2)) & ((f2 != fc) | face_); kk = abs(K + K[j]); tilt = abs(N[:, 0] * N[j][:, 1] - N[:, 1] * N[j][:, 0]); l = np.where(kk > 1e-9, np.sqrt(2 * g / np.maximum(kk, 1e-300)), np.where(tilt > 1e-9, g / np.maximum(tilt, 1e-300), np.inf))
        s.g = np.where(ok, g, np.inf); s.f = np.where(ok, np.maximum(g / gam, l / kap), np.inf); S = np.minimum(th / rho, s.f); Y = np.r_[X, np.array([c[:2] for c in C]).reshape(-1, 2)]; S = np.r_[S, E / eps]; s.why = np.r_[np.where(th / rho <= s.f, 0, 1), np.full(len(C), 2)]
        k = np.flatnonzero(S < 4 * h); k = k[np.argsort(S[k])]; s.Y, s.S, s.why = Y[k], S[k], s.why[k]

    def mark(s, leaves):
        """leaves too large; the largest ratio of a leaf to what is asked there; the place"""
        n, w, where = 0, 0., None
        for k, c in enumerate(leaves):
            if not len(c): continue
            H = s.h / 2**k; q = H / cellmin(s.Y, s.S, s.beta, c * H, H); n += int((q > TOL).sum()); i = int(q.argmax())
            if q[i] > w: w = float(q[i]); where = ((c[i] + .5) * H).tolist()
        return n + s.cusps, round(w, 3), where
