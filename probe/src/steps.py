"""steps.py OUT GAP ORG LISTS...: steps of conjugate iterations with patches of 2 x 2 x 2 cells one after the other (down, up) and one coarse level of 2 x 2 x 2 cells glued; cell 1; LISTS = FAR:RADIUS:NEAR. Error in the energy norm against the direct solution."""
import sys, json, time, itertools, numpy as np, scipy.linalg as sl
from pf import *
from run import LIST, place


def go(fn, gap, org, lists):
    out = {}; o = np.array([.37, .21, -.3]) if org == 'b' else np.random.default_rng(int(org)).random(3)
    for l in lists:
        far, r, near_ = l.split(':'); po = Pose(float(gap)); lats = [Lattice(1., o, at=place(po, 'far' + r)), Lattice(1., o, at=place(po, 'box' + r))]; R = Room(po, lats, [LIST[far], LIST[near_]], 5, 2.5, .3); E = R.solve(full=True); n = R.N; nc = len(R.cells); idx = {tuple(i): c for c, (_, i) in enumerate(R.cells)}; sl_ = [slice(R.off[i], R.off[i + 1]) for i in range(nc)]
        # each cell's own orthonormal functions
        T = []; X = np.zeros((n, 6))
        for i in range(nc):
            A = R.K.get((i, i)); m = R.m[i]
            if A is None: T.append(np.zeros((m, 0))); continue
            d = np.diag(A); d = np.where(d > 1e-30, 1 / np.sqrt(np.maximum(d, 1e-300)), 0); w, V = np.linalg.eigh(A * d * d[:, None]); k = w > 1e-10 * w[-1]; T.append(d[:, None] * V[:, k] / np.sqrt(w[k]))
        o2 = np.concatenate([[0], np.cumsum([t.shape[1] for t in T])]); s2 = [slice(o2[i], o2[i + 1]) for i in range(nc)]; N = o2[-1]; nbr = {i: {} for i in range(nc)}
        for (i, j), B in R.K.items(): B = T[i].T @ B @ T[j]; nbr[i][j] = B; nbr[j][i] = B.T
        f = -np.concatenate([T[i].T @ R.b[sl_[i]] for i in range(nc)]); A = lambda x: np.concatenate([sum(B @ x[s2[j]] for j, B in nbr[i].items()) if nbr[i] else x[s2[i]] for i in range(nc)])
        P = []; lo = min(idx)
        I = np.array(list(idx)); a, b = I.min(0), I.max(0)
        for q in itertools.product(*[range(a[d], b[d]) for d in range(3)]):
            g = [idx[k] for k in (tuple(np.add(q, e)) for e in itertools.product((0, 1), repeat=3)) if k in idx and o2[idx[k] + 1] > o2[idx[k]]]
            if g: M = np.block([[nbr[i].get(j, np.zeros((s2[i].stop - s2[i].start, s2[j].stop - s2[j].start))) for j in g] for i in g]); M[np.diag_indices(len(M))] += 1e-6; P.append((g, np.concatenate([np.arange(s2[i].start, s2[i].stop) for i in g]), sl.cho_factor(M.astype(np.float32))))
        # coarse: polynomial functions of a glued group, written in its cells' functions
        cols = []; kinds = R.info
        for q in {tuple(k >> 1 for k in i) for i in idx}:
            g = [idx[k] for k in (tuple(2 * np.array(q) + e) for e in itertools.product((0, 1), repeat=3)) if k in idx]; C = {}
            for i in g:
                ka, kb, nv, ns = R.info[R.of[i]]; c = np.array(R.cells[i][1]) - 2 * np.array(q) - .5          # u_cell = u_group - c
                terms = [((int(R.vt[ka + t, 0]), k), EXP[R.vt[ka + t, 1]], 3 * t + k) for t in range(nv) for k in range(3)] + [(('s', 0), EXP[R.st[kb + t]], 3 * nv + t) for t in range(ns)]; have = {(z, e): at for z, e, at in terms}
                for z, e, _ in terms:
                    v = C.setdefault((z, e), {}).setdefault(i, np.zeros(R.m[i]))                      # (u + c)^e expanded
                    for x in itertools.product(*[range(k + 1) for k in e]): v[have[z, x]] += np.prod([math.comb(e[d], x[d]) * c[d] ** (e[d] - x[d]) for d in range(3)])
            for z, vs in C.items():
                col = np.zeros(N)
                for i, v in vs.items():
                    if T[i].shape[1]: col[s2[i]] = np.linalg.lstsq(T[i], v, rcond=None)[0]
                cols.append(col)
        Z = np.array(cols).T; k = np.linalg.norm(Z, axis=0) > 1e-12; Z = Z[:, k] / np.linalg.norm(Z[:, k], axis=0); AZ = np.column_stack([A(Z[:, i:i + 200]) for i in range(0, Z.shape[1], 200)]); G = Z.T @ AZ; w, V = np.linalg.eigh((G + G.T) / 2); k = w > 1e-10 * w[-1]; V = V[:, k] / np.sqrt(w[k])

        def sweep(x, r, order):
            for g, ix, F in order:
                d = sl.cho_solve(F, r[ix].astype(np.float32)).astype(float); x[ix] += d; at = 0
                for i in g:
                    m = s2[i].stop - s2[i].start; e = d[at:at + m]; at += m
                    for j, B in nbr[i].items(): r[s2[j]] -= B.T @ e

        def prec(r):
            x = np.zeros_like(r); r = r.copy(); sweep(x, r, P); e = Z @ (V @ (V.T @ (Z.T @ r))); x += e; r -= A(e); sweep(x, r, P[::-1]); return x
        # reference by many steps; errors in the energy norm
        x = np.zeros_like(f); r = f.copy(); H = [x.copy()]; z = prec(r); p = z.copy(); rz = (r * z).sum(0); t0 = time.time()
        for it in range(90):
            q = A(p); al = rz / (p * q).sum(0); x = x + al * p; r = r - al * q; H.append(x.copy()); z = prec(r); r1 = (r * z).sum(0); p = z + r1 / rz * p; rz = r1
            if (abs(r).max(0) < 1e-13 * abs(f).max(0)).all(): break
        er = []; nx = np.sqrt((x * A(x)).sum(0))
        for h in H: d = h - x; er.append((np.sqrt(np.maximum((d * A(d)).sum(0), 0)) / nx).tolist())
        er = np.array(er); st = {t: int(max(np.argmax(er[:, j] < float(t)) for j in range(6))) for t in ('1e-4', '1e-6', '1e-8')}; F = R.E0 - x.T @ f; out[l] = dict(R=E.tolist(), F=np.diag(F).tolist(), steps=st, ran=len(H) - 1, er=er.tolist(), N=int(N), coarse=int(V.shape[1])); json.dump(out, open(fn, 'w')); print(l, 'N', N, 'coarse', V.shape[1], 'steps', st, 'ran', len(H) - 1, np.diag(E).round(3), np.diag(F).round(3), '%.0f s' % (time.time() - t0), '%.1f GB' % (peak() / 1e9), flush=True)


if __name__ == '__main__':
    import math
    go(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:])
