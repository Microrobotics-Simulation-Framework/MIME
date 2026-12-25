"""solve3.py OUT PLACE GAP LIST WX,WY,WZ N:BETA:EPS KINDS: conjugate steps with patches of cells on one block; stored numbers of each kind."""
import sys, json, time, itertools
import numpy as np, scipy.linalg as sl
from cell3 import Scene, Block
from run3 import LIST, org, at

fn, p, gap, l, w, q, kinds = sys.argv[1:8]; gap = float(gap); w = tuple(map(int, w.split(','))); n, be, ep = q.split(':'); t0 = time.time(); RHO = 1e-10
B = Block(Scene(gap), 1., org(p), at(p, gap), LIST[l][0], vec=LIST[l][1], w=w, n=int(n), beta=float(be), eps=float(ep)); m, cells, K, b = B.m, B.cells, B.K, B.b; N = len(K); idx = {c: i for i, c in enumerate(cells)}; e0 = B.e0; del B
d = 1 / np.sqrt(np.diag(K)); K *= d; K *= d[:, None]; b = d[:, None] * b
at_ = lambda a: slice(a * m, (a + 1) * m)
for a in range(len(cells)):           # each cell's own functions orthonormal, ridge inside
    s = at_(a); L = np.linalg.cholesky(K[s, s] + RHO * np.eye(m)); K[s] = sl.solve_triangular(L, K[s], lower=True); K[:, s] = sl.solve_triangular(L, K[:, s].T, lower=True).T; b[s] = sl.solve_triangular(L, b[s], lower=True)
K = (K + K.T) / 2; K[np.diag_indices(N)] = 1 + RHO; F = sl.cho_factor(K, lower=True, check_finite=False); r = np.random.default_rng(5); R = np.c_[b, r.standard_normal((N, 2))]; X = sl.cho_solve(F, R); del F
print('built', time.time() - t0, N, flush=True)
RES = [dict(place=p, gap=gap, list=l, m=m, cells=len(cells), left=np.diag(e0 - b.T @ X[:, :3]).tolist())]
sv = {}
for name, off in (('face', (1, 0, 0)), ('face z', (0, 0, 1)), ('edge', (1, 1, 0)), ('edge z', (1, 0, 1)), ('corner', (1, 1, 1))):
    v = [np.linalg.svd(K[at_(i), at_(idx[tuple(np.add(c, off))])], compute_uv=False) for c, i in idx.items() if tuple(np.add(c, off)) in idx]
    if v: sv[name] = {'%g' % t: [int(np.median([(x > t).sum() for x in v])), int(max((x > t).sum() for x in v))] for t in (1e-1, 1e-2, 1e-3, 1e-4, 1e-6, 1e-8)}
RES.append(dict(rank_of_neighbour_blocks=sv)); print(json.dumps(sv), flush=True)


def windows(sh):
    out = []
    for c in cells:
        g = [tuple(np.add(c, o)) for o in itertools.product(*[range(k) for k in sh])]
        if all(x in idx for x in g): out.append([idx[x] for x in g])
    return out


def run(kind):
    base, _, opt = kind.partition('-'); W = {'222': [(2, 2, 2)], '221': [(2, 2, 1), (2, 1, 2), (1, 2, 2)], 'pair': [(2, 1, 1), (1, 2, 1), (1, 1, 2)], 'one': [(1, 1, 1)], 'add': [(2, 2, 2)]}[base]; P = [g for sh in W for g in windows(sh)]; st = 0; pt = []
    for g in P:
        e = np.concatenate([np.arange(a * m, (a + 1) * m) for a in g]); L = np.linalg.cholesky(K[np.ix_(e, e)]); k = len(g); full = len(e) * (len(e) + 1) // 2; num = full
        if opt == 'f4': L = L.astype(np.float32).astype(float); num = full / 2
        if opt == 'f2': L = L.astype(np.float16).astype(float); num = full / 4
        if opt[:1] == 'r':              # neighbour blocks of the triangle kept by their leading directions
            tol = float(opt[1:]); num = k * m * (m + 1) // 2 if k > 1 else full
            for i in range(k):
                for j in range(i):
                    u, s, v = np.linalg.svd(L[at_(i), at_(j)], full_matrices=False); q = int((s > tol).sum()); L[at_(i), at_(j)] = (u[:, :q] * s[:q]) @ v[:q]; num += min(2 * m * q, m * m)
        st += num; pt.append((slice(e[0], e[-1] + 1) if e[-1] - e[0] + 1 == len(e) else e, L))
    def cyc(R):
        Z = np.zeros_like(R)
        if base == 'add':
            for e, L in pt: Z[e] += sl.solve_triangular(L, sl.solve_triangular(L, R[e], lower=True, check_finite=False), lower=True, trans='T', check_finite=False)
            return Z
        R = R.copy()
        for e, L in pt + pt[::-1]:
            z = sl.solve_triangular(L, sl.solve_triangular(L, R[e], lower=True, check_finite=False), lower=True, trans='T', check_finite=False); Z[e] += z; R -= K[:, e] @ z
        return Z
    x = np.zeros_like(R); rr = R.copy(); en = lambda e: np.sqrt(np.maximum((e * (K @ e)).sum(0), 0)); E0 = en(X); z = cyc(rr); pp = z.copy(); rz = (rr * z).sum(0); hit = {}
    for it in range(1, 201):
        Kp = K @ pp; al = rz / np.maximum((pp * Kp).sum(0), 1e-300); x += al * pp; rr -= al * Kp; e = (en(x - X) / E0).max()
        for t in (1e-4, 1e-8):
            if e < t: hit.setdefault('%g' % t, it)
        if e < 1e-8 or time.time() - t0 > 2700: break
        z = cyc(rr); rn = (rr * z).sum(0); pp = z + rn / rz * pp; rz = rn
    # numbers of an inner cell: windows meeting a cell are shared by their cells
    k = len(P[0]); per = sum(1 for _ in W) * (st / len(P)); d = dict(kind=kind, patches=len(P), steps=hit, last=float(e), stored_block=st, stored_an_inner_cell=per, in_m2=per / m / m, doubles=True); RES.append(d); json.dump(RES, open(fn, 'w')); print(json.dumps(d), 't', round(time.time() - t0), flush=True)


json.dump(RES, open(fn, 'w'))
for k in kinds.split('/'): run(k)
