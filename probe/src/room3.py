"""3-D room of tensor cells with any widths, each axis walled or periodic.  Velocity = w Q2 Q2 Q2 (Bernstein on each fluid interval),
w = 1 / (1 + sum of 1 / wall distance).  Star patches and edge chains for all axes; leaf level only."""
import numpy as np, scipy.linalg as sla, scipy.sparse as sp, sys, time, itertools
from lay import gauss, ber
from lay3 import Slab
np.set_printoptions(linewidth=200, precision=3)
class Room:
    def __init__(s, W, per):
        s.W = [np.array(w, float) for w in W]; s.per = per; s.n = [len(w) for w in W]; s.m = [2 * n + (0 if p else 1) for n, p in zip(s.n, per)]
        s.N = int(np.prod(s.m)) * 3; s.cells = list(itertools.product(*[range(n) for n in s.n])); s.cid = {c: k for k, c in enumerate(s.cells)}; s.assemble()
    def ix(s, g, c): return ((((g[0] % s.m[0]) if s.per[0] else g[0]) * s.m[1] + (g[1] % s.m[1] if s.per[1] else g[1])) * s.m[2] + (g[2] % s.m[2] if s.per[2] else g[2])) * 3 + c
    def assemble(s):
        nq = 8; tq, wq = gauss(nq); T = np.array([ber(t)[0] for t in tq]); Td = np.array([ber(t)[1] for t in tq]); K = np.zeros((s.N, s.N)); s.B = np.zeros((4 * len(s.cells), s.N))
        for k, c in enumerate(s.cells):
            l = [s.W[a][c[a]] for a in range(3)]; inv = np.ones((nq,) * 3); dinv = []
            for a in range(3):
                sh = [1, 1, 1]; sh[a] = nq
                if s.per[a]: dinv.append(np.zeros((nq,) * 3)); continue
                lo = s.W[a][:c[a]].sum() + l[a] * tq; hi = s.W[a][c[a] + 1:].sum() + l[a] * (1 - tq)
                inv = inv + (1 / lo + 1 / hi).reshape(sh); dinv.append(np.broadcast_to((-1 / lo ** 2 + 1 / hi ** 2).reshape(sh), (nq,) * 3))
            w = 1 / inv; qw = np.einsum('i,j,k->ijk', wq, wq, wq) * l[0] * l[1] * l[2]; g = []
            F = np.einsum('ai,bj,ck->abcijk', T, T, T)
            for a in range(3):
                M = [T, T, T]; M[a] = Td / l[a]; g.append((np.einsum('ai,bj,ck->abcijk', *M) * w[..., None, None, None] + F * (-w * w * dinv[a])[..., None, None, None]).reshape(nq ** 3, 27))
            q = qw.ravel(); G = [[(x * q[:, None]).T @ y for y in g] for x in g]; Ke = np.zeros((81, 81)); tr = G[0][0] + G[1][1] + G[2][2]
            for a in range(3):
                for b in range(3): Ke[a::3, b::3] = (tr if a == b else 0) + G[b][a]
            # rows from face fluxes and mean values, so that sums over cells close to rounding whatever the quadrature
            Be = np.zeros((4, 81)); vol = (F * w[..., None, None, None]).reshape(nq ** 3, 27)
            for a in range(3):
                Be[1 + a, a::3] -= (q / l[a]) @ vol
                oth = [x for x in range(3) if x != a]
                for sd in (0, 1):
                    pos = [s.W[x][:c[x]].sum() + l[x] * tq for x in range(3)]; lohi = []
                    f = c[a] + sd
                    if not s.per[a] and f in (0, s.n[a]): continue
                    iv = np.ones((nq, nq))
                    for x in range(3):
                        if s.per[x]: continue
                        if x == a: iv = iv + 1 / s.W[a][:f].sum() + 1 / s.W[a][f:].sum()
                        else: v = 1 / pos[x] + 1 / (s.W[x][c[x] + 1:].sum() + l[x] * (1 - tq)); iv = iv + (v[:, None] if x == oth[0] else v[None, :])
                    sh = np.einsum('ai,bj->abij', T, T) / iv[..., None, None]; e3 = np.zeros(3); e3[2 * sd] = 1
                    full = np.einsum('abij,k->abijk', sh, e3); full = np.moveaxis(full, 4, 2 + a).reshape(nq * nq, 27)
                    area = np.outer(wq, wq).ravel() * l[oth[0]] * l[oth[1]] * (1 if sd else -1); cc = {oth[0]: np.repeat(tq - .5, nq), oth[1]: np.tile(tq - .5, nq), a: np.full(nq * nq, sd - .5)}
                    Be[0, a::3] += area @ full
                    for x in range(3): Be[1 + x, a::3] += (area * cc[x]) @ full
            d = np.array([s.ix((2 * c[0] + i, 2 * c[1] + j, 2 * c[2] + h), e) for i in range(3) for j in range(3) for h in range(3) for e in range(3)])
            K[np.ix_(d, d)] += Ke; s.B[4 * k:4 * k + 4, d] += Be
        S = 1 / np.sqrt(np.diag(K)); s.K = K * S[:, None] * S; s.B = s.B * S; s.B /= np.linalg.norm(s.B, axis=1)[:, None]; s.Ks = sp.csr_matrix(s.K)
        U, sv, Vt = np.linalg.svd(s.B); s.sv = sv; s.Z = Vt[len(s.B) - 1:].T
    def sup(s, a, g):
        """cells along axis a that node g touches"""
        n = s.n[a]; q = [g // 2] if g % 2 else [g // 2 - 1, g // 2]; return [x % n for x in q] if s.per[a] else [x for x in q if 0 <= x < n]
    def stars(s):
        out = []; V = [range(n) if p else range(1, n) for n, p in zip(s.n, s.per)]
        for v in itertools.product(*V):
            cs = [set(s.sup(a, 2 * v[a])) for a in range(3)]; gs = [[g for g in range(s.m[a]) if set(s.sup(a, g)) <= cs[a]] for a in range(3)]
            C = np.array([s.ix(g, c) for g in itertools.product(*gs) for c in range(3)]); Rw = np.array([4 * s.cid[c] + r for c in itertools.product(*[sorted(x) for x in cs]) for r in range(4)])
            U, sv, Vt = np.linalg.svd(s.B[np.ix_(Rw, C)]); rk = len(Rw) - 1; Y = Vt[rk:].T; L = np.linalg.cholesky(Y.T @ s.K[np.ix_(C, C)] @ Y); out.append((C, sla.solve_triangular(L, Y.T, lower=True).T, (sv[rk - 1], sv[rk])))
        return out
    def own(s, c):
        gs = [[2 * c[a] + 1] + ([0] if c[a] == 0 and not s.per[a] else []) + ([2 * s.n[a]] if c[a] == s.n[a] - 1 and not s.per[a] else []) for a in range(3)]
        return np.array([s.ix(g, d) for g in itertools.product(*gs) for d in range(3)])
    def chains(s, normals=(0, 1, 2)):
        out = []; s.crow = 0
        for b in normals:
            for a in range(3):
                if a == b: continue
                c = 3 - a - b
                for r in (range(s.n[b]) if s.per[b] else range(1, s.n[b])):
                    for j in range(s.n[c]):
                        cols = []
                        for i in (range(s.n[a]) if s.per[a] else range(s.n[a] + 1)):
                            v = np.zeros(s.N); g = [0, 0, 0]; g[a], g[b], g[c] = 2 * i, 2 * r, 2 * j + 1; v[s.ix(g, b)] = 1; cs = []
                            for ca in s.sup(a, 2 * i):
                                q = [0, 0, 0]; q[a], q[b], q[c] = ca, r % s.n[b], j; k = 4 * s.cid[tuple(q)]; f = list(g); f[a] = 2 * ca + 1; f = s.ix(f, b); v[f] = -(s.B[k] @ v) / s.B[k, f]
                                q2 = list(q); q2[b] = (r - 1) % s.n[b]; cs += [tuple(q), tuple(q2)]
                            for cc in cs:
                                o = s.own(cc); k = 4 * s.cid[cc]; A = s.B[np.ix_(range(k + 1, k + 4), o)]; X = np.linalg.solve(s.K[np.ix_(o, o)], A.T); v[o] -= X @ np.linalg.solve(A @ X, s.B[k + 1:k + 4] @ v)
                            cols.append(v)
                        V = np.array(cols).T; s.crow = max(s.crow, abs(s.B @ V).max()); C = np.nonzero(abs(V).sum(1))[0]; V = V[C]; L = np.linalg.cholesky(V.T @ s.K[np.ix_(C, C)] @ V); out.append((C, sla.solve_triangular(L, V.T, lower=True).T, None))
        return out
    spectrum = Slab.spectrum
def run(name, W, per, es):
    for e in es:
        t0 = time.time(); s = Room([[e if x == 'e' else (100 * e if x == 'E' else x) for x in w] for w in W], per); st = s.stars(); ch = s.chains(); cz = s.chains((2,)); s.chains()
        print('%s e %.0e: unknowns %d kernel %d; global rank %.1e/%.1e; stars least kept/dropped %.1e/%.1e; chain rows %.0e' % (name, e, s.N, s.Z.shape[1], s.sv[-2], s.sv[-1], min(p[2][0] for p in st), max(p[2][1] for p in st), s.crow))
        for nm, P in (('stars', st), ('stars + chains', st + ch), ('stars + chains, z planes only', st + cz)):
            ev = s.spectrum(P); nz = ev[ev > 1e-9]; print('   %-30s zeros %d under 0.05: %d lowest %s' % (nm, (ev < 1e-9).sum(), (nz < .05).sum(), nz[:8]), flush=True)
        print('   %.0f s' % (time.time() - t0), flush=True)
CASES = {'floor layer, side walls': ([[.7, 1, 1, .8], [1] * 4, ['e', 1, .63]], (0, 1, 0)), 'floor + side layer': ([['e', 1, 1, .8], [1] * 4, ['e', 1, .63]], (0, 1, 0)),
         'floor, top, two sides': ([['e', 1, 1, 'e'], [1] * 4, ['e', 1, 'e']], (0, 1, 0)), 'corner of three layers': ([['e', 1, 1, .8], ['e', 1, 1, .7], ['e', 1, 1, .63]], (0, 0, 0)),
         'floor e, side unequal': ([['E', 1, 1, .8], [1] * 4, ['e', 1, .63]], (0, 1, 0)), 'no layer': ([[.7, 1, 1, .8], [1] * 4, [.4, 1, .63]], (0, 1, 0))}
if __name__ == '__main__':
    for k in sys.argv[1].split(','): nm = list(CASES)[int(k)]; run(nm, *CASES[nm], (1e-3, 1e-5) if int(k) < 5 else (1,))
