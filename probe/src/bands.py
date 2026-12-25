"""bands.py: numbers a chain-ordered factor of a run's patch needs (counted, not built). Stations = lattice slabs of the run's own level across its axis; unknowns living in one station and that station's rows are eliminated first, then the unknowns shared by two stations."""
import numpy as np
def count(l, M, S, run, axis, k):
    """l: leaf level of the solver; run: leaves; -> (chain factor, dense Y's size bound n(n - rows))"""
    e = np.array([M.of_leaf[i] for i in run]); st = np.array([int(S.leaf[i][1][axis]) >> (S.leaf[i][0] - k) for i in run]); at = dict(zip(e.tolist(), st.tolist())); w = np.zeros(l.nb, bool); w[e] = True
    cand = np.unique(np.concatenate([l.Sr.indices[l.Sr.indptr[c]:l.Sr.indptr[c + 1]] for c in e])); lo, hi = st.min(), st.max(); inn = np.zeros(hi - lo + 1, int); sh = np.zeros(hi - lo + 2, int)
    for j in cand:
        t = l.Sp.indices[l.Sp.indptr[j]:l.Sp.indptr[j + 1]]
        if not w[t].all(): continue
        z = [at[int(c)] for c in t]
        if min(z) == max(z): inn[z[0] - lo] += 1
        else: sh[max(z) - lo] += 1
    for s in st: inn[s - lo] += 4
    f = sum(i * (i + 1) // 2 + i * (sh[q] + sh[q + 1]) + sh[q] * (sh[q] + 1) // 2 + sh[q] * sh[q + 1] for q, i in enumerate(inn)); n = int(inn.sum() - 4 * len(st) + sh.sum())
    return int(f), int(n * max(n - 4 * len(st) + 1, 0))
if __name__ == '__main__':
    """bands.py CASE ...: leaf patches unchanged; tubes as dense patches and as block-tridiagonal factors; what the tubes replace"""
    import sys, rooms, runs, mg, time
    for case in sys.argv[1:]:
        t0 = time.time(); S = rooms.make(case); Lf = rooms.system(S); M = mg.MG(S, Lf, null='drop'); l = M.lev[0]; X, inf = runs.sets(S, 'tubeS')
        V = [frozenset(x.tolist()) for x in X]; own = {}
        for q, v in enumerate(V):
            for i in v: own.setdefault(i, []).append(q)
        keep = [q for q, v in enumerate(V) if not any(p != q and (v < V[p] or (v == V[p] and p < q)) for p in own[next(iter(v))])]
        back = {int(l.M.of_leaf[i]): i for i in range(len(S.leaf))}; star = sum(int(y.size) for y in l.Y); gone = 0; ng = 0
        for q, c in enumerate(l.starcells):
            s = [back[int(e)] for e in c]
            if len(s) and any(all(i in V[p] for i in s) for p in own.get(s[0], []) if p in set(keep)): gone += int(l.Y[q].size); ng += 1
        tri = dense = 0; big = []
        for q in keep:
            f, d = count(l, l.M, S, X[q], inf[q][1], inf[q][0]); tri += f; dense += d; big.append((f, len(X[q]), inf[q][2]))
        cut = int(sum(S.piv[i, 0] < (S.h0 / 2.**k)**3 * (1 - 1e-12) for i, (k, x) in enumerate(S.leaf))); allY = sum(int(y.size) for a in M.lev for y in a.Y)
        print(case, 'leaves', S.nleaf, 'cut', cut, 'n', Lf.n, 'star leaf %.3e' % star, 'star all %.3e' % allY, 'replaced', ng, 'of', len(l.starcells), '%.3e' % gone, 'tubes', len(keep), 'tri %.3e' % tri, 'dense %.3e' % dense, 'tri/leaf star %.2f' % (tri / star), 'net/all %.2f' % ((tri - gone) / allY), 'per cut leaf %.0f' % (tri / max(cut, 1)), 'largest', max(big), '%.0f s' % (time.time() - t0), flush=True)
