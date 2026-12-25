"""count4.py CASE...: set-up work by count (columns cubed): every star patch, against every region of the selection; and the part of both that touches a cut leaf. Leaf level and all."""
import sys, numpy as np, mg, rooms, spec4
for case in sys.argv[1:]:
    S = rooms.Room(**rooms.parse(case)); Lf = rooms.system(S); M = spec4.build(S, Lf, 'ht8'); h = S.h0 / 2.**np.array([k for k, _ in S.leaf]); cut = S.piv[:, 0] < h**3 * (1 - 1e-12)
    P = M.lev[0]; c0 = np.zeros(P.nb, bool); c0[P.M.of_leaf] = cut; c = c0; a = b = 0.
    for l, X in zip(M.lev, M.sels):
        a += sum(float(len(p))**3 for p in l.pl); r = [i for i in X.info if 'size' in i]; b += sum(float(i['size'])**3 for i in r); print(case, 'level', l.M.K, 'cut leaves', int(cut.sum()), 'of', len(cut), 'stars', len(l.pl), '%.2e' % sum(float(len(p))**3 for p in l.pl), 'regions', len(r), '%.2e' % sum(float(i['size'])**3 for i in r), 'median size', int(np.median([i['size'] for i in r])), 'grown', sum(i['grew'] > 0 for i in r), 'nsel', l.nsel, 'numbers of one', [int(np.median(np.diff(l.P.tocsc().indptr)[-l.nsel:])) if l.nsel else 0])
    print(case, 'all: stars %.2e regions %.2e ratio %.1f' % (a, b, b / a), flush=True)
    for arm in ('plain', 'h', 'ht8'):
        N = spec4.build(S, Lf, arm); g = np.random.default_rng(1); f = Lf.D.tocsr()[:Lf.nk]; x = mg.cyclec(N, f.T @ g.standard_normal((f.shape[0], 2))); print('   rows after one cycle', arm, '%.1e' % (abs(Lf.B @ x).max() / abs(abs(Lf.B) @ abs(x)).max()), 'energy %.2e' % np.linalg.norm(f @ x))
