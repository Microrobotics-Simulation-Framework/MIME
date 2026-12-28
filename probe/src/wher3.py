"""which pieces hide energy: python wher3.py pose al eps:q2 motion [add]"""
import sys, numpy as np, lean, pts3, scipy.sparse as S_
from poses import POSES
pose, al, sp, k = sys.argv[1], float(sys.argv[2]), sys.argv[3], int(sys.argv[4]); add = int(sys.argv[5]) if len(sys.argv) > 5 else 1
c, half, R = POSES[pose]; b = lean.Box(c, half, R); m = pts3.March(lean.Room((0, 0, 0), (8, 6, 6)), b, 1., eps=float(sp.split(':')[0]), q2=float(sp.split(':')[1]), rho=al, layers=lean.lengths(1., al, 1., least=1/16), reach=3., gs=2); sp_ = m.space
K, M, r, MB, nb, sq = m.assemble(sp_); A = S_.csr_matrix(K+al*M); nf = sp_.nf; KR = A[:nf][:, nf:].toarray(); KK = A[nf:][:, nf:].toarray(); KK = KK+np.triu(KK, 1).T; Y = m.solve(sp_, A, -KR); S = KK+KR.T@Y; x = np.concatenate([Y, np.eye(6)])[:, [k]]
_, b1, n1 = m.reading(sp_, x, al, 0); _, b2, n2 = m.reading(sp_, x, al, add); cells, T, o, N, inb = m.pieces(sp_, None); P = sorted(b2); d = np.array([b2[p]-b1[p] for p in P])/S[k, k]; i = np.argsort(-abs(d)); cnt = np.bincount(o)
print(pose, 'S', S[k, k], 'points', n1, 'hidden', d.sum(), 'pieces for 90 % of it', np.searchsorted(np.cumsum(d[i]), .9*d.sum()), 'of', len(P), 'body', b.c-b.reach(), b.c+b.reach()); al_ = m.alive(sp_, [sp_.box(c) for c in cells])
for j in i[:25]: p = P[j]; print('%.4f' % d[j], np.round(T[p, :3], 3), np.round(T[p, 3:]-T[p, :3], 3), 'n', N[p], 'cell', cells[o[p]], 'pieces', cnt[o[p]], 'alive', al_[o[p]])
