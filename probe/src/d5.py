"""d5.py out.jsonl form spec ...: at iterates 4 and 12: E over truth of the form, where eta sits, the size of the rim unknowns, the residual of the mixed system, and the same minimum by a dense orthogonal factorisation of Q cor F (columns scaled)"""
import sys, time, numpy as np, scipy.sparse as sp, scipy.linalg as sl, score, bound3, bound4
from score import *
form = sys.argv[2]; mk = (bound3.Bound3 if form[0] == 'm' else bound4.Bound4).make(int(form[1:]))
for a in sys.argv[3:]:
    k, kw, m = spec(a); C = cases.build(k, **kw); B = mk(C.S); S = C.S; T = Truth(S, it=5); X = []; cases.iterate(C, lambda j, x: (X.append(x.copy()), j >= 12)[1], 13, Bound(S)); c0 = int(np.argmin(S.area)); cs = np.cumsum([0] + B.dims)
    Cm = (sp.diags(B.w1[:, 0]) @ B.F - sp.diags(B.w[:, 0]) @ (B.others @ B.F)).tocsc()[:, B.mk]; A = (B.Q @ Cm).toarray(); cn = np.sqrt((A * A).sum(0)); A1 = A / cn; Qr, Rr = sl.qr(A1, mode='economic'); sv = np.linalg.svd(Rr, compute_uv=False)
    print(a, form, 'leaves', S.N, 'tiny leaf', c0, 'piece', S.area[c0], 'its energies', np.sort(B.s[cs[c0]:cs[c0 + 1]])[:7], 'rim forces of the tiny leaf', getattr(B, 'nrim', [B.NS] * S.N)[c0], 'A', A.shape, 'scaled sv', sv[0], sv[-4:], 'col norms', cn.min(), cn.max())
    for j in (4, 12):
        x = X[j]; e = T.en(x - T.x); r, t, p = B.loads(B.residual(x)[1]); y, mu = B.last; a0 = B.w * r[S.idx]; rhs = np.vstack([B.Qh @ a0, np.zeros((B.nm, a0.shape[1]))]); zz = np.vstack([y, mu[B.mk] * B.cn[:, None]]); res = np.abs(B.KKT @ zz - rhs).max() / np.abs(rhs).max()
        l2 = lambda v: np.sqrt((v * v).sum(0)); q = B.Q @ t; per = np.add.reduceat((q ** 2).sum(1), cs[:-1]); i = np.argsort(-per)[:3]; q0 = B.Q @ a0; z = -sl.solve_triangular(Rr, Qr.T @ q0)
        for _ in range(2): z = z - sl.solve_triangular(Rr, Qr.T @ (q0 + A1 @ z))
        mq = z / cn[:, None]; tq = a0 + Cm @ mq; tq2 = tq - B.w * (B.scatter @ tq - r)[S.idx]
        print('  step', j, 'form: E/e', l2(q) / e, 'by s y', l2(B.s[:, None] * y) / e, 'kkt residual %.1e' % res, 'mu max %.2e (scaled %.2e)' % (np.abs(mu).max(), np.abs(zz[B.nq:]).max()), 'top leaves', i, (per[i] / per.sum()).round(4), 'pieces', S.area[i], '| dense QR: E/e', l2(B.Q @ tq) / e, 'after hand-back', l2(B.Q @ tq2) / e, 'as predicted by QR', l2(q0 + A1 @ z) / e, 'mu max %.2e' % np.abs(mq).max(), 'sum %.1e' % (l2(B.scatter @ tq - r) / l2(r)).max(), flush=True)
        qc = q[cs[c0]:cs[c0 + 1], 0]; print('     tiny leaf: Q t by energy direction (stiff to soft)', qc, '\n     Qh t', (B.Qh @ t)[cs[c0]:cs[c0 + 1], 0], '\n     s', B.s[cs[c0]:cs[c0 + 1]], flush=True)
