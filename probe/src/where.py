"""where.py OUT CASE...: where the unchanged loop's last iterate still errs (energy of the error leaf by leaf, against a double-double reference), and which rows the solver's own tree leaves unmet. Numbers only."""
import json, sys, time
import numpy as np
import two, check, truth
from levels import Solver
from loop import Sys
from mult import loop_all
nr = np.linalg.norm


def main(out, *names):
    rec = []
    for name in names:
        t0 = time.time()
        P = two.code_b(name)
        T = truth.Truth(P, 4 * int(np.argmax(np.abs(P.one[::4]))))
        sv = Solver(P.dc, lambda *a: None)
        S = Sys(sv)
        H, _ = loop_all(S, P.F, P.G)
        k = int(np.argmin([a['whole'] for a in H]))
        e = np.asarray(T.err(H[k]['U']), float)
        E = P.D @ e
        X = P.D @ T.U
        cell = np.repeat(np.arange(P.N), np.diff(P.at))
        q = np.array([np.bincount(cell, E[:, j]**2, P.N) for j in range(6)]).T
        x = np.array([np.bincount(cell, X[:, j]**2, P.N) for j in range(6)]).T
        j = int(np.argmax(np.sqrt(q.sum(0) / x.sum(0))))
        o = np.argsort(-q[:, j])[:6]
        c = P.cols
        g = np.random.default_rng(3).standard_normal((4 * P.N, 6))
        one = P.one
        g -= np.multiply.outer(one, one @ g)
        rem = g - P.B @ sv.tree(g)
        rem -= np.multiply.outer(one, one @ rem)
        w = nr(rem, axis=1)
        r = np.argsort(-w)[:4]
        lf = lambda i: dict(leaf=int(i), share=float(P.share[i]), level=int(P.leaf[i][0]), cut=bool(P.cut[i]), unknowns=len(c[i]), row_singular=[float(v) for v in np.linalg.svd(P.B[4 * i:4 * i + 4].toarray(), compute_uv=False)])
        v = dict(case=name, whole=H[k]['whole'], step=k, load=j, error=float(np.sqrt(q[:, j].sum() / x[:, j].sum())), top=[dict(part=float(q[i, j] / q[:, j].sum()), own=float(np.sqrt(q[i, j] / max(x[i, j], 1e-300))), touches_smallest=bool(np.intersect1d(c[i], c[int(np.argmin(P.share))]).size), **lf(i)) for i in o],
                 rows=[dict(row=int(i % 4), left=float(w[i]), **lf(i // 4)) for i in r], defect=float(nr(P.B @ e)))
        # what the solver's own operators read at the reference, rounded to doubles: is the loop's floor its operator's, or its corrections'?
        R = P.F - S.K(T.U)
        p = S.pj(sv.treeT(R))
        try:
            v['whole_at_truth'] = [float(a) for a in np.ravel(S.resid(T.U, p, S.K(T.U)))]
        except Exception as x_:
            v['whole_at_truth'] = repr(x_)[:80]
        rec.append(v)
        json.dump(rec, open(out, 'w'), indent=0, default=lambda a: a.item())
        print(name, round(time.time() - t0), 'whole %.1e true %.1e' % (v['whole'], v['error']), 'at truth', v['whole_at_truth'])
        for t in v['top']:
            print('   part %.2f own %.0e' % (t['part'], t['own']), {a: t[a] for a in ('leaf', 'share', 'level', 'cut', 'unknowns', 'touches_smallest')}, ['%.0e' % a for a in t['row_singular']])
        print('   rows left', [(t['row'], '%.0e' % t['left'], t['leaf'], '%.0e' % t['share'], ['%.0e' % a for a in t['row_singular']]) for t in v['rows']], flush=True)
        T.C.free()


if __name__ == '__main__':
    main(*sys.argv[1:])
