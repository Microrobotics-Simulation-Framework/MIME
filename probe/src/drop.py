"""drop.py OUT CASE...: the smallest pieces' loads dropped one at a time from the check ('rows_too'): is the number left still over the true error, and which test sees the drop? Numbers only."""
import json, sys, time
import numpy as np
import two, check, truth
from chk import TOL, loops_b
nr = np.linalg.norm


def main(out, *names):
    rec = []
    for name in names:
        t0 = time.time()
        P = two.code_b(name)
        T = truth.Truth(P, 4 * int(np.argmax(np.abs(P.one[::4]))))
        go, _ = loops_b(P)
        H = go()
        T.C.free()
        w = [a for a, _ in H]
        k = next((i for i, v in enumerate(w) if v < TOL), int(np.argmin(w)))
        K = check.Check(P, metric='energy', rows=True)
        size = K.en(T.U)
        c_ = np.argsort(P.share)[:16]
        rows = []
        for kk in sorted({3, k}):
            u = H[kk][1]
            e = K.en(T.err(u))
            q0 = K(u, TOL)
            for c in c_:
                q = K(u, TOL, drop_leaf=int(c))
                rows.append(dict(step=kk, share=float(P.share[c]), own_share_most=float(K.w[K.off[c]:K.off[c + 1]].max()), own_share_least=float(K.w[K.off[c]:K.off[c + 1]].min()), sum=[float(v.max()) for v in q['sum']], void=int(q['void'].sum()), void_rim=int(q['void_rim'].sum()),
                                 E=float((q['E'] / e).min()), raw=float((q['rim'] / e).min()), full=float((q0['E'] / e).min())))
        rec.append(dict(case=name, rows=rows))
        json.dump(rec, open(out, 'w'), indent=0)
        print(name, k, round(time.time() - t0))
        for r in rows:
            print('  step %d share %.0e own shares %.0e..%.0e sums' % (r['step'], r['share'], r['own_share_least'], r['own_share_most']), ['%.0e' % v for v in r['sum']], 'void', r['void'], 'rim', r['void_rim'], 'left over truth %.4g, whole %.4g' % (r['raw'], r['full']), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
