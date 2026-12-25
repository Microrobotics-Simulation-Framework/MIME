"""A true throat: two chambers joined only through a wet part of length l.  Rows left after
1, 2, 3 passes, the condition of the scalar system, the start's factor."""
import sys, numpy as np
from gs2d import *
print('L cx l kind | leaves dofs joined-through | cond S | rows left over largest datum after pass 1, 2, 3, 4 (mean rows; all rows) | rounding-scale measure after pass 4 | factor (root reference) | largest lam')
for L in (0, 1):
    for cx in (0.0, 0.3):
        for l in (2e-1, 5e-2, 2e-2, 5e-3, 2e-3, 5e-4):
            try:
                M = make_throat(L, l, cx)
                st = Start(M, 'J')
                D = np.vstack(M.roots) / st.dg
                cross = sum(1 for k in M.segs if k[0] == 1 and k[1] == 3 * M.U and len(M.segs[k]) == 3)
                for kind in ('forced', 'smooth', 'white'):
                    g = data(st, kind)
                    u = np.zeros(len(st.dg))
                    out = []
                    for it in range(4):
                        u = u + st.apply(g - st.Bh @ u)
                        r = st.Bh @ u - g
                        out.append('%.1e;%.1e' % (np.abs(r[st.i0]).max() / np.abs(g).max(), np.abs(r).max() / np.abs(g).max()))
                    rT = (np.abs(r) / (np.abs(st.Bh) @ np.abs(u) + np.abs(g))).max()
                    try:
                        ur, Er = reference_qr(st, g)
                        fac = '%.3f' % np.sqrt(np.sum((D @ u) ** 2) / Er)
                    except Exception as e:
                        fac = 'FAIL'
                    lam = np.zeros(M.nl)
                    from scipy.linalg import cho_solve
                    lam[st.keep] = cho_solve(st.cf, g[st.i0][st.keep] / st.sd) / st.sd
                    print('%d %.1f %.0e %s | %d %d %d | %.1e | %s | %.1e | %s | %.1e' % (L, cx, l, kind, M.nl, len(st.dg), cross, st.condS, ' '.join(out), rT, fac, np.abs(lam).max()), flush=True)
            except Exception as e:
                print('%d %.1f %.0e | FAIL %s' % (L, cx, l, repr(e)[:150]), flush=True)
