"""why.py CASE...: where the rows' error sits at the end of the loop, and the rounding of the product B U itself"""
import sys
import numpy as np
from arm import rig, cg, Meas, nr
from disc import Disc
from graph import Graph
from levels import Solver
from loop import Sys
import dd
for name in sys.argv[1:]:
    dc = Disc(rig(name))
    dc.assemble()
    for al in (0.0, 1e4):
        dc.system(al * 4.0**dc.rig.L)
        sv = Solver(dc, lambda *a: None)
        S = Sys(sv)
        g = Graph(dc, S.B)
        G = g.pj(dc.G)
        U0 = g.start(G)
        for tag, U in (('start', U0), ('end', cg(S, dc.F, G, U0, g.read, g.pj, Meas(dc, S.l), g.T, limit=20)[0])):
            e = g.pj(S.B @ U) - G
            j = int(np.argmax(nr(e, axis=0) / nr(G, axis=0)))
            r = int(abs(e[:, j]).argmax())
            i, lf = r // 4, dc.leaves[r // 4]
            size = abs(S.B) @ abs(U[:, j])
            ex = dd.mv(S.B.tocsr(), U) - G                              # the product without rounding
            ex = ex.f()
            ex = g.pj(ex)
            c = dc.cols[i]
            print(name, 'alpha %g' % al, tag, 'motion', j, 'rows %.1e' % (nr(e[:, j]) / nr(G[:, j])), 'exact product %.1e' % (nr(ex[:, j]) / nr(G[:, j])), '| worst leaf share %.3f' % (e[r, j]**2 / (e[:, j]**2).sum()), 'row', r % 4, 'level', lf.k, 'share of cell %.1e' % (lf.vol / lf.h**3), 'box', np.round(lf.l / lf.h, 9).tolist(),
                  '| rounding bound %.1e' % (2.2e-16 * nr(size) / nr(G[:, j])), '| largest coefficient %.1e' % abs(U[:, j]).max(), 'there %.1e' % abs(U[c, j]).max(), '| smallest kept', min(x['smallest_kept'] for x in sv.stats if 'smallest_kept' in x), flush=True)
            back = nr(g.pj(S.B @ (U + g.T(-e))) - G, axis=0)[j] / nr(G[:, j])
            tr = nr(g.pj(S.B @ (U - sv.tree(e))) - G, axis=0)[j] / nr(G[:, j])
            print('    after one more pass of the graph map %.1e, of the tree %.1e' % (back, tr), flush=True)
