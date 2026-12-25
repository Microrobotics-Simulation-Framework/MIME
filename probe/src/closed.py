"""closed.py CASE OUT h:L[:m] ...: two spheres through the second code with its first fixed rule (order 4) and with the rule that is raised until every piece closes; weight length = h."""
import sys, json, numpy as np
from geom import Rig, Body, Ellipsoid
from disc import Disc
from levels import leaf_level
from loop import Sys, Direct
from cases import CASES
from exact import Exact
from post import against
c = CASES[sys.argv[1]]; ex = Exact(c['ecc']); out = []
off, d, e = np.array(c['off']), np.array(c['d']), c['ecc']
for q in sys.argv[3:]:
    h, L, m = (float(x) for x in (q + ':3').split(':')[:3])
    for rule in ('order4', 'closed'):
        r = Rig([Body([Ellipsoid(off + e * d, 3.0)], length=3.0)], Ellipsoid(off, 7.0), off + (e + 3 + (4 - e) / 2) * d, h, int(L), m, order=4 if rule == 'order4' else None)
        dc = Disc(r); dc.assemble(); S = Sys(leaf_level(dc), dc.pj); X = Direct(S, lambda *a: None); U, p, i = X.solve(dc.F, dc.G); X.free()
        DU = S.l.Dx(U); x = dc.F.T @ U; E = dc.D0 - x - x.T + DU.T @ DU; E = (E + E.T) / 2; R = dc.D0 - x - dc.G.T @ p
        out.append(dict(case=sys.argv[1], h=h, L=L, m=m, rule=rule, n=dc.n, closure=dc.closure, residual=i['residual'], D=E.tolist(), err={k: np.asarray(v).tolist() for k, v in against(E, d, ex).items()}, react=float(np.linalg.norm(R - E) / np.linalg.norm(E))))
        print(q, rule, 'closure %.1e' % dc.closure, {k: '%.3e' % v for k, v in out[-1]['err'].items() if k != 'diag'}, flush=True)
        json.dump(out, open(sys.argv[2], 'w'))
        del dc, S, X
