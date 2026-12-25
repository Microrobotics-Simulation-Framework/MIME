"""sc2.py CASE L: the second code: reference and the reads of the drag at the unchanged loop's iterates. Numbers only."""
import sys, os, json, time, gc, resource, numpy as np, scipy.sparse as sp
import cas, lp, truth, corr
from geom import Rig
from disc import Disc
from levels import Solver
from loop import Sys
nr = np.linalg.norm; case, L = sys.argv[1], int(sys.argv[2]); t0 = time.time(); c = cas.case(case); res = dict(case=case, L=L, room=c['inside'], code=2); os.makedirs('out', exist_ok=True)
def save(st): res['stage'] = st; res['wall'] = time.time() - t0; res['rss_gib'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20; json.dump(res, open('out/%s_L%d_reads.json' % (case, L), 'w'), default=lambda o: o.item()); print(st, '%.0f s %.2f' % (res['wall'], res['rss_gib']), flush=True)
dc = Disc(Rig(c['off'], c['d'], c['ecc'], 1., L, 3.)); dc.assemble(); sv = Solver(dc, lambda *a: None); S = Sys(sv); l = S.l; F, G, D0 = dc.F, dc.G, dc.D0; res.update(n=dc.n, leaves=len(dc.leaves), least_piece=float(min(x.vol / x.h**3 for x in dc.leaves))); save('built')
class O:
    D = staticmethod(l.Dx); Dt = staticmethod(l.Dty); cycle = staticmethod(sv.cycle); tree = staticmethod(sv.tree); treeT = staticmethod(sv.treeT)
i = np.concatenate([np.repeat(np.arange(l.off[k], l.off[k + 1]), len(q)) for k, q in enumerate(l.cols)]); j = np.concatenate([np.tile(q, len(D)) for D, q in zip(l.D, l.cols)]); D = sp.csr_matrix((np.concatenate([D.ravel() for D in l.D]), (i, j)), (l.off[-1], l.n)); D.eliminate_zeros(); del i, j
T = truth.Truth(D, S.B, F, G, D0, dc.one); C = corr.Corr(T.D, T.B, l); res['ref'] = T.refine(C); res['ref_rounds'] = len(T.log); res['drag'] = np.asarray(T.Es, float).tolist(); C.free(); del C; gc.collect(); save('reference'); print(res['ref'])
d = lp.Data(F, G, D0, S.B, S.BT, S.pj); R, H, res['reads'] = lp.reads(O, d, T); res['old'] = R; res['err_old'] = [float(nr(np.asarray(x['E'] - T.Es, float)) / T.size) for x in H]; save('done'); print(case, 'steps', R['count8'], R['count10'], 'floor', R['floor'], 'worst', {q: min(x[q][0] for x in res['reads']) for q in ('old', 'new', 'turned', 'rep1', 'rep2')})
