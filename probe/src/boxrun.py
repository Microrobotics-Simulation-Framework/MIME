"""boxrun.py OUTDIR KIND:I:REGION ... : boxes in a box through the frozen build 2 (files unchanged), four loads (two white body loads, two white rows), true error against the refined direct solution.
CUTS=1e-14,1e-10: the patch cut; 1e-10 runs the older loop (put-back only)."""
import json, os, resource, sys, time, traceback
import numpy as np
import gscene, levels, block
from disc import Disc
from levels import Solver
from slots import Slots, Plain
from gmap import Graph, ByRows, Settled
import graph as whole_rows
nr = lambda x: np.linalg.norm(x, axis=0)
LIMIT = int(os.environ.get('LIMIT', '60'))


def one(name, out):
    t0 = time.time()
    k, i, g = name.split(':')
    rig = gscene.rig(k, i if k in ('slot', 'two') else int(i), g)
    dc = Disc(rig)
    rec = dict(case=name, look=gscene.look(dc), leaves=len(dc.leaves), L=rig.L, smallest=min(l.vol / l.h**3 for l in dc.leaves), arms={})
    say = ''
    try:
        dc.assemble()
        rec['n'] = dc.n
        r = np.random.default_rng(1)
        levels.KCUT = 1e-14
        sv = Solver(dc, lambda *x: None)
        B, e = sv.lv[0].G, np.array([1, 1, 1e-3, 1e-3])                 # two loads mostly on the body, two mostly in the rows
        dc.F = r.standard_normal((dc.n, 4)) * np.sqrt(dc.diag)[:, None] * e
        dc.G = B @ (r.standard_normal((dc.n, 4)) / np.sqrt(dc.diag)[:, None] * e[::-1])
        dc.D0 = np.zeros((4, 4))
        P = Plain(sv)
        gs = whole_rows.Graph(dc, P.B)
        dc.G = P.G = gs.pj(dc.G)
        P.F = dc.F
        rec['sets'] = gs.nsets
        Uref, info, Eref = block.reference(dc, P, sv.lv[0], dc.pj, dc.D0)
        rec['reference'] = info
        truth = dict(Dx=P.Dx, DU=P.Dx(Uref))
        truth['size'] = nr(truth['DU'])
        for cut in (os.environ.get('CUTS', '1e-14')).split(','):
            if float(cut) != 1e-14:
                levels.KCUT = float(cut)
                P = Plain(Solver(dc, lambda *x: None))
                P.F, P.G = dc.F, dc.G
            st = Settled(ByRows(gs), P.Bx, P.BTx)
            U, H, hit, why = block.loop(P, st.T, st.read, st.M.pj, st.T, False, LIMIT, None, lift=st.T, truth=truth, mend=float(cut) == 1e-14)
            f = lambda h: [float('%.3g' % x) for x in (h['whole'], h['rows'], h.get('energy', 9), h['err'].max())]
            q = hit if hit is not None else len(H) - 1
            rec['arms'][cut] = dict(stop=hit, why=why, at=f(H[q]), errs=H[q]['err'].tolist(), H=[f(h) for h in H])
            say += ' [%s] %s true %.1e' % (cut, hit if hit is not None else why, H[q]['err'].max())
    except Exception as x:
        rec['broke'] = '%s: %s' % (type(x).__name__, str(x)[:200])
        rec['trace'] = traceback.format_exc()[-800:]
        say += ' BROKE ' + rec['broke']
    rec['seconds'], rec['peak'] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    with open(out + '/b.jsonl', 'a') as F:
        F.write(json.dumps(rec, default=float) + '\n')
    print(name, rec['look'], 'n', rec.get('n'), 'sets', rec.get('sets'), 'ref %.0e' % (rec.get('reference', {}).get('last_step') or 9), say, '%.0f s %.1f GiB' % (rec['seconds'], rec['peak']), flush=True)


if __name__ == '__main__':
    os.makedirs(sys.argv[1], exist_ok=True)
    for q in sys.argv[2:]:
        one(q, sys.argv[1])
