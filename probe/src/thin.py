"""the lower side on a tree of its own that may refine to the body, for cases where it stopped.  python thin.py OUT KMAX case ..."""
import sys, json, time, resource, numpy as np, fresh, run, bnd, model as M
from fseed import SEED
run.case = fresh.case; out, K = sys.argv[1], int(sys.argv[2]); H = fresh.draw(SEED)
for c in map(int, sys.argv[3:]):
    j = H[c]; t = time.time(); r = dict(case=c, K=K); M.Scene.cells = bnd.ORIG
    try: s = M.Scene(fresh.case(j), tuple(j['pose']), {**M.OPT, **run.RULE, **j['kw']}); g = s.geom(); L, i, _ = bnd.lower(s, g, tree=bnd.tree_of(s, dict(scale=.5, K_max=K))); r.update(Lown=np.diag(bnd.world(s, L)).tolist(), RL=bnd.world(s, L).tolist(), info=i)
    except Exception as e: r['error'] = repr(e)[:200]
    r.update(wall=round(time.time() - t, 1), peak=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2)); open(out, 'a').write(json.dumps(r) + '\n'); print(c, j['kind'], j['par'], j['kw'], r.get('Lown'), r.get('error'), r['wall'], r['peak'], flush=True)
