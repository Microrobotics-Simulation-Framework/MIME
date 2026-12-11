"""int7 smoke for item (g): per rung and pose, build the default Geo (seam H2q) and the 'I' arm (named), compare R's layout and the
declared checks' records. Usage (from the engine root): python -I -B ../an/geo_g.py <out.jsonl> <rung> <pose,...>"""
import os, sys, json, time, hashlib
sys.path.insert(0, os.getcwd()); sys.path.insert(0, os.path.join(os.getcwd(), 'suite'))
import numpy as np
from engine import rt, declared
from engine.core import Geo, setup
import suite as su, fast, contract  # noqa: F401  (contract adds the 'near' pose)
out, rung_name, poses = sys.argv[1], sys.argv[2], sys.argv[3].split(',')
rung = fast.FAST_RUNGS.get(rung_name) or su.RUNGS.get(rung_name) or json.load(open('suite/rungs.json'))[rung_name]
f = open(out, 'w')
def rec(**k):
    f.write(json.dumps(k, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o)) + '\n'); f.flush()
rec(sha={p: hashlib.sha256(open(p, 'rb').read()).hexdigest() for p in ('engine/core.py', 'engine/fold.py', 'engine/declared.py')})
for pose in poses:
    G = {}
    for arm in ('H2', 'I'):
        t0 = time.time(); rt.JOB.clear(); rt.JOB.update(dict(rung, pose=pose)); declared.set_override(None)
        a, T, B_, sp3, M = setup(su.POSES[pose]); rt.EXACT[0] = True; cen = (a['xbs'][0], a['cy'], a['cz'])
        kw = {} if arm == 'H2' else dict(seam='I', override={'seam_rule': 'int7 smoke: the I arm'})
        try:
            g = Geo(a, B_, M, cen, **kw); G[arm] = g
            r = g.registry
            rec(rung=rung_name, pose=pose, arm=arm, ok=True, t=round(time.time() - t0, 1), seam=r.get('seam_rule'), floor=r.get('fold_floor'),
                skin={k: r['skin'].get(k) for k in ('value', 'ok', 'margin_bow_line', 'margin_H20_line', 'n_under', 'n_skin', 'n_judged', 'n_free_rim', 'override')},
                detJ={k: r['detJ_cells'].get(k) for k in ('value', 'det_ratio_min_inner', 'det_ratio_min_outer')}, n_folded=int(g.folded.sum()),
                n_wall=int(g.colwall.sum()), n_free=int(g.colfree.sum()), hR=g.hR)
        except declared.Breach as ex:
            rec(rung=rung_name, pose=pose, arm=arm, ok=False, breach=ex.entry, measured=ex.measured, line=ex.line, msg=str(ex)[:300])
    if len(G) == 2:
        d = np.abs(G['H2'].XR - G['I'].XR).max()
        rec(rung=rung_name, pose=pose, cmp='XR H2 - I', maxabs=float(d), equal=bool(d == 0), ok=True)
f.close()
