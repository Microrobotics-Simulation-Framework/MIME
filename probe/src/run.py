"""run.py FORM.py scenes3/X.json [...] [cell=1] [key=value]: solve, save the work matrix as out/FORM_X_CELL_TAG.npz, compare where a reference is at hand"""
import sys, os, json, time, resource, importlib, numpy as np; import score3; from scene3 import Scene3
a = sys.argv[1:]; F = importlib.import_module(a[0][:-3]); o = dict(v.split('=', 1) for v in a[1:] if '=' in v); cells = [float(v) for v in o.pop('cell', '1').split('/')]; tag = o.pop('tag', ''); os.makedirs('out', exist_ok=True); opt = {k: float(v) for k, v in o.items()}
for f in [v for v in a[1:] if v.endswith('.json')]:
    for h in cells:
        S = Scene3(f); t = time.time()
        try:
            r = F.solve(S, 2/3 if abs(h-2/3) < .01 else h, **opt); P = np.asarray(r['P'], float); np.savez('out/%s_%s_%.2f%s.npz' % (a[0][:-3], S.name, h, tag), P=P); d = dict(scene=S.name, form=a[0], cell=h, **opt, n=r['n'], pts=r['pts'], stored=r['stored'], t_setup=r['t_setup'], t_solve=r['t_solve'], warn=r['warn'], steps=r['steps'])
            if os.path.exists('refs3/%s.npz' % S.name): z, own = score3.refer(S); d.update(score3.compare(S, P, z['P']), own=[round(v, 2) for v in own])
        except Exception as e: import traceback; traceback.print_exc(); d = dict(scene=S.name, form=a[0], cell=h, **opt, failed=repr(e)[:300])
        d.update(sec=round(time.time()-t), gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20, 1)); print(json.dumps(d), flush=True)
