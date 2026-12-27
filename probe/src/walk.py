"""force on bodies carried through dense fluid: python walk.py FORM CASE H K,K.. [STEPS]  (32 steps a unit of time, lattice corners number K); PLUS=1: more points in the second form"""
import sys, json, os, time, numpy as np, fresh
fm, n, h = sys.argv[1], sys.argv[2], float(sys.argv[3]); S = int(sys.argv[5]) if len(sys.argv) > 5 else 32; sc = fresh.trip(n); os.makedirs('out', exist_ok=True)
import importlib; M = importlib.import_module(dict(V='vform', Z='zpot', P='present')[fm])
if os.environ.get('PLUS') and fm == 'Z': import zpot_space; zpot_space.OPT.update(nq=14, nqo=10, nlow=9)
for k in map(int, sys.argv[4].split(',')):
    t = time.time()
    try: r = M.path(sc, h=h, off=tuple(fresh.offs(h)[k]), dt=1/32, steps=S, **(dict(count=0, tell=False) if fm == 'Z' else {})); d = dict(form=fm, case=n, h=h, k=k, plus=bool(os.environ.get('PLUS')), F=np.array(r['F']).tolist())
    except Exception as e: d = dict(form=fm, case=n, h=h, k=k, stop=repr(e)[:200])
    d['sec'] = round(time.time()-t); json.dump(d, open('out/walk_%s_%s_%g_%d.json' % (fm+'+'*bool(os.environ.get('PLUS')), n, h, k), 'w')); print(fm, n, h, k, d['sec'], d.get('stop', ''), flush=True)
