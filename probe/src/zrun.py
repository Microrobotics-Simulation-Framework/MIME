"""python zrun.py rest|path|free MODULE SEED NAMES H,H   (seed oN: the older generator with seed N). Loads for free paths come from load_SEED.json"""
import sys, os, json, gzip, time, resource, traceback, importlib, numpy as np
import genk, genold, genlead
from iface import Refused, test_rest
def plain(x):
    if isinstance(x, dict): return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (np.ndarray, np.generic)): return plain(x.tolist())
    if isinstance(x, (list, tuple)): return [plain(v) for v in x]
    return float('%.12g' % x) if isinstance(x, float) else x
kind, mod, seed, names, hs = sys.argv[1:6]; names = names.split(','); M = importlib.import_module(mod); os.makedirs('out', exist_ok=True)
S = genold.scenes(int(seed[1:]), kind != 'rest') if seed[0] == 'o' else json.load(open('free_%s.json' % seed)) if kind == 'free' else genk.scenes(int(seed), kind != 'rest')
KEEP = ('R', 'lad', 'tie', 'warn', 'marks', 'F', 'q', 'pose', 't', 'est', 'warn_each', 'tied', 'D', 'P', 'unknowns', 'leak')
for sc in S:
    if sc['name'] not in names: continue
    bare = {k: v for k, v in sc.items() if k not in ('name', 'group', 'travel', 'probe', 'least', 'tries', 'off', 'off2')}; bare.update(name='', group='', travel=0., probe=[])
    for h in map(float, hs.split(',')):
        t0 = time.time(); r = dict(code=mod, kind=kind, scene=sc['name'], h=h); off = tuple(x*h for x in sc['off'])
        try:
            if kind == 'rest': a = M.rest(bare, h=h, off=off)
            else: dt, N = genlead.steps(dict(sc, paths=[{}]))[int(os.environ.get('LEV', 1))]; r['dt'] = dt; a = M.path(bare, h=h, off=off, dt=dt, steps=N)
            r['out'] = {k: a[k] for k in KEEP if k in a}
        except Refused as e: r['refused'] = str(e)
        except Exception: r['error'] = traceback.format_exc()[-900:]
        r['sec'] = round(time.time()-t0, 1); r['peak'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024
        gzip.open('out/%s_%s_%s_h%g_l%s.json.gz' % (mod, kind, sc['name'], h, os.environ.get('LEV', '1')), 'wt').write(json.dumps(plain(r))); print(mod, kind, sc['name'], h, r['sec'], r['peak'], r.get('refused') or r.get('error') or 'ok', flush=True)
