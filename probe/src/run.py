"""One arm: run a code on scenes, one JSON file a run. The code is a module with rest() and path() (iface.py).
python run.py MODULE rest  SEED|open NAMES|all|first|rest H,H,..   [off|off2|unit]     unit: `off` moved by whole cells (control)
python run.py MODULE path  SEED|open NAMES|all H LEVEL  [off|off2] [PART/PARTS]     LEVEL 0, 1, 2: coarse, middle, fine step
PART/PARTS cuts a long path in equal parts, each started from the steady field at its own start (the same cut for code and reference)."""
import sys, os, json, time, gzip, resource, traceback, importlib, numpy as np
import iface
from iface import Refused, points, test_rest, test_path, free
from measure import cuts


def plain(x):
    if isinstance(x, dict): return {str(k): plain(v) for k, v in x.items()}
    if isinstance(x, (np.ndarray, np.generic)): return plain(x.tolist())
    if isinstance(x, (list, tuple)): return [plain(v) for v in x]
    if isinstance(x, float): return float('%.9g' % x)
    return x


def pick(seed, names, mv):
    if seed == 'open': S = [dict(s, off=[.21, .37], off2=[.66, .08]) for s in iface.examples().values() if not mv or s['rho'] > 0]
    elif 'fx' in names: import film; return [film.one(int(seed), n) if n[:2] == 'fx' else pick(seed, n, mv)[0] for n in names.split(',')]
    else: import gen; S = gen.scenes(int(seed), mv) if names in ('all', 'first', 'rest') else [gen.one(int(seed), g, int(n[3:]), mv) for n in names.split(',') for g in gen.GROUP if g[:2] == n[:2]]
    if names == 'first': return [s for s in S if gen.first(s['name'])]
    if names == 'rest': return [s for s in S if not gen.first(s['name'])]
    if names[2] == 'r': import film; S = [dict(s, probe=s['probe']+film.inner(s)) for s in S]
    return S if names == 'all' else [s for s in S if s['name'] in names.split(',')]


def places(sc):
    """a fixed set of points for a path: 16 a unit square of the room, plus the probes; NaN inside solids is allowed"""
    s = dict(sc, solids=[]); X, c = points(s, n=4); return X


def go(mod, kind, sc, h, off, lev=0, part=(1, 1)):
    M = importlib.import_module(mod); t0 = time.time(); r = dict(code=mod, kind=kind, scene=sc['name'], group=sc['group'], h=h, off=off, lev=lev, part=part)
    bare = {k: v for k, v in sc.items() if k not in ('name', 'group', 'travel', 'probe', 'least', 'tries', 'off', 'off2')}; bare.update(name='', group='', travel=0., probe=[])
    try:
        if kind == 'rest': X = np.concatenate([points(sc)[0], cuts(sc)[0]]); a = M.rest(bare, h=h, off=tuple(off), pts=X); r['bad'] = test_rest(sc, a, X) if 'unknowns' in a else []
        else:
            import gen; dt, N = gen.steps(sc)[lev]; k0 = N*(part[0]-1)//part[1]; k1 = N*part[0]//part[1]; X = places(sc); ev = max(1, N//8)
            if part[1] > 1 and any(free(sc)): raise ValueError('a free path is not cut')
            a = M.path(bare, h=h, off=tuple(off), dt=dt, steps=k1-k0, pts=X, every=ev, t0=k0*dt); r.update(dt=dt, k0=k0, every=ev); r['bad'] = test_path(sc, a, k1-k0, X, ev) if 'unknowns' in a else []
        r['out'] = a
    except Refused as e: r['refused'] = str(e)
    except Exception: r['error'] = traceback.format_exc()[-900:]
    r['sec'] = round(time.time()-t0, 1); r['peak'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss//1024; return plain(r)


if __name__ == '__main__':
    mod, kind, seed, names = sys.argv[1:5]; os.makedirs('out', exist_ok=True); a = sys.argv[5:]
    for sc in pick(seed, names, kind == 'path'):
        if kind == 'rest': jobs = [(float(h), 0, (1, 1)) for h in a[0].split(',')]; w = a[1] if len(a) > 1 else 'off'
        else: w = a[2] if len(a) > 2 else 'off'; jobs = [(float(a[0]), int(a[1]), tuple(map(int, a[3].split('/'))) if len(a) > 3 else (1, 1))]
        for h, lev, part in jobs:
            o = [x*h+(m*h if w == 'unit' else 0) for x, m in zip(sc['off' if w == 'unit' else w], (3, -2))]; r = go(mod, kind, sc, h, o, lev, part); r['place'] = w
            f = 'out/%s_%s_%s_%s_h%g_l%d_%d.json.gz' % (mod, kind, sc['name'], w, h, lev, part[0]); gzip.open(f, 'wt').write(json.dumps(r)); print(f, 'sec', r['sec'], 'peak MiB', r['peak'], r.get('refused') or r.get('error') or r['bad'] or 'ok', flush=True)
