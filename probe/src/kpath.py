"""python kpath.py SEED SCENE LEVEL VARIANT,.. [H] [PART/PARTS] [STEPS]: paths of variants, force and energies step by step"""
import sys, os, json, gzip, time, traceback, numpy as np, stepx
from var import setv, scene
import gen
from run import plain
seed, n, lev, vs = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), sys.argv[4]; H = float(sys.argv[5]) if len(sys.argv) > 5 else 1.; part = tuple(map(int, sys.argv[6].split('/'))) if len(sys.argv) > 6 else (1, 1)
sc, bare = scene(seed, n); dt, N = gen.steps(sc)[lev]; k0 = N*(part[0]-1)//part[1]; k1 = N*part[0]//part[1]; os.makedirs('out', exist_ok=True)
if len(sys.argv) > 7: k1 = min(k1, k0+int(sys.argv[7]))
for vn in vs.split(','):
    t0 = time.time(); setv(vn, bare, [k*dt for k in np.linspace(k0, k1, 17)]); r = dict(seed=seed, scene=n, lev=lev, var=vn, h=H, dt=dt, rho=sc['rho'], part=part, k0=k0)
    try: r['out'] = stepx.path(bare, H, tuple(np.array(sc['off'])*H), dt, k1-k0, k0*dt)
    except Exception: r['error'] = traceback.format_exc()[-900:]
    f = 'out/kpath_%d_%s_l%d_%s_h%g_%d.json.gz' % (seed, n, lev, vn+('_r%g' % sc['rho'] if 'DENS' in os.environ else ''), H, part[0]); gzip.open(f, 'wt').write(json.dumps(plain(r))); print(f, round(time.time()-t0), r.get('error', 'ok'), flush=True)
