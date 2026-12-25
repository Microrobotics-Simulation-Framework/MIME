"""second fitted solver on a driven path: python mrun.py SEED NAME LEVEL PART/PARTS. Forces only."""
import sys, json, gzip, time, os
import gen, mine
from run import plain
seed, n, lev, pt = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]), [int(x) for x in sys.argv[4].split('/')]; sc = next(s for s in gen.scenes(seed, True) if s['name'] == n); dt, N = gen.steps(sc)[lev]; a = N*(pt[0]-1)//pt[1]; b = N*pt[0]//pt[1]
os.makedirs('out', exist_ok=True); t = time.time(); o = mine.path(sc, dt=dt, steps=b-a, t0=a*dt); r = dict(code='codem', kind='path2', scene=n, lev=lev, part=pt, dt=dt, k0=a, F=o['F'], sec=time.time()-t)
gzip.open('out/codem_path_%s_l%d_%d.json.gz' % (n, lev, pt[0]), 'wt').write(json.dumps(plain(r))); print(n, lev, pt, 'sec %.0f' % r['sec'])
