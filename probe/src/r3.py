import sys, runpy, json, numpy as np
import poses, mg, casetab, sysb, twist, mot, direct
k = sys.argv[1]
c = casetab.CASES[k]
OFF = np.tile(np.array(c['off'], float), (16, 1))
DIR = np.tile(np.array(c['d'], float), (16, 1))
poses.poses = lambda n=16, seed=None: (OFF, DIR)
sys.argv = ['run3.py', '0', '3', '--h', '1', '--m', '3', '--ecc', str(c['ecc']), '--do', 'ritz,sweep', '--steps', '30', '--out', 'out/r_%s_first.json' % k]
g = runpy.run_path('run3.py', run_name='__main__')
r = g['res']
o = dict(case=k, ritz_top=[max(r['ritz%d' % i]['ev']) for i in (1, 2)], ritz_low=[min(r['ritz%d' % i]['ev']) for i in (1, 2)], ritz_steps=[r['ritz%d' % i]['steps'] for i in (1, 2)], sweep_true=[x['true'] for x in r['sweep']], sweep_rows=[x['vol'] for x in r['sweep']])
json.dump(o, open('out/r_%s.json' % k, 'w'))
print(o)
