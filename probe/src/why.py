"""one fresh step scene with settings changed one at a time: python why.py SEED kind INDEX opt/opt/.."""
import sys, json, ast, fresh, bench, cl
s, kind, i = int(sys.argv[1]), sys.argv[2], int(sys.argv[3]); sc = fresh.rest(s, i+1, *((24., 10**(1+s % 3)) if kind == 'step' else ()))[i]; r = [bench.ref(sc, q) for q in (.6, .4)]
class A: pass
import numpy as np
print('truth, two sizes: loads', (100*(np.diag(r[0]['P'])/np.diag(r[1]['P'])-1)).round(2).tolist(), 'mix', (100*bench.worst(r[0]['P'], r[1]['P'])[[0, -1]]).round(2).tolist())
for o in sys.argv[4].split('/'):
    d = {k: ast.literal_eval(v) for k, v in (x.split('=') for x in o.split(',') if x)}; f = cl.solve(sc, d.pop('h', 1.), **d); print(o or 'S', json.dumps({k: v for k, v in bench.score(sc, f, r[1]).items()}), list(f.info.values()), flush=True)
