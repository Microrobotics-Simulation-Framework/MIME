"""python sw.py key=v1,v2 ... ; every combination (off uses / for ,), 4 side by side, results in out/"""
import sys, itertools, os
from concurrent.futures import ProcessPoolExecutor
def one(kw):
    import contextlib, com; n = 'out/'+'_'.join('%s%s' % (k if k not in ('scene',) else '', v) for k, v in kw.items()).replace(',', '-')
    with open(n+'.log', 'w') as f, contextlib.redirect_stdout(f):
        try: com.run(n+'.json', kw)
        except Exception as e: import traceback; traceback.print_exc(file=f); return n+' FAILED '+repr(e)
    return n
if __name__ == '__main__':
    os.makedirs('out', exist_ok=True); K = [z.split('=') for z in sys.argv[1:]]; T = [dict(zip([k for k, _ in K], [x.replace('/', ',') for x in c])) for c in itertools.product(*[v.split(',') for _, v in K])]
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(one, T): print(r, flush=True)
