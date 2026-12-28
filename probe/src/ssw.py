"""python ssw.py key=v,key=v .. : each argument one soft run (values with / for ,), 4 side by side"""
import sys, os, contextlib
from concurrent.futures import ProcessPoolExecutor
def one(z):
    import soft; kw = {k: v.replace('/', ',') for k, v in (y.split('=') for y in z.split(','))}; n = 'out/'+z.replace(',', '_').replace('=', '').replace('/', '-')
    with open(n+'.log', 'w') as f, contextlib.redirect_stdout(f):
        try: soft.main(n+'.json', kw)
        except Exception as e: import traceback; traceback.print_exc(file=f); return n+' FAILED '+repr(e)
    return n
if __name__ == '__main__':
    os.makedirs('out', exist_ok=True)
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(one, sys.argv[1:]): print(r, flush=True)
