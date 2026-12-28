"""python sfr.py key=v,key=v ..: fresh soft scenes with the frozen soft.py, unchanged; 4 side by side"""
import sys, os, contextlib
from concurrent.futures import ProcessPoolExecutor
import fsoft
def one(z):
    import soft; kw = {k: v.replace('/', ',') for k, v in (y.split('=') for y in z.split(','))}; d = fsoft.draw(kw['case']); soft.CASE[kw['case']] = (d['c'], d['lx'], d['ly'], d['G']); soft.load = lambda case: lambda B, t: fsoft.force(d, B, t); kw.setdefault('rho', '%g' % d['rho']); n = 'out/'+z.replace(',', '_').replace('=', '').replace('/', '-')
    with open(n+'.log', 'w') as f, contextlib.redirect_stdout(f):
        try: soft.main(n+'.json', kw)
        except Exception as e: import traceback; traceback.print_exc(file=f); return n+' FAILED '+repr(e)
    return n
if __name__ == '__main__':
    os.makedirs('out', exist_ok=True)
    with ProcessPoolExecutor(4) as ex:
        for r in ex.map(one, sys.argv[1:]): print(r, flush=True)
