"""many bodies, unit motions: python rest.py OUT KIND N H A NAME .. [low] [nq=..] [off=x,y]   NAME: B (every body everywhere), w2 w3 w4 (window, cells), w3a (lifts not faded), w3s (other window shape), p3 (control: hard choice)"""
import sys, json, time, resource, numpy as np, leanw, many
def form(z):
    if z == 'B': return {}
    k = dict(pick=float(z[1:])) if z[0] == 'p' else dict(win=float(z[1:].rstrip('as')))
    if z[-1] == 'a': k['lw'] = 0
    if z[-1] == 's': k['wt'] = 1
    return k
if __name__ == '__main__':
    kind, n, h, a = sys.argv[2], int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5]); kw = dict(z.split('=') for z in sys.argv[6:] if '=' in z); off = tuple(float(x) for x in kw.pop('off', '.37,.21').split(',')); P, r = many.geo(many.get(kind, n))
    for z in sys.argv[6:]:
        if '=' in z or z == 'low': continue
        t = time.time(); s = leanw.Space(P, r, off, h, a, **form(z), **{k: int(v) for k, v in kw.items()}); d = dict(kind=kind, nb=n, h=h, a=a, form=z, kw=kw, off=off, R=s.R().tolist(), n=s.n, nnz=s.nnz, lift=s.lft, setup=s.setup, pts=s.npt, sec=[round(x, 1) for x in s.sec])
        if 'low' in sys.argv: d['low'] = s.low()
        d['all'] = round(time.time()-t, 1); d['gb'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20, 2); open(sys.argv[1], 'a').write(json.dumps(d)+'\n'); d.pop('R'); print(d, flush=True); del s
