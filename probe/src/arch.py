"""An arch with two stable shapes: the kick at which a fine fixed step first snaps it (bisection), then guarded runs at kicks near it. python arch.py OUT CASE"""
import sys, json, gzip; from hv import *
np.seterr(all='ignore'); c = sys.argv[2]; f = lambda t, **k: run(c, k.pop('guard', 'none'), k.pop('acc', 1e-2), top=t, check=False, tmax=k.pop('tmax', 60.), **k); side = lambda o: o['mid'] > 0 if o['stop'] == 'end' else None
lo = hi = None; t = .4
for i in range(12):
    s = side(f(t, fixed=6)); print('scan', t, s, flush=True)
    if s is False: hi = t; break
    lo = t; t *= 1.35
out = dict(case=c, lo=lo, hi=hi, rows=[])
if hi and lo:
    for i in range(9):
        m = (lo + hi)/2; s = side(f(m, fixed=6))
        if s is False: hi = m
        else: lo = m
    out['edge'] = e = (lo + hi)/2; print('edge', e, 'width', hi - lo, flush=True)
    for q in (.003, .01, .03, .1, .3):
        for sg in (1, -1):
            t = e*(1 + sg*q); a, b = side(f(t, fixed=6)), side(f(t, fixed=7)); L = [sg*q, a, b]
            for g in ('none', 'half', 'sign', 'full'):
                for ac in ((1e-2,) if g == 'none' else (1e-2, 3e-3)): o = f(t, guard=g, acc=ac, tmax=70.); L.append([g, ac, side(o), o['stop'], o['W']['pass'], len(o['rows'])])
            out['rows'].append(L); print(L, flush=True)
        with gzip.open(sys.argv[1] + '.gz', 'wt') as z: json.dump(out, z)
with gzip.open(sys.argv[1] + '.gz', 'wt') as z: json.dump(out, z)
