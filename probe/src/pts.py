"""is a low reading a matter of integration points? python pts.py KEY H K [nq nqo nlow]..  second form at rest, with its own mark"""
import sys, json, os, numpy as np, zpot, zpot_space as zs, fresh, iface
key, h, k = sys.argv[1], float(sys.argv[2]), int(sys.argv[3]); sc, _ = fresh.get(key); os.makedirs('out', exist_ok=True); o = []
for s in sys.argv[4:] or ['10,7,6']:
    zs.OPT.update(dict(zip(('nq', 'nqo', 'nlow', 'small'), [int(v) if '.' not in v else float(v) for v in s.split(',')]))); r = zpot.rest(sc, h=h, off=tuple(fresh.offs(h)[k]), count=False); o.append(dict(key=key, h=h, k=k, pts=s, R=r['R'].tolist(), warn=bool(r['warn']), marks=r['marks'])); print(key, h, k, s, np.diag(r['R']).round(3), 'warn', r['warn'], {a: round(float(b), 5) for a, b in r['marks'].items() if b is not None}, flush=True)
json.dump(o, open('out/pts_%s_%g_%d.json' % (key.replace(':', '_'), h, k), 'w'))
