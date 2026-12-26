"""Spectrum of the row operator for the row kinds, sealed plate and fin. Usage: python sp.py OUT [CENTER]"""
import json, sys, numpy as np, za
H = 1 / 16.; xc = 8.3 * H; t = 0.1; out = []; CEN = int(sys.argv[2]) if len(sys.argv) > 2 else 0
scenes = dict(plate=dict(bodies=[[xc - t * H / 2, xc + t * H / 2, -1, 2], [0.2, xc - (t / 2 + 1) * H, 0.3, 0.6], [xc + (t / 2 + 1) * H, 0.8, 0.3, 0.6]], U=[[0, 0, 1, 0, 0, 0]]),
              fin=dict(bodies=[[8.2 * H, 8.7 * H, -1, 6.3 * H], [0.2, 0.44, 0.2, 0.5]], U=[[0, 0, 1, 0]]))
for nm, sc in scenes.items():
    for k in ('V', 'VC', 'VS'):
        c = dict(nx=16, ny=16, h=H, q=6, sub=2, kinds=[k], eig=1, center=CEN, **sc)
        if k == 'VS': c['thin'] = [0]
        r = za.run(c)[k]; ev = np.array(r['evd']); rec = dict(scene=nm, kind=k, rows=r['m'], low=ev[:6].tolist(), mlow=r['ev'][:8], top=r['evtop'], mdrop=r['mdrop'], massmin=r['mlow'])
        out.append(rec); print(nm, k, 'rows', r['m'], 'lowest', ' '.join('%.2e' % v for v in ev[:6]), '| in row mass:', ' '.join('%.2e' % v for v in r['ev'][:8]), 'dropped %d least mass %.1e' % (r['mdrop'], r['mlow']), flush=True)
json.dump(out, open(sys.argv[1], 'w'))
