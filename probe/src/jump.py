"""the same tilted block at 21 places over one lattice cell, close to the floor. python jump.py al from to [n]"""
import sys, json, numpy as np, lay, scene3 as sc
al = float(sys.argv[1]); n = int(sys.argv[4]) if len(sys.argv) > 4 else 6
for i in range(int(sys.argv[2]), int(sys.argv[3])):
    t = i / 20; S = sc.get('tfloor-100-0-%.4f-%.4f-%d' % (.3 + .1 * t, .1 + .06 * t, al)); b = S['bodies'][0]; b['c'][0] = 3.4 + t
    for l in S['loads'].values():
        for p in l: p['c'] = b['c']
    m = lay.Model(S, near='auto', lay=(1,), wall=False); m.build(n, n); m.solve(); r = m.reading(n + 1, n + 1); row = dict(i=i, al=al, points=m.npt, word=float(np.abs(r['one']).max()), C=np.diag(m.C).tolist(), cross=m.C[0].tolist()); print(json.dumps(row), flush=True); open('out/jump_%g_%d.jsonl' % (al, int(sys.argv[2])), 'a').write(json.dumps(row) + '\n')
