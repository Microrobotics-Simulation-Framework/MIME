"""python runr.py SCENE [n=5] [top=7] [h=1.] [hb=.5] [grade=1] [tag=..]: one implicit step of a round body; solve on one set of points, word from another"""
import sys, os, json, time, resource, numpy as np, round3 as r3, lay
a = dict(v.split('=', 1) for v in sys.argv[2:]); ev = lambda k, d: eval(a[k]) if k in a else d; S = r3.scene(sys.argv[1], ev('grade', 0), ev('core', None)); h = ev('h', 1.); hb = ev('hb', .5); n, top = ev('n', 5), ev('top', 7)
m = r3.Model(S, h, hb * h, 'auto', ev('w', h), 1e6, (1,), wall=False, inner=False); m.fade = .25; tag = a.get('tag', '%s_h%g_hb%g%s' % (S['name'], h, hb, '_g' if ev('grade', 0) else '')); os.makedirs('out', exist_ok=True)
if ev('vol', 0): c = m.count(n, n); print('points %d volume %.8f of 288' % tuple(c), [len(q[0]) for q in m.layout()]); sys.exit()
while True:
    t1 = time.time(); m.build(n, n); m.boxes = m.ei = m.L = None; row = dict(tag=tag, scene=S['name'], n=n, N=m.N, points=m.npt, functions=round(m.nfun / m.npt), volume=(m.vol / [1, S['V']][:2] if len(m.mu) == 2 else m.vol).tolist()); m.solve(); r = m.reading(n + 1, n + 1)
    row.update(word=[float(np.abs(r['one']).max()), float(np.abs(r['mix']).max())], word_one=np.round(r['one'], 3).tolist(), it=m.it, sec=round(time.time() - t1), mem=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2), C=np.diag(m.C).tolist()); print(json.dumps(row), flush=True); np.savez_compressed('out/%s.npz' % tag, C=m.C, names=list(S['loads']), row=json.dumps(row))
    if (row['word'][0] <= 1 and row['word'][1] <= 2.5) or n >= top: break
    n += 1
print('points %s' % ('enough' if row['word'][0] <= 1 and row['word'][1] <= 2.5 else 'NOT ENOUGH'))
