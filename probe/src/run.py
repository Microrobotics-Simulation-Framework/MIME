"""python run.py SCENE [n=5] [top=7] [h=1.] [hb=.5] [w=h] [tag=..] [vol=1]: one implicit step, solved on one set of points, read again on another"""
import sys, os, json, time, resource, numpy as np, more, spec
a = dict(v.split('=', 1) for v in sys.argv[2:]); ev = lambda k, d: eval(a[k]) if k in a else d; h, hb = ev('h', 1.), ev('hb', .5); more.H0[0] = h; S = more.scene(sys.argv[1]); n, top = ev('n', 5), ev('top', 7); hole = S['bodies'][0].get('ring') or S['bodies'][0].get('helix')
if 'grade' in a: S['bodies'][0]['grade'] = ev('grade', 0)
m = more.Model(S, h, hb * h, 'auto', ev('w', .5 if hole else h), 1e6, (1,), wall=False, inner=False, mirror='helix' not in S['bodies'][0]); m.fade = .25; tag = a.get('tag', '%s_h%g_hb%g' % (S['name'], h, hb)); os.makedirs('out', exist_ok=True); t0 = time.time()
if ev('vol', 0): c = m.count(n, n); print('points %d volume %.8f of 288, body? pieces' % tuple(c), [len(q[0]) for q in m.layout()], 'bad', getattr(m.bd[0], 'bad', 0), 'mirror', m.mir, 'N0', m.N0, 'sec %.1f' % (time.time() - t0)); sys.exit()
while True:
    t1 = time.time(); m.build(n, n); m.boxes = m.ei = m.L = None; row = dict(tag=tag, scene=S['name'], h=h, hb=hb, w=m.w, n=n, N=m.N, points=m.npt, volume=(m.vol[1:].sum() / S['V'], m.vol[-1] / S['Vc'] if S['Vc'] else 1), bad=int(getattr(m.bd[0], 'bad', 0))); m.solve(); r = m.reading(n + 1, n + 1)
    row.update(word=[float(np.abs(r['one']).max()), float(np.abs(r['mix']).max())], word_one=np.round(r['one'], 3).tolist(), it=m.it, nnz=int(m.ts['nnz']), sec=round(time.time() - t1), mem=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2), C=np.diag(m.C).tolist()); print(json.dumps(row), flush=True); np.savez_compressed('out/%s.npz' % tag, C=m.C, names=list(S['loads']), row=json.dumps(row))
    ok = row['word'][0] <= 1 and row['word'][1] <= 2.5
    if ok or n >= top: break
    n += 1
print('points %s' % ('enough' if ok else 'NOT ENOUGH'))
