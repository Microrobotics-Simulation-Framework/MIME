"""python run.py SCENE [old=1] [n=5] [top=7] [h=1.] [tag=..]: one implicit step; the solve on one set of points, the word from another. Files as soft3.py writes them."""
import sys, os, json, time, resource, numpy as np, c3lay as lay, oldscene as sc
a = dict(v.split('=', 1) for v in sys.argv[2:]); ev = lambda k, d: eval(a[k]) if k in a else d; S = sc.get(sys.argv[1]); h = ev('h', 1.); old = bool(ev('old', 0)); n, top = ev('n', 5), ev('top', 7); lay.WAY.update(ev('way', {})); lay.OTHER.update(ev('other', {}))
m = lay.Model(S, h, ev('own', .5) * h, 'auto', h, ev('stiff', 1e6), (1,), ev('pl', 0.), wall=ev('wall', old), mirror=ev('mirror', round(6 / h) % 2 == 0), under=ev('under', 0)); m.byrule = not old; m.rich = ev('rich', m.rich); m.kc = ev('kc', m.kc); m.fade = ev('fade', m.fade); tag = a.get('tag', '%s_h%g%s' % (S['name'], h, '_old' if old else '')); os.makedirs('out', exist_ok=True)
while True:
    t1 = time.time(); m.build(n, n); m.boxes = None; m.ei = None; m.L = None
    row = dict(tag=tag, scene=S['name'], h=h, w=m.w, old=old, stiff=ev('stiff', 1e6), n=n, N=m.N, points=m.npt, functions=round(m.nfun / m.npt), **m.tm, volume=m.vol.tolist()); print(json.dumps(row), flush=True); m.solve(); row.update(m.ts, it=m.it, res=m.res); t = time.time()
    r = m.reading(n + 1, n + 1); row.update(word=[float(np.abs(r['one']).max()), float(np.abs(r['mix']).max())], word_one=np.round(r['one'], 3).tolist(), word_mix=r['mix'].tolist(), word_load=np.round(r['load'], 3).tolist(), word_vol=r['vol'].tolist(), word_points=r['points'], check=round(time.time() - t, 1)); D, K = r['D'], r['K']
    if old: q = m.reading(n + 1, n + 1, new=False); row.update(same=[float(np.abs(q['one']).max()), float(np.abs(q['mix']).max())])
    fl = m.flux() if S['opens'] else np.zeros((0, m.C.shape[0])); row.update(witness=r['one'].tolist(), total=round(time.time() - t1, 1), mem=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2), C=np.diag(m.C).tolist())
    np.savez_compressed('out/%s.npz' % tag, C=m.C, flux=fl, K=K, D_water=D[0], D_bodies=D[1:], row=json.dumps(row)); open('out/rows.jsonl', 'a').write(json.dumps(row) + '\n'); print(json.dumps(row), flush=True); ok = row['word'][0] <= 1 and row['word'][1] <= 2.5
    print('points %s: singles %.2f %%, mixtures %.2f %%' % ('enough' if ok else 'NOT ENOUGH', *row['word']), flush=True)
    if ok or n >= top: break
    n += 1
