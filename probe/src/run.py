"""python run.py SCENE [n=6] [h=1.] [hb=.5] [kinds=own,room,all,all2,own2]: one implicit step, then second answers with functions struck out"""
import sys, os, json, time, resource, numpy as np, lay, scene3 as sc, strike
a = dict(v.split('=', 1) for v in sys.argv[2:]); ev = lambda k, d: eval(a[k]) if k in a else d; name = sys.argv[1]; h, hb, n = ev('h', 1.), ev('hb', .5), ev('n', 6); t0 = time.time()
if '-' in name:
    import fscene; S = sc.get(name); m = lay.Model(S, h, hb * h, 'auto', h, 1e6, (1,), 0., wall=False)
else:
    import more; more.H0[0] = h; S = more.scene(name); hole = S['bodies'][0].get('ring') or S['bodies'][0].get('helix')
    if 'grade' in a: S['bodies'][0]['grade'] = ev('grade', 0)
    m = more.Model(S, h, hb * h, 'auto', ev('w', .5 if hole else h), 1e6, (1,), wall=False, inner=False, mirror='helix' not in S['bodies'][0])
m.fade = .25; m.build(n, n); m.boxes = m.ei = m.L = None; t1 = time.time(); tag = a.get('tag', '%s_h%g_hb%g' % (name, h, hb)); os.makedirs('out', exist_ok=True)
s = strike.Strike(m); m.solve(); t2 = time.time(); out = dict(C=m.C, names=list(S['loads'])); row = dict(tag=tag, scene=name, h=h, hb=hb, n=n, N=m.N, nnz=len(m.val), setup=round(t1 - t0, 1), solve=round(t2 - t1, 1), res=m.res); del m.val, m.idx
print(json.dumps(row), flush=True); d = np.sqrt(np.diag(m.C))
for k in a.get('kinds', 'own,room,all,all2,own2').split(','):
    C, r = s.works(strike.KINDS[k]); out['C_' + k] = C; r['one'] = np.round(100 * (np.diag(C) / np.diag(m.C) - 1), 3).tolist(); r['mix'] = np.round(strike.mixed(C, m.C), 3).tolist(); row[k] = r; print(k, json.dumps(r), flush=True)
    row['mem'] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2); np.savez_compressed('out/%s.npz' % tag, row=json.dumps(row), **out)
open('out/rows.jsonl', 'a').write(json.dumps(row) + '\n'); print('mem', row['mem'])
