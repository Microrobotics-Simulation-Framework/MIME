"""var.py CASE...: rounding only. The unchanged solver against slot forms that differ in how a patch's functions are stored (qr: turned in doubles; full: as they are; ext: turned in 80 bits) and in y (fresh: read again from x after each coarse visit)."""
import sys, json, runpy, numpy as np, poses, mg, light, casesl, sysb, mot, loc
out = sys.argv[sys.argv.index('--out') + 1]; case = sys.argv[1]; sys.argv = ['drv.py', case, '--ctl', '0', '--out', out]; g = runpy.run_path('drv.py', run_name='__main__'); res = dict(case=case, mode='var'); rr = {'old': g['res']['old'], 'qr': g['res']['new']}
for nm, k in (('full', dict(turn='full')), ('ext', dict(turn='ext')), ('full+fresh', dict(turn='full', fresh=True)), ('ext+fresh', dict(turn='ext', fresh=True))): rr[nm] = g['run'](loc.rebuild(g['M'], **k), 45)[0]
D = np.array(rr['old']['D'][-1]); k = rr['old']['count']
for nm, r in rr.items(): m = len(r['hist']); res[nm] = dict(count=r['count'], count10=r['count10'], floor=r['floor'], rows0=r['hist'][0][1], rows=[x[1] for x in r['hist']], true=[x[0] for x in r['hist']], rows_at=r['hist'][k][1] if k is not None and k < m else None, rows_worst=max(x[1] for x in r['hist']), drag=float(np.linalg.norm(np.array(r['D'][-1]) - D) / np.linalg.norm(D))); print(case, nm, {a: b for a, b in res[nm].items() if a not in ('rows', 'true')}, flush=True)
json.dump(res, open(out, 'w'), indent=0)
