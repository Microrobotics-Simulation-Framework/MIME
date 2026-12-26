"""paths of 256 steps: python marchv.py FORM CASE H STEPS [STEPS A UNIT TIME] -> forces, energies, balance"""
import sys, json, os, time, numpy as np, fresh
fm, n, h, S = sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]); N = int(sys.argv[5]) if len(sys.argv) > 5 else 128; sc = fresh.trip(n); dt = 1./N; t = time.time(); os.makedirs('out', exist_ok=True)
if fm == 'V': import vform as M
elif fm == 'Z': import zpot as M
else: import present as M
r = M.path(sc, h=h, off=tuple(fresh.OFF), dt=dt, steps=S); r = {k: np.array(r[k]) for k in ('t', 'pose', 'q', 'F', 'K', 'Kw', 'Kd', 'D', 'P') if k in r}; b = r['K']-r['Kw']+r['Kd']+dt*r['D']-dt*r['P']; big = np.maximum.reduce([r['K'], r['Kw'], dt*abs(r['D']), abs(dt*r['P'])]); re = np.r_[0, r['Kw'][1:]-r['K'][:-1]]; F = r['F'].reshape(S, -1); d2 = np.abs(F[2:]-2*F[1:-1]+F[:-2])
print(fm, n, h, N, 'balance, share of the largest term: worst %.1e' % abs(b/big).max(), 'old energy read again on the new fluid: change a step, share %.1e worst, %.1e sum of gains, %.1e sum of losses' % (abs(re/r['K']).max(), (re[1:].clip(0)/r['K'][1:]).sum(), (-re[1:].clip(None, 0)/r['K'][1:]).sum()), 'steps in which energy rose beyond the work: %d' % int((np.diff(r['K'])-dt*r['P'][1:]+dt*r['D'][1:] > 1e-6*big[1:]).sum()), 'force kick, share of the median size', (d2.max(0)/np.median(abs(F), 0)).round(4), 'sec', round(time.time()-t))
json.dump({k: v.tolist() for k, v in r.items()}, open('out/march_%s_%s_%g_%d.json' % (fm, n, h, N), 'w'))
