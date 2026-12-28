"""paths: python mar.py OUT FORM CASE N H key=value ..   FORM L own, Z frozen second form"""
import sys, json, time, numpy as np, fresh, iface, many
import os, importlib
lean = importlib.import_module(os.environ.get('LEAN', 'leanw'))
form, case, N, h = sys.argv[2], sys.argv[3], int(sys.argv[4]), float(sys.argv[5]); kw = dict(z.split('=') for z in sys.argv[6:]); sc = many.get('pa', int(case[2:])) if case[:2] == 'pa' else fresh.trip(case); t = time.time(); T = 1.
def geo(t):
    S = iface.placed(sc, iface.pose(sc, t)); return [np.array(sc['wall']['rooms'][0], float)]+[lean.ring(s['disc'][:2], s['disc'][2]) if s['disc'] else np.array(s['rim'][0], float) for s in S], [s['ref'] for s in S]
if form == 'L':
    steps = int(kw.pop('steps', N)); r = lean.march(geo, lambda t: iface.rate(sc, t), T, N, sc['rho'], fresh.OFF, h, steps, **{k: float(v) if k in ('win', 'reach', 'pick') else int(v) for k, v in kw.items()}); K = np.array(r['K']); b = K-r['Kw']+r['Kd']+(np.array(r['D'])-r['P'])/N; r['bal'] = float(abs(b).max()/K.max()); r['rise'] = float((np.diff(K)+(np.array(r['D'])[1:]-np.array(r['P'])[1:])/N).max()/K.max())
r.update(form=form, case=case, N=N, h=h, kw=kw, seed=fresh.SEED, sec=round(time.time()-t)); open(sys.argv[1], 'a').write(json.dumps(r)+'\n'); print(form, case, N, h, kw, r['sec'], 's', r.get('bal'), r.get('rise'), r.get('n', [0])[-1], r['F'][:2], r['F'][-1])
