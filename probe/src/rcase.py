"""python rcase.py OUT.json CASE HF AMAX DT [WX WY GROW MU] : a case of cases.json by the fitted-mesh reference"""
import sys, json, time, numpy as np, ref, shapes as sh
def setup(p, hf, amax, W=(0., 0.)):
    outs = [((b['kind'], b['kw']), np.array(b['c']), b['th']) for b in p['bodies']]; soft = [b['soft'] > 0 for b in p['bodies']]; X, TF, parts, wall = ref.mesh(outs, p['box'], hf, amax, soft, p['bodies'][0].get('core')); B = []
    for b, (TS, face, cn), ((kind, kw), c, th) in zip(p['bodies'], parts, outs):
        r = b['rho']; A, I = ref.polygon(kind, kw); d = dict(c=c, Om=b['v'][2], rho=r, face=face, TS=TS, slip=kind == 'disc' and TS is None)
        if TS is None: d.update(rig=face, mass=r * A, inertia=r * I)
        else:
            q = b.get('core') or 0.; d.update(G=b['G'] / b['soft'], lam=b['lam'] / b['soft'], rig=cn if cn is not None else np.zeros(0, int), mass=r * np.pi * q * q, inertia=r * np.pi * q ** 4 / 2)
        B.append(d)
    return ref.Ref(X, TF, B, wall, p['rho'], p['mu'], sh.field([(b['c'], *b['v'], b['Rc'], b['wide']) for b in p['bodies']]), [np.array(b['acc']) for b in p['bodies']], W=W)
if __name__ == '__main__':
    out, name, hf, amax, dt = sys.argv[1], sys.argv[2], *map(float, sys.argv[3:6]); p = json.load(open('cases2.json' if name[-1] == '2' else 'cases.json'))[name.rstrip('2')]; g, mu = (list(map(float, sys.argv[8:10])) + [0., -1.])[:2] if len(sys.argv) > 8 else (0., -1.); p['mu'] = p['mu'] if mu < 0 else mu; p['box'] = [b + 2 * g for b in p['box']]; [b.update(c=[z + g for z in b['c']]) for b in p['bodies']]; t0 = time.time(); W = tuple(map(float, sys.argv[6:8])) or (0., 0.); s = setup(p, hf, amax, W); r0 = s.read(); print('nodes', s.n, 'start', np.round(r0, 5).tolist(), flush=True); stop, ts = ref.march(s, dt, p['T'], first=8)
    json.dump(dict(name=name, mu=p['mu'], grow=g, W=W, hf=hf, amax=amax, dt=dt, nodes=s.n, stop=stop, t=ts, r=s.log, r0=r0), open(out, 'w')); print(name, stop, round(time.time() - t0, 1), 's', len(ts), 'steps', np.round(s.log[-1], 5).tolist() if s.log else '')
