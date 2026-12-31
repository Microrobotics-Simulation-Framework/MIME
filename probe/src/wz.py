"""wz.py SCENE at=0 wid=.0625 n=17 top=1 ridge= kind= carry= plant=0 seed=1: WHOLE marches shifted over the room's grid, with scan.py's detector (does the middle lie on the curve from the left or from the right?), not whole.py's plain halving. plant: % of the holding force added beyond a secret place."""
import sys, json, os, time, numpy as np, sc, jm
from scan import fit
def main(a):
    o = dict(v.split('=') for v in a[1:]); tag = 'y-' + '-'.join(a).replace('=', ''); g = lambda k, v: float(o.pop(k, v)); dt, T, at, wid, n, top, ridge, plant, seed = g('dt', .05), g('T', .75), g('at', 0), g('wid', .0625), int(g('n', 17)), int(g('top', 1)), g('ridge', 0), g('plant', 0), int(g('seed', 1)); kind, carry = o.pop('kind', 'diag'), o.pop('carry', 'old'); rule, it = o.pop('rule', 'cubic'), int(g('it', 14)); d = sc.load(a[0]); C = {}; st = time.time(); os.makedirs('out', exist_ok=True); X = at + np.linspace(-wid / 2, wid / 2, n); lo, hi = X[5], X[n - 6]; sec = lo + (hi - lo) * np.random.default_rng(seed).uniform(); hold = None
    def f(x):
        if x not in C:
            e = json.loads(json.dumps(d)); q = np.array(e['q0']); q[:, 0] += x; q[:, 1] += .6 * x; e['q0'] = q.tolist(); s, p, r, _ = sc.form(e, dict(o)); R = jm.Go(s, dt, p, r, ridge * (s.H / .25)**2 if kind == 'law' else ridge, kind=kind, carry=carry).run(T); C[x] = np.array(R[-1]['F'])
        return C[x] + (0 if hold is None or x < sec else plant / 100 * np.outer(hold, [1, 0, 0]).ravel())
    F = np.array([f(x) for x in X]); h0 = np.median(np.hypot(F[:, 0::3], F[:, 1::3]), 0); hold = h0; F = np.array([f(x) for x in X]); nr = lambda v: float(100 * jm.size(v, hold).max()); done = []; fnd = []
    for _ in range(top):
        D2 = np.array([nr((F[i + 1] - F[i]) - (4 * (F[i] - F[i - 1] + F[i + 2] - F[i + 1]) - (F[i - 1] - F[i - 2] + F[i + 3] - F[i + 2])) / 6) if 5 <= i < n - 6 and i not in done else 0 for i in range(n - 1)]); i = int(D2.argmax()); done.append(i); l, h = X[i - 1], X[i + 2]; kl, kr = np.arange(i - 4, i), np.arange(i + 2, i + 6); z = [nr(f(h) - f(l))]
        for _ in range(it): c = (l + h) / 2; v = f(c); l, h = (c, h) if (nr(v - f(l)) <= nr(f(h) - v) if rule == 'plain' else nr(v - fit(X, F, kl, c)) < nr(v - fit(X, F, kr, c))) else (l, c); z.append(nr(f(h) - f(l)))
        fnd.append(dict(at=l, rough=float(D2[i]), zoom=z, plant=bool(plant and l <= sec <= h)))
    json.dump(dict(X=X.tolist(), F=F.tolist(), hold=hold.tolist(), found=fnd, sec=float(sec), plant=plant), open('out/%s.json' % tag, 'w'))
    for v in fnd: print(tag, 'at %.5f rough %.5f first %.4f middle %.2e last %.2e' % (v['at'], v['rough'], v['zoom'][0], v['zoom'][7], v['zoom'][-1]), 'PLANT FOUND' if v['plant'] else 'plant missed' if plant else '', 'sec %.0f GB %.2f' % (time.time() - st, jm.gb()), flush=True)
if __name__ == '__main__': main(sys.argv[1:])
