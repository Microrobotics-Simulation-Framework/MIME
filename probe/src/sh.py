"""sh.py SCENE shifts=25 way=room|path width=.5: the force after a MARCH (step .05 to t .5: the holding force) when everything is shifted a little: room = all bodies over the room's cells along x+.6y; path = the mover starts further on. Then a zoom on the roughest place"""
import sys, json, os, time, numpy as np, multi as m, sc
def main(a):
    o = dict(v.split('=') for v in a[1:]); tag = o.pop('out', 's-' + '-'.join(a).replace('=', '')); n = int(o.pop('shifts', 25)); way = o.pop('way', 'room'); wid = float(o.pop('width', .5)); T = float(o.pop('T', .5)); dt = float(o.pop('dt', .05)); d = sc.load(a[0]); V = np.array(d['move'].get('V', np.zeros((len(d['q0']), 3)))); os.makedirs('out', exist_ok=True); st = time.time(); C = {}
    def f(x):
        if x not in C:
            e = json.loads(json.dumps(d)); q = np.array(e['q0'])
            if way == 'room': q[:, 0] += x; q[:, 1] += .6 * x * (a[0][0] not in 'B')
            else: q[:, :2] += x * V[:, :2]
            e['q0'] = q.tolist(); s, p, r, _ = sc.form(e, dict(o)); C[x] = np.ravel(m.march2(s, dt, T, p, r)[-1]['F']); json.dump([(k, v.tolist()) for k, v in C.items()], open('out/%s.json' % tag, 'w'))
        return C[x]
    X = np.linspace(-wid / 2, wid / 2, n); F = np.array([f(x) for x in X]); nb = F.shape[1] // 3; nrm = lambda E: np.max([np.hypot(E[..., 3 * i], E[..., 3 * i + 1]) / np.median(np.hypot(F[:, 3 * i], F[:, 3 * i + 1])) for i in range(nb)], 0); dd = np.diff(F, axis=0); rough = nrm(dd[1:-1] - (dd[:-2] + dd[2:]) / 2); i = int(rough.argmax()) + 1; a_, b_ = X[i], X[i + 1]; h = [100 * float(nrm(f(b_) - f(a_)))]; w0 = b_ - a_
    while b_ - a_ > 1e-4 * w0: c = (a_ + b_) / 2; a_, b_ = (a_, c) if nrm(f(c) - f(a_)) > nrm(f(b_) - f(c)) else (c, b_); h.append(100 * float(nrm(f(b_) - f(a_))))
    print(tag, 'swing over all shifts %.3f %%' % (100 * nrm(np.ptp(F, axis=0))), 'roughest step %.4f %%' % (100 * rough.max()), 'zoom', ' '.join('%.1e' % v for v in h), 'left %.1e %%: %s' % (h[-1], 'JUMP' if h[-1] > max(1e-6, 10 * h[0] * 1e-4) else 'no jump over that'), 'sec %.0f' % (time.time() - st), flush=True)
if __name__ == '__main__': main(sys.argv[1:])
