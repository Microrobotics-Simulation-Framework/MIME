"""whole.py SCENE shifts=17 wid=.25 T=.5 ridge=: whole marches, everything shifted over the room's grid (x + .6 y; along x only for one box at a wall), then the zoom on the two roughest places. Truth: next to no change"""
import sys, json, os, time, numpy as np, multi as m, sc, jm
def main(a):
    o = dict(v.split('=') for v in a[1:]); tag = o.pop('out', 'w-' + '-'.join(a).replace('=', '')); g = lambda k, v: float(o.pop(k, v)); dt, T, n, wid, ridge, top = g('dt', .05), g('T', .5), int(g('shifts', 17)), g('wid', .25), g('ridge', 0), int(g('top', 2)); kind, wk = o.pop('kind', 'diag'), g('wk', 1); carry = o.pop('carry', 'old'); agree = g('agree', 0); d = sc.load(a[0]); C = {}; st = time.time(); os.makedirs('out', exist_ok=True)
    def f(x):
        if x not in C:
            e = json.loads(json.dumps(d)); q = np.array(e['q0']); q[:, 0] += x; q[:, 1] += .6 * x * (a[0][0] != 'B'); e['q0'] = q.tolist(); s, p, r, _ = sc.form(e, dict(o)); R = jm.Go(s, dt, p, r, ridge * (s.H / .25)**2 if kind == 'law' else ridge, kind=kind, wk=wk, carry=carry, agree=agree).run(T); C[x] = R[-1]['F']; C['n'] = R[-1]['n']
        return C[x]
    X = np.linspace(-wid / 2, wid / 2, n); F = np.array([f(x) for x in X]); hold = np.median(np.hypot(F[:, 0::3], F[:, 1::3]), 0); nr = lambda x: float(100 * jm.size(x, hold).max()); D = np.diff(F, axis=0); R2 = np.array([nr(D[i] - (D[max(i - 1, 0)] + D[min(i + 1, len(D) - 1)]) / 2) for i in range(len(D))]); fnd = []
    for i in np.argsort(-R2)[:top]:
        l, h = X[i], X[i + 1]; z = [nr(f(h) - f(l))]
        for _ in range(16): c = (l + h) / 2; l, h = (l, c) if nr(f(c) - f(l)) > nr(f(h) - f(c)) else (c, h); z.append(nr(f(h) - f(l)))
        fnd.append(z)
    json.dump(dict(X=X.tolist(), F=F.tolist(), hold=hold.tolist(), zoom=fnd), open('out/%s.json' % tag, 'w'))
    print(tag, 'n', C['n'], 'swing %.4f %%' % nr(np.ptp(F, axis=0)), 'roughest %.4f %%' % R2.max(), 'zooms: first, middle, last', ['%.1e %.1e %.1e' % (z[0], z[8], z[-1]) for z in fnd], 'sec %.0f GB %.2f' % (time.time() - st, jm.gb()), flush=True)
if __name__ == '__main__': main(sys.argv[1:])
