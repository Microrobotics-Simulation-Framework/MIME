"""jref.py SCENE POINT h0=2e-5 grow=1.15 hm=.00625 lay=.003 f=1: a disc whose told speed jumps, on the fitted mesh that rides with it. Steps end on the jump, start again at h0 after it and grow; the two steps after the jump are plain backward ones (the history across the jump is never used).
out: rows t, h, F (end of step), q, V; the push over any window = sum of h F for the two plain steps, trapezes after."""
import sys, json, os, time, numpy as np, scene10 as s10, scene11 as s11, run, rm
s10.pose, s10.rate = s11.pose, s11.rate
P0 = s10.pose
import ref
def main(a):
    o = dict(z.split('=', 1) for z in a[2:]); g = lambda k, v: float(o.pop(k, v)); tag = o.pop('out', '-'.join(a).replace('=', '')); d = s11.load(a[0], os.path.join(s10.H, 'scenes11.json')); rho = d['rho'][a[1]]; tj = d['jump']['t']; T = float(o.pop('till', d['T'])); h0, gr, hm, f, lay = g('h0', 2e-5), g('grow', 1.15), g('hm', .00625), g('f', 1), g('lay', .003)
    hp = g('hpre', hm); S = ref.setup(d, rho, {'mu': o.pop('mu', '1')}); assert not o, o; S['told'] = s11.rate(d); m = ref.Ref(S, hp, order=2, f=f, geo=dict(lay=lay, laywall=.05, hc=.001)); R = []; t0 = time.time(); os.makedirs('out', exist_ok=True); h = hm; k = 99
    while m.t < T-1e-10:
        if m.t < tj-1e-10: n = max(1, int(np.ceil((tj-m.t)/hp-1e-9))); h = (tj-m.t)/n
        else:
            if k == 99: k = 0; h = h0
            n = max(1, int(np.ceil((T-m.t)/h-1e-9))); h = min(h, (T-m.t)/n if n < 3 else h)
        m.dt = h; m.first = m.first or k in (0, 1); r = m.step(); R.append(dict(t=r['t'], h=h, k=k, F=(-np.array(r['F'])).tolist(), q=r['q'], V=r['V'], book=r['book'], E=r['E']))
        if k != 99: k += 1; h = min(h*gr, hm)
        if m.n % 20 == 0 or k in (1, 2, 3): print(tag, m.n, '%.6f' % m.t, 'h %.1e' % R[-1]['h'], np.round(R[-1]['F'], 3).tolist(), 'n', r['n'], 'reb', m.nreb, 'sec %.0f' % (time.time()-t0), flush=True); json.dump(R, open('out/%s.json' % tag, 'w'))
    json.dump(R, open('out/%s.json' % tag, 'w')); print(tag, 'DONE', len(R), 'sec %.0f' % (time.time()-t0))
if __name__ == '__main__': main(sys.argv[1:])
