"""starts.py key=value: how many answers has the step of the meeting? Newton (whole slope) from many first guesses: the gap left is f times the old one, with and without a guess at the spins"""
import sys, numpy as np, meet as k
o = dict(v.split('=') for v in sys.argv[1:]); g = lambda a, d: type(d)(o.get(a, d)); rho = g('rho', 100.); S, c, V = k.scene(o.get('scene', 'un'), g('H', .5), rho, rb=float(o['rb']) if 'rb' in o else None); dt = g('dt', .05)
O, st, _ = k.march(S, dt, g('at', 3) * dt, c, V, o.get('rule', 'end'), mode='full', keep=True); print(sys.argv[1:], 'gaps', *['%.3e' % r['gap'] for r in O], flush=True)
for n in range(g('more', 3)):
    found = []; g0 = k.gaps(S, st['c']).min(); s = k.Step(S, st, dt, np.zeros(3 * S.nbod), o.get('rule', 'end'))
    for f in (.9, .5, .2, .05, .01, .001):
        for w in (0., .02, -.02):
            d = dt * st['q'].copy(); d[:, 2] = 0; lo, hi = 0., 1.
            if S.nbod > 1 and k.gaps(S, st['c'] + d).min() > f * g0: hi = 8.
            for _ in range(60):
                m = (lo + hi) / 2; lo, hi = (m, hi) if k.gaps(S, st['c'] + m * d).min() > f * g0 else (lo, m)
            e = lo * d; e[:, 2] = w * np.array([1, -1])[:S.nbod]; r = k.solve(s, mode='full', c1=st['c'] + e, most=25); gg = k.gaps(S, r['c']).min()
            if r['ok'] and not any(abs(r['c'] - a[0]).max() < 1e-6 for a in found): found.append((r['c'], gg, r['its'], f, w, r)); print('   step', n, 'answer: gap %.5e spins' % gg, r['x'][S.told].reshape(-1, 3)[:, 2].round(4), 'speeds', r['x'][S.told].reshape(-1, 3)[:, :2].round(4).tolist(), 'solves', r['its'], 'from f %g spin %g' % (f, w), flush=True)
            if not r['ok']: print('   step', n, 'not settled from f %g spin %g' % (f, w), flush=True)
    print('step', n, 'from gap %.3e:' % g0, len(found), 'answers', flush=True)
    r = min(found, key=lambda a: abs(np.log(a[1] / g0)))[5]; st = dict(c=r['c'], x=r['x'], xo=st['x'], q=r['x'][S.told].reshape(-1, 3), M0=r['M'], act=r['new'], xb=None, K=next((k_ for a, _, k_ in r['KS'] if a == 1), None))
