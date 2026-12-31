"""scan.py SCENE at=.5 dir=0.7 wid=.04 n=41 top=5 ridge=0 plant=0 visc=0 seed=1: one step of a march with the OLD FLOW HELD FIXED, the mover's end place moved by q along direction dir (radians). The detector is not told where sets change or where a
fault was planted: it takes the roughest steps of the curve, halves a bracket round each, asking each time whether the middle lies on the curve from the left or on the one from the right, down to 1e-7 of the width, and calls what stays a jump. plant: % of the holding force added beyond a secret place. visc: viscosity times 1 + visc beyond it."""
import sys, json, os, time, numpy as np, multi as m, sc, jm
def fit(X, F, k, q): c = X[k].mean(); h = np.ptp(X[k]); return np.linalg.solve(np.vander((X[k] - c) / h, 4), F[k]).T @ np.vander([(q - c) / h], 4)[0]     # cubic through four places, read at q
def main(a):
    o = dict(v.split('=') for v in a[1:]); tag = o.pop('out', 'z-' + '-'.join(a).replace('=', '')); g = lambda k, v: float(o.pop(k, v)); dt, at, di, wid, n, top, ridge, plant, visc, seed = g('dt', .05), g('at', .5), g('dir', .7), g('wid', .04), int(g('n', 41)), int(g('top', 5)), g('ridge', 0), g('plant', 0), g('visc', 0), int(g('seed', 1)); mv = int(g('body', -1)); kind = o.pop('kind', 'diag'); d = sc.load(a[0]); s, p, r, _ = sc.form(d, o); assert not o, o; os.makedirs('out', exist_ok=True); st = time.time()
    if mv < 0: mv = int(np.argmax(np.abs(np.array(r(.5))).max(1)))
    sec = wid * (np.random.default_rng(seed).uniform() - .5) * .9; dr = np.zeros((s.nbod, 3)); dr[mv, :2] = np.cos(di), np.sin(di); G = jm.Go(s, dt, p, r, ridge * (s.H / .25)**2 if kind == 'law' else ridge, (lambda w: 1 + visc * (np.sum(w * dr) > sec)) if visc else None, kind=kind); hs = []
    G.run(at - dt, say=lambda q, P: hs.append(jm.size(q['F'], 1.)))
    P = G.prep(G.st); b, _ = G.fin(G.st, P); hold = np.median(np.array(hs[len(hs) // 2:] + [jm.size(b['F'], 1.)]), 0); C = {}; S = {}
    def f(q):
        if q not in C:
            P = G.prep(G.st, q * dr); v, new = G.fin(G.st, P); C[q] = v['F'] + (plant / 100 * np.tile(hold, (3, 1)).T.ravel() * np.tile([1, 0, 0], s.nbod) if q > sec else 0); S[q] = new['act']
        return C[q]
    nr = lambda x: float(100 * jm.size(x, hold).max()); X = np.linspace(-wid / 2, wid / 2, n); F = np.array([f(x) for x in X]); fnd, cut, done = [], [], []; fc = lambda q: f(q) - sum((J for x, J in cut if q > x), np.zeros(3 * s.nbod))
    while len(fnd) < top:                        # what is found is taken out of the curve before the next is looked for
        Y = np.array([fc(x) for x in X]); D2 = np.array([nr((Y[i + 1] - Y[i]) - (4 * (Y[i] - Y[i - 1] + Y[i + 2] - Y[i + 1]) - (Y[i - 1] - Y[i - 2] + Y[i + 3] - Y[i + 2])) / 6) if 5 <= i < n - 6 and i not in done else 0 for i in range(n - 1)]); i = int(D2.argmax()); done.append(i); l, h = X[i - 1], X[i + 2]; kl, kr = np.arange(i - 4, i), np.arange(i + 2, i + 6); first = nr(f(h) - f(l))
        while h - l > 1e-7 * wid: c = (l + h) / 2; v = fc(c); l, h = (c, h) if nr(v - fit(X, Y, kl, c)) < nr(v - fit(X, Y, kr, c)) else (l, c)     # nearer to the curve from the left: the jump lies further right
        J = f(h) - f(l); ch = [jm.who(s, k) for k in np.setxor1d(S[l], S[h])]; fnd.append(dict(at=l, left=nr(J), first=first, rough=float(D2[i]), change=ch, vec=(100 * jm.size(J, hold)).tolist(), tq=J[2::3].tolist(), plant=bool(l <= sec <= h)))
        if nr(J) > 1e-4: cut.append(((l + h) / 2, J)); done.pop()
    chg = sum(len(np.setxor1d(S[a_], S[b_])) for a_, b_ in zip(X[:-1], X[1:])); js = [v for v in fnd if v['left'] > 1e-4]
    json.dump(dict(X=X.tolist(), F=F.tolist(), hold=hold.tolist(), found=fnd, sec=sec, plant=plant, visc=visc, changes=chg), open('out/%s.json' % tag, 'w'))
    print(tag, 'n', len(S[X[0]]), 'hold', np.round(hold, 2), 'swing %.3f %%' % nr(np.ptp(F, axis=0)), 'sets change %d times' % chg, '| jumps', len(js), 'largest %.5f %%' % max([v['left'] for v in js], default=0), 'worst left %.1e' % max(v['left'] for v in fnd), ('PLANT %s' % ('FOUND, read %.4f' % max(v['left'] for v in fnd if v['plant']) if any(v['plant'] for v in fnd) else 'MISSED')) if plant or visc else '', 'sec %.0f GB %.2f' % (time.time() - st, jm.gb()), flush=True)
    for v in fnd: print('   at %+.5f' % v['at'], 'first %.4f' % v['first'], 'rough %.4f' % v['rough'], 'left %.6f' % v['left'], v['change'], '<- planted' if v['plant'] else '', flush=True)
if __name__ == '__main__': main(sys.argv[1:])
