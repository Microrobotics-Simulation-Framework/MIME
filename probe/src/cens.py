"""cens.py SCENE key=value: march; from t0 on, at every step switch each function near the cut (mass within `band` of it), one at a time, at the same place with the same old flow. % of the holding force.
keep=3: for the largest `keep` of the run, follow the march some steps with the function switched once."""
import sys, json, os, time, numpy as np, multi as m, sc, jm
def main(a):
    o = dict(v.split('=') for v in a[1:]); tag = o.pop('out', 'c-' + '-'.join(a).replace('=', '')); dt = float(o.pop('dt', .05)); t0 = float(o.pop('t0', .4)); T = float(o.pop('T', 1.)); band = float(o.pop('band', 10)); d = sc.load(a[0]); s, p, r, _ = sc.form(d, o); assert not o, o; os.makedirs('out', exist_ok=True); st = time.time(); G = jm.Go(s, dt, p, r); H = []; Fs = []
    while G.st['n'] < round(T / dt):
        P = G.prep(G.st); base, new = G.fin(G.st, P); real = np.setxor1d(new['act'], G.st['act']); w = dict(t=P['t'], F=base['F'].tolist(), n=base['n'], real=len(real), pts=P['npt'], false=base['false'] / max(abs(base['W']), 1e-300), J=[])
        if P['t'] > t0 - 1e-9:
            rat = P['d'][G.may] / (s.tau * G.alone[G.may]); c = np.flatnonzero((rat > 1 / band) & (rat < band)); on = new['act']
            for k in c: i = G.may[k]; q, _ = G.fin(G.st, P, np.setxor1d(on, [i])); w['J'].append([int(i), jm.who(s, i), float(rat[k]), bool(i in G.st['act']), (q['F'] - base['F']).tolist(), (q['F1'] - base['F1']).tolist()])
            q, _ = G.fin(G.st, P); w['noise'] = float(abs(q['F'] - base['F']).max())
        H.append(w); json.dump(H, open('out/%s.json' % tag, 'w')); G.st = new
    F = np.array([w['F'] for w in H if w['t'] > t0 - 1e-9]).reshape(-1, s.nbod, 3); hold = np.median(np.hypot(F[..., 0], F[..., 1]), 0); J = [(w['t'], *j) for w in H for j in w['J']]; z = np.array([100 * jm.size(j[5], hold) for j in J]); top = z.max(1); ra = np.array([j[3] for j in J]); near = (ra > 1 / 3) & (ra < 3); room = np.array([j[2][0] == 'r' for j in J])
    print(tag, 'n %d' % H[-1]['n'], 'hold', np.round(hold, 2), 'switched', len(J), 'near', near.sum(), 'changes a step %.1f' % np.mean([w['real'] for w in H if w['t'] > t0]), '| largest %.4f near %.4f' % (top.max(), top[near].max()), 'by body', np.round(z[near].max(0), 4), 'rms near %.4f' % np.sqrt((top[near]**2).mean()), 'over .1: %d .01: %d .001: %d' % tuple((top[near] > v).sum() for v in (.1, .01, .001)), 'largest room %.4f bodies %.4f' % (top[near & room].max(initial=0), top[near & ~room].max(initial=0)), 'noise %.1e' % (100 * max(w.get('noise', 0) for w in H) / hold.min()), 'sec %.0f GB %.2f' % (time.time() - st, jm.gb()), flush=True)
    for k in np.argsort(-top)[:8]: j = J[k]; print('   t %.3f' % j[0], j[2], 'mass/cut %.2f' % j[3], 'was on' if j[4] else 'was off', '%', np.round(z[k], 4), 'of which stage 1', np.round(100 * jm.size(j[6], hold), 4), flush=True)
if __name__ == '__main__': main(sys.argv[1:])
