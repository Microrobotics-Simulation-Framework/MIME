"""oj.py PROGRAM SCENE t=.. a=..: one step from rest at the place of time t, all forces for unit motions of every body. PROGRAM: form or ref. gap= moves body 1 of two along the line of centres"""
import sys, json, os, time, numpy as np, sc
def place(d, t, gap):
    q = sc.motion(d)[0](t)
    if gap: B = d['bodies']; e = q[1, :2] - q[0, :2]; e /= np.hypot(*e); q[1, :2] = q[0, :2] + e * (B[0]['R'] + B[1]['R'] + gap)
    return q
def main(a):
    prog, n = a[:2]; o = dict(v.split('=') for v in a[2:]); tag = o.pop('out', '-'.join(a).replace('=', '')); T = [float(v) for v in o.pop('t', '0').split(',')]; A = o.pop('a', 'flag'); gaps = [float(v) for v in o.pop('gap', '0').split(',')]; sc.SAG = float(o.pop('sag', sc.SAG)); d = sc.load(n); a_ = d['rho'] / .05 if A == 'flag' else float(A); out = []; os.makedirs('out', exist_ok=True)
    for t in T:
        for g in gaps:
            t0 = time.time(); q = place(d, t, g); e = dict(d, q0=q.tolist(), move=dict(kind='line', V=(0 * q).tolist())); k = dict(o)
            if prog == 'form': import multi as m; s, *_ = sc.form(e, k); J = m.held(s, q, a_); r = dict(n=s.nun, pts=sum(s.npt))
            else: import run; f = float(k.pop('f', 1)); geo = dict(lay=.02, laywall=.05); geo.update({z[2:]: float(k.pop(z)) for z in list(k) if z.startswith('g_')}); S = sc.ref(e, k); S['rho'] = a_ * .05 if a_ else 1e-9; m = run.March(S, .05, order=1, f=f, geo=geo); r = dict(n=m.step(commit=False)['n']); J = m.J[:, 1:]
            assert not k, k; out.append(dict(t=t, gap=g, J=J.tolist(), **r)); json.dump(out, open('out/%s.json' % tag, 'w')); print(prog, n, t, g, r, 'diag', np.diag(J).round(5).tolist(), 'sym %.0e' % (abs(J - J.T).max() / abs(J).max()), 'sec %.0f' % (time.time() - t0), flush=True)
if __name__ == '__main__': main(sys.argv[1:])
