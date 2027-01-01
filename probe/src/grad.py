"""grad.py SCENE POINT STEPS th=: after STEPS steps, one more step with the moving body's place (and, in proportion, its way in the step) shifted by +-h: slope of the end force and of the push, h from 1e-2 to 1e-6. One slope at all h = differentiable, no jump on the ladder."""
import sys, json, numpy as np, copy, scene10 as sc, form as fo, thr
def main(a):
    d = sc.load(a[0]); rho = d['rho'][a[1]]; o = dict(z.split('=') for z in a[3:]); F = fo.Form(d['room'], d['bodies'], rho, d['mu'], **({'n': 64} if a[1] == 'HARD' else {})); P, V = sc.pose(d), sc.rate(d); m = thr.March3(F, d['q0'], P, V, alarm=False, passes=2, end=True, th=float(o.get('th', .875))); dt = .05
    for i in range(int(a[2])): m.advance(dt)
    K = ('x', 'xo', 'M0', 'v', 'vo', 'q', 't', 'k'); S = {k: copy.copy(getattr(m, k)) for k in K}; b = int(np.argmax(np.abs(np.array(d['move']['V'])).sum(1))); E = np.zeros_like(np.array(d['q0'], float)); E[b, 0] = 1.; rows = []; f = {}
    def go(h):
        [setattr(m, k, v) for k, v in S.items()]; t0 = S['t']; m.pose = lambda t: np.array(P(t), float)+h*(t-t0)/dt*E; m.rate = lambda t: np.array(V(t), float)+(h/dt*E if t > t0+1e-12 else 0*E); r = m.advance(dt); return np.r_[r['force'], r['push']]
    for h in (1e-2, 3e-3, 1e-3, 3e-4, 1e-4, 1e-5, 1e-6): u = go(h); v = go(-h); g = (u-v)/(2*h); rows.append([h, *g.tolist()]); print('h %.0e slope end force' % h, np.round(g[3*b:3*b+3], 6).tolist(), 'push', np.round(g[3*F.nb-3+3*b:3*F.nb+3*b], 6).tolist(), flush=True)
    json.dump(dict(args=a, rows=rows), open('out/grad_%s.json' % '-'.join(a).replace('=', ''), 'w'))
main(sys.argv[1:])
