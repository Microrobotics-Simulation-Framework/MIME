"""rix.py OUT.json SCENE POINT key=value...: one short march from rest (smooth start) per place of a slide of the whole march; the force at every step.
SCENE: box (over the floor), disc (the same), boxes (corner over a held box's face), discs (past a held disc). slide=x (along), y (towards), turn (the last body's grid turned), both (all bodies together along the room)
part=i/n: every n-th place from i (arms share a slide); places + 1 places, both ends of the repeat. The place and the angle asked for hold at the END of the march."""
import sys, json, time, numpy as np, form as fo, step as st, run as rn, lay as ly
a = sys.argv[1:]; o = dict(z.split('=') for z in a[3:]); pt = a[2]; rho = dict(SLOW=1., FLAGSHIP=100., HARD=1000.)[pt]; rho = float(o.get('rho', rho)); dt = float(o.get('dt', .025)); K = int(o.get('steps', 4)); tr = float(o.get('ramp', .075)); g = float(o.get('gap', .04)); th = float(o.get('angle', .02))
kw = {k: rn.KEYS[k](o[k]) for k in rn.KEYS if k in o}
if kw.get('law') or kw.get('wall'): kw.setdefault('lay', dt)
kw.setdefault('n', ly.LAW['n'] if kw.get('law') else 64 if rho > 500 else 32); W = [float(z) for z in o.get('room', '6,3').split(',')]; V1 = [float(z) for z in o.get('V', '.6,-.5,.3').split(',')]
c, s = np.cos(th), np.sin(th)
if a[1] == 'box': B = [dict(box=[1., 1.])]; qe = [[2.75, .5*c+.5*abs(s)+g, th]]; V = [V1]
elif a[1] == 'disc': B = [dict(R=.5)]; qe = [[2.75, .5+g, th]]; V = [V1]
elif a[1] == 'boxes': B = [dict(box=[1.2, .8]), dict(box=[.8, .8])]; W = [6., 4.]; t2 = .5+th; c, s = np.cos(t2), np.sin(t2); low = .4*(c+s); ox = .4*(s-c); qe = [[2.75, 1.4, 0.], [2.75+.05-(-.4*c+.4*s), 1.8+g+.4*(s+c), t2]]; V = [[0, 0, 0], V1]
elif a[1] == 'discs': B = [dict(R=.5), dict(R=.4)]; W = [5.5, 4.]; qe = [[2.75, 1.4, 0.], [2.8, 1.4+np.sqrt((.9+g)**2-.05**2), th]]; V = [[0, 0, 0], V1]
qe, V = np.array(qe, float), np.array(V, float); way = lambda t: (lambda z: (tr*(z**3-z**4/2) if z < 1 else tr/2+t-tr))(min(t/tr, 1.)); spd = lambda t: (lambda z: z*z*(3-2*z))(min(t/tr, 1.)); T = K*dt
F = fo.Form(W, B, rho, level=float(o.get('level', 1)), **kw); N = int(o.get('places', 64)); L = float(o.get('span', 0)); kind = o.get('slide', 'x'); i0, np_ = [int(z) for z in o.get('part', '0/1').split('/')]; D = np.zeros_like(qe)
ux = np.unique(np.round(F.G[0].X[:, 0], 9)); mid = np.diff(ux)[len(ux)//2]
if 'span' not in o: L = 2*mid                                             # one repeat of the room's columns (their cut alternates)
if kind == 'turn':
    D[-1, 2] = 1
    if 'span' not in o: L = 4*np.pi/int((abs(np.hypot(*F.G[-1].X.T)-B[-1]['R']) < 1e-9).sum())          # two sides of the round grid: one repeat
elif kind == 'y': D[-1, 1] = 1
elif kind == 'both': D[:, 0] = 1; qe[:, 0] += W[0]/2-2.75-L/2
else: D[-1, 0] = 1
x = np.arange(N+1)*L/N+float(o.get('from', 0)); out = dict(scene=a[1], point=pt, options=o, n=int(F.n), corners=[len(G.X) for G in F.G], L=L, x=[], F=[], R1=[], gap=[], sec=[])
print(a[1:], 'n', F.n, out['corners'], 'layer', F.layer, 'L', L, flush=True)
for i in range(i0, N+1, np_):
    w = time.time(); q = qe+x[i]*D; pose = lambda t: q-(way(T)-way(t))*V; m = st.March(F, pose(0.), pose, lambda t: spd(t)*V, alarm=False, passes=int(o.get('passes', 2))); f = []; r = []
    for k in range(K): h = m.advance(dt); f.append(h['force'].tolist()); r.append((m.rl/dt).tolist())
    out['x'].append(float(x[i])); out['F'].append(f); out['R1'].append(r); out['gap'].append(h['gap']); out['sec'].append(time.time()-w); json.dump(out, open(a[0], 'w')); print(i, '%.5f' % x[i], np.round(f[-1], 3), 'gap %.4f' % h['gap'], '%.1f s' % out['sec'][-1], flush=True)
