"""jump3.py SCENES NAME POINT STEP OUT march=n level= lines=a-b places=12 window=.01 : after a march, every body led off its told place along a line, all over the same old flow. Largest fifth difference on each line bounds any jump in the window; one line with a planted one of .05 %"""
import sys, os, json, time, numpy as np; D = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [D]
import scene10 as sc, form as fo, step as st, run as rn
f, name, pt, dt, out = sys.argv[1:6]; o = dict(z.split('=') for z in sys.argv[6:]); dt = float(dt); lev = float(o.get('level', 1)); d = sc.load(name, f); rho = d['rho'][pt]; fkw = dict(n=64) if pt == 'HARD' else {}
F = fo.Form(d['room'], d['bodies'], rho, d['mu'], level=lev, **fkw); nb = len(d['bodies']); P, V = sc.pose(d), sc.rate(d); a, b = map(int, o.get('lines', '0-20').split('-')); M = int(o.get('places', 12)); win = float(o.get('window', .01)); R = []; T0 = time.time()
ns = sorted({int(x) for x in o['march'].split(',')}); m = st.March(F, d['q0'], P, V, alarm=False, log=lambda z: None); keep = {}
for i in range(max(ns)):
    m.advance(dt)
    if i+1 in ns: keep[i+1] = dict(m.__dict__)
for l in range(a, b):
    g = np.random.default_rng(100+l); way = g.normal(size=(nb, 3)); way /= abs(way).max(); way[:, :2] *= .7; n = ns[l % len(ns)]; s0 = g.uniform(-.3, .3)*.05; k = keep[n]; s0 = float(o.get('s0', s0))
    if 'along' in o: v = V(k['t']+dt); u = np.zeros((nb, 3)); u[:, :2] = v[:, :2]/max(abs(v[:, :2]).max(), 1e-9); u[:, 2] = way[:, 2]; way = u*np.r_[1, 1, 1]      # along the told path, each body turned at random: near bodies don't cross
    def force(e):
        m.__dict__.update(k); t1 = k['t']+dt; m.pose = lambda t: P(t)+e*way*min(1., (t-k['t'])/dt); m.rate = lambda t: V(t)+e*way/dt; return m.step(dt, m.pose(t1), m.rate(t1))['force']
    x = s0+win*np.arange(M+1)/M; Y = np.array([force(z) for z in x]); sz = np.array([max(np.hypot(*Y[:, 3*i:3*i+2].T).max(), 1e-12) for i in range(nb)]).max(); rad = [b_['R'] if 'R' in b_ else max(b_['box'])/2 for b_ in d['bodies']]; W = np.array([w for i in range(nb) for w in (1, 1, 1/rad[i])])/sz*100; Y = Y*W
    G = abs(np.diff(Y, 5, axis=0)).max(1); z = dict(line=l, march=n, s0=s0, size=float(sz), fifth=float(G.max()), change=np.ptp(Y, 0).max().item(), Y=Y.tolist())
    if l < a+3: B = Y*(1+5e-4*(x > x[0]+.553*win))[:, None]; z['planted_fifth'] = float(abs(np.diff(B, 5, axis=0)).max())
    if l < a+4:
        c = x[M//2]; z['slopes'] = {}
        for h in (1e-3, 1e-4, 1e-5, 1e-6): z['slopes']['%g' % h] = ((force(c+h)-force(c-h))/(2*h)*W).tolist()
    R.append(z); print(l, n, 'fifth %.2e %%' % z['fifth'], 'planted %.2e' % z.get('planted_fifth', 0), 'change %.2f' % z['change'], '%.0f s' % (time.time()-T0), flush=True); json.dump(dict(scene=name, point=pt, level=lev, amounts=F.n, window=win, places=M, lines=R), open(out, 'w'))
