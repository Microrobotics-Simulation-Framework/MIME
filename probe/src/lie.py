"""lie.py OUT.json SCENE POINT key=value...: the same told march with the round bodies' grids laid at other angles; a disc is the same at every angle, so the whole spread is the grid's.
file=fresh.json dt=.05 at=1.1 K=6 (march of K steps that ENDS at the told time `at`, smooth start over the first two; K=0: the scene's own march from t = 0 to `at`)
lies=b:z,b:z;... each item one laying: body b's grid turned by z of its OWN sides. none: 8 each over two sides (one repeat); only=b: of body b alone
D.key, S.key: of the first and the second body (n sn g smax L B m); anything else: the form's keys (law eps degree theta level passes H ...)"""
import sys, json, time, importlib, numpy as np, form as fo, step as st, run as rn, scene10 as sc, lay as ly
def count(F, b): return int((abs(np.hypot(*F.G[b+1].X.T)-F.circ[b+1]) < 1e-9).sum())
def main(a):
    out, name, pt = a[:3]; o = dict(z.split('=', 1) for z in a[3:]); d = sc.load(name, o.get('file', 'fresh.json')); st.GUESS = int(o.get('guess', 1)); st.EACH = int(o.get('each', 0)); rho = float(o.get('rho', dict(d['rho'], SLOW=1e-3)[pt])); dt = float(o.get('dt', .05)); at = float(o.get('at', 1.1)); K = int(o.get('K', 6)); PM = importlib.import_module(o.get('prog', 'step')); PM.AGAIN = int(o.get('again', 0)); pw = dict(passes=int(o.get('passes', 2))) if o.get('prog') != 'new' else {}; kw = {k: rn.KEYS[k](o[k]) for k in rn.KEYS if k in o}; kw.setdefault('n', 64 if rho > 500 else 32); kw.get('law') and 'n' not in o and kw.update(n=ly.LAW['n'])
    if kw.get('law') or kw.get('wall'): kw.setdefault('lay', dt)
    for i, c in enumerate('DSE'):
        for k, v in o.items():
            if k.startswith(c+'.'): d['bodies'][i][k[2:]] = int(v) if k[2:] in ('n', 'm') else float(v)
    F = fo.Form(d['room'], d['bodies'], rho, d['mu'], level=float(o.get('level', 1)), **kw); ns = [count(F, b) if F.circ[b+1] else 0 for b in range(F.nb-1)]; P, V = sc.pose(d), np.array(d['move']['V'], float)
    if 'gap' in o: q = P(at); r = [b['R'] for b in d['bodies']]; u = q[1, :2]-q[0, :2]; u /= np.hypot(*u); far = (r[0]+r[1]+float(o['gap']))*u+q[0, :2]-q[1, :2]; d['q0'][1][:2] = (np.array(d['q0'][1][:2])+far).tolist(); P = sc.pose(d)       # the whole way moved off, so that the gap at `at` is this
    if K: T = K*dt; tr = 2*dt if K > 1 else 1e-9; rp = lambda t: sc.ramp(t, tr); pose = lambda t: P(at)-(rp(T)[0]-rp(t)[0])*V; rate = lambda t: rp(t)[1]*V
    else: pose, rate = P, sc.rate(d)
    N = K or int(round(at/dt)); J = [[(int(z.split(':')[0]), float(z.split(':')[1])) for z in y.split(',')] for y in o['lies'].split(';')] if 'lies' in o else [[(0, 0.)]]+[[(b, .25*j)] for b in range(len(ns)) if ns[b] and o.get('only', str(b)) == str(b) for j in range(1, 8)]
    R = dict(scene=name, point=pt, rho=rho, options=o, sides=ns, amounts=F.n, corners=[len(G.X) for G in F.G], layer=float(getattr(F, "layer", 0)), steps=N, dt=dt, runs=[]); print(name, pt, o, 'n', F.n, R['corners'], ns, flush=True)
    for L in J:
        z = np.zeros((F.nb-1, 3))
        for b, x in L:
            if b < 10: z[b, 2] = x*2*np.pi/ns[b]
            else: z[b-10, 0] = x                                         # b >= 10: body b - 10 moved by x along x, a true change of the scene
        w = time.time(); m = PM.March(F, pose(0.)+z, lambda t: pose(t)+z, rate, alarm=False, **pw, log=print); r = dict(lie=L, move=[], F=[], push=[], R1=[], book=[], res=[], gap=[], t=[], end='done')
        try:
            for i in range(N): h = m.advance(dt); r['move'].append(h.get('moves', h.get('change', [z[:] for z in getattr(PM, 'MOVE', [])]))); getattr(PM, 'MOVE', []).clear(); r.setdefault('pf', []).append(h.get('passforce')); r['F'].append(np.ravel(h['force']).tolist()); r['push'].append(np.ravel(h.get('push', h['force'])).tolist()); getattr(m, 'rl', None) is not None and r['R1'].append((m.rl/dt).tolist()); r['book'].append([float(h['book1']), float(h.get('book2', 0)), float(h['energy'])]); r['res'].append([x[1:3] for x in h.get('res', [[0, 0, 0]])]); r['gap'].append(h['gap']); r['t'].append(h['t'])
        except st.Stop as e: r['end'] = str(e)
        r['sec'] = time.time()-w; R['runs'].append(r); json.dump(R, open(out, 'w')); print(L, r['end'], np.round(r['F'][-1], 3), 'left %.1e' % max(x[0] for y in r['res'] for x in y), '%.0f s' % r['sec'], flush=True)
if __name__ == '__main__': main(sys.argv[1:])
