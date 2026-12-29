"""python run3.py lim RATIO AL load[,load] key=value    one tiny push from rest, against the still references
   python run3.py block|free|press key=value ..          marches; out/NAME.json after every step"""
import sys, os, json, time, numpy as np, scene3 as sc
from march3 import March
kv = dict(v.split('=', 1) for v in sys.argv[2:] if '=' in v); ev = lambda k, d: eval(kv[k]) if k in kv else d; OPT = {k: ev(k, d) for k, d in dict(h=1., near=(.05, .15), n=5, nr=5, mh=.5, lam=1e-9, reach=1.5, its=6, tol=1e-3, share=.25, ct=3e-6).items()}
def lim():
    ratio, al, ls = float(sys.argv[2]), float(sys.argv[3]), sys.argv[4].split(','); P = kv.get('scene'); S = sc.get(P) if P else sc.block(ratio, .35, al); L = S['loads']; R = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ref', (P or 'block-%g-0.35-%g' % (ratio, al)) + '.npz'), allow_pickle=True); C = np.diag(R['C']); nm = list(R['names'])
    for l in ls:
        t = time.time(); nb = [b['name'] for b in S['bodies']]; M = March(S, [ev('stiff', 1e6) if b['ratio'] == 'rigid' else ratio for b in S['bodies']], al, **dict(OPT, its=1)); eps = 1e-6; f = lambda X, of, t: eps * sum(sc.force(p, M.x) * ((X > np.array(p['box'][0]) - 1e-9) & (X < np.array(p['box'][1]) + 1e-9)).all(1)[:, None] * (of == nb.index(p['on']))[:, None] for p in L[l]); _, r = M.share(2., True, f); c = r['work'] / 2 / eps**2; ref = C[nm.index(l)]; print(l, 'work %.6g ref %.6g  %+.2f %%' % (c, ref, 100 * (c / ref - 1)), {k: r[k] for k in ('N', 'npt', 'cgit', 'tim', 'tb', 'vol', 'dmin')}, round(time.time() - t, 1), flush=True)
        if ev('see', 0): print([float('%.2g' % (e[0] / M.m2.E[-1][0] - 1)) for e in M.m2.E[1::ev('see', 0)]])
def scenes():
    k = sys.argv[1]; G = ev('G', 100.); rho = ev('rho', 10.); T = ev('T', 1.); dt = ev('dt', .05); sh = np.array(ev('at', (0., 0., 0.))); f0 = ev('f0', 30.); room = list(map(float, ev('room', (8, 6, 6)))); mid = np.array([room[0] / 2 - .13, room[1] / 2, room[2] / 2 + .06])
    if k == 'block':
        b = sc.box('block', 1, mid + sh, (1, 1, 1)); S = dict(name=k, room=room, bodies=[b]); g = lambda t: np.sin(np.pi * t / .6)**2 if t < .6 else 0.; shape = lambda X: np.stack([1 + .5 * X[:, 2], 0 * X[:, 0], .3 + .5 * X[:, 0]], 1); return S, [G], rho, None, lambda X, of, t: f0 * g(t) * shape(X), T, dt
    if k == 'sheet':                               # thin sheet 4 x 3 x .1, ends pushed one way and the middle the other, a little push along
        b = sc.box('sheet', 1, mid + sh, ev('half', (2, 1.5, .05))); g = lambda t: np.sin(np.pi * t / .6)**2 if t < .6 else 0.; return dict(name=k, room=room, bodies=[b]), [G], rho, None, lambda X, of, t: f0 * g(t) * np.stack([0 * X[:, 0] + .3, 0 * X[:, 0], .5 - np.cos(np.pi * X[:, 0] / 2)], 1), T, dt
    if k in ('straight', 'slant', 'turn'):         # told motion of r7rf3: the body is pulled to the told speed by kap (U - u); its push is the force on the water
        import scenes3 as z3; o = z3.scene3(k, 'soft', rho); c0, Q0 = o['pose'](0.); b = sc.box('box', 1, np.array(c0) + sh, z3.HALF, np.array(Q0).tolist()); w = lambda x, t: np.asarray(o['rate'](t)[0]) + np.cross(np.asarray(o['rate'](t)[1]), x - (np.asarray(o['pose'](t)[0]) + sh)); load = lambda X, of, t: 0 * X; load.told = w; return dict(name=k, room=[8., 6., 6.], bodies=[b]), [G], rho, None, load, T, dt
    if k == 'press':                               # block between two free plates (rubber of stiffness Gp), each pushed inwards by a force that rises to P and stays
        c = np.array([3.87, 3, 4.06]) + sh; g0, h = ev('gap', .5), np.array([1.35, 1.25, .2]); d = np.array([0, 0, 1 + g0 + h[2]]); B = [sc.box('block', 1, c, (1, 1, 1)), sc.box('low', 1, c - d, h), sc.box('high', 1, c + d, h)]; P = ev('P', 100.); a = lambda t: np.sin(np.pi * t / .4)**2 if t < .2 else 1.; V = 8 * np.prod(h); sg = np.array([0, 1., -1.]); return dict(name=k, room=[8., 6., 8.], bodies=B), [G, ev('Gp', 1e5), ev('Gp', 1e5)], rho, None, lambda X, of, t: a(t) * P / V * sg[of][:, None] * np.array([0, 0, 1.]), T, dt
    if k == 'free':
        import scenes3 as z3; o = z3.scene3('free', 'soft', rho); b = sc.box('box', 1, o['c0'] + sh, o['half']); S = dict(name=k, room=[8., 6., 6.], bodies=[b]); m, I = float(np.mean(o['mass'])), np.array(o['inertia']); V = 8 * np.prod(o['half']); I = np.diag(I) if I.ndim == 1 else I; holder = {}
        def load(X, of, t):                        # force and torque as a force per volume F/V + a x r, on the present places
            F, Tq = o['load'](t); M = holder['M']; r = M.x - (M.Va @ M.x) / V; J = np.einsum('n,nij->ij', M.Va, np.einsum('n,ij->nij', (r**2).sum(1), np.eye(3)) - np.einsum('ni,nj->nij', r, r)); return np.asarray(F) / V + np.cross(np.linalg.solve(J, np.asarray(Tq)), r)
        load.hold = holder; return S, [G], rho, [2.], load, T, dt
def main():
    S, G, rho, rb, load, T, dt = scenes(); M = March(S, G, rho, rb, **OPT); getattr(load, 'hold', {})['M'] = M; M.told = getattr(load, 'told', None); M.kap = ev('kap', 1e5); nm = kv.get('tag') or '_'.join([sys.argv[1]] + [a.replace('=', '') for a in sys.argv[2:]]); os.makedirs('out', exist_ok=True); rows = []; print('stored points', len(M.x), 'map numbers', M.m.bd[0].N, flush=True)
    for i in range(int(round(T / dt))):
        o = M.step(dt, load)
        if ev('wit', 1) and (i % ev('every', 1) == 0): t = time.time(); K, R = M.second((M.e) * dt, OPT['n']); o['K2'], o['R2'] = K / max(o['K_water'], 1e-300) - 1, R / max(o['rub_last'], 1e-300) - 1; o['wsec'] = round(time.time() - t, 1)
        K, R, o['vb3'] = M.third(M.e * dt); o['K3'], o['R3'] = K / max(o['K_water'], 1e-300) - 1, R / max(o['rub_last'], 1e-300) - 1
        rows.append(o); json.dump(dict(args=sys.argv[1:], rows=rows), open('out/%s.json' % nm, 'w')); 
        if len(G) > 1: M_ = M.m.bd; o['gaps'] = [float((M_[a].fwd(q * M_[a].h)[0] - M_[b].fwd(-q * np.r_[M_[a].h[:2], M_[b].h[2]] * [-1, -1, 1])[0])[0, 2]) for a, b, q in ((2, 0, np.array([[0, 0, -1.]])), (0, 1, np.array([[0, 0, -1.]])))]
        print('gaps', np.round(o.get('gaps', []), 4), ' '.join('%s %.4g' % (k, o[k]) for k in ('t', 'K_water', 'K2', 'R2', 'K3', 'R3', 'vb3', 'K_body', 'E', 'lost', 'work', 'num', 'bal', 'strain', 'strain_rms', 'det', 'mapgap', 'dmin', 'vol', 'sec', 'mem') if k in o), 'c', np.round(o['b0']['c'], 5), 'v', np.round(o['b0']['v'], 5), 'w', np.round(o['b0']['w'], 5), 'it', o['it'], 'h', o['hist'], 'tim', o['tim'], 'N', o['N'], o['npt'], o['cgit'], flush=True)
        if min(o.get('gaps', [9])) < .297: print('gap reached: stopped'); break
        if o['dmin'] < .05: print('the coat folds: stopped'); break
lim() if sys.argv[1] == 'lim' else main()
