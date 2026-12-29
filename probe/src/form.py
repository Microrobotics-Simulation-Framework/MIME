"""The form under test (march3.py and what it imports: copied, not changed) on the scenes of cases.py.   python form.py CASE key=value.."""
import sys, os, json, time, numpy as np, scene3 as sc, cases
from march3 import March
kv = dict(v.split('=', 1) for v in sys.argv[2:]); ev = lambda k, d: eval(kv[k]) if k in kv else d
o = cases.get(sys.argv[1]); dt, T = ev('dt', .05), ev('T', o['T']); b = sc.box('block', 1, np.array(o['c']) + np.array(ev('at', (0, 0, 0))), o['h'], cases.Q(o).tolist()); a, A = np.array(o['a']), np.array(o['A'])
OPT = {k: ev(k, d) for k, d in dict(h=1., near=(.05, .15), n=5, nr=5, its=6, tol=1e-3).items()}
M = March(dict(name='block', room=list(cases.ROOM), bodies=[b]), [o['G']], o['rho'], [o['rb']], **OPT); load = lambda X, of, t: o['f0'] * cases.g(o, t) * (a + X @ A.T); pr = cases.probes(o); x0 = M.m.bd[0].fwd(pr)[0]; rows = []; os.makedirs('out', exist_ok=True); tag = kv.get('tag', 'form_' + sys.argv[1]); print('stored points', len(M.x), 'even', M.m.mir, flush=True)
for i in range(int(round(T / dt))):
    try: r = M.step(dt, load)
    except Exception as e: print('STOPPED at step', i + 1, repr(e)[:300]); json.dump(dict(case=o, args=sys.argv[1:], rows=rows, stopped=repr(e)[:300]), open('out/%s.json' % tag, 'w')); break
    K, R, r['vb3'] = M.third(M.e * dt); r['K3'], r['R3'] = K / max(r['K_water'], 1e-300) - 1, R / max(r['rub_last'], 1e-300) - 1
    if ev('look', 0):                              # where does the water run away? largest speeds on a scattered net, their place in the block's own axes, distance to floor; how much sum weight lies near
        from scipy.stats import qmc
        m = M.m2; L = np.array(cases.ROOM); x = qmc.Sobol(3, seed=7).random_base2(17) * (L - [0, 3, 0]) + [0, 3, 0]; _, ins = m.shares(x); x = x[~ins]; u, g_ = m.flow(x, True); q = np.linalg.norm(u, axis=1); k = np.argsort(-q)[:6]; X = m.bd[0].inv(x[k])
        for a_, b_, c_ in zip(k, X, x[k]): print('   look speed %.3g at' % q[a_], c_.round(3), 'own axes', b_.round(3), 'past the face', (np.abs(b_) - m.bd[0].h).round(3), flush=True)
        n_ = [int((q > v * np.abs(r['b0']['v']).max()).sum()) for v in (1.5, 3, 10, 100)]; cc = np.abs(m.c[:, 0]); fam = [(m.F[i][1], float(cc[a0:a1].max())) for i, (a0, a1) in enumerate(m.fam)]; print('   look share of net over 1.5, 3, 10, 100 body speeds', [round(v / len(q), 6) for v in n_], 'largest numbers', [(a_, '%.3g' % b_) for a_, b_ in fam], flush=True)
    r['P'] = (M.m.bd[0].fwd(pr)[0] - x0).tolist(); rows.append(r); json.dump(dict(case=o, args=sys.argv[1:], rows=rows), open('out/%s.json' % tag, 'w'))
    print(' '.join('%s %.4g' % (k, r[k]) for k in ('t', 'K_water', 'K3', 'R3', 'vb3', 'K_body', 'E', 'work', 'bal', 'strain', 'strain_rms', 'mapgap', 'dmin', 'vol', 'sec', 'mem')), 'c', np.round(r['b0']['c'], 5), 'v', np.round(r['b0']['v'], 5), 'it', r['it'], 'h', r['hist'], 'tim', r['tim'], flush=True)
