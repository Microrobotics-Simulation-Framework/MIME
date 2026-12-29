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
    r['P'] = (M.m.bd[0].fwd(pr)[0] - x0).tolist(); rows.append(r); json.dump(dict(case=o, args=sys.argv[1:], rows=rows), open('out/%s.json' % tag, 'w'))
    print(' '.join('%s %.4g' % (k, r[k]) for k in ('t', 'K_water', 'K3', 'R3', 'vb3', 'K_body', 'E', 'work', 'bal', 'strain', 'strain_rms', 'mapgap', 'dmin', 'vol', 'sec', 'mem')), 'c', np.round(r['b0']['c'], 5), 'v', np.round(r['b0']['v'], 5), 'it', r['it'], 'h', r['hist'], 'tim', r['tim'], flush=True)
