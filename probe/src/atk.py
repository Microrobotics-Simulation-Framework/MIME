"""atk.py books|weak|turns|back|tilt ...: a judge's attacks on FADEcut (frozen files), own code round it"""
import sys, json, math, time, os, numpy as np, scipy.sparse as sp, scipy.linalg as la
import two, scene9
from two import march, held
from run9 import form
w = sys.argv[1]; o = dict(v.split('=') for v in sys.argv[2:]); g = lambda k, d: float(o.get(k, d)); cell, dt, rho = g('cell', .5), g('dt', .05), g('rho', 100); kind = o.get('kind', 'box'); os.makedirs('out', exist_ok=True); ra = scene9.ramp
body = dict(R=.71) if kind == 'disc' else dict(box=(1.9, 1.3)); L = (12, 12) if g('big', 0) else (8, 6); mk = lambda **k: form(kind, cell, rho/dt, L=L, rho=rho, rb=0., **body, **k)
def told(q0, V, T): return (lambda t: np.array(q0)+ra(t)[0]*np.array(V)), (lambda t: ra(t)[1]*np.array(V))
if w == 'books':                                   # the same functions, sums with finer points: does the true energy ever rise beyond the work?
    s = mk(); fine = mk(**({'gr': 10, 'gt': 9} if kind == 'disc' else {'gt': 9, 'gp': 10})); rec = []; old = s.mats
    def spy(c, x=None, v=(0, 0, 0)):
        if x is not None: rec.append((np.array(c), x.copy()))
        return old(c, x, v)
    s.mats = spy; q0 = [3.4, 2.9, .37] if kind == 'box' else [3.4, 2.9, 0]; pose, rate = told(q0, (.8, .45, g('spin', .3)), g('T', 1)); O = march(s, dt, g('T', 1), pose, rate); X = {}
    a1, a2 = .5-12**-.5, .5+12**-.5
    for n in range(1, len(rec)//2): (c1, y1), (c2, y2) = rec[2*n], rec[2*n+1]; d = (y2-y1)/(a2-a1); X[n] = y1-a1*d     # state after step n
    E2, D2 = {0: 0.}, {}
    for n, x in X.items(): M, K = fine.mats(pose(n*dt))[:2]; E2[n] = float(x@(M@x))/2; D2[n] = dt*float(x@(K@x))
    tot = np.mean([abs(r['W'])+abs(r['D']) for r in O]); f = [E2[n]-E2[n-1]+D2[n]-O[n-1]['W'] for n in X]; own = [O[n-1]['E']-(O[n-2]['E'] if n > 1 else 0)+O[n-1]['D']-O[n-1]['W'] for n in X]
    print('books', kind, 'cell', cell, 'dt', dt, 'rho', rho, '| energy by own sums against fine sums, worst %.3g %%' % (100*max(abs(E2[n]-O[n-1]['E'])/max(E2[n], 1e-9) for n in X if n > 2)), '| rubbed, worst %.3g %%' % (100*max(abs(D2[n]-O[n-1]['D'])/max(D2[n], 1e-9) for n in X if n > 2)), '| false energy of a step by fine sums, worst %.4f %% of the turnover (own sums %.4f)' % (100*max(f)/tot, 100*max(own)/tot))
if w == 'weak':                                    # condition and the weakest functions over many poses
    r = np.random.default_rng(int(g('seed', 5))); s = mk(); A_ = []; m = r.uniform; C = L[0]/2, L[1]/2
    for i in range(int(g('n', 60))):
        c = np.array([C[0]+m(-.6, .6), C[1]+m(-.5, .5), m(0, 6.28) if kind == 'box' else 0.]); s.rho = rho/dt if rho else 0.; s.rb = 0.; M, K = s.mats(c); A = (M+K).tocsr(); f = s.lists(c)[0][3:]; A = A[f][:, f].toarray(); d = np.diag(A); k = d > 0; A = A[np.ix_(k, k)]; d = d[k]; B = A/np.sqrt(d[:, None]*d); e = la.eigvalsh(B); F = held(s, c, rho/dt, (.6, .8, 0)); y = s.mats
        n1 = r.standard_normal(B.shape)*1e-12; n1 = (n1+n1.T)/2; b = -np.asarray((M+K).tocsr()[f][:, :3]@two.turn(np.array([.6, .8, 0]), -c[2])).ravel()[k]/np.sqrt(d); x0 = la.solve(B, b, assume_a='sym'); x1 = la.solve(B+n1, b, assume_a='sym'); A_.append((e[0], e[-1], d.min()/d.max(), abs((b@x1-b@x0)/(b@x0)), int((~k).sum())))
    A_ = np.array(A_); print('weak', kind, 'cell', cell, 'rho/dt', rho/dt, '| least eigenvalue of the scaled matrix %.2e, greatest %.1f, condition up to %.1e, lightest function %.1e of the heaviest, 1e-12 noise moves the push by up to %.1e, functions without energy %d' % (A_[:, 0].min(), A_[:, 1].max(), (A_[:, 1]/A_[:, 0]).max(), A_[:, 2].min(), A_[:, 3].max(), A_[:, 4].max()))
if w == 'turns':
    om = g('om', 4); T = g('T', 9.5); q0 = [L[0]/2+.13, L[1]/2-.08, 0.]; pose, rate = told(q0, (0, 0, om), T); s = mk(); O = march(s, dt, T, pose, rate); q = np.array([r['F'] for r in O]); t = np.array([r['t'] for r in O]); json.dump([{k: np.asarray(v).tolist() for k, v in r.items()} for r in O], open('out/turns-%s-%g-%g-%g.json' % (kind, cell, dt, rho), 'w'))
    k = t > .5*T; j = np.abs(np.diff(q[:, 2], 2))[k[2:]]; print('turns', kind, 'cell', cell, 'dt', dt, 'turned', round(pose(T)[2]/6.2832, 2), 'times | torque', q[k, 2].min(), 'to', q[k, 2].max(), '| kink of a step, worst %.3g %%' % (100*j.max()/abs(q[k, 2]).mean()), '| side force up to %.3g' % abs(q[k, :2]).max(), '| births', sum(r['born'] for r in O), 'false energy', max(r['book'] for r in O), 'E', O[-1]['E'])
if w == 'back':                                    # there and back again, twice, turning a little
    T = g('T', 4); A = g('A', 1.1); p = 2*math.pi/2; z = lambda t: (A/2*(1-math.cos(p*t)), A/2*p*math.sin(p*t)); al = g('dir', .3); u = np.array([math.cos(al), math.sin(al), .25]); q0 = np.array([L[0]/2-.5*A*u[0], L[1]/2-.5*A*u[1], g('th', .2) if kind == 'box' else 0]); s = mk(); O = march(s, dt, T, lambda t: q0+z(t)[0]*u, lambda t: z(t)[1]*u); q = np.array([r['F'] for r in O]); json.dump([{k: np.asarray(v).tolist() for k, v in r.items()} for r in O], open('out/back-%s-%g-%g-%g.json' % (kind, cell, dt, g('dir', .3)), 'w'))
    d3 = np.linalg.norm(np.diff(q[:, :2], 3, axis=0), axis=1)[3:]; print('back', kind, 'cell', cell, 'dt', dt, '| force up to', np.linalg.norm(q[:, :2], axis=1).max(), '| roughness (third difference) worst', d3.max(), 'median', np.median(d3), '| births', sum(r['born']+r['dropped'] for r in O), '| false energy', max(r['book'] for r in O), '| end E', O[-1]['E'])
