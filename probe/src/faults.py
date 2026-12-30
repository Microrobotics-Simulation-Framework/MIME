"""faults.py: planted faults, read by rec.py, on a cheap working code: one backward step from rest on a coarse fitted mesh that is stretched as the box moves (smooth in the place: must pass), and the same with a mesh built anew at every place (must be seen). python faults.py 1, 2, 3 -> faults.txt"""
import sys, json, numpy as np
import scene9, rec, ale9, fem8, example8
from rec import Rec
P = 'FLAGSHIP'; say = lambda *a: (print(*a, flush=True), open('faults.txt', 'a').write(' '.join(map(str, a))+'\n'))
fl = ale9.Flow('glide-box', P, .05, 2.5); fl.m = dict(fl.m); u0 = np.zeros(fl.n2); memo = {}
def smooth(q):                                     # push that moves the box at unit speed after one step from rest, at place 3.65+q
    q = float(q)
    fl.m['pose'], fl.m['rate'] = (lambda t: np.array([3.65+q, 3.05, 0.])), (lambda t: np.array([1., 0, 0])); return fl.step(0., None, 1., u0, None, None)[1][:2]
def rebuilt(q): S = scene9.one('sweep-box-x', q, P); F = fem8.Fem(S, fem8.mesh([S.bodies[0].outline], S.room, 2., 4., S.rho0**-.5), k=3); return scene9.resistance(S, F.P)[:2, 0], F.nt
def bad(q): S = scene9.one('sweep-box-x', q, P); r = example8.solve(S); return scene9.resistance(S, r['P'])[:2, 0], r['n']
part = sys.argv[1]; Q = np.arange(33)/64; A = np.array([smooth(q) for q in (Q if part == '1' else Q[:1])]); truth = (Q, A)
def sweep(F, name, counts=None): r = Rec(name, 'sweep-box-x', P); [r.add(q, f, unknowns=1000 if counts is None else counts[i]) for i, (q, f) in enumerate(zip(Q, F))]; return r
if part == '1':
    r = sweep(A, 'smooth'); w = r.row(truth); say('CONTROL smooth form: force', w['force'], 'jump %.2g %%' % w['jump_pct'], w['jump'], 'spread %.2g %%' % w['spread_pct'], 'changes', w['changes'])
    w = sweep(A, 'x', [1000+(i == 9) for i in range(len(Q))]).row(truth); say('PLANTED one unknown more at one place -> changes', w['changes'], w['counts'])
    for x in (.8, 1.2, 4.9, 5.1): w = sweep(A*(1+x/100), 'x').row(truth); say('PLANTED force %+.1f %% ->' % x, '%.2f' % w['err_worst'], w['force'])
    step = lambda q, J: (q > .3777)*J/100*np.linalg.norm(A[0])*np.array([1., 0])
    for J in (.05, .2, .9, 1.1):
        f = lambda q: smooth(q)+step(q, J); r = sweep(A+np.array([step(q, J) for q in Q]), 'x'); z = r.zoom(f); w = r.row(truth); say('PLANTED jump %.2f %% at .3777 -> jump %.3f %% %s, zoom leaves %.3f %% at %.4f, is a jump: %s' % (J, w['jump_pct'], w['jump'], z['left_pct'], z['at'], z['is_jump']))
    z = sweep(A, 'x').zoom(smooth); say('CONTROL zoom on the smooth form: leaves %.2g %% of a first step %.2g %%, is a jump: %s' % (z['left_pct'], z['first_pct'], z['is_jump']))
    steep = lambda q: smooth(q)*(1+.01*np.tanh((q-.3777)/.004)); r = sweep(np.array([steep(q) for q in Q]), 'x'); z = r.zoom(steep); say('CONTROL a steep smooth slope (2 %% within .01 cell): jump %.2f %%, zoom leaves %.2g %%, is a jump: %s' % (r.jump()[0], z['left_pct'], z['is_jump']))
    B = [rebuilt(q) for q in Q]; r = sweep([b[0] for b in B], 'rebuilt', [b[1] for b in B]); r.zoom(lambda q: rebuilt(q)[0]); w = r.row(truth); say('REAL FAULT mesh built anew at each place (coarse): force %.2f %% %s, jump %.3f %%, is a jump: %s, counts change: %s %s' % (w['err_worst'], w['force'], w['jump_pct'], w['is_jump'], w['changes'], w['counts']))
    B = [bad(q) for q in Q[::4]]; r = Rec('example8', 'sweep-box-x', P); [r.add(q, b[0], unknowns=b[1]) for q, b in zip(Q[::4], B)]; w = r.row((Q[::4], A[::4])); say('REAL FAULT example8 (points ignore outlines): force %.1f %% %s, jump %.2f %% %s' % (w['err_worst'], w['force'], w['jump_pct'], w['jump']))
if part == '2':
    r = Rec('x', 'sweep-box-x', P); r.add(0, A[0]); q0 = .21; e = .04; D = lambda e: (smooth(q0+e)-smooth(q0-e))/2/e; own = (4*D(e/2)-D(e))/3          # stands in for a form's own gradient
    for name, g in (('CONTROL right gradient', own), ('PLANTED gradient +.05 %', own*1.0005), ('PLANTED gradient +1 %', own*1.01)): k = r.gradient(smooth, q0, g); w = r.row(); say(name, '-> own off by %.2g %% (ladder agrees to %.2g %%): %s; one slope: %s (apart %.2g %%)' % (k['own_pct'], k['ladder_pct'], w['own_gradient'], k['one_slope'], k['apart_pct']))
    for J in (1e-4, 1e-3, 1e-2, .1): k = r.gradient(lambda q: smooth(q)+(q > q0+3e-5)*J/100*np.linalg.norm(A[0])*np.array([1., 0]), q0); say('PLANTED jump %.0e %% beside the place -> one slope: %s (apart %s %%)' % (J, k['one_slope'], '%.3g' % k['apart_pct']))
if part == '3':
    for x in (0., 2e-5, 5e-5, 1e-4, 2e-4, 1e-3):
        g = ale9.Flow('glide-disc', P, .05, 2.5, order=1); L = g.run(.6, x, say=99); r = Rec('march', 'glide-disc', P); [r.add(l[0], l[1:3], energy=l[4], work=l[5], spent=l[6], handed=l[7], unknowns=1) for l in L]; w = r.row(); n = Rec('m', 'g', P); [n.add(l[0], l[1:3], energy=l[4], work=l[5], spent=l[6]) for l in L]; v = n.row(); say('%s old speeds x (1 + %.0e) -> false energy worst step %.3g %%, sum %.3g %%: %s; lost %.1f %%. Without `handed`: %.3g %% %s' % ('CONTROL' if x == 0 else 'PLANTED', x, w['false_worst'], w['false_sum'], w['energy'], w['lost_sum'], v['false_worst'], v['energy']))
    for n, v in (('round 8 stripped coat, turning box', (1.2, 8.7, 15.5)), ('round 8 form 1', (5., 3.3, 1.7)), ('perfect first order', (2.1, 1.05, .5))): t = rec.trend([dict(dt=.05/2**i, err_worst=e) for i, e in enumerate(v)]); say('trend,', n, v, '-> grows:', t['grows'], 'falls:', t['falls'])
