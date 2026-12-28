"""python try1.py CASE [h]: does each kind of field work at all? (building aid, not a test)"""
import sys, math, time, numpy as np, mscene as ms, core
from core import Field
from laws.viscosity import Viscosity
from laws.volume import Volume
from laws.given import Given
from laws.conduct import Conduct
from laws.keep import Keep
from laws.swell import Swell
from laws.sieve import Sieve
from oldscene import push
T = lambda P: ms.rot(P, .3)+np.array([1.1, .7]); case = sys.argv[1]; h = float(sys.argv[2]) if len(sys.argv) > 2 else 1.; room = T(ms.PLAIN); box = T(ms.bar(3., .5, 1.6, .8)); t = time.time()
one = {('side', i): ('one', 'wall', 1.) for i in range(4)}; say = lambda *a: print(case, *a, '%.1fs' % (time.time()-t), flush=True)
if case == 'even':                                                             # told 1 on the wall, two bodies: 1 everywhere
    two = [T(ms.bar(2., 1.6, 1.4, .5, .2)), T(ms.bar(3.8, 1.75, 1.4, .5, .2))]; o = core.solve(dict(room=room, polys=two, laws=[[Conduct(1., 'T')], [Conduct(5., 'T')], [Conduct(.1, 'T')]], fields=[Field('T', 'plain', hold=one)]), h); X = ms.points(dict(room=room, bodies=[dict(poly=p) for p in two]), .2)[0]; say(abs(o.value('T', X)[-1]-1).max(), o.sp.N)
if case == 'heat':                                                             # r7plg's box, k = 100: work of heating 1 in the box
    P = T(ms.bar(3., .5, 1.6, .8)); hold = {('side', i): ('one', 'wall', 0.) for i in range(4)}
    for k in (.01, 100.): o = core.solve(dict(room=room, polys=[P], laws=[[Conduct(1., 'T')], [Conduct(k, 'T'), Given('q', 1.)]], fields=[Field('T', 'plain', ('q',), hold)]), h); say(k, 'work', o.F[:, -1]@o.Z[:, -1], 'flux into the wall', o.pull[o.sp.F['T'].col(('g', 'wall'))], 'given', ms.area(P), o.sp.N)
if case == 'near':                                                             # growth without a source: all stuffs can change volume, right end open
    for K in (1e4, 1e6, 1e8):
        o = core.solve(dict(room=room, ends=[1], polys=[box], laws=[[Viscosity(1.), Volume(K)], [Viscosity(1.), Volume(K), Given('volume rate', 1/ms.area(box))]], fields=[Field('v', 'flow', net='volume rate')]), h); X, w, n = o.sp.face(('side', 1), 0); say(K, 'outflow', (o.value('v', X, 0)[-1]*n).sum(1)@w, 'far', o.sp.F['v'].ql, 'near', o.sp.F['v'].nl, o.sp.N)
if case == 'two':                                                              # skeleton s in the box, total flow w everywhere; hard drag: the plain soft body
    L = [Given('force', push(l), i) for i, l in enumerate(ms.loads(np.array(box), ms.mat(), 0))]; n = len(L); a = core.solve(dict(room=room, polys=[box], laws=[[Viscosity(1.)], [Viscosity(10.)]+L], fields=[Field('w', 'flow', ('force',))], cases=n) | dict(laws=[[Viscosity(1., field='w')], [Viscosity(10., field='w')]+L]), h); say('one motion', np.diag(a.F[:, :n].T@a.Z[:, :n]).round(6))
    for k in (1., 1e3, 1e6, 1e9): o = core.solve(dict(room=room, polys=[box], laws=[[Viscosity(1., field='w')], [Viscosity(10., field='s'), Sieve(k, 'w', 's')]+L], fields=[Field('w', 'flow'), Field('s', 'flow', ('force',), where=(1,))], cases=n), h); say(k, np.diag(o.F[:, :n].T@o.Z[:, :n]).round(6), o.sp.N)
if case == 'both':                                                             # push, heat by rubbing, swelling by heat, one solve
    hold = {}; f = ms.loads(np.array(box), ms.mat(), 0)[0]; sc = dict(room=room, ends=[1], polys=[box], rate=10., laws=[[Viscosity(1.), Conduct(1., 'T'), Keep(1., 'T')], [Viscosity(1.), Volume(3.), Conduct(5., 'T'), Keep(2., 'T'), Swell(.3, 'T'), Given('force', push(dict(f, f0=[5., 1.])))]], fields=[Field('v', 'flow', ('force',), net='volume rate'), Field('T', 'plain', ('heating', 'loss'))]); o = core.solve(sc, h); z = o.Z[:, -1]; s = o.sp; vis = sum(z@(o.rows(l)@z) for L in s.laws for l in L if isinstance(l, Viscosity)); kept = [z@o.T[l][0]*0 for L in s.laws for l in L if isinstance(l, Keep)]; say('loops', s.loops, s.left, 'N', s.N, 'rubbing', vis)
    amt = 0.
    for r in (0, 1):
        X, W = s.points(r); amt += [1., 2.][r]*float(o.value('T', X, r)[-1]@W)*10
    say('heat stored / s', amt)
if case == 'steps':
    from core.opt import OPT; OPT['patch'] = float(sys.argv[4]) if len(sys.argv) > 4 else OPT['patch']
    for lam in [None if x == '0' else float(x) for x in sys.argv[3].split(',')]:
        P = box; L = [Given('force', push(l), i) for i, l in enumerate(ms.loads(np.array(P), ms.mat(), 0))]; n = len(L); o = core.solve(dict(room=room, polys=[P], laws=[[Viscosity(1.)], [Viscosity(1.)]+L+([Volume(lam)] if lam else [])], fields=[Field('v', 'flow', ('force',), net='volume rate')], cases=n), h); W = np.diag(o.F[:, :n].T@o.Z[:, :n]); H = o.sp.count(o.F[:, :n], o.Z[:, :n]); k = [[next((i+1 for i, x in enumerate(w) if x < e), -1) for e in (1e-2, 1e-4, 1e-6, 1e-8)] for w in H]; say(lam, W.round(5), 'steps to 1e-2, -4, -6, -8', k, 'end', [(len(w), float('%.1g' % w[-1])) for w in H], o.sp.N)
