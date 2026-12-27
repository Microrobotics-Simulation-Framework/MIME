"""controls of the reference: closed answers, and another seat's code (r5test/soft/fe.py, own mesh, own law) on two of its scenes"""
import sys, math, copy, numpy as np, mscene as ms, mref
pi = math.pi; ring = lambda R, n=480: ms.disc(3, 3, R, n); q = .5
def one(m, **k): return ms.scene('x', ring(2.), [(ring(.5), m)], **k)
a, b = .5, 2.
r = mref.Ref(one(ms.mat(None)), q); print('spin, rigid disc in round room: work/exact-1', r.Pm[2, 2]*(4*pi/(1/a**2-1/b**2))/(1/(pi*a*a)**0)/( (1/math.sqrt(pi*a*a)/ (pi*a*a)*pi*a**4/2)**2 )-1)
s = one(ms.mat(1., lam=3.)); r = mref.Ref(s, q); f = 1/(pi*a*a)/math.sqrt(pi*a*a)       # radial force f r on a disc that can be squeezed, closed room of fluid: nothing can move
print('swell in a closed room: work (0)', r.Pm[5, 5], 'spin', r.Pm[2, 2])
s = one(ms.mat(2., lam=3., rate=1.)); s['open'] = list(range(480)); r = mref.Ref(s, q)     # free outside: v = c x inside, c a^2/x outside; stress: 2 mu c + 2 lam c - lam = -2 c - 0 (outer edge: -p + 2 mu c a2/b2.. = 0)
c = 3./(2*2+2*3+2*1*(1-a*a/b/b)); print('wants to swell, open outside: volume/exact-1', r.vol[0]/(2*c*pi*a*a)-1)
A = one(ms.mat(None), a=0.); A['given'] = [[0, 0, 1.]]; r = mref.Ref(A, q); T = 4*pi/(1/a**2-1/b**2); print('told spin: torque/exact-1', abs(r.F[0, 2])/T-1, 'sign', np.sign(r.F[0, 2]), 'W/exact-1', r.W/T-1)
sys.path[:0] = sys.argv[1:2]
import cases, fe
c, z = fe.run('sheet_0.05_1_3', .1, .5); V = c['V']; L = []; X = np.array([[0, 0], [1, 0], [0, 1.]]); g = cases.pull(X).T; M = (g[1:]-g[0]).T; k = c['kb']; cc = ms.cen(V)
s = dict(name='x', room=cases.ROOM.tolist(), open=[], fluid=ms.mat(), bodies=[dict(poly=V.tolist(), mat=ms.mat(c['G'], lam=c['lam'], k=k))], loads=[dict(body=0, f0=(k*(g[0]+M@cc)).tolist(), A=(k*M).tolist(), c=cc.tolist())], given=[None], drive=[], a=0.); r = mref.Ref(s, .5); A_, B_ = cases.probes(c); u, w = z.at(A_), r.flow(A_)[0]
print('soft sheet, other code: J %.6f mine %.6f' % (z.J, z.c0-r.Pm[0, 0]), 'flow apart', math.sqrt(((u-w)**2).sum()/(u**2).sum()))
c, z = fe.run('thin_0.3_0.5_10', .1, .5); o = ms.slot(.3, .5); s = ms.scene('x', o, [], [5, 11], ms.mat(1., n=.5), extra=[dict(side=11, p=10.)]); r = mref.Ref(s, .5); print('slot, other code: flow rate', z.out()[0], 'mine', r.Pm[0, 0]/10)
