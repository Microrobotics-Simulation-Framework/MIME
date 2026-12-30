"""fatk.py books SCENE dt | cond SCENE | jump SCENE | still SCENE: a judge's attacks on R9FLM's form (frozen multi.py)"""
import sys, json, math, time, numpy as np, scipy.linalg as la, scipy.sparse as sp, multi as m
sys.argv, A = ['flmrun.py', 'none', 'm-pair'], sys.argv
src = open('flmrun.py').read().split("if sys.argv[1] == 'march':")[0]; exec(src); w, n = A[1:3]; o = dict(v.split('=') for v in A[3:]); d = json.load(open('sc/%s.json' % n)); dt = float(o.get('dt', .05)); Hc = float(o.get('H', d.get('H', .5))); rho = float(d.get('rho', 100)); bod, q0, V = told(d); s = make(tuple(d['room']), Hc, bod, rho); pose, rate = (lambda t: q0+ramp(t)[0]*V), (lambda t: ramp(t)[1]*V)
if w == 'books':
    lay = 3*Hc; fine = Many(tuple(d['room']), Hc, s.B, rho=rho, rb=0., gt=int(o.get('q', 11)), gs=int(o.get('q', 11)), gr=int(o.get('q', 11))+3); rec = []; old = s.carry
    def spy(R, v, x): rec.append(x.copy()); return old(R, v, x)
    s.carry = spy; T = float(o.get('T', .7)); O = march2(s, dt, T, pose, rate); a1, a2 = .5-12**-.5, .5+12**-.5; X = {k: rec[2*k]-a1*(rec[2*k+1]-rec[2*k])/(a2-a1) for k in range(1, len(rec)//2)}; E, D = {0: 0.}, {}
    for k, x in X.items(): M, K = fine.assemble(pose(k*dt)); x = np.asarray(x); E[k] = float(x@(M@x))/2; D[k] = dt*float(x@(K@x))
    W = np.mean([abs(r['W'])+abs(r['D']) for r in O]); f = {k: E[k]-E[k-1]+D[k]-O[k-1]['W'] for k in X}; k0 = max(f, key=f.get); print('books', n, 'H', Hc, 'dt', dt, '| energy by its sums against fine sums, worst %.3g %%' % (100*max(abs(E[k]-O[k-1]['E'])/E[k] for k in X if k > 2)), '| rubbed, worst %.3g %%' % (100*max(abs(D[k]-O[k-1]['D'])/D[k] for k in X if k > 2)), '| false energy of a step by fine sums, worst %.3g %% of the turnover at t %.2f (own %.3g)' % (100*f[k0]/W, k0*dt, 100*max(r['false'] for r in O)/W))
if w == 'jump':                                    # resistance at rest and at FLAGSHIP while the scene passes: values a hair apart along the whole path against a smooth curve
    for a in (0., rho/dt):
        Z = []; Q = np.linspace(.3, .3+float(o.get('span', .02)), int(o.get('N', 41)))
        for z in Q: J = held(s, pose(z), a); i = 3*(len(bod)-1 if n != 'm-corner' else 0); Z.append([J[i, i], J[i+1, i+1], J[i, i+1], J[i+2, i+2]])
        Z = np.array(Z); c = np.polynomial.chebyshev.chebfit(np.linspace(-1, 1, len(Q)), Z, 9); r = Z-np.polynomial.chebyshev.chebval(np.linspace(-1, 1, len(Q)), c).T; print('jump', n, 'a', a, 'stray from a smooth curve, % of the push:', (100*abs(r).max(0)/abs(Z[:, [0, 1, 0, 3]]).max(0)).round(6), 'largest step to step kink', (100*abs(np.diff(r, axis=0)).max(0)/abs(Z[:, [0, 1, 0, 3]]).max(0)).round(6))
