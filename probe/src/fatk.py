"""fatk.py books SCENE dt | cond SCENE | jump SCENE | still SCENE: a judge's attacks on R9FLM's form (frozen multi.py)"""
import sys, json, math, time, numpy as np, scipy.linalg as la, scipy.sparse as sp, multi as m
sys.argv, A = ['flmrun.py', 'none', 'm-pair']+[v for v in sys.argv if v.startswith('own=')], sys.argv
src = open('flmrun.py').read().split("if sys.argv[1] == 'march':")[0]; exec(src); w, n = A[1:3]; o = dict(v.split('=') for v in A[3:]); d = json.load(open('sc/%s.json' % (n if w != 'orbit' else 'm-pair'))); dt = float(o.get('dt', .05)); Hc = float(o.get('H', d.get('H', .5))); rho = float(d.get('rho', 100)); bod, q0, V = told(d); s = make(tuple(d['room']), Hc, bod, rho); pose, rate = (lambda t: q0+ramp(t)[0]*V), (lambda t: ramp(t)[1]*V)
m.GX.update({k: np.polynomial.legendre.leggauss(k) for k in range(21, 48)})   # only for my finer sums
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
if w == 'orbit':                                   # body 1 goes round held disc 0 several times at a fixed gap: tangential and radial force must be smooth; books
    R0, R1, gp = 1., .2, float(o.get('gap', .01)); bod = [dict(R=R0), dict(R=R1)] if n != 'box' else [dict(R=R0), dict(box=[.4, .3])]; ro = R0+(R1 if n != 'box' else .15)+gp; om = float(o.get('om', 1)); T = float(o.get('T', 13)); s = make((6, 6), Hc, bod, 100.); c = np.array([3.03, 2.97]); al = lambda t: .3+om*ramp(t)[0]; e = lambda a: np.array([math.cos(a), math.sin(a)]); roll = 1. if n == 'box' else 0.
    P = lambda t: np.array([[*c, 0], [*(c+ro*e(al(t))), roll*(al(t)-math.pi/2)]]); Q = lambda t: np.array([[0, 0, 0], [*(ro*om*ramp(t)[1]*np.array([-math.sin(al(t)), math.cos(al(t))])), roll*om*ramp(t)[1]]])
    O = march2(s, dt, T, P, Q); t = np.array([r['t'] for r in O]); F = np.array([r['F'][1] for r in O]); er = np.array([e(al(x)) for x in t]); et = np.stack([-er[:, 1], er[:, 0]], 1); tg, rd = (F[:, :2]*et).sum(1), (F[:, :2]*er).sum(1); k = t > .6*T; W = np.mean([abs(r['W'])+abs(r['D']) for r in O]); print('orbit', n, 'gap', gp, 'dt', dt, 'H', Hc, 'rounds %.2f' % ((al(T)-.3)/6.2832), '| push along %.4g to %.4g, across %.4g to %.4g | kink of a step, worst %.3g %% of the push' % (tg[k].min(), tg[k].max(), rd[k].min(), rd[k].max(), 100*np.abs(np.diff(tg, 2))[k[2:]].max()/abs(tg[k]).mean()), '| births', sum(r['born'] for r in O), '| false energy, worst %.2g %%' % (100*max(r['false'] for r in O)/W), flush=True)

def linepts(s, C, g):                              # points on lines along the box's first axis, every line cut at the box's lattice, the disc's rings, the room's cell lines and both outlines: no strip can be missed
    C = np.real(np.asarray(C)); ib = [i for i, b in enumerate(s.B) if isinstance(b, Box)][0]; bx, cb = s.B[ib], C[ib]; a, b = bx.box; ca, sa = np.cos(cb[2]), np.sin(cb[2]); Lx, Ly = s.X.b[-1], s.Y.b[-1]; loc = lambda P: np.array([[ca, sa], [-sa, ca]])@(np.asarray(P)-cb[:2])
    cir = [(loc(C[i, :2]), b_.R+np.r_[0., b_.sb]) for i, b_ in enumerate(s.B) if i != ib]; cor = np.array([loc(P) for P in ((0, 0), (Lx, 0), (0, Ly), (Lx, Ly))]); vb = np.concatenate([bx.T.b, [-b, b], cor[:, 1]]+[c[1]+z*r for c, r in cir for z in (-1, 1)]); vb = np.unique(np.round(vb[(vb >= cor[:, 1].min()) & (vb <= cor[:, 1].max())], 12)); vb = np.unique(np.concatenate([np.linspace(p, q, 1+int(np.ceil((q-p)/.08))) for p, q in zip(vb[:-1], vb[1:])]))
    z, zw = np.polynomial.legendre.leggauss(g); out, ow = [], []
    for p, q in zip(vb[:-1], vb[1:]):
        th = (z+1)/2*math.pi; tw = zw*math.pi/2*np.sin(th)/2*(q-p)          # crowded towards both ends: square roots at a tangent line
        for v, wv in zip(p+(q-p)*(1-np.cos(th))/2, tw):
            U = [bx.P.b, [-a, a]]; lo, hi = -1e9, 1e9
            for c, n0, L, k in ((ca, cb[0]-sa*v, Lx, s.X.b), (sa, cb[1]+ca*v, Ly, s.Y.b)):
                if abs(c) > 1e-12: e = np.sort([-n0/c, (L-n0)/c]); lo, hi = max(lo, e[0]), min(hi, e[1]); U.append((k-n0)/c)
                elif not 0 < n0 < L: hi = lo
            if hi <= lo: continue
            for c, r in cir: h = r**2-(v-c[1])**2; h = np.sqrt(h[h > 0]); U += [c[0]-h, c[0]+h]
            U = np.concatenate(U); U = np.unique(np.r_[lo, U[(U > lo) & (U < hi)], hi]); m0 = (U[1:]+U[:-1])/2; ok = (np.diff(U) > 1e-13) & ~((abs(m0) < a) & (abs(v) < b))
            for c, r in cir: ok &= (m0-c[0])**2+(v-c[1])**2 > r[0]**2
            l, d = U[:-1][ok], np.diff(U)[ok]; u = (l[:, None]+d[:, None]*(z+1)/2).ravel(); out.append(np.c_[cb[0]+ca*u-sa*v, cb[1]+sa*u+ca*v]); ow.append((d[:, None]*zw/2).ravel()*wv)
    return np.concatenate(out), np.concatenate(ow)
if w == 'lines':
    rec = []; old = s.carry; T = float(o.get('T', .7)); s.carry = lambda R, v, x: (rec.append(x.copy()), old(R, v, x))[1]; O = march2(s, dt, T, pose, rate); a1, a2 = .5-12**-.5, .5+12**-.5; X = {k: np.asarray(rec[2*k]-a1*(rec[2*k+1]-rec[2*k])/(a2-a1)) for k in range(1, len(rec)//2)}; W = np.mean([abs(r['W'])+abs(r['D']) for r in O]); area = np.prod(d['room'])-sum(np.prod(b['box']) if 'box' in b else math.pi*b['R']**2 for b in bod); s.carry = old
    for g in [int(v) for v in o.get('g', '3/4/6').split('/')]:
        E, D, ar = {0: 0.}, {}, 0
        for k, x in X.items():
            px, pw = linepts(s, pose(k*dt), g); ar = max(ar, abs(pw.sum()/area-1)); s.points = lambda C, q=(px, pw): q; M, K = s.assemble(np.real(pose(k*dt))); del s.points; E[k] = float(x@(M@x))/2; D[k] = dt*float(x@(K@x))
        f = {k: E[k]-E[k-1]+D[k]-O[k-1]['W'] for k in X}; k0 = max(f, key=f.get); print('lines', n, 'H', Hc, 'dt', dt, 'g', g, 'points', len(pw), '| area off %.1e' % ar, '| energy off, worst %.3g %%' % (100*max(abs(E[k]-O[k-1]['E'])/E[k] for k in X if k > 2)), '| rubbing seen by the form over the true, %%: %s' % ' '.join('%.1f' % (100*O[k-1]['D']/D[k]) for k in X if k > 2), '| false energy of a step, worst %.3g %% of the turnover at t %.2f (own %.3g)' % (100*f[k0]/W, k0*dt, 100*max(r['false'] for r in O)/W), flush=True)
