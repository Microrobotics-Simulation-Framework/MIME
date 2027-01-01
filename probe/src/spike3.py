"""spike3.py OUT mode=near|swap level=.5 march=12 : line 3 of the corner scene again, exactly: the places that stood out (2 and 5), their neighbours, and places close by; with the sums' area, the smallest piece, the number of pieces, the solve's residual, and three sums over a FIXED flow (which must be smooth in the place whatever the solve does)"""
import sys, os, json, time, numpy as np; D = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [D]
import scene10 as sc, form as fo, step as st
out = sys.argv[1]; o = dict(z.split('=') for z in sys.argv[2:]); lev = float(o.get('level', .5)); n = int(o.get('march', 12)); swap = o.get('mode') == 'swap'; dt = .05; d = sc.load('C1', 'fresh.json'); P0, V0 = sc.pose(d), sc.rate(d); nb = 2; l = 3
g = np.random.default_rng(100+l); way = g.normal(size=(nb, 3)); way /= abs(way).max(); way[:, :2] *= .7; s0 = g.uniform(-.3, .3)*.05; x12 = s0+.002*np.arange(13)/12; o_ = np.array([1, 0]) if swap else np.array([0, 1])
P = lambda t: np.asarray(P0(t))[o_]; V = lambda t: np.asarray(V0(t))[o_]; B = [d['bodies'][i] for i in o_]; F = fo.Form(d['room'], B, d['rho']['FLAGSHIP'], d['mu'], level=lev); m = st.March(F, np.array(d['q0'])[o_], P, V, alarm=False, log=lambda z: None); T0 = time.time(); LOG = []
m0, t0_, s0_ = m.mats, st.told_solve, F.sums; fx = {}
def mats(q, v, want):
    r = m0(q, v, want); (c, pc), M = r[0], r[1]; W = pc[1]; a = np.add.reduceat(W, pc[2][:-1][np.diff(pc[2]) > 0]); e = dict(kind='place', area_off=float(W.sum()-F.area+sum(F.solid)), pieces=len(pc[3]), empty=int((np.diff(pc[2]) == 0).sum()), least=float(a.min()), under_1e9=int((a < 1e-9).sum()), points=len(W))
    if fx: e['M'] = float(fx['y']@(r[2]@fx['x'])); e['weakM'] = float(fx['y']@((M-r[2])@fx['x'])); e['K'] = None if r[4] is None else float(fx['y']@(r[4]@fx['x']))
    LOG.append(e); return r
def told_solve(A, load, told, val, spd, U=None, c=None):
    x, r = t0_(A, load, told, val, spd, U, c); w = A@x-load; w[told] = 0; LOG.append(dict(kind='solve', spd=bool(spd), residual=float(abs(w).max()/abs(load).max()), x_max=float(abs(x).max()))); return x, r
def sums(c, pc, want, x=None, water=False):
    r = s0_(c, pc, want, x, water)
    if want == 4 and fx: LOG.append(dict(kind='carry', N=float(fx['y']@(r[2]@fx['x']))))
    return r
m.mats, st.told_solve, F.sums = mats, told_solve, sums
for i in range(n):
    if i == n-1: fx0 = m.x.copy()
    m.advance(dt)
fx.update(y=fx0, x=m.x.copy()); k = dict(m.__dict__); print('marched', n, 'amounts', F.n, '%.0f s' % (time.time()-T0), flush=True); R = []; v1 = np.asarray(V0(k['t']+dt)); u = np.zeros((nb, 3)); u[:, :2] = v1[:, :2]/abs(v1[:, :2]).max(); u[:, 2] = way[:, 2]; u = u[o_]
def ev(name, e):
    m.__dict__.update(k); LOG.clear(); t1 = k['t']+dt; m.pose = lambda t: P(t)+e*u*min(1., (t-k['t'])/dt); m.rate = lambda t: V(t)+e*u/dt
    try: f = m.step(dt, m.pose(t1), m.rate(t1))['force'].reshape(-1, 3)[o_].ravel()
    except st.Stop as z: f = np.full(6, np.nan); print('STOP', z)
    R.append(dict(name=name, e=repr(float(e)), force=f.tolist(), log=[dict(z) for z in LOG])); json.dump(dict(amounts=F.n, swap=swap, level=lev, march=n, x12=x12.tolist(), runs=R), open(out, 'w'))
    q = [z for z in LOG if z['kind'] == 'place']; s = [z for z in LOG if z['kind'] == 'solve']; h = [z for z in LOG if z['kind'] == 'carry']; print(name, 'e %.9f' % e, 'force', f.round(4).tolist(), '%.0f s' % (time.time()-T0)); print('    area off', ['%.1e' % z['area_off'] for z in q], 'pieces', [z['pieces'] for z in q], 'empty', [z['empty'] for z in q], 'least', ['%.1e' % z['least'] for z in q], 'residual', ['%.1e' % z['residual'] for z in s]); print('    fixed flow: M', ['%.10g' % z['M'] for z in q], 'K', ['%.10g' % z['K'] for z in q if z['K']], 'N', ['%.10g' % z['N'] for z in h[:2]], flush=True)
a = x12[2]; b = x12[5]
L = [('place2', a), ('place1', x12[1]), ('place3', x12[3]), ('place2+1e-9', a+1e-9), ('place2-1e-9', a-1e-9), ('place2+1e-7', a+1e-7), ('place2-1e-7', a-1e-7), ('place5', b), ('place5+1e-7', b+1e-7)]
if not swap: L += [('place2+1e-6', a+1e-6), ('place2-1e-6', a-1e-6), ('place2+1e-5', a+1e-5), ('place2-1e-5', a-1e-5), ('place5-1e-7', b-1e-7), ('place2+4e-5', a+4e-5), ('place2-4e-5', a-4e-5), ('place2+3e-8', a+3e-8), ('place2+1e-8', a+1e-8)]
for z in L: ev(*z)
