"""python flux.py h JUMP GAP SEED [ridge=..] [nq=..] [fac=..] [dl=..]: heat made in a body, room walls at 0. The flux through each side of the body, read four ways, against own truth:
slope inside / outside at a distance d from the face; pull on the outline's own numbers (from the body's half of the sums alone, and from the fluid's half)"""
import sys, json, time, math, numpy as np, tru, core
from core import Field
from core.opt import OPT
from core.solve import Answer
from laws.conduct import Conduct
from laws.given import Given
t0 = time.time(); h, J, gap, seed = float(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]); opt = dict(a.split('=') for a in sys.argv[5:] if '=' in a); OPT.update({k: float(v) if k not in ('nq', 'nk', 'deg', 'lv') else int(v) for k, v in opt.items()}); r3 = lambda a: [float('%.3g' % x) for x in np.ravel(a)]
def turn(P, t, c=(0., 0.)): c = np.array(c); return (np.array(P, float)-c)@np.array([[math.cos(t), math.sin(t)], [-math.sin(t), math.cos(t)]])+c
rng = np.random.default_rng(seed); L, B = rng.uniform(1., 2.), rng.uniform(.5, 1.1); a = rng.uniform(.1, 1.2); P = turn([[-L/2, -B/2], [L/2, -B/2], [L/2, B/2], [-L/2, B/2]], a); P += [rng.uniform(2.2, 3.4), gap-P[:, 1].min()]; room = np.array([[0, 0], [5.5, 0], [5.5, 3.], [0, 3.]], float); t = rng.uniform(0, .7); room, P = turn(room, t), turn(P, t); off = tuple(rng.uniform(0, 1, 2)*h)
qs = [lambda X: np.ones(len(X)), lambda X: X@[math.cos(t), math.sin(t)]-2.8, lambda X: X@[-math.sin(t), math.cos(t)]-.8]; laws = [[Conduct(1., 'T')], [Conduct(J, 'T')]+[Given('heating', (lambda f: lambda q: f(q.x))(f), i) for i, f in enumerate(qs)]]
sp = core.Space(dict(room=room, polys=[P], laws=laws, fields=[Field('T', 'plain', ('heating',), {('side', i): ('one', 'wall', 0.) for i in range(4)})], cases=3), h, off); o = sp.solve(); Z = o.Z[:, :3]; b = sp.F['T']
# weights: 1 on the nodes of one side, 0 on the others (the method's own hats); the last: all of them
nodes = [(k, x) for k, x in b.at.items()]; E = [(P[i], P[(i+1) % 4]) for i in range(4)]; V = np.zeros((sp.N, 5))
for k, x in nodes:
    d = [abs((x-p)@np.array([q[1]-p[1], p[0]-q[0]]))/np.hypot(*(q-p)) + 9*max(0, -(x-p)@(q-p), (x-q)@(q-p)) for p, q in E]; V[b.col(k), int(np.argmin(d))] = 1
V[:, 4] = V[:, :4].sum(1); W = Answer(sp, V, np.zeros((sp.N, 5)), {}) if False else type('A', (), {})()
sp.now = sp.K; tr = Answer(sp, V, np.zeros((sp.N, 5)), {})
def bodyK(r): return o.rows(next(l for l in laws[r] if isinstance(l, Conduct)))
K1, K0 = bodyK(1), bodyK(0); F = o.F[:, :3]; inn, out = V.T@(F-K1@Z), V.T@(K0@Z)
R = []
for q in ((.5, .3) if h > .4 else (.5, .3)):
    f = tru.Plain(room, [P], q, gap=gap).solve([1., J], [0., 0.], lambda X, tag: np.stack([g(X)*(tag == 1) for g in qs], 1), {i: 0. for i in range(4)}); j = f.face(1); c = P.mean(0); y = f.xy[j]; phi = tr.value('T', y+1e-9*(c-y), 1)[:5].T; R.append((f, f.through(1, phi)))
f, T = R[1]; top = abs(T[:4]).max(0); d = dict(h=h, J=J, gap=gap, seed=seed, opt=opt, N=sp.N, work_pct=r3(100*(np.einsum('ni,ni->i', F, Z)/f.work-1)), truth_work=r3(100*(R[0][0].work/f.work-1)), truth_flux=r3(100*abs(R[0][1]-T).max(0)/top), pull_in=r3(100*abs(inn-T)[:4].max(0)/top), pull_out=r3(100*abs(out-T)[:4].max(0)/top), in_vs_out=r3(100*abs(inn-out).max(0)/top), pull_total=r3(100*(inn[4]/T[4]-1)))
if 'each' in sys.argv:                                                         # every single number of the outline (hats a quarter cell apart)
    V1 = np.zeros((sp.N, len(nodes)))
    for i, (k, x) in enumerate(nodes): V1[b.col(k), i] = 1
    t1 = Answer(sp, V1, np.zeros(V1.shape), {}); y = f.xy[f.face(1)]; T1 = f.through(1, t1.value('T', y+1e-9*(P.mean(0)-y), 1).T); I1 = V1.T@(F-K1@Z); print(json.dumps(dict(each=True, h=h, J=J, gap=gap, seed=seed, nodes=len(nodes), rms_pct=r3(100*np.sqrt(((I1-T1)**2).sum(0)/(T1**2).sum(0))), worst_pct_of_rms=r3(100*abs(I1-T1).max(0)/np.sqrt((T1**2).mean(0)))))); sys.exit()
def slopes(r, dist):
    """same weights, but the slope at a distance from the face; closely spaced points, closer at corners and at every node"""
    S = np.zeros((5, 3)); g, w = np.polynomial.legendre.leggauss(6); rms = []
    for p, q in E:
        L = np.hypot(*(q-p)); n = np.array([q[1]-p[1], p[0]-q[0]])/L; u = [(x-p)@(q-p)/L/L for k, x in nodes if abs((x-p)@n) < 1e-9]; m = sorted({0., 1., *[z for z in u if 1e-9 < z < 1-1e-9]}); cut = sorted({float(a+(z-a)*s) for a, z in zip(m[:-1], m[1:]) for s in (0, *(.5**i for i in range(1, 14)), *(1-.5**i for i in range(2, 14)), 1)}); x = np.concatenate([a+(z-a)*(g+1)/2 for a, z in zip(cut[:-1], cut[1:])]); v = np.concatenate([(z-a)*w/2 for a, z in zip(cut[:-1], cut[1:])])*L; X = p+x[:, None]*(q-p)+(dist if r == 0 else -dist)*n
        G = o.value('T', X, r, 'slope')[:3]; fl = -(J if r else 1.)*np.einsum('cnd,d->cn', G, n); S += np.einsum('in,cn,n->ic', tr.value('T', p+x[:, None]*(q-p)-1e-9*n, 1)[:5], fl, v)
    return S
for r, nm in ((1, 'slope_in'), (0, 'slope_out')):
    for z in (2e-9, 1e-6, 1e-4, 1e-2*h): S = slopes(r, z); d['%s_%.0e' % (nm, z)] = r3(100*abs(S-T)[:4].max(0)/top); d['%s_tot_%.0e' % (nm, z)] = r3(100*(S[4]/T[4]-1))
# the field itself inside: flux error over the whole body
X, w = sp.points(1); i = np.linspace(0, len(w)-1, 6000).astype(int); X, w = X[i], w[i]; A = o.value('T', X, 1, 'slope')[:3]; tt, l = f.find(X); B_ = np.einsum('nab,nbd,nac->cnd', tru.dshp(l), f.g[tt], f.U[f.D[tt]]); d['inside_rms'] = r3(100*np.sqrt(((A-B_)**2).sum(2)@w/((B_**2).sum(2)@w))); e = f.work-np.einsum('ni,ni->i', F, Z); own = np.einsum('ni,ni->i', Z, K1@Z); d['share_of_work_inside'] = r3(own/f.work); d['bound_inside_rms'] = r3(100*np.sqrt(abs(e)/own)); d['sec'] = round(time.time()-t0, 1); print(json.dumps(d), flush=True)
