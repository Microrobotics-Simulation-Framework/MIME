"""python own.py h WHAT NUMBER: new laws written by the scorer, core untouched, against own truth.
clog b: drag of a porous body that depends on a concentration; drift: the same, the concentration carried by the flow for 4 steps; film k: heat film on a face; slip k [tie]: relative motion on a face; skin k: a skin that resists stretching"""
import sys, time, numpy as np, scipy.sparse as sps, tru, core, kit
from core import Field
from laws.viscosity import Viscosity
from laws.conduct import Conduct
from laws.keep import Keep
from laws.given import Given
from mine.clog import Clog
from mine.film import Film
from mine.slip import Slip
from mine.skin import Skin
t0 = time.time(); h, what, z = float(sys.argv[1]), sys.argv[2], float(sys.argv[3]); S = kit.Scene(12, 'box', .15); P, c, room = S.P, S.c, S.room; off = tuple(S.shift*h); d = dict(h=h, what=what, number=z); Fs = [lambda X: np.stack([1+0*X[:, 0], .3+0*X[:, 0]]), lambda X: 3*np.stack([-(X-c)[:, 1], (X-c)[:, 0]]), lambda X: -4*(X-c).T]
force = lambda X, t: np.stack([f(X).T*(t == 1)[:, None] for f in Fs], 2); loads = lambda: [Given('force', (lambda f: lambda q: f(q.x))(f), i) for i, f in enumerate(Fs)]; ENDS = {('side', 3): ('one', 'left', 0.), ('side', 1): ('one', 'right', 1.)}; FACE = [(('stuff', 1), 0)]
def judge(o, W, Q): d.update(N=o.sp.N, work_pct=kit.r3(100*(np.diag(W)/np.diag(Q[1])-1)), mix_pct=100*kit.worst(W, Q[1]), truth_moves_pct=kit.r3(100*(np.diag(Q[0])/np.diag(Q[1])-1)))
def rim(s, rows, comps):
    """adds sums over the body's face to the truth: rows(shape, slope, tangent, normal) -> [(weight, matrix over (outer, inner) numbers)]"""
g3 = np.array([-.7745966692414834, 0, .7745966692414834])/2+.5; w3 = np.array([5, 8, 5])/18; n3 = np.stack([(1-g3)*(1-2*g3), g3*(2*g3-1), 4*g3*(1-g3)], 1); s3 = np.stack([4*g3-3, 4*g3-1, 4-8*g3], 1)
if what in ('clog', 'drift'):
    mov = what == 'drift'; ks = [2., 3.]
    def go(old, rate, foot, drive): return core.solve(dict(room=room, polys=[P], laws=[[Viscosity(1.), Conduct(1., 'C')]+([Keep(1., 'C')] if mov else []), [Viscosity(1.), Conduct(4., 'C'), Clog(5., z, 'C')]+([Keep(1., 'C')] if mov else [])+drive], fields=[Field('v', 'flow', ('force',)), Field('C', 'plain', (), ENDS)], rate=rate, cases=0 if mov else 3), h, off, old, foot)
    if not mov:
        o = go(None, 0., None, loads()); Q = []
        s = o.sp                                                               # cases are linear; the concentration is told by the walls alone: solve again with the weights of the run
        K = s.weigh(o.Z[:, -1]); F = o.F[:, :3]; Z = s.factor(K)(F, np.zeros(s.N), np.zeros(3)); W = F.T@Z
        for q in (.6, .4): C = tru.Plain(room, [P], q, gap=.15).solve([1., 4.], [0., 0.], lambda X, t: np.zeros((len(X), 1)), {3: 0., 1: 1.}); v = np.einsum('qa,ta->tq', tru.N_, C.U[:, 0][C.D]).ravel(); Q.append(tru.Flow(room, [P], q, gap=.15).solve([1., 1.], [None, None], force, drag=lambda X, t: 5*np.exp(z*v)*(t == 1)).W)
        judge(o, W, Q); d['wall_only_err'] = float(abs(o.value('C', c[None])[-1][0]-C.at(c[None])[0, 0]))
    else:
        o = None; M = []; dt = .1; drive = [Given('force', lambda q: 30*Fs[0](q.x))]; start = type('M', (), dict(memory={}, recall=lambda s, f, X, r, w: ((X-c)@[1., 0.] > 0)*1.))()
        for i in range(4): prev = o; o = go(o or start, 1/dt, (lambda X, r: X-dt*np.moveaxis(prev.value('v', X)[-1], 0, 0)) if prev else None, drive); X, w = o.sp.points(1); M.append([float(o.value('v', c[None])[-1][0, 0]), float(o.value('C', X, 1)[-1]@w/w.sum())])
        d.update(N=o.sp.N, speed_and_mean=M)
if what == 'film':
    qs = [lambda X: 1+0*X[:, 0], lambda X: (X-c)[:, 0], lambda X: (X-c)[:, 1]]; WALL = {('side', i): ('one', 'wall', 0.) for i in range(4)}; Tk = dict(room=room, polys=[P], laws=[[Conduct(1., 'A')], [Conduct(20., 'B')]+[Given('heating', (lambda f: lambda q: f(q.x))(f), i) for i, f in enumerate(qs)]], fields=[Field('A', 'plain', (), WALL, where=(0,)), Field('B', 'plain', ('heating',), where=(1,))], cases=3, faces=[(('stuff', 1), 0, [Film(z, 'A', 'B')])]); o = core.solve(Tk, h, off); Q = []
    def extra(s):
        E, L, t, n = s.rimE; N = np.concatenate([n3, -n3], 1); back = {b: a for a, b in s.new.items()}; A = np.array([[back[int(x)] for x in e] for e in E]); D = np.concatenate([E, A], 1); return s.put(z*np.einsum('e,q,qa,qb->eab', L, w3, N, N), D)
    for q in (.5, .3): s = tru.Plain(room, [P], q, gap=.15).split(1); s.extra = extra; s.solve([1., 20.], [0., 0.], lambda X, t: np.stack([f(X)*(t == 1) for f in qs], 1), {i: 0. for i in range(4)}); Q.append(s.F.T@s.U)
    judge(o, o.F[:, :3].T@o.Z[:, :3], Q)
if what in ('slip', 'skin'):
    tie = float(sys.argv[4]) if len(sys.argv) > 4 else 1e5; two = what == 'slip'; F_ = [Field('v', 'flow', ('force',), where=(0,)), Field('u', 'flow', ('force',), where=(1,))] if two else [Field('v', 'flow', ('force',))]; o = core.solve(dict(room=room, polys=[P], laws=[[Viscosity(1.)], [Viscosity(5., field='u' if two else 'v')]+loads()], fields=F_, cases=3, faces=[(('stuff', 1), 0, [Slip(z, tie, 'v', 'u') if two else Skin(z)])]), h, off); Q = []
    def extra(s):
        E, L, t, n = s.rimE; o_ = 0
        if two: back = {b: a for a, b in s.new.items()}; A = np.array([[back[int(x)] for x in e] for e in E]); D = np.concatenate([E, A], 1); N = np.concatenate([n3, -n3], 1); R = [(z, t, N, None), (tie, n, N, None)]
        else: D = E; R = [(z, t, s3, L)]
        for k, e, N, dl in R: G = np.concatenate([N[None]*e[:, 0, None, None], N[None]*e[:, 1, None, None]], 2)/(1 if dl is None else dl[:, None, None]); o_ = o_+s.put(k*np.einsum('e,q,eqa,eqb->eab', L, w3, G, G), np.concatenate([D, D+s.nv], 1), None, (2*s.nv,)*2)
        return o_
    for q in (.6, .4):
        s = tru.Flow(room, [P], q, gap=.15); s.rimE = s.edges(1)
        if two: s.split(1)
        s.extra = extra; Q.append(s.solve([1., 5.], [None, None], force).W)
    judge(o, o.F[:, :3].T@o.Z[:, :3], Q); d['tie'] = tie if two else None
    if two: X, w, n = o.sp.face(('stuff', 1), 0); v, u = o.value('v', X, 0)[:3], o.value('u', X-3e-9*n, 1)[:3]; j = u-v; nn = (j*n).sum(2); d['leak_across_pct'] = kit.r3(100*np.sqrt(nn**2@w/((u**2).sum(2)@w))); d['slip_pct'] = kit.r3(100*np.sqrt((j**2).sum(2)@w/((u**2).sum(2)@w)))
d['sec'] = round(time.time()-t0, 1); kit.say(d)
