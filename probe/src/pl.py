"""python pl.py h SEED [KIND]: plain field, one drawn body: jump 1e-3 to 1e5, maybe direction-dependent, maybe with storage; work of three heatings, field, flux through each side by the pull on the outline's own numbers"""
import sys, time, math, numpy as np, tru, core, kit
from core import Field
from core.solve import Answer
from laws.conduct import Conduct
from laws.keep import Keep
from laws.given import Given
t0 = time.time(); h, seed = float(sys.argv[1]), int(sys.argv[2]); S = kit.Scene(seed, *sys.argv[3:4]); g = S.g; J = float(10**g.uniform(-3, 5)); r = 1. if g.random() < .5 else float(10**g.uniform(.3, 1.3)); a = g.uniform(0, 3); Q = kit.turn(np.eye(2), a); k1 = J*(Q.T@np.diag([1., r])@Q); c = 0. if g.random() < .6 else float(10**g.uniform(0, 3)); cc = [c, c*float(g.uniform(.5, 3))]; P = S.P; n = len(P)
qs = [lambda X: 1+0*X[:, 0], lambda X: (X-S.c)[:, 0], lambda X: (X-S.c)[:, 1]]; laws = [[Conduct(1., 'T'), Keep(cc[0], 'T')], [Conduct(k1, 'T'), Keep(cc[1], 'T')]+[Given('heating', (lambda f: lambda q: f(q.x))(f), i) for i, f in enumerate(qs)]]
sp = core.Space(dict(room=S.room, polys=[P], laws=laws, fields=[Field('T', 'plain', ('heating',), {('side', i): ('one', 'wall', 0.) for i in range(4)})], rate=1., cases=3), h, tuple(S.shift*h)); o = sp.solve(); Z, F = o.Z[:, :3], o.F[:, :3]; b = sp.F['T']; W = F.T@Z; E = [(P[i], P[(i+1) % n]) for i in range(n)]; V = np.zeros((sp.N, n+1))
for k, x in b.at.items(): V[b.col(k), int(np.argmin([np.hypot(*(x-p-np.clip((x-p)@(q-p)/((q-p)@(q-p)), 0, 1)*(q-p))) for p, q in E]))] = 1
V[:, n] = V[:, :n].sum(1); sp.now = sp.K; tr = Answer(sp, V, np.zeros((sp.N, n+1)), {}); K1 = sum(o.rows(l) for l in laws[1][:2]); K0 = sum(o.rows(l) for l in laws[0]); inn, out = V.T@(F-K1@Z), V.T@(K0@Z); R = []
for q in (.5, .3):
    f = tru.Plain(S.room, [P], q, gap=S.gap).solve([1., k1], cc, lambda X, tag: np.stack([y(X)*(tag == 1) for y in qs], 1), {i: 0. for i in range(4)}); x = f.xy[f.face(1)]; R.append((f, f.through(1, tr.value('T', x+1e-9*(S.c-x), 1)[:n+1].T)))
f, T = R[1]; top = abs(T[:n]).max(0); X, w = sp.points(1); i = np.random.default_rng(1).choice(len(w), 3000); A, B = o.value('T', X[i], 1)[:3].T, f.at(X[i]); kit.say(dict(h=h, seed=seed, kind=S.kind, gap=S.gap, J=J, ratio=r, c=cc, N=sp.N, work_pct=kit.r3(100*(np.diag(W)/np.diag(f.F.T@f.U)-1)), mix_pct=100*kit.worst(W, f.F.T@f.U), truth_moves_pct=kit.r3(100*(R[0][0].work/f.work-1)), T_pct=kit.r3(100*np.sqrt((w[i]@(A-B)**2)/(w[i]@B**2))), pull_pct=kit.r3(100*abs(inn-T)[:n].max(0)/top), pull_out_pct=kit.r3(100*abs(out-T)[:n].max(0)/top), in_vs_out=kit.r3(abs(inn-out).max(0)/top), truth_pull_pct=kit.r3(100*abs(R[0][1]-T)[:n].max(0)/top), sec=round(time.time()-t0, 1)))
