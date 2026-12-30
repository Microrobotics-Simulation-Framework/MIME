"""The joined form behind the round's interface: solve(scene, cell, own, lift) -> dict."""
import os, time, math, numpy as np, form
from form import *
CORES = int(os.environ.get('CORES', '1'))
class Map:
    """place map of the scene's body with jets of the rest place"""
    def __init__(s, b): s.b = b
    def fwd(s, X): return s.b.fwd(X)[0]
    def inv(s, x): return s.back(s.b.inv(x))
    def back(s, X):
        n = len(X); J = np.linalg.inv(s.b.fwd(X)[1]) if n else np.zeros((0, 2, 2)); N = np.zeros((n, 2, 2, 2))
        if s.b.pose.bent and n: e = 1e-5; M = np.stack([(s.b.fwd(X+d)[1]-s.b.fwd(X-d)[1])/2/e for d in (np.array([e, 0.]), np.array([0., e]))], 3); N = -np.einsum('nai,nibc,nbj,nck->najk', J, M, J, J)
        return [np.stack([X[:, k], J[:, k, 0], J[:, k, 1], N[:, k, 0, 0], N[:, k, 0, 1], N[:, k, 1, 1]]) for k in (0, 1)]
class Told:                                        # a law handed in by the scene
    def __init__(s, l): s.l = l
    def rows(s, x): return [s.l.rows(x)]
class Face:
    def __init__(s, l, P): s.l, s.P = l, P
    def rows(s, x): A = s.P; B = np.roll(A, -1, 0); e = B-A; t = np.clip(((x[:, None]-A)*e).sum(2)/(e*e).sum(1), 0, 1); k = np.hypot(*(x[:, None]-A-t[..., None]*e).transpose(2, 0, 1)).argmin(1); return [s.l.rows(x, (e/np.hypot(*e.T)[:, None])[k])]
def union(Ps):                                     # outlines that share pieces of face -> one outline
    E = {}; name = {}
    k = lambda p: name.setdefault(tuple(np.round(p, 9)), tuple(p)) and tuple(np.round(p, 9))
    for P in Ps:
        for a, b in zip(P, np.roll(P, -1, 0)): E[k(a)] = E.get(k(a), [])+[k(b)]
    for a in list(E): E[a] = [b for b in E[a] if a not in E.get(b, [])]
    E = {a: b[0] for a, b in E.items() if b}; a = next(iter(E)); o = [a]
    while E[o[-1]] != a: o.append(E[o[-1]])
    return np.array([name[p] for p in o])
def make(S, cell, own):
    n = len(S.bodies); g = list(range(n))
    for i, j in S.welds: g = [g[i] if v == g[j] else v for v in g]
    law = [Matter(b.stiff, b.rho, b.K, [Told(l) for l in S.laws if l.on == 'body' and l.body == i]) for i, b in enumerate(S.bodies)]; bs = []
    for r in dict.fromkeys(g): m = [i for i in range(n) if g[i] == r]; bs.append(Body(union([S.bodies[i].rest for i in m]) if len(m) > 1 else S.bodies[m[0]].rest, Map(S.bodies[m[0]]), [(i+1, S.bodies[i].rest, law[i]) for i in m]))
    sc = Form(bs, Matter(1., S.rho0), tuple(S.room), cell, short=max(S.rho0, 1)**-.5 if S.rho0 and S.rho0 < 2e4 else 2e4**-.5, own=own); sc.face = [Face(l, S.bodies[l.body].outline) for l in S.laws if l.on == 'face']; return sc
def solve(S, cell=1., own=1., lift=1., **k):
    for a, v in k.items(): form.SET[a] = type(form.SET[a])(v)
    t = time.time(); sc = make(S, cell, own); x, w, lab = points(sc); g, u = np.polynomial.legendre.leggauss(6)
    for i, l in enumerate(sc.face):                # points on a face, for a law that lives there
        A = cap(l.P, .1*cell); B = np.roll(A, -1, 0); L = np.hypot(*(B-A).T); x = np.r_[x, (A[:, None]+(B-A)[:, None]*(g[None, :, None]+1)/2).reshape(-1, 2)]; w = np.r_[w, (L[:, None]*u/2).ravel()]; lab = np.r_[lab, np.full(len(L)*len(u), 1000*(i+1)+l.l.body+1)]
    F = [lambda x, lab, j=j: S.force(j, x, lab-1) for j in range(len(S.names))]; factor(sc, x, w, lab, F, CORES); t1 = time.time(); form.solve(sc, math.sqrt(lift)); t2 = time.time()
    def at(z): r = sc.rows(z, S.where(z)+1); return np.stack([r[0]@sc.c, r[1]@sc.c], 1)
    return dict(P=sc.P, n=sc.live, pts=len(x), steps=None, stored=sc.live*(sc.live+1)//2, t_setup=t1-t, t_solve=t2-t1, warn=[], at=at, sc=sc)
from core import cap
