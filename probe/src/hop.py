"""hop.py OUT key=value .. sets=0>2,2>0 weights=2000,10000 : second form at one place. The resting flow with one list of cells, then ONE implicit step with another list at the very same place (weight of |v - old|^2: density over step). Power the body then needs, less the drag before: the kick a change of the list makes, nothing else moving."""
import sys, json, time
import en, math
import numpy as np
a, u, out = en.a, np.append(en.vec('dir'), [0, 0, 0]), dict(args=en.a, rows=[]); n = int(a['npt']); sc = en.scene(float(a['j'])); st = {}


class Step(en.Room):
    prev = None; w = 0.
    def was(s, X, W, act):
        P = s.prev; A = P.lv0; o = np.concatenate([[0], np.cumsum(A.m[act])]).astype(int); c = np.concatenate([(P.x * A.t[:, None])[A.off[i]:A.off[i + 1]] for i in act]) if act else np.zeros((0, 6)); return en.Room.speed(P, X, W, act, o)[0] @ c
    def strain(s, X, W, act, o):
        D, D0 = en.mix.Room.strain(s, X, W, act, o); q = math.sqrt(s.w); return np.vstack([D, q * s.speed(X, W, act, o)[0]]), np.vstack([D0, q * s.was(X, W, act)])
    def ends(s):
        """halves of the integrals of |v|^2, |old|^2, |v - old|^2 along the path's motion"""
        A = s.lv0; C = s.x * A.t[:, None] @ u[:, None]; e = np.zeros(3)
        for act, ids in s.G.items():
            act = [A.ix[c] for c in act if c in A.ix]; o = np.concatenate([[0], np.cumsum(A.m[act])]).astype(int); c = np.concatenate([C[A.off[i]:A.off[i + 1]] for i in act]) if act else np.zeros((0, 1))
            for X, W in s.chunks(ids, n, 0): E, E0 = s.speed(X, W, act, o); v = E0 @ u - (E @ c)[:, 0]; z = E0 @ u - s.was(X, W, act) @ u; e += [v @ v / 2, z @ z / 2, (v - z) @ (v - z) / 2]
        return e


def room(k, cls=en.Room, **f):
    a['drop'] = k; Step.prev, Step.w = f.get('prev'), f.get('w', 0.); R = cls(sc, 1., en.vec('org'), 0, float(a['reach']), 2, n, 2. if sc.kind == 'turned' else 3., log=lambda *x, **k: None); R.setup(32); R.solve(100, log=lambda *x, **k: None); return R


S = a['sets'].split(',')
for q in S:
    x, y = q.split('>')
    for k in (x, y):
        if k not in st: st[k] = room(k); T = st[k].twice(st[k].x, n)[0]; st[k].T = u @ T @ u; st[k].J = u @ st[k].R @ u; st[k].K = None if k not in [z.split('>')[0] for z in S] else 1; st[k].b0 = None
    for w in a['weights'].split(','):
        t = time.time(); A, B = st[x], st[y]; w = float(w); R = room(y, Step, prev=A, w=w); J = u @ R.R @ u; v, o, d = R.ends(); P = J + w * (v - o - d)
        r = dict(set=q, weight=w, rich=[sum(any(k) for k in z.lv0.keys) for z in (A, B)], drag=[A.J, B.J], T=[A.T, B.T], power=P, J=J, Tv=v, To=o, Td=d, kick=100 * (P - A.J) / A.J, foretold=100 * w * (B.T - A.T) / A.J, ran=R.ran, left=R.last, t=time.time() - t); out['rows'].append(r); json.dump(out, open(sys.argv[1], 'w')); print(r, flush=True)
