"""shift.py OUT form=.. k=0,1,2 weight=2000 key=value..: the body stands still in the room, the lattice moves by one step (dir, step) under it. Resting flow on lattice k, one implicit step on lattice k+1 (weight of |v - old|^2: density over step). Power the body then needs against the drag before."""
import sys, json, time, math
import numpy as np
K = [x for x in sys.argv if x.startswith('k=')][0][2:].split(','); WT = float(([x[7:] for x in sys.argv if x.startswith('weight=')] or ['2000'])[0]); sys.argv = [x for x in sys.argv if not x.startswith(('k=', 'weight='))]
import en
a = en.a; d = en.vec('dir'); u = np.append(d, [0, 0, 0]); org0 = en.vec('org'); out = dict(args=a, weight=WT, rows=[]); q6 = lambda M: float(u @ M @ u)
def lattice(k):
    o = org0 - k * float(a['step']) * d; o = o - np.ceil(o); return o
body = float(a['j'])
if a['form'] == 'today':
    from en import leanm, tod, FaceMap
    from disc import bern
    import space
    def solve(Y):
        P = leanm.face_map(Y, FaceMap); g = P.fo.route(Y.net)[0], Y.gm; S = leanm.LSlots(Y); U, H, hit = leanm.loop(S, Y, P, Y.load, g, 60, D0=Y.D0); return U, np.asarray(H[-1]['E']), float(np.max(H[-1]['energy']))
    def make(k, al, prev=None):
        a['org'] = ','.join(repr(float(x)) for x in lattice(k)); leanm.ALPHA = al; Y = leanm.LDisc(en.rig(body)); OO = np.zeros((6, 6))
        if prev is not None:
            Y.old = []
            for l in Y.leaves: v = prev(l.q[0] - Y.rig.lo); Y.old.append(v); OO += np.einsum('p,pcm,pcn->mn', l.q[1], v, v) / 2
        r = Y.rig; box = [(l.k, l.I, l.a, l.l) for l in Y.leaves]; ids = dict(Y.leafid); Y.assemble(); mass, dif = Y.mass, Y.dif; U, E, left = solve(Y); T, Td = np.zeros((6, 6)), np.zeros((6, 6))
        for (c, M, X), G in zip(mass, dif):
            x = np.concatenate([U[c], np.eye(6)]); T += x.T @ M @ x / 2
            if G is not None: Td += x.T @ G @ x / 2
        def field(R):
            """velocity of the solved field at room places R: (n, 3, 6)"""
            X = R + r.lo; at = np.full(len(X), -1)
            for k_ in range(r.L + 1):
                I = np.floor((X - r.org) / r.hk(k_)).astype(int)
                for p in np.flatnonzero(at < 0): at[p] = ids.get((k_, tuple(int(z) for z in I[p])), -1)
            assert (at >= 0).all(), 'a point outside every leaf'; w, _, qs, _ = r.fields(X); o = qs[:, None, None] * r.V(X)
            for i in np.unique(at): p = np.flatnonzero(at == i); t = (X[p] - box[i][2]) / box[i][3]; f = space.tens([bern(t[:, e], 2)[0] for e in range(3)]) @ mass[i][2]; c = mass[i][0].reshape(-1, 3); o[p] += np.einsum('pq,qcm->pcm', w[p, None] * f, U[c].reshape(-1, 3, 6))
            return o
        return dict(E=E, T=T, Td=Td, OO=OO, left=left, field=field)
else:
    from en import mix, Room
    sc = en.scene(body); n = int(a['npt'])
    def looker(R):
        A = R.lv0; C = R.x * A.t[:, None]
        def field(X):
            q = np.floor((X - R.org) * 4 / R.h).astype(int); v = np.zeros((len(X), 3, 6)); key, inv = np.unique(q, axis=0, return_inverse=True); inv = inv.ravel()
            for i, z in enumerate(key):
                S = [[k // 4 - 1, k // 4] if k % 4 == 0 else [k // 4, k // 4 + 1] if k % 4 == 3 else [k // 4] for k in z]; act = [A.ix[c] for c in ((x, y, w) for x in S[0] for y in S[1] for w in S[2]) if c in A.ix]; p = np.flatnonzero(inv == i); o = np.concatenate([[0], np.cumsum(A.m[act])]).astype(int); E, E0 = Room.speed(R, X[p], np.ones(len(p)), act, o)
                v[p] = (E0 - (E @ np.concatenate([C[A.off[k]:A.off[k + 1]] for k in act]) if act else E0)).reshape(len(p), 3, 6)
            return v
        return field
    class Step(Room):
        prev = None; w = 0.; keep = {}
        def was(s, X):
            k = X.tobytes()
            if k not in s.keep: s.keep[k] = s.prev(X)
            return s.keep[k]
        def strain(s, X, W, act, o): D, D0 = mix.Room.strain(s, X, W, act, o); E, E0 = s.speed(X, W, act, o); g = math.sqrt(s.w); r = np.sqrt(np.repeat(W, 3))[:, None]; return np.vstack([D, g * E]), np.vstack([D0, g * (E0 - r * s.was(X).reshape(-1, 6))])
        def ends(s):
            A = s.lv0; C = s.x * A.t[:, None]; e = np.zeros((3, 6, 6))
            for act, ids in s.G.items():
                act = [A.ix[c] for c in act if c in A.ix]; o = np.concatenate([[0], np.cumsum(A.m[act])]).astype(int); c = np.concatenate([C[A.off[i]:A.off[i + 1]] for i in act]) if act else np.zeros((0, 6))
                for X, W in s.chunks(ids, n, 0): E, E0 = s.speed(X, W, act, o); v = E0 - E @ c; z = np.sqrt(np.repeat(W, 3))[:, None] * s.was(X).reshape(-1, 6); e += np.array([v.T @ v, z.T @ z, (v - z).T @ (v - z)]) / 2
            return e
    def make(k, al, prev=None):
        Step.prev, Step.w, Step.keep = prev and staticmethod(prev), al, {}; R = (Room if prev is None else Step)(sc, 1., lattice(k), 0, float(a['reach']), 2, n, 3., log=lambda *x, **k: None); R.setup(32); R.solve(100, log=lambda *x, **k: None); e = R.ends() if prev is not None else np.array([R.twice(R.x, n)[0]] * 3); return dict(E=R.R, T=e[0], OO=e[1], Td=e[2], left=R.last, field=looker(R), rich=sum(any(k) for k in R.lv0.keys))
last = {}
for k in map(float, K):
    t = time.time(); A = last.get(k) or make(k, 0.); t1 = time.time(); B = make(k + 1, WT, A['field']); J = q6(B['E']); Tv, To, Td = q6(B['T']), q6(B['OO']), q6(B['Td']); P = J + WT * (Tv - To - Td); r = dict(k=k, drag=q6(A['E']), T=q6(A['T']), power=P, J=J, Tv=Tv, To=To, Td=Td, left=[A['left'], B['left']], rich=[A.get('rich'), B.get('rich')], t=[t1 - t, time.time() - t1], kick=100 * (P / q6(A['E']) - 1)); out['rows'].append(r); json.dump(out, open(sys.argv[1], 'w')); print(r, flush=True)
