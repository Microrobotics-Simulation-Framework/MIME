"""control8.py: planted faults. python control8.py plant   every reference with a fault put in: must be a MISS each time, and the coarser reference must pass.
python control8.py film scenes/... : the judge's own program with the film (or slot) forgotten: its water counted as the soft body beside it. Must be a MISS."""
import sys, os, glob, json, numpy as np
from scene8 import Scene, inpoly
import score8, ref8
from fem8 import Fem
HERE = os.path.dirname(os.path.abspath(__file__))
def plant():
    r = np.random.default_rng(1); T = {k: [0, 0] for k in ('single load 6 % off, each load, both signs', 'one mixture 12 % off, 20 drawn a scene', 'holding force 6 % off', 'coarser reference passes')}; n = lambda k, ok: T[k].__setitem__(slice(None), [T[k][0]+bool(ok), T[k][1]+1])
    for f in sorted(glob.glob(os.path.join(HERE, 'scenes/*.json'))):
        S = Scene(f); g = os.path.join(HERE, 'refs', S.name+'.npz')
        if not os.path.exists(g): print('no reference', S.name); continue
        z, own = score8.refer(S); Q = z['P']; v = lambda P: score8.verdict(score8.compare(S, P, Q), own, 1.); n('coarser reference passes', v(z['P0']) == 'pass'); m = [j for j, l in enumerate(S.loads) if l.get('main', True) and l['name'] != 'old']
        for j in m:
            for s in (.94, 1.06): d = np.ones(len(Q)); d[j] = s**.5; n('single load 6 % off, each load, both signs', v(Q*d*d[:, None]) == 'MISS')
        q = [j for j in m if S.loads[j].get('mix', True)]; G = Q[np.ix_(q, q)]; w, V = np.linalg.eigh(G/np.sqrt(np.outer(np.diag(G), np.diag(G)))); k = w > 1e-5*w.max(); B = np.sqrt(np.diag(G))[:, None]*V[:, k]*np.sqrt(w[k])
        for _ in range(20): a = r.standard_normal(k.sum()); a /= np.linalg.norm(a); P = Q.copy(); P[np.ix_(q, q)] += r.choice([-.12, .12])*np.outer(B@a, B@a); n('one mixture 12 % off, 20 drawn a scene', v(P) == 'MISS')
        if S.hold:
            i = [S.names.index(h) for h in S.hold['loads']]; o = S.names.index('old'); b = S.bodies[0]
            for s in (.94, 1.06): F = score8.held(S, Q)/[1, 1, b.J/b.area]; P = Q.copy(); P[i, o] -= Q[np.ix_(i, i)]@F*(s-1); P[o, i] = P[i, o]; n('holding force 6 % off', v(P) == 'MISS')
    for k, (a, b) in T.items(): print('%-45s %d of %d' % (k, a, b))
def film(paths):
    for p in paths:
        S = Scene(p); X, t, lab = ref8.tris(S, 1.45); mid = X[t].mean(1); soft = [i for i, b in enumerate(S.bodies) if not b.rigid]
        if S.kind == 'film': import film8; r = film8.build(S.d['film']); m = np.zeros(len(t), bool); [m.__ior__(inpoly(mid, np.r_[A, B[::-1]])) for A, B in r.films]; m &= lab < 0
        else: from scipy.spatial import ConvexHull; O = S.bodies[0].outline; m = (lab < 0) & inpoly(mid, O[ConvexHull(O).vertices])
        lab = lab.copy(); lab[m] = soft[0]; F = ref8.solved(S, (X, t, lab), 'pardiso'); z, own = score8.refer(S); c = score8.compare(S, F.P, z['P']); print('%-12s triangles filled %d: %s, worst single %.0f, mixture %.0f' % (S.name, m.sum(), score8.verdict(c, own, 1.), c['worst'], c['worst_mix']), flush=True)
if __name__ == '__main__': plant() if sys.argv[1] == 'plant' else film(sys.argv[2:])
