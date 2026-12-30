"""ref8.py: references. python ref8.py scenes/NAME.json [...] [q=1] [solver=pardiso] [second=1]  -> refs/NAME.npz (P: power matrix; P0: the same on a coarser mesh, for the reference's own error; close: closing speeds)
A scene with an old flow gets it first (scenes/old/NAME.npz, part of the scene): ten steps of .05 from rest, body at its place in its own frame, flow carried along (march below).
second=1: a second method beside it (r7sin's six-point triangles, its own code tri.py), printed only."""
import sys, os, json, time, resource, numpy as np
import fem8, film8, score8
from scene8 import Scene, Field
from fem8 import Fem, mesh, mono
HERE = os.path.dirname(os.path.abspath(__file__))
class Bare(Scene):                                 # the scene without its old flow
    def __init__(s, f): d = dict(f if isinstance(f, dict) else json.load(open(f))); d['old'] = None; d['loads'] = [l for l in d['loads'] if l['name'] != 'old']; super().__init__(d)
class Now:                                         # speed field of a solved Fem, fast enough for a million places
    def __init__(s, M, u):
        X, T = M.V, M.T; s.F = F = Field.__new__(Field); F.V, F.T = X, T; F.a, F.Ji = M.a, M.Ji; from scipy.spatial import cKDTree; F.k = cKDTree(X[T].mean(1)); mid = mono(M.k, np.array([[0, 0], [1, 0], [0, 1], [.5, 0], [.5, .5], [0, .5]]))[0]@M.C; F.G = np.arange(6*len(T)).reshape(-1, 6); F.u = np.stack([(u[M.G+d*M.N]@mid.T).ravel() for d in (0, 1)], 1)
    def __call__(s, x): return s.F(x)
def tris(S, f):                                    # f: 1 fine, 1.45 coarse
    if S.kind == 'film': return film8.tris(S, 1.15*f)
    return mesh([b.outline for b in S.bodies], S.room, 3. if f == 1 else 2., 1. if f == 1 else 1.4*f/1.45, S.rho0**-.5 if S.rho0 else None)
def march(path, f=1.):
    S = Bare(path); d = json.load(open(path)); q = d['step']; dt, V = q['dt'], np.array(q['V']); b = S.bodies[0]; al = S.rho0; M0 = mesh([b.outline], S.room, 2.5, 1.25*f, al**-.5); M = Fem(S, M0, keep=True); n = 3; k = b.J/b.area; v = V*[1, 1, k]; om = V[2]; R = np.array([[np.cos(om*dt), -np.sin(om*dt)], [np.sin(om*dt), np.cos(om*dt)]]); u = np.zeros(2*M.N); y, lab = M.yq, M.lq; wat = lab < 0; rel = lambda x, w: w-np.stack([V[0]-om*(x[:, 1]-b.mid[1]), V[1]+om*(x[:, 0]-b.mid[0])], 1); hist = []
    def back(now, x):                              # what the matter at x brings: speed at the place it left, turned with the body's frame
        w = now(x); z = x-dt*rel(x, w); z = x-dt*rel(x, .5*(w+now(np.clip(z, 0, S.room)))) ; return now(np.clip(z, 0, S.room))@R.T
    for it in range(q['steps']):
        g = np.zeros((2*M.N, 1))
        if it: M.put(g, 0, al*wat[:, None]*carried)
        w = M.solve(g)[:, 0] if it else np.zeros(2*M.N); a = np.linalg.solve(M.P[:3, :3], v-M.F[:, :3].T@w); u = w+M.u[:, :3]@a; hist.append(a*[1, 1, k]); now = Now(M, u); carried = np.zeros((len(y), 2)); carried[wat] = back(now, y[wat]); print('step', it+1, 'holding force', np.round(hist[-1], 4), flush=True)
    X, T, _ = M0; E = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1); U, inv = np.unique(E, axis=0, return_inverse=True); G = np.concatenate([T, len(X)+inv.reshape(3, -1).T], 1); x = np.concatenate([X, X[U].mean(1)]); g = back(now, x); os.makedirs(os.path.join(HERE, 'scenes/old'), exist_ok=True); np.savez_compressed(os.path.join(HERE, 'scenes', d['old']), V=X, T=T.astype(np.int32), G=G.astype(np.int32), u=g.astype(np.float32), hist=np.array(hist))
def second(S, f=1.):                               # r7sin's judge: other elements, other meshes, stiffness 1e6 for rigid
    import tri, judge
    L = [(i, (lambda j, i: lambda x: S.force(j, x, np.full(len(x), i)))(j, i)) for j in range(len(S.loads)) for i in range(len(S.bodies))]; Mx = judge.mesh([b.outline for b in S.bodies], S.room, 4., f, S.rho0**-.5 if S.rho0 else None); P = tri.fem(Mx, [min(b.stiff, 1e6) for b in S.bodies], L, rho=S.rho0, rhob=[b.rho for b in S.bodies])[0]; T = np.kron(np.eye(len(S.loads)), np.ones((len(S.bodies), 1))); return T.T@P@T, len(Mx[1])
def solved(S, M, so):                              # the fast factor; if its repeated correction does not settle (flat films under about 1e-4), the one with row exchange
    if so == 'pardiso':
        for fem8.DEL in (1e-7, 1e-6, 1e-5):
            F = Fem(S, M)
            if np.isfinite(F.P).all() and F.last < 1e-6: return F
    return Fem(S, M, solver='lu')
def one(path, o):
    t = time.time(); d = json.load(open(path)); f = float(o.get('q', 1))
    if d.get('old') and not os.path.exists(os.path.join(HERE, 'scenes', d['old'])): march(path, f)
    S = Scene(path); so = o.get('solver', 'pardiso'); A = [solved(S, tris(S, h*f), so) for h in (1.45, 1.)]; P0, P = A[0].P, A[1].P; r = score8.compare(S, P0, P); at = lambda M: score8.closing(S, M.at); c = [at(M) for M in A]; k = dict(close=list(c[1].values()), close0=list(c[0].values())) if c[1] else {}; os.makedirs(os.path.join(HERE, 'refs'), exist_ok=True); np.savez(os.path.join(HERE, 'refs', S.name+'.npz'), P=P, P0=P0, names=np.array(S.names), tri=np.array([M.nt for M in A]), **k); z = dict(scene=S.name, kind=S.kind, own=r['worst'], own_mix=r['mix'], hold=r.get('hold_vector'), tri=[M.nt for M in A], it=A[1].it, last=float('%.1g' % A[1].last), close_own=[round(a/b, 3) for a, b in zip(k['close0'], k['close'])] if k else None)
    if S.hold: z['holding'] = np.round(score8.held(S, P), 3).tolist()
    if int(o.get('second', 0)) and S.kind != 'film' and not S.laws and not S.old and all(b.K is None for b in S.bodies) and not S.welds: Q, n = second(S); r2 = score8.compare(S, Q, P); z['second'] = [r2['single'], r2['mix'], n]
    z |= dict(sec=round(time.time()-t), gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20, 1)); print(json.dumps(z), flush=True); open(o.get('out', 'refs.jsonl'), 'a').write(json.dumps(z)+'\n')
if __name__ == '__main__':
    a = sys.argv[1:]; o = dict(v.split('=', 1) for v in a if '=' in v)
    for p in [v for v in a if v.endswith('.json')]:
        try: one(p, o)
        except Exception as ex: import traceback; traceback.print_exc(); open(o.get('out', 'refs.jsonl'), 'a').write(json.dumps(dict(scene=p, failed=repr(ex)[:300]))+'\n')
