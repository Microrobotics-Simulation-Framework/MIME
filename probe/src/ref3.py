"""ref3.py: references of ONE exactly rigid body in the room, on curved tetrahedra fitted to it (public library ngsolve): only the water is meshed; six unit motions; speed degree 3, pressure 2.
python ref3.py scenes3/NAME.json [q=1] [old=1: only the old flow]  -> refs3/NAME.npz (P: power matrix of the loads, R: resistance, b: pull of the old flow). q scales every size.
Old flow (part of the scene): scenes3/old/NAME.npz, ten steps of .05 from rest in the body's own frame, matter traced back, then sampled on a graded grid."""
import sys, os, json, time, resource, numpy as np, ngsolve as ng
from ngsolve import *
from ngsolve.utils import IntegrationRuleSpace
from netgen.occ import *
from netgen.meshing import BoundaryLayerParameters
from scene3 import Scene3
HERE = os.path.dirname(os.path.abspath(__file__)); ng.SetNumThreads(int(os.environ.get('NT', '4')))
def mesh(S, q, k):
    b = S.bodies[0]; room = Box((0, 0, 0), tuple(S.room)); room.faces.name = 'wall'; hf, he = .3*q, .1*q*float(os.environ.get('EDGE', '1')); lay = S.al**-.5 if S.al else 0
    if b.shape == 'ball': g = Sphere(Pnt(*b.c), b.R); hf = .35*q
    else:
        g = Box(tuple(b.c-b.half), tuple(b.c+b.half)); a = np.arccos(np.clip((np.trace(b.Q)-1)/2, -1, 1))
        if a > 1e-9: n = np.array([b.Q[2, 1]-b.Q[1, 2], b.Q[0, 2]-b.Q[2, 0], b.Q[1, 0]-b.Q[0, 1]]); g = g.Rotate(Axis(tuple(b.c), gp_Dir(*map(float, n))), np.degrees(a))
    g.faces.name = 'skin'; low = min(b.c[2]-(b.R if b.shape == 'ball' else np.abs(b.Q)[2]@b.half), 9)
    for f in g.faces: f.maxh = min(hf, 1.2*low*q+.02) if f.center.z < b.c[2]-.2 or b.shape == 'ball' and low < .3 else hf
    for e in g.edges: e.maxh = he
    if low < .3:
        d = 2.4*low
        for f in room.faces:
            if f.center.z < 1e-9: f.maxh = .5*q
    t = [lay*v*q for v in (.8, 1.4, 2.6)]; kw = dict(boundary_layers=[BoundaryLayerParameters(boundary='skin', thickness=t, domain='default', disable_curving=False)]) if lay and lay < .1 else {}
    w = room-g; m = Mesh(OCCGeometry(w).GenerateMesh(maxh=1.5*q, grading=.35, **kw)); m.Curve(k); return m
class Flow:
    def __init__(s, S, q, k=3):
        s.S, s.k = S, k; m = s.m = mesh(S, q, k); b = S.bodies[0]; V = VectorH1(m, order=k, dirichlet='wall|skin'); Q = H1(m, order=k-1); X = s.X = V*Q; (u, p), (v, w) = X.TnT(); D = lambda g: .5*(g+g.trans); s.a = a = BilinearForm(X, symmetric=True); a += (2*InnerProduct(D(Grad(u)), D(Grad(v)))+S.al*u*v-div(u)*w-div(v)*p-1e-9/max(1, S.al)*p*w)*dx(bonus_intorder=2); a.Assemble(); s.inv = a.mat.Inverse(X.FreeDofs(), inverse=os.environ.get('INV', 'sparsecholesky')); s.free = Projector(X.FreeDofs(), True); r = CF((x, y, z))-CF(tuple(b.c)); s.phi = []
        for i in range(6):
            e = CF(tuple(np.eye(3)[i%3])); g = GridFunction(X); g.components[0].Set(e if i < 3 else Cross(e, r), definedon=m.Boundaries('skin')); f = g.vec.CreateVector(); f[:] = 0; s.finish(g, f); s.phi.append(g)
        s.R = np.array([[s.en(g, h) for h in s.phi] for g in s.phi]); s.n = X.ndof
    def finish(s, g, f):                           # g holds the boundary values; solve for the rest
        y, r, d = (f.CreateVector() for _ in range(3))
        for _ in range(3): s.a.Apply(g.vec, y); y.data -= f; r.data = s.free*y; d.data = s.inv*r; g.vec.data -= d
        s.left = Norm(r)
    def en(s, g, h): y = g.vec.CreateVector(); s.a.Apply(h.vec, y); return InnerProduct(g.vec, y)
    def rules(s, o): I = IntegrationRuleSpace(s.m, order=o); c = [GridFunction(I) for _ in range(6)]; [c[i].Interpolate(q) for i, q in enumerate((x, y, z))]; s.I, s.c = I, c; return np.stack([q.vec.FV().NumPy() for q in c[:3]], 1).copy()
    def load(s, G):                                # right-hand side al G . v for values G at the rules' places
        for i in range(3): s.c[3+i].vec.FV().NumPy()[:] = G[:, i]
        v = s.X.TestFunction()[0]; f = LinearForm(s.X); f += s.S.al*CF(tuple(s.c[3:]))*v*dx(intrules=s.I.GetIntegrationRules()); f.Assemble(); return f.vec
    def speed(s, g, P, V):                         # speeds at places; in the body the rigid one
        b = s.S.bodies[0]; o = V[:3]+np.cross(V[3:], P-b.c); q = b.inv(P); wet = ((q*q).sum(1) > (b.R*(1+1e-6))**2) if b.shape == 'ball' else (abs(q) > b.half+1e-7).any(1); e = 1e-7; wet &= ((P > e) & (P < s.S.room-e)).all(1); out = ~((P > -1e-12) & (P < s.S.room+1e-12)).all(1); o[out | (~wet & ((P <= e) | (P >= s.S.room-e)).any(1))] = 0; k = np.flatnonzero(wet)
        for c in np.array_split(k, max(1, len(k)//200000)): mp = s.m(*P[c].T); nr = mp['nr']; j = nr >= 0; o[c[j]] = np.asarray(g.components[0](mp[j])).reshape(-1, 3)
        return o
def roll(S, F):
    d = S.d['step']; V = np.array(d['V']); dt = d['dt']; b = S.bodies[0]; w = V[5]*dt; T = np.array([[np.cos(w), -np.sin(w), 0], [np.sin(w), np.cos(w), 0], [0, 0, 1]]); P = F.rules(2*F.k+1); G = None; hist = []
    def back(g, X): rig = lambda Y: V[:3]+np.cross(V[3:], Y-b.c); u = F.speed(g, X, V); Y = np.clip(X-dt*(u-rig(X)), 0, S.room); u = .5*(u+F.speed(g, Y, V)); return F.speed(g, np.clip(X-dt*(u-rig(X)), 0, S.room), V)@T.T
    for it in range(d['steps']):
        g = GridFunction(F.X); f = F.load(G) if it else None; g.vec.data = sum(float(V[i])*F.phi[i].vec for i in range(6) if V[i])
        if it: h = GridFunction(F.X); F.finish(h, f); hold = F.R@V-np.array([InnerProduct(f, p.vec) for p in F.phi]); g.vec.data += h.vec
        else: hold = F.R@V
        hist.append(hold); print('step', it+1, 'holding force and torque', np.round(hold, 3), flush=True); G = back(g, P)
    L = []
    for a in range(3):                             # graded lines: .55 layer thickness at the body's faces, growing by half, at most .4
        e, hi = .55*S.al**-.5, S.room[a]; o = [0., hi]
        for s0 in (b.c[a]-b.half[a], b.c[a]+b.half[a]):
            for sg in (-1, 1):
                t, h = 0., e
                while h < .4 and 0 < s0+sg*t < hi: o.append(s0+sg*t); t += h; h *= 1.5
        o = np.array(sorted(set(np.round(o, 9)))); o = o[np.r_[True, np.diff(o) > .4*e]]; z = [o[0]]
        for v in o[1:]: n = int(np.ceil((v-z[-1])/.42)); z += list(z[-1]+(v-z[-1])*np.arange(1, n+1)/n)
        L.append(np.array(z))
    X = np.stack(np.meshgrid(*L, indexing='ij'), -1); U = back(g, X.reshape(-1, 3)).reshape(X.shape); os.makedirs(os.path.join(HERE, 'scenes3/old'), exist_ok=True); f = os.path.join(HERE, 'scenes3/old', S.name+'.npz'); np.savez_compressed(f, gx=L[0], gy=L[1], gz=L[2], u=U.astype(np.float16), hist=np.array(hist)); print('old flow saved', X.shape, os.path.getsize(f), flush=True)
def one(path, o):
    t0 = time.time(); d = json.load(open(path)); q = float(o.get('q', 1)); bare = dict(d); bare.pop('old', None); S = Scene3(bare); F = Flow(S, q); t1 = time.time()
    if d.get('old') and not os.path.exists(os.path.join(HERE, 'scenes3', d['old'])): roll(S, F)
    if o.get('old'): return
    L = [j for j, n in enumerate(S.names) if n != 'old']; A = np.stack([S.resultant(j, 0) for j in L], 1); R = (F.R+F.R.T)/2; P = np.full((len(S.names),)*2, np.nan); P[np.ix_(L, L)] = A.T@np.linalg.solve(R, A); b = np.zeros(6); hold = None
    if d.get('old'): S = Scene3(path); f = F.load(S.old(F.rules(int(o.get('rule', 2*F.k+3))))); b = np.array([InnerProduct(f, p.vec) for p in F.phi]); j = S.names.index('old'); P[L, j] = P[j, L] = A.T@np.linalg.solve(R, b); hold = (R@np.array(S.hold['V'])-b)
    os.makedirs(os.path.join(HERE, 'refs3'), exist_ok=True); np.savez(os.path.join(HERE, 'refs3', '%s_%s%sq%g.npz' % (S.name, 'e%s_' % os.environ['EDGE'] if 'EDGE' in os.environ else '', 'r%s_' % o['rule'] if 'rule' in o else '', q)), P=P, R=R, b=b, names=np.array(S.names)); z = dict(scene=S.name, q=q, elements=F.m.ne, n=F.n, left=float('%.1g' % F.left), diag=[float('%.6g' % v) for v in np.diag(R)], hold=None if hold is None else [float('%.6g' % v) for v in hold], sec=[round(t1-t0), round(time.time()-t1)], gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20, 1)); print(json.dumps(z), flush=True); open('refs3.jsonl', 'a').write(json.dumps(z)+'\n')
if __name__ == '__main__':
    a = sys.argv[1:]; o = dict(v.split('=', 1) for v in a if '=' in v)
    for p in [v for v in a if v.endswith('.json')]:
        for q in o.get('q', '1').split('/'):
            try: one(p, dict(o, q=q))
            except Exception as ex: import traceback; traceback.print_exc(); open('refs3.jsonl', 'a').write(json.dumps(dict(scene=p, q=q, failed=repr(ex)[:300]))+'\n')
