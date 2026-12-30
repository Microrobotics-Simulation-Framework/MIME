"""scene3.py: read a 3-D single-step scene of round 8 (numpy only; no mesh). IFACE3D.md explains it.
al u - div(2 n D(u)) + grad p = f, div u = 0 in the room, walls still; n = 1 in water, .ratio in a soft body; rigid bodies move by six motions and are free."""
import json, os, numpy as np
class Body:
    """shape 'ball' (R), 'box' (half, Q: x = c + Q q), 'bent' (half, Rad: a sheet bent about y, ends up)"""
    def __init__(s, d):
        s.d = d; s.name, s.shape = d['name'], d['shape']; s.c = np.array(d['c'], float); s.rigid = d['ratio'] == 'rigid'; s.ratio = np.inf if s.rigid else float(d['ratio']); s.rho = float(d['rho']); s.R = d.get('R'); s.half = np.array(d.get('half', [s.R]*3), float); s.Q = np.array(d.get('Q', np.eye(3)), float); s.Rad = d.get('Rad')
        s.vol = 4/3*np.pi*s.R**3 if s.shape == 'ball' else 8*np.prod(s.half); a, b, c = s.half; I = .4*s.R**2*np.eye(3) if s.shape == 'ball' else np.diag([b*b+c*c, a*a+c*c, a*a+b*b])/3; s.J = s.vol*s.Q@I@s.Q.T       # J: only for ball and box
        if s.shape == 'steps':                         # a union of boxes that meet at faces, one body: 'boxes' [[lo, hi], ...] in its own coordinates (x = c + Q q), half: half its bounding box about c
            if s.rigid: raise ValueError('a rigid body of steps: not written')
            s.boxes = np.array(d['boxes'], float); s.vol = float((s.boxes[:, 1]-s.boxes[:, 0]).prod(1).sum())
    def fwd(s, q):
        q = np.asarray(q, float)
        if s.shape != 'bent': return s.c+q@s.Q.T
        h = q[..., 0]/s.Rad; r = s.Rad-q[..., 2]; return s.c+np.stack([r*np.sin(h), q[..., 1], s.Rad-r*np.cos(h)], -1)
    def inv(s, x):
        x = np.asarray(x, float)-s.c
        if s.shape != 'bent': return x@s.Q
        z = s.Rad-x[..., 2]; return np.stack([s.Rad*np.arctan2(x[..., 0], z), x[..., 1], s.Rad-np.hypot(x[..., 0], z)], -1)
    def inside(s, x):
        q = s.inv(x)
        if s.shape == 'steps': return np.any([((q > lo-1e-12) & (q < hi+1e-12)).all(-1) for lo, hi in s.boxes], 0)
        return (q*q).sum(-1) < s.R**2 if s.shape == 'ball' else (abs(q) < s.half).all(-1)
class Old:
    """given speed: trilinear between the nodes of a graded grid (lines gx, gy, gz); inside the body it is the body's rigid speed"""
    def __init__(s, f): z = np.load(f); s.g = [z[k].astype(float) for k in ('gx', 'gy', 'gz')]; s.u = z['u'].astype(float)
    def __call__(s, x):
        I, T = [], []
        for a in range(3): g = s.g[a]; i = np.clip(np.searchsorted(g, x[:, a])-1, 0, len(g)-2); I.append(i); T.append(np.clip((x[:, a]-g[i])/(g[i+1]-g[i]), 0, 1))
        o = 0
        for a in (0, 1):
            for b in (0, 1):
                for c in (0, 1): o = o+((T[0] if a else 1-T[0])*(T[1] if b else 1-T[1])*(T[2] if c else 1-T[2]))[:, None]*s.u[I[0]+a, I[1]+b, I[2]+c]
        return o
class Scene3:
    def __init__(s, f):
        if isinstance(f, str): s.dir = os.path.dirname(os.path.abspath(f)); f = json.load(open(f))
        s.d = f; s.name, s.kind = f['name'], f['kind']; s.room = np.array(f['room'], float); s.al = float(f['al']); s.bodies = [Body(b) for b in f['bodies']]; s.names = [l['name'] for l in f['loads']]; s.loads = f['loads']; s.hold = f.get('hold'); s.old = Old(os.path.join(s.dir, f['old'])) if f.get('old') else None; s.laws = []; s.bounds = {b.name: i for i, b in enumerate(s.bodies)}
    def where(s, x):
        o = np.full(len(x), -1)
        for i, b in enumerate(s.bodies): o[b.inside(x)] = i
        return o
    def mu(s, lab): return np.array([b.ratio for b in s.bodies]+[1.])[lab]
    def rho(s, lab): return np.array([b.rho for b in s.bodies]+[s.al])[lab]
    def force(s, j, x, lab):                       # load j, force per volume
        l = s.loads[j]; o = np.zeros((len(x), 3))
        if l['name'] == 'old': k = s.rho(lab) > 0; o[k] = s.rho(lab)[k, None]*s.old(x[k]); return o
        for p in l['parts']:
            i = s.bounds[p['on']]; k = np.flatnonzero(lab == i)
            if p.get('box') and len(k): q = s.bodies[i].inv(x[k]); lo, hi = np.array(p['box']); k = k[((q > lo-1e-9) & (q < hi+1e-9)).all(1)]
            o[k] += np.array(p['f0'])+(x[k]-np.array(p['c']))@np.array(p['A']).T
        return o
    def resultant(s, j, i):                        # net force and torque of load j on rigid body i about its middle
        b = s.bodies[i]; F, T = np.zeros(3), np.zeros(3)
        for p in s.loads[j].get('parts', []):
            if p['on'] != b.name: continue
            A = np.array(p['A']); f = np.array(p['f0'])+A@(b.c-np.array(p['c'])); F += f*b.vol; M = s.sec(b)@A.T; T += np.array([M[1, 2]-M[2, 1], M[2, 0]-M[0, 2], M[0, 1]-M[1, 0]])     # integral of r x (A r) = eps_ijk <r_j r_l> A_kl
        return np.r_[F, T]
    def sec(s, b): return .5*np.trace(b.J)*np.eye(3)-b.J                                                   # integral of r r^T
