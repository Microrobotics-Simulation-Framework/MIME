"""BASELINE: the frozen second form of round 4, with the additions made to it in rounds 4 and 5, behind the interface of IFACE.md. Nothing in the form is changed.
rigid: zpot.rest; one soft convex body: outline polynomials of degree 6 (own.Body); porous, shear-dependent: own.ZF; swelling: discs only (cz.Step with the mirror rule), stiff in shape"""
import math, types, numpy as np, mscene as ms
import iface, zpot, own, cz, swx
from geo import Poly
cz.swell = swx.swell; swx.IMAGE = cz.IMAGE = cz.DISC = True
ID = [dict(v=[0]*3, a=[0]*3, om=0., ph=0.)]
def world(sc):
    """room as hull, blocks and open ends; the blocks reach a little beyond the hull"""
    th, sh = sc['frame']; R = np.array(sc['room']); F = ms.rot(R-sh, -th); lo, hi = F.min(0), F.max(0); T = lambda P: (ms.rot(P, th)+sh).tolist(); n = len(R); B = []
    if n == 4: pass
    elif n == 6:
        k = next(i for i in range(n) if not ((abs(F[i]-lo) < 1e-9) | (abs(F[i]-hi) < 1e-9)).any()); x, y = F[k]; x1 = hi[0]+.2 if ((F[(k+1) % n]-F[k-1])[0] < 0) ^ False and max(F[k-1][0], F[(k+1) % n][0]) > x+1e-9 else lo[0]-.2; y1 = hi[1]+.2 if max(F[k-1][1], F[(k+1) % n][1]) > y+1e-9 else lo[1]-.2; a, b = sorted((x, x1)), sorted((y, y1)); B = [T([[a[0], b[0]], [a[1], b[0]], [a[1], b[1]], [a[0], b[1]]])]
    elif n == 12:
        X = np.unique(F[:, 0].round(9)); Y = np.unique(F[:, 1].round(9)); B = [T([[X[1], Y[0]-.2], [X[2], Y[0]-.2], [X[2], Y[1]], [X[1], Y[1]]]), T([[X[1], Y[2]], [X[2], Y[2]], [X[2], Y[3]+.2], [X[1], Y[3]+.2]])]
    else: raise NotImplementedError('room')
    return dict(hull=T([[lo[0], lo[1]], [hi[0], lo[1]], [hi[0], hi[1]], [lo[0], hi[1]]]), blocks=B, rooms=[R.tolist()], ends=[[*R[i], *R[(i+1) % n]] for i in sc['open']])
def isdisc(P): c = P.mean(0); r = np.hypot(*(P-c).T); return len(P) > 60 and np.ptp(r) < 1e-6*r.mean()
def convex(P): t = np.roll(P, -1, 0)-P; u = np.roll(t, -1, 0); return (t[:, 0]*u[:, 1]-t[:, 1]*u[:, 0] > -1e-9).all()
def solid(k, P):
    if isdisc(P): c = P.mean(0); return dict(body=k, ref=c.tolist(), disc=[*c.tolist(), float(np.hypot(*(P[0]-c)))], rim=[], conv=[])
    if not convex(P): raise NotImplementedError('bent body')
    return dict(body=k, ref=ms.cen(P).tolist(), disc=None, rim=[P.tolist()], conv=[P.tolist()])
def fields(l, X): return np.array(l['f0'])+(X-np.array(l['c']))@np.array(l['A']).T
def gen(l, P):
    """force and torque of a load about the centroid"""
    X = own.fan(P) if convex(P) else None; y = X[:, :2]-ms.cen(P); f = fields(l, X[:, :2]); w = X[:, 2]; return np.array([w@f[:, 0], w@f[:, 1], w@(y[:, 0]*f[:, 1]-y[:, 1]*f[:, 0])])
class A: warn = False; mark = 0.; F = None; W = 0.; P = None; info = {}
def solve(sc, h=1., off=(.37, .21), old=None):
    B = [np.array(b['poly']) for b in sc['bodies']]; M = [b['mat'] for b in sc['bodies']]; nb = len(B); L = sc['loads']; o = A(); o.F = np.zeros((nb, 3)); W = world(sc); m = len(L)
    if any((ms.segd(p, np.array(sc['room'])) < 1e-9).any() for p in B): raise NotImplementedError('body on the wall')
    if any(x['rate'] for x in M): return swelling(sc, h, off, old, B, M, W, o)
    Z = dict(name='g', group='g', rho=0., wall=W, solids=[solid(k, p) for k, p in enumerate(B)], paths=ID*max(nb, 1), probe=[], travel=1.); nl = sc['fluid']['n'] != 1
    if nb and all(x['mu'] is None for x in M) and not nl: return rigid(sc, h, off, old, B, W, Z, o)
    if sc['a']: raise NotImplementedError('soft body in motion: no code of the frozen form')
    if nb > 1: raise NotImplementedError('more than one body, not all rigid')
    if nb and M[0]['mu'] is None: raise NotImplementedError('rigid body free in a shear-dependent fluid')
    por = nb and M[0]['k'] > 0; V = B[0] if nb else None; K = 1e-6*(M[0]['mu'] if nb else 1.); sols = []; o.P = np.zeros((m, m)); X = own.fan(V) if nb and convex(V) else None
    if nb and not convex(V): raise NotImplementedError('bent body')
    body = lambda l: own.Body(V, M[0]['mu'], M[0]['lam'] or 1e5*max(1, M[0]['mu']), K, lambda Y: (fields(l, Y)/K).T, 6, pot=True, q=6)
    c = None
    for j, l in enumerate(L):
        if por:
            if c is None: c = own.ZF(dict(Z, solids=[]), h, off, cut=V)
            k = lambda Y: M[0]['k']*own.inside(V, Y); c.solve(k=k, g=lambda Y: (fields(l, Y)*own.inside(V, Y)[:, None]/M[0]['k']).T)
        else:
            b = body(l) if nb else None
            if c is None: c = own.ZF(Z, h, off, body=b)
            c.body = b; mu = None; last = None; p = None if nb else np.array([l['p']*(i == l['side']) for i in sc['open']], float); f = sc['fluid']
            for it in range(60 if nl else 1):
                c.solve(mu=mu, P=p); d = 1 if last is None else np.linalg.norm(c.r2-last)/np.linalg.norm(c.r2); last = c.r2
                if not nl or d < 1e-6: break
                mu = (1+c.r2/f['g0']**2)**((f['n']-1)/2)
        z = types.SimpleNamespace(**{k: v for k, v in c.__dict__.items() if k not in ('box',)}); z.at = types.MethodType(own.ZF.at, z); z.cols = types.MethodType(own.ZF.cols, z); z.vec = types.MethodType(own.ZF.vec, z); z.outline = types.MethodType(own.ZF.outline, z); sols.append(z); o.warn |= bool(c.warn); o.mark = max(o.mark, float(c.marks['speed']))
    fl = lambda Y: np.stack([np.nan_to_num(z.at(np.asarray(Y, float))) for z in sols]+[np.zeros((len(Y), 2))]); o.flow = fl
    if nb:
        v = fl(X[:, :2])
        for i, l in enumerate(L): o.P[i] = (X[:, 2][:, None]*fields(l, X[:, :2])*v[:m]).sum((1, 2))
    else:
        for j, z in enumerate(sols): o.P[:, j] = [l['p']*z.Q[sc['open'].index(l['side'])] for l in L]
    o.info = dict(unknowns=int(c.nun)); return o
def rigid(sc, h, off, old, B, W, Z, o):
    nb = len(B); m = len(sc['loads']); Gf = np.array([[*sum([list(gen(l, B[b])) if l['body'] == b else [0, 0, 0] for b in range(nb)], [])] for l in sc['loads']]).reshape(m, 3*nb); q0 = np.array([g or [0, 0, 0] for g in sc['given']], float).ravel(); cache = {}
    if sc['a']:
        if any(g is None for g in sc['given']): raise NotImplementedError('free rigid body in a march')
        import zpot_space as zs
        S = iface.placed(Z, np.zeros((nb, 3))); f = old and (lambda X: old.flow(X)[-1]); U = np.vstack([np.eye(3*nb), np.zeros((1 if f else 0, 3*nb))]); U = np.column_stack([U, np.eye(len(U))[:, -1]]) if f else U; bit, _ = zpot.alive_bits(Z)[0]; al = sc['a']*sc['fluid']['rho']; s = zs.Space(Z, bit, S, h, off, rho_dt=al, old=f); Lv = s.level(); q = np.r_[q0, 1.] if f else q0; X = zs.direct(Lv, U); r = sum(((lambda e: e.T@e)(R@X[ix]+T@U)) for R, T, ix in zip(Lv.R, Lv.T, Lv.ix)); F = (r@q)[:3*nb]; o.F = F.reshape(nb, 3); o.P = np.zeros((0, 0)); o.W = float(q0@F); x, u = X@q[:, None], U@q[:, None]; fd = zpot.Field(s, Lv, x, u[:3*nb])
        def flow(Y):
            Y = np.asarray(Y, float); v = np.zeros((1, len(Y), 2)); i = np.flatnonzero(zpot.kn.where(Y, s.G.seg, s.G.circ))
            if len(i): v[0, i] = fd(Y[i])[0, :2].T
            return inside(v, Y, B, [q0])
        o.flow = flow; o.info = dict(unknowns=int(Lv.n)); return o
    r = zpot.rest(Z, h, off, count=False); R = r['R'][:3*nb, :3*nb]; Q = np.column_stack([np.linalg.solve(R, Gf.T), q0]); o.P = Gf@Q[:, :m]; F = R@q0; o.F = F.reshape(nb, 3); o.W = float(q0@F); o.warn = bool(r['warn']); o.mark = float(max(r['marks']['speed'], r['marks']['force'])); o.info = {}
    def flow(Y): Y = np.asarray(Y, float); u = zpot.rest(Z, h, off, pts=Y, count=False, tell=False)['u'][:3*nb]; return inside(np.einsum('cnd,cj->jnd', np.nan_to_num(u), Q), Y, B, Q.T)
    o.flow = flow; return o
def inside(v, Y, B, Q):
    for k, p in enumerate(B):
        i = ms.inpoly(Y, p); i = i | (np.hypot(*(Y-p.mean(0)).T) <= np.hypot(*(p[0]-p.mean(0)))*(1+1e-9)) if isdisc(p) else i; y = Y[i]-ms.cen(p)
        for j, q in enumerate(Q): v[j, i] = np.stack([q[3*k]-q[3*k+2]*y[:, 1], q[3*k+1]+q[3*k+2]*y[:, 0]], 1)
    return v
def swelling(sc, h, off, old, B, M, W, o):
    if not all(isdisc(p) for p in B): raise NotImplementedError('swelling body that is not a disc')
    if any(x['lam'] is not None for x in M): raise NotImplementedError('swelling against a stiffness')
    nb = len(B); R = np.array([math.sqrt(ms.area(p)/math.pi) for p in B]); c = np.array([p.mean(0) for p in B]); r = [x['rate']*ms.area(p) for x, p in zip(M, B)]; P = np.array(sc['room']); n = len(P); cs = types.SimpleNamespace(nb=nb, m=3*nb+1, tgt=1 if nb > 1 else None, pil=[], kind='x', c=c, R=R, sgn=np.array([1., -1.][:nb]))
    cs.scene = lambda c, R: dict(name='s', group='s', rho=1., wall=W, solids=[dict(body=k, ref=c[k].tolist(), disc=[*c[k].tolist(), float(R[k])], rim=[], conv=[]) for k in range(nb)], paths=ID*nb, probe=[], travel=1.); cs.sides = [(a, np.array([-(b-a)[1], (b-a)[0]])/np.hypot(*(b-a))) for i, (a, b) in enumerate(zip(P, np.roll(P, -1, 0))) if i not in sc['open']]
    if sc['open']: i = sc['open'][0]; a, b = P[i], P[(i+1) % n]; t = (b-a)/np.hypot(*(b-a)); e = (a+b)/2+1.5*np.array([t[1], -t[0]]); cs.o = lambda c: e
    else: cs.o = lambda c: c[1]
    al = sc['a']*sc['fluid']['rho']; prev = types.SimpleNamespace(vel=(lambda X: old.flow(X)[-1]) if old is not None else (lambda X: np.zeros((len(X), 2)))); mom = np.zeros(3*nb); mass = np.zeros(3*nb)
    for k in range(nb):
        if sc['a']: X = own.fan(B[k], 3); y = X[:, :2]-c[k]; v = prev.vel(X[:, :2]); w = X[:, 2]*sc['a']*M[k]['rho']; mom[3*k:3*k+3] = w@v[:, 0], w@v[:, 1], w@(y[:, 0]*v[:, 1]-y[:, 1]*v[:, 0]); mass[3*k:3*k+3] = w.sum(), w.sum(), w@(y**2).sum(1)
    s = cz.Step(cs, c, R, h, off, al, 0., prev); G = s.G; Gi = G.copy(); nf = 3*nb; Gi[-1, -1] += sum(2*M[k]['mu']/(2*math.pi*R[k]**2) for k in range(nb)); m = len(sc['loads']); Lf = np.array([sum([list(gen(l, B[b])) if l['body'] == b else [0, 0, 0] for b in range(nb)], []) for l in sc['loads']]).reshape(m, nf); K = G[:nf, :nf]+np.diag(mass); Q = np.linalg.solve(K, Lf.T); o.P = Lf@Q; sw = r[0]; q = np.r_[np.linalg.solve(K, mom-G[:nf, -1]*sw-s.g0[:nf]), sw]; o.W = float(q@(Gi@q)+q@s.g0+q[:nf]@(mass*q[:nf]-mom)); s.finish(q); o.warn = bool(s.warn); o.mark = float(s.marks['speed']); z = s.z
    def flow(Y):
        v = np.zeros((m+1, len(Y), 2))
        for j in range(m+1): s.z = np.r_[Q[:, j], 0, 0] if j < m else z; s.q = s.z[:-1]; v[j] = np.nan_to_num(s.vel(np.asarray(Y, float)))
        s.z, s.q = z, z[:-1]; return v
    o.flow = flow; o.info = dict(unknowns=int(s.nun)); return o
