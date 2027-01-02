"""Told rigid bodies moving in a closed box of water with inertia, 3-D, on a fitted tetrahedral mesh that rides with the bodies (public library ngsolve, LGPL).
Speeds of order k, pressure of order k-1 (both continuous); two-step (BDF2) rule in time on the moving mesh; forces from the weak form.
usage: fit3.py '{"scene":"ball-along","rho":100,"dt":0.025,...}' out.json"""
import sys, json, time, resource, os
import numpy as np
import ngsolve as ng
from ngsolve import *
from netgen.occ import *
from ngsolve.krylovspace import GMResSolver
P = dict(scene='ball-along', rho=100., mu=1., dt=.025, T=1., k=3, hb=.3, hr=1., he=None, stiff=0., hg=None, rg=.5, lay=[.03, .07], layw=None, beta=1., bw=None, sh=.35, grade=.4, can=None, one=False, rest=False, squeeze=.45, refac=12, inv='sparsecholesky', kd=3, tol=1e-9, order=3, fold=.2, maxw=1e9, sym=True, room=None, save=None, then=.05)
a = json.loads(sys.argv[1]); assert not set(a) - set(P), set(a) - set(P); P.update(dict(kd=1, stiff=1.5, squeeze=.28) if 'cube' in a.get('scene', '') else {}); P.update(a); p_ = type('o', (), P)
ng.SetNumThreads(int(os.environ.get('NT', '4'))); ng.ngsglobals.msg_level = 0
t00 = time.time(); k, rho, mu, dt = p_.k, p_.rho, p_.mu, p_.dt
def way(t): z = np.clip(t / .25, 0, 1); return .25 * (z ** 3 - z ** 4 / 2) + max(t - .25, 0)
def rate(t): z = np.clip(t / .25, 0, 1); return z * z * (3 - 2 * z)
# ---- scenes: each body: kind, place(s) -> centre, angle about an axis; direction of speed
c3, s3 = np.cos(.3), np.sin(.3); BOX1 = [(-3, -3, 0), (3, 3, 5)]; BOX2 = [(-3, -3, -3), (3, 3, 3)]
def sc(name):
    g = {'ball-along': .1, 'ball-along-03': .03, 'cube-along': .3, 'cube-along-1': .1}.get(name)
    if g: return dict(box=BOX1, b=[dict(kind=name[:4], tilt=0, c=lambda s: (-.4375 + s, 0, 1 + g), v=(1, 0, 0), lift=max(0, p_.squeeze - g))], quarter=False)
    if name == 'ball-to': return dict(box=BOX1, b=[dict(kind='ball', tilt=0, c=lambda s: (0, 0, 1.975 - s), v=(0, 0, -1), lift=-.45)], quarter=True)
    if name == 'cube-to': return dict(box=BOX1, b=[dict(kind='cube', tilt=0, c=lambda s: (0, 0, 2.175 - s), v=(0, 0, -1), lift=-.4)], quarter=True)
    if name == 'cube-tilt': return dict(box=BOX1, b=[dict(kind='cube', tilt=.3, c=lambda s: (-.4375 + s, 0, .3 + c3 + s3), v=(1, 0, 0), lift=max(0, p_.squeeze - .3))], quarter=False)
    if name == 'balls-pass': return dict(box=BOX2, b=[dict(kind='ball', tilt=0, c=lambda s: (-.4375 + s, 0, -1.05), v=(1, 0, 0), lift=-.1), dict(kind='ball', tilt=0, c=lambda s: (.4375 - s, 0, 1.05), v=(-1, 0, 0), lift=.1)], quarter=False)
    if name.startswith('slowcube'): g = float(name.split('_')[2]); w_ = name.split('_')[1]; return dict(box=BOX1, b=[dict(kind='cube', tilt=0, c=lambda s: (0, 0, 1 + g), v=dict(along=(1, 0, 0), to=(0, 0, -1))[w_], lift=max(0, p_.squeeze - g))], quarter=w_ == 'to')
    if name.startswith('slow'): g = float(name.split('_')[2]); d = dict(along=(1, 0, 0), to=(0, 0, -1))[name.split('_')[1]]; return dict(box=[(-3, -3, 0), (3, 3, 5)], b=[dict(kind='ball', tilt=0, c=lambda s: (0, 0, 1 + g), v=d, lift=max(0, p_.squeeze - g))], quarter=name.split('_')[1] == 'to')
    raise ValueError(name)
S = sc(p_.scene); B = S['b']; lo, hi = map(np.array, p_.room or S['box']); quarter = S['quarter']; two = len(B) == 2
# ---- mesh: laid where gaps are wide (bodies lifted), then drawn to the true places
c0 = [np.array(b['c'](0.)) + np.array([0, 0, b['lift']]) for b in B]
if two: c0 = [np.array([0, 0, -1.2]), np.array([0, 0, 1.2])]                              # the two balls one over the other, turned later
if p_.can: room = Cylinder(Pnt(0, 0, lo[2]), Z, r=p_.can, h=hi[2] - lo[2]) * Box((0 if quarter else -9, 0, lo[2]), (9, 9, hi[2]))
else: room = Box((0 if quarter else lo[0], 0, lo[2]), tuple(map(float, hi)))
room.maxh = p_.hr; eps = 1e-6
w = room
for i, b in enumerate(B):
    c = c0[i]
    if b['kind'] == 'ball': g = Sphere(Pnt(*c), 1)
    else:
        g = Box(Pnt(*(c - 1)), Pnt(*(c + 1)))
        if b['tilt']: g = g.Rotate(Axis(Pnt(*c), Y), b['tilt'] * 180 / np.pi)
    g.faces.name = f'b{i}'; g.faces.maxh = p_.hb
    if b['kind'] == 'cube': g.edges.maxh = p_.he or p_.hb
    w = w - g
for f in w.faces:
    c = f.center; bb = f.bounding_box; sp = [abs(bb[0][j] - bb[1][j]) for j in range(3)]
    if f.name and f.name.startswith('b'): continue
    if sp[1] < 1e-4 and abs(c.y) < 1e-4: f.name = 'mid'
    elif quarter and sp[0] < 1e-4 and abs(c.x) < 1e-4: f.name = 'midx'
    elif sp[2] < 1e-4: f.name = 'floor' if abs(c.z - lo[2]) < 1e-4 else 'top'
    elif p_.can: f.name = 'can'
    else: f.name = 'wx' if sp[0] < 1e-4 else 'wy'
w.mat('water'); kw = {}
from netgen.meshing import BoundaryLayerParameters
mids = 'mid|midx' if quarter else 'mid'
if p_.lay:
    L = [BoundaryLayerParameters(boundary='b.*', thickness=p_.lay, domain='water', project_boundaries=mids, disable_curving=False)]
    if not two: L.append(BoundaryLayerParameters(boundary='floor', thickness=p_.layw or p_.lay, domain='water', project_boundaries=mids + '|wx|wy|can', disable_curving=False))
    kw['boundary_layers'] = L
geo = OCCGeometry(w)
if p_.hg:                                                                               # finer where the film will be
    from netgen.meshing import MeshingParameters
    mp = MeshingParameters(maxh=p_.hr, grading=p_.grade, **kw); q = c0[0]; zs = [lo[2], q[2] - 1] if not two else [-.2, .2]
    for x_ in np.arange(0 if quarter else -p_.rg, p_.rg + .01, p_.hg):
        for y_ in np.arange(0, p_.rg + .01, p_.hg):
            if x_ * x_ + y_ * y_ < p_.rg ** 2 * 1.02:
                for z_ in (zs[0], .5 * (zs[0] + zs[1]), zs[1]): mp.RestrictH(x=float(q[0] + x_), y=float(y_), z=float(z_), h=p_.hg)
    m = Mesh(geo.GenerateMesh(mp=mp))
else: m = Mesh(geo.GenerateMesh(maxh=p_.hr, grading=p_.grade, **kw))
m.Curve(k); tmesh = time.time() - t00
fac = 4 if quarter else 2; bn = '|'.join(f'b{i}' for i in range(len(B)))
# ---- moving the mesh: harmonic increments on the mesh as it lies; walls let it slide along themselves
VD = VectorH1(m, order=p_.kd); D = GridFunction(VD); m.SetDeformation(D); pose = [(c0[i], 0.) for i in range(len(B))]; C3 = CF((x, y, z))
Hs = [H1(m, order=p_.kd, dirichlet=bn + s) for s in ('|wx|midx|can', '|floor|top')]
def jac(): return np.array(Integrate(1, m, VOL, element_wise=True))
def moveto(new):
    global pose
    for j, V in zip((0, 2), Hs):
        data = []
        for (c, th), (cn, tn) in zip(pose, new):
            d = tn - th; r = C3 - CF(tuple(c)); R = np.array([[np.cos(d), 0, np.sin(d)], [0, 1, 0], [-np.sin(d), 0, np.cos(d)]])[j] - np.eye(3)[j]; data.append(float(cn[j] - c[j]) + sum(float(R[l]) * r[l] for l in range(3)))
        if all((abs(cn[j] - c[j]) + abs(tn - th)) < 1e-15 for (c, th), (cn, tn) in zip(pose, new)): Dj = None
        else:
            g = GridFunction(V); g.Set(m.BoundaryCF({f'b{i}': q for i, q in enumerate(data)}, default=0), definedon=m.Boundaries(bn)); u, v = V.TnT(); A = BilinearForm(V, symmetric=True); A += specialcf.mesh_size ** (-p_.stiff) * InnerProduct(grad(u), grad(v)) * dx; A.Assemble(); r = g.vec.CreateVector(); r.data = -(A.mat * g.vec); g.vec.data += A.mat.Inverse(V.FreeDofs(), inverse='sparsecholesky') * r; Dj = g
        if j == 0: first = Dj
    for j, g in ((0, first), (2, Dj)):
        if g is not None: D.components[j].vec.data += g.vec
    pose = new
def target(s):
    cs = [np.array(b['c'](s), float) for b in B]
    if not two: return [(c, 0.) for c in cs]
    d = cs[1] - cs[0]; th = np.arctan2(d[0], d[2]); return [(c, th) for c in cs]
# cells drawn towards the skins by a smooth map of space: near a skin lengths shrink beta times, nought change from the distance sh on
def gr(s, be, sh): q = IfPos(1 - sqrt(s * s) / sh, 1 - sqrt(s * s) / sh, 0); return s - (1 - be) * s * q * q * q
def drawn():
    q = [C3[0], C3[1], C3[2]]; be = p_.beta
    for b, c in zip(B, c0):
        r = [q[l] - float(c[l]) for l in range(3)]
        if b['kind'] == 'ball': R = sqrt(r[0] ** 2 + r[1] ** 2 + r[2] ** 2); f = (1 + gr(R - 1, be, p_.sh)) / R; f = IfPos(R - .5, f, 1); q = [float(c[l]) + f * r[l] for l in range(3)]
        else:
            C, Si = np.cos(b['tilt']), np.sin(b['tilt']); r = [C * r[0] - Si * r[2], r[1], Si * r[0] + C * r[2]]; r = [IfPos(w_, 1 + gr(w_ - 1, be, p_.sh), -1 + gr(w_ + 1, be, p_.sh)) for w_ in r]; r = [C * r[0] + Si * r[2], r[1], -Si * r[0] + C * r[2]]; q = [float(c[l]) + r[l] for l in range(3)]
    if not two: q[2] = float(lo[2]) + gr(q[2] - float(lo[2]), p_.bw or be, p_.sh)
    return CF(tuple(q)) - C3
if p_.beta < 1:
    d_ = GridFunction(VD); d_.Set(drawn(), dual=True); D.vec.data = d_.vec
    for l, walls in enumerate(('|wx|midx|can', '|wy|mid|can', '|floor|top')):
        W1 = VD.components[l]; z_ = ~W1.GetDofs(m.Boundaries(bn + walls)); D.components[l].vec.data = Projector(z_, True) * d_.components[l].vec
vol0 = jac(); tg = target(0.); base = pose; N = 12 if not two else 24
for j in range(1, N + 1): q = j / N; moveto([(b0[0] + q * (t1[0] - b0[0]), q * t1[1]) for b0, t1 in zip(base, tg)])
JM = specialcf.JacobianMatrix(3)
def quality():
    d_ = Det(JM); one_ = np.array(Integrate(IfPos(d_, 1, 0) / sqrt(d_ * d_), m, VOL, order=2 * k + 2, element_wise=True)); two_ = np.array(Integrate(1 / sqrt(d_ * d_), m, VOL, order=2 * k + 2, element_wise=True)); q = one_ / two_; n_ = int(((q > 1e-9) & (q < 1 - 1e-9)).sum()); return -float(n_) if n_ else float((jac() / vol0).min())
q0 = quality(); print('mesh', m.ne, 'minvol ratio', round(q0, 3), 'mesh s', round(tmesh), flush=True)
# ---- spaces and the step
V = VectorH1(m, order=k, dirichlet=bn + '|wx|wy|floor|top|can', dirichlety='mid', dirichletx='midx'); Q = H1(m, order=k - 1); X = V * Q; (u, p), (v, q) = X.TnT(); sy = lambda g: .5 * (g + g.trans)
g, g1, g2, g3 = [GridFunction(X) for _ in range(4)]; D1, D2, D3 = [GridFunction(VD) for _ in range(3)]; W = GridFunction(VD); us = GridFunction(V); hist = GridFunction(V); al = Parameter(0.); free = X.FreeDofs()
bi = 2 * k if p_.kd > 1 else 2; slow = rho == 0
K = BilinearForm(X, symmetric=True); K += (2 * mu * InnerProduct(sy(Grad(u)), sy(Grad(v))) + al * u * v - p * div(v) - q * div(u) - 1e-10 / max(mu, rho) * p * q) * dx(bonus_intorder=bi)
A = BilinearForm(X); A += (2 * mu * InnerProduct(sy(Grad(u)), sy(Grad(v))) + al * u * v - p * div(v) - q * div(u) - 1e-10 / max(mu, rho) * p * q) * dx(bonus_intorder=bi)
if not (slow or p_.rest): A += rho * InnerProduct(Grad(u) * (us - W), v) * dx(bonus_intorder=bi)
H = LinearForm(X); H += hist * v * dx(bonus_intorder=bi); inv = None; nfac = 0; tim = dict(asm=0., fac=0., sol=0., mov=0.)
def factor():
    global inv, nfac
    inv = None; t = time.time(); M = K if p_.sym else A
    if p_.sym: K.Assemble()
    inv = M.mat.Inverse(free, inverse=p_.inv); nfac += 1; tim['fac'] += time.time() - t
def forces(r, cs):
    out = []
    for i, c in enumerate(cs):
        e = CF((x, y, z)) - CF(tuple(map(float, c))); T = [CF((1, 0, 0)), CF((0, 1, 0)), CF((0, 0, 1)), CF((0, -e[2], e[1])), CF((e[2], 0, -e[0])), CF((-e[1], e[0], 0))]; f = []
        for q in T: w_ = GridFunction(X); w_.components[0].Set(q, definedon=m.Boundaries(f'b{i}')); f.append(fac * InnerProduct(w_.vec, r))
        if fac >= 2: f[1] = f[3] = f[5] = 0.
        if fac == 4: f[0] = f[4] = 0.
        out += f
    return [float(a) for a in f] if len(cs) == 1 else [float(a) for a in out]
def solve(al_, V_):
    """one linear solve for the speeds and pressure, body speeds V_"""
    global inv
    al.Set(al_); t = time.time(); A.Assemble(); H.Assemble(); tim['asm'] += time.time() - t
    if inv is None: factor()
    bc = GridFunction(X); bc.components[0].Set(m.BoundaryCF({f'b{i}': CF(tuple(float(a) for a in V_[i])) for i in range(len(B))}, default=CF((0, 0, 0))), definedon=m.Boundaries(bn)); pr = Projector(free, True); g.vec.data = pr * g.vec; g.vec.data += Projector(free, False) * bc.vec
    t = time.time(); r, d = H.vec.CreateVector(), H.vec.CreateVector(); r.data = H.vec - A.mat * g.vec; r.data = pr * r; n0 = Norm(r); fr = Norm(H.vec) + Norm(bc.vec) * 1e-30
    its = []
    for turn in range(3):
        S_ = GMResSolver(mat=A.mat, pre=inv, maxiter=60, tol=p_.tol, printrates=False); d[:] = 0; S_.Solve(rhs=r, sol=d, initialize=True); d.data = pr * d; g.vec.data += d; r.data = H.vec - A.mat * g.vec; n1 = Norm(Projector(free, True) * r) if False else None; rr = r.CreateVector(); rr.data = pr * r; its.append(len(S_.residuals) if hasattr(S_, 'residuals') else S_.iterations); n1 = Norm(rr)
        if n1 < p_.tol * 10 * max(n0, 1e-300) or n1 < 1e-11: break
        r.data = rr
    tim['sol'] += time.time() - t; r.data = A.mat * g.vec - H.vec; return r, its, n1 / max(n0, 1e-300)
def energy(): U = g.components[0]; return fac * .5 * rho * Integrate(U * U, m, order=2 * k + 2), fac * 2 * mu * Integrate(InnerProduct(sy(Grad(U)), sy(Grad(U))), m, order=2 * k + 2)
def saveflow(fn, t):
    """the flow as plain arrays: reference points of each cell kind, places and speeds there (cubic in tets; cubic x cubic in prisms); read by flow.py"""
    tri = [(i / k, j / k) for i in range(k + 1) for j in range(k + 1 - i)]; ref = {ET.TET: [(i / k, j / k, l / k) for i in range(k + 1) for j in range(k + 1 - i) for l in range(k + 1 - i - j)], ET.PRISM: [(a_, b_, l / k) for a_, b_ in tri for l in range(k + 1)]}; o = dict(t=t, k=k, c=np.array([c for c, _ in pose]), v=np.array([np.array(b['v']) * rate(t) for b in B]), rho=rho, mu=mu); kinds = {}
    for e in m.Elements(VOL): kinds[e.type] = kinds.get(e.type, 0) + 1
    print('cells', kinds, flush=True); assert set(kinds) <= set(ref), kinds
    for et, n_ in kinds.items():
        R_ = ref[et]; mp_ = m.MapToAllElements({et: IntegrationRule(points=R_, weights=[1.] * len(R_)), **{o_: IntegrationRule(points=[], weights=[]) for o_ in ref if o_ != et}}, VOL); nm = 'tet' if et == ET.TET else 'prism'; X_ = np.array(CF((x, y, z))(mp_)).reshape(n_, len(R_), 3); U_ = np.array(g1.components[0](mp_)).reshape(n_, len(R_), 3); o[nm + '_ref'] = np.array(R_); o[nm + '_x'] = X_; o[nm + '_u'] = U_
        C_ = [(.13, .21, .37), (.52, .11, .08)]; mc = m.MapToAllElements({et: IntegrationRule(points=C_, weights=[1., 1.]), **{o_: IntegrationRule(points=[], weights=[]) for o_ in ref if o_ != et}}, VOL); o[nm + '_chkx'] = np.array(CF((x, y, z))(mc)).reshape(-1, 3); o[nm + '_chku'] = np.array(g1.components[0](mc)).reshape(-1, 3)   # for testing the reader
    np.savez_compressed(fn, **o)
out = dict(P=P, ne=m.ne, ndof=X.ndof, q0=q0, version=ng.__version__, t=[0.], F=[[0.] * (6 * len(B))], E=[0.], loss=[0.], way=[0.], its=[], q=[]); dump = lambda: json.dump(out, open(sys.argv[2], 'w'))
V_of = lambda t: [np.array(b['v']) * rate(t) for b in B]; cs = lambda: [c for c, _ in pose]
if slow or p_.rest or p_.one:                                                             # one solve at the start place: slow flow, or one plain step from rest at speed 1
    r, its, res = solve(0. if slow else rho / dt, [np.array(b['v'], float) for b in B]); e, l = energy(); out.update(t=[dt], F=[forces(r, cs())], E=[e], loss=[l], its=[its], res=res)
    print('F', np.round(out['F'][0], 5), 'E', e, 'loss', l, 'work', sum(np.dot(b['v'], out['F'][0][6 * i:6 * i + 3]) for i, b in enumerate(B)), 'its', its, res, flush=True)
else:
    n = int(round(p_.T / dt)); D1.vec.data = D.vec; D2.vec.data = D.vec; D3.vec.data = D.vec; co = {1: (1., -1., 0., 0.), 2: (1.5, -2., .5, 0.), 3: (11 / 6, -3., 1.5, -1 / 3)}[p_.order]; ex = {1: (2., -1., 0.), 2: (2., -1., 0.), 3: (3., -3., 1.)}[p_.order]; al_ = co[0] * rho / dt
    for j in range(1, n + 1):
        t = j * dt; tm = time.time(); moveto(target(way(t))); tim['mov'] += time.time() - tm
        W.vec.data = co[0] / dt * D.vec + co[1] / dt * D1.vec + co[2] / dt * D2.vec + co[3] / dt * D3.vec; u1, u2, u3 = [q_.components[0] for q_ in (g1, g2, g3)]; us.vec.data = ex[0] * u1.vec + ex[1] * u2.vec + ex[2] * u3.vec; hist.vec.data = -co[1] * rho / dt * u1.vec - co[2] * rho / dt * u2.vec - co[3] * rho / dt * u3.vec
        if (j - 1) % p_.refac == 0: inv = None
        g.vec.data = 2 * g1.vec - g2.vec; r, its, res = solve(al_, V_of(t))
        for _ in range(2 if p_.order == 1 else 0): us.vec.data = g.components[0].vec; r, its, res = solve(al_, V_of(t))          # the plain backward step, its own new flow carrying
        f = forces(r, cs()); e, l = energy(); qv = quality(); out['t'].append(t); out['F'].append(f); out['E'].append(e); out['loss'].append(l); out['way'].append(way(t)); out['its'].append(its); out['q'].append(qv)
        g3.vec.data = g2.vec; g2.vec.data = g1.vec; g1.vec.data = g.vec; D3.vec.data = D2.vec; D2.vec.data = D1.vec; D1.vec.data = D.vec
        print(f'{t:.4f}', ' '.join(f'{a:.4f}' for a in f), f'E {e:.4f} loss {l:.4f} its {its} res {res:.1e} q {qv:.2f} s {time.time() - t00:.0f}', flush=True); dump()
        if not np.isfinite(e): break
        if p_.save and abs(t - p_.save) < 1e-9:                                         # keep this flow, then ONE plain backward step of length `then` from it, its own new flow carrying
            saveflow(sys.argv[2].replace('.json', '_flow.npz'), t); h = p_.then; moveto(target(way(t + h))); W.vec.data = 1 / h * D.vec - 1 / h * D1.vec; hist.vec.data = rho / h * g1.components[0].vec; inv = None; one = []
            for turn in range(6): us.vec.data = (g1 if turn == 0 else g).components[0].vec; r, its, res = solve(rho / h, V_of(t + h)); one.append(forces(r, cs())); print('one plain step', turn, one[-1], its, res, flush=True)
            e2, l2 = energy(); out.update(one_plain=dict(t=t + h, h=h, F_by_turn=one, E0=e, E1=e2, loss=l2)); dump(); break
out.update(time=tim, nfac=nfac, total=time.time() - t00, gb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20); dump(); print('unknowns', X.ndof, 'elements', m.ne, 'gb', round(out['gb'], 2), 'times', {a: round(b) for a, b in tim.items()}, 'factors', nfac)
