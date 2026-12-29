"""Outside judge for the bending sheet: public library ngsolve, elements that ride with the sheet (method of r7asm's truth.py, written again for a law with a rest stretch, in space, in the plane, and for an endless plane sheet).
Speed degree k, pressure k-1, free to jump at the skin; mesh in the water follows by a stretched-sheet rule; second-order backward steps, all at the new time.
python truth.py CASE space|plane|endless k HOUT HEDGE HFACE STEPS_A_PERIOD [T=..] [tag=..] [K= rho= G= h=]"""
import sys, os, json, time, resource, numpy as np, ngsolve as ng
from ngsolve import *
from netgen.occ import *
import scene
WE = float(os.environ.get('WE', '2'))
ng.SetNumThreads(int(os.environ.get('NT', '4')))
def mesh_of(o, way, hout, hedge, hface):
    h, c = o['h'], o['c']; grade = float(os.environ.get('GRADE', '.35'))
    if way == 'space':
        room = Box((0, 0, 0), (8, 3, 6)); room.faces.name = 'wall'; room.faces.Max(Y).name = 'mid'; b = Box((c[0] - h[0], 3 - h[1], c[2] - h[2]), (c[0] + h[0], 3, c[2] + h[2])); b.faces.name = 'skin'; b.faces.Max(Y).name = 'mid'; b.mat('body'); b.maxh = hface
        for f in b.faces: f.maxh = hface
        for e in b.edges: e.maxh = hface if abs(e.start.y - 3) + abs(e.end.y - 3) < 1e-9 or abs(e.start.y - e.end.y) > .1 else hedge
        w = room - b; w.mat('water')
        for f in w.faces:
            if abs(f.center.y - 3) < 1e-9: f.name = 'mid'
        return Mesh(OCCGeometry(Glue([w, b])).GenerateMesh(maxh=hout, grading=grade))
    if way == 'plane':
        r = Rectangle(8, 6).Face(); r.edges.name = 'wall'; b = MoveTo(c[0] - h[0], c[2] - h[2]).Rectangle(2 * h[0], 2 * h[2]).Face(); b.edges.name = 'skin'; b.faces.name = 'body'; b.faces.maxh = hface; b.edges.maxh = hface; b.vertices.maxh = hedge; w = r - b; w.faces.name = 'water'; return Mesh(OCCGeometry(Glue([w, b]), dim=2).GenerateMesh(maxh=hout, grading=grade))
    L = o['lam']; H = 6.; z = [0, H / 2 - h[2], H / 2 + h[2], H]; f = []
    for i in range(3):
        q = MoveTo(0, z[i]).Rectangle(L, z[i + 1] - z[i]).Face(); q.faces.name = ('water', 'body', 'water')[i]; q.edges.name = 'skin'; q.faces.maxh = hface if i == 1 else hout
        if i != 1: (q.edges.Min(Y) if i == 0 else q.edges.Max(Y)).name = 'wall'
        (q.edges.Max(Y) if i == 0 else q.edges.Min(Y)).maxh = hface; f.append(q)
    for q in f: q.edges.Max(X).Identify(q.edges.Min(X), 'per', IdentificationType.PERIODIC)
    return Mesh(OCCGeometry(Glue(f), dim=2).GenerateMesh(maxh=hout, grading=grade))
def march(o, way, k, hout, hedge, hface, per, T, out, tol=1e-6):
    t0 = time.time(); sp = way == 'space'; n = 3 if sp else 2; two = 2 if sp else 1; m = mesh_of(o, way, hout, hedge, hface); G, rho = o['G'], o['rho']; dt = o['P'] / per; c0 = np.array(o['c']) if sp else np.array([o['c'][0], o['c'][2]]); h = np.array(o['h']) if sp else np.array([o['h'][0], o['h'][2]])
    if way == 'endless': c0 = np.array([o['lam'] / 2, 3.])
    V = VectorH1(m, order=k, dirichlet='wall', **({'dirichlety': 'mid'} if sp else {})); V = Periodic(V) if way == 'endless' else V; P1, P2 = [Compress(H1(m, order=k - 1, definedon=m.Materials(s))) for s in ('water', 'body')]; X = V * P1 * P2; (u, p, pb), (v, q, qb) = X.TnT(); W, B = dx(definedon=m.Materials('water'), bonus_intorder=2), dx(definedon=m.Materials('body'), bonus_intorder=2)
    s = GridFunction(X); U, Pw, Pb = s.components; u1, u2, d, d1, d2 = [GridFunction(V) for _ in range(5)]; I = Id(n); F = I + Grad(d); J = Det(F); Fi = Inv(F); al, be_ = Parameter(0.), Parameter(0.); X1, X3 = x - c0[0], (z if sp else y) - c0[-1]; kw = 2 * np.pi / o['lam']; a2 = 1 - 2 * (al * cos(kw * X1) + be_ * sin(kw * X1)) * X3; Ci = CF((1 / a2, 0, 0, 0, 1, 0, 0, 0, a2), dims=(3, 3)) if sp else CF((1 / a2, 0, 0, a2), dims=(2, 2)); FC = F * Ci
    b0 = 1.5 / dt; ut = (1.5 * U - 2 * u1 + .5 * u2) / dt; w = (1.5 * d - 2 * d1 + .5 * d2) / dt; D = lambda g: g + g.trans; be = 2 * dt / 3; L = Grad(U) * Fi; Lv = Grad(v) * Fi
    jm, jf = Parameter(0.), Parameter(0.); R = LinearForm(X); R += (J * (-rho * (ut + L * (U - w)) * v - .5 * InnerProduct(D(L), D(Lv)) + Pw * Trace(Lv) + q * Trace(L))).Compile() * W
    R += (-rho * ut * v - G * InnerProduct(FC - Fi.trans, Grad(v)) + J * Pb * Trace(Lv) + qb * ((J - 1 - jm) / be + jf)).Compile() * B
    Lu = Grad(u) * Fi; A = BilinearForm(X, symmetric=True); A += (J * (rho * b0 * u * v + .5 * InnerProduct(D(Lu), D(Lv)) - p * Trace(Lv) - q * Trace(Lu)) - 1e-10 * p * q) * W
    A += (rho * b0 * u * v + be * G * (InnerProduct(Grad(u) * Ci, Grad(v)) + InnerProduct(Lu, Lv.trans)) - be * J * Pb * (Trace(Lu) * Trace(Lv) - InnerProduct(Lu, Lv.trans)) - J * (pb * Trace(Lv) + qb * Trace(Lu)) - 1e-10 / G * pb * qb) * B
    ex = BilinearForm(V, symmetric=True); ue, ve = V.TnT(); sy = lambda g: g + g.trans; ex += specialcf.mesh_size**-WE * (InnerProduct(sy(Grad(ue)), sy(Grad(ve))) + .5 * Trace(Grad(ue)) * Trace(Grad(ve))) * W; ex.Assemble(); body = V.GetDofs(m.Materials('body')); ei = ex.mat.Inverse(V.FreeDofs() & ~body, inverse='sparsecholesky'); bi = np.flatnonzero(np.array(list(body)))
    vec = lambda gf: gf.vec.FV().NumPy(); r1 = d.vec.CreateVector(); inv = None; nfac = 0; Vb = float(Integrate(CF(1) * B, m)) * two; avg = lambda c: np.array([Integrate(c[a_] * B, m) for a_ in range(n)]) * two / Vb; pr = np.linspace(-1, 1, 9) * h[0] * (1 - 1e-9); mp = [m(c0[0] + a, 3 - 1e-9, c0[-1]) if sp else m(c0[0] + a, c0[-1]) for a in pr]
    rows = []; diss = 0.; prev = 0.; N = int(round(T * per / o['P'])); info = dict(ne=m.ne, ndof=X.ndof, way=way); print(info, 'mesh', round(time.time() - t0, 1), flush=True)
    for i in range(1, N + 1):
        ts = time.time(); t = i * dt; _, c_, s_ = scene.wave(o, t); al.Set(c_); be_.Set(s_); vec(u2)[:] = vec(u1); vec(u1)[:] = vec(U); vec(d2)[:] = vec(d1); vec(d1)[:] = vec(d)
        if i > 1: s.vec.FV().NumPy()[:V.ndof] = 2 * vec(u1) - vec(u2)
        its = 0; hist = []; fac = False; HX, HF = [], []; inv = None if i % 4 == 1 else inv
        while True:
            dv = vec(d); dv[bi] = ((4 * vec(d1) - vec(d2)) / 3 + be * vec(U))[bi]; r1.data = ex.mat * d.vec; d.vec.data -= ei * r1
            if inv is None: A.Assemble(); inv = A.mat.Inverse(X.FreeDofs(), inverse='sparsecholesky'); nfac += 1; fac = True
            jm.Set(float(Integrate((J - 1) * B, m)) * two / Vb); jf.Set(float(Integrate(J * Trace(L) * B, m)) * two / Vb); R.Assemble(); c = s.vec.CreateVector(); c.data = inv * R.vec; its += 1; f_ = c.FV().NumPy().copy(); x_o = s.vec.FV().NumPy().copy(); du = np.abs(f_[:V.ndof]).max() / max(1e-12, np.abs(vec(U)).max()); hist.append(float(du))
            if du < tol: s.vec.data += c; break
            HX.append(x_o); HF.append(f_); HX, HF = HX[-7:], HF[-7:]; nx = x_o + f_                     # Anderson's mixing of the last rounds, judged on the speeds
            if len(HX) > 1: dF = np.stack([HF[-1] - q for q in HF[:-1]], 1); dX = np.stack([HX[-1] - q for q in HX[:-1]], 1); ga = np.linalg.lstsq(dF[:V.ndof], f_[:V.ndof], rcond=1e-8)[0]; nx = nx - (dX + dF) @ ga
            s.vec.FV().NumPy()[:] = nx
            if its % 8 == 0: inv = None
            if its > 40 or not np.isfinite(du): print('share of water mesh turned inside out, before the step and now', prev_neg, float(Integrate(IfPos(J, 0, 1) * W, m)), flush=True); raise SystemExit('no rest at step %d: %s' % (i, hist))
        K, Kb = float(Integrate(.5 * rho * J * U * U * W, m)) * two, float(Integrate(.5 * rho * U * U * B, m)) * two; E = float(Integrate(.5 * G * (J**(-2 / n) * InnerProduct(FC, F) - n) * B, m)) * two; now = two * float(Integrate(.5 * J * InnerProduct(D(L), D(L)) * W, m)); diss += dt * (now + prev) / 2; prev = now; cm, vm = avg(d), avg(U); jw = float(Integrate((J - 1)**2 * B, m)) * two / Vb
        if sp: cm[1] = vm[1] = 0
        prev_neg = [float(Integrate(IfPos(J - q_, 0, 1) * W, m)) for q_ in (0, .3)]; rows.append(dict(neg=prev_neg, t=t, c=(c0 + cm).tolist(), v=vm.tolist(), K_water=K, K_body=Kb, E=E, lost=diss, P=[[float(q) for q in d(a)] for a in mp], Jrms=jw**.5, it=its, nfac=nfac, sec=round(time.time() - ts, 1), mem=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)))
        if i % 4 == 0 or i == N: json.dump(dict(case=o, info=info, args=sys.argv[1:], rows=rows), open(out, 'w')); q = rows[-1]; print('t %.4f c %s v %s E %.4g K %.4g %.4g lost %.4g ends %s J %.0e it %d fac %d sec %.1f mem %.2f' % (t, np.round(cm, 5), np.round(vm, 5), E, K, Kb, diss, np.round([q['P'][j][-1] for j in (0, 4, 8)], 3), q['Jrms'], its, nfac, q['sec'], q['mem']), flush=True)
if __name__ == '__main__':
    a = [v for v in sys.argv[1:] if '=' not in v]; kv = dict(v.split('=') for v in sys.argv[1:] if '=' in v); o = dict(scene.C[a[0]]); [o.update({k_: float(kv[k_])}) for k_ in ('K', 'rho', 'G', 'lam') if k_ in kv]
    if 'h' in kv: o['h'] = (o['h'][0], o['h'][1], float(kv['h']))
    os.makedirs('out', exist_ok=True); march(o, a[1], int(a[2]), *map(float, a[3:6]), int(a[6]), float(kv.get('T', o['T'])), 'out/%s.json' % kv.get('tag', 'truth_' + '_'.join(a)))
