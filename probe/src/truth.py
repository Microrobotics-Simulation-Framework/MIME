"""An outside soft march: block of rubber in closed carried water, on tetrahedra that ride with the body (public library ngsolve).
Speed degree k, pressure k-1 (free to jump at the skin); the mesh in the water follows by a stretched-sheet rule; all equations on the rest mesh;
second-order backward steps, every step iterated to rest (geometry, carrying, stress, all at the new time).
python truth.py CASE k HOUT HEDGE HFACE STEP [T=..] [tag=..]"""
import sys, os, json, time, resource, numpy as np, ngsolve as ng
from ngsolve import *
from netgen.occ import *
import cases
ng.SetNumThreads(int(os.environ.get('NT', '4')))
def mesh_of(o, hout, hedge, hface, k):
    h = o['h']; c = o['c']; ev = cases.even(o); room = Box((0, 0, 0), (8, 3 if ev else 6, 6)); room.faces.name = 'wall'
    if ev: room.faces.Max(Y).name = 'mid'
    b = Box((-h[0], -h[1], -h[2]), (h[0], 0 if ev else h[1], h[2])); b = b.Rotate(Axis((0, 0, 0), Z), float(np.degrees(o.get('yaw', 0)))).Rotate(Axis((0, 0, 0), Y), float(np.degrees(o['tilt']))).Move(Vec(*c)); b.faces.name = 'skin'; b.mat('body'); b.maxh = hface
    if ev: b.faces.Max(Y).name = 'mid'
    for f in b.faces: f.maxh = hface
    for e in b.edges: e.maxh = hface if ev and abs(e.start.y - 3) + abs(e.end.y - 3) < 1e-9 else hedge
    w = room - b; w.mat('water')
    for f in w.faces:
        if ev and abs(f.center.y - 3) < 1e-9: f.name = 'mid'
    m = Mesh(OCCGeometry(Glue([w, b])).GenerateMesh(maxh=hout, grading=float(os.environ.get('GRADE', '.35')))); return m
def march(o, k, hout, hedge, hface, dt, T, out, tol=1e-6):
    t0 = time.time(); m = mesh_of(o, hout, hedge, hface, k); G, rho, rb = o['G'], o['rho'], o['rb']; Q = cases.Q(o); c0 = np.array(o['c']); Vb = 8 * np.prod(o['h']); ev = cases.even(o); two = 2 if ev else 1
    V = VectorH1(m, order=k, dirichlet='wall', **(dict(dirichlety='mid') if ev else {})); P1, P2 = [Compress(H1(m, order=k - 1, definedon=m.Materials(s))) for s in ('water', 'body')]; X = V * P1 * P2; (u, p, pb), (v, q, qb) = X.TnT(); W, B = dx(definedon=m.Materials('water'), bonus_intorder=2), dx(definedon=m.Materials('body'), bonus_intorder=2)
    s = GridFunction(X); U, Pw, Pb = s.components; u1, u2, d, d1, d2 = [GridFunction(V) for _ in range(5)]; I = Id(3); F = I + Grad(d); J = Det(F); Fi = Inv(F); g_ = Parameter(0.); x_ = CF((x, y, z)) - CF(tuple(c0)); Qc = CF(tuple(Q.ravel()), dims=(3, 3)); XB = Qc.trans * x_
    f = o['f0'] * g_ * (CF(tuple(o['a'])) + CF(tuple(np.array(o['A']).ravel()), dims=(3, 3)) * XB); b0 = 1.5 / dt; ut = (1.5 * U - 2 * u1 + .5 * u2) / dt; w = (1.5 * d - 2 * d1 + .5 * d2) / dt; D = lambda g: g + g.trans; be = 2 * dt / 3
    L = Grad(U) * Fi; Lv = Grad(v) * Fi
    R = LinearForm(X); R += (J * (-rho * (ut + L * (U - w)) * v - .5 * InnerProduct(D(L), D(Lv)) + Pw * Trace(Lv) + q * Trace(L))).Compile() * W
    R += (-rho * rb * ut * v + f * v - G * InnerProduct(F - Fi.trans, Grad(v)) + J * (Pb * Trace(Lv) + qb * Trace(L))).Compile() * B
    Lu = Grad(u) * Fi; A = BilinearForm(X, symmetric=True); A += (J * (rho * b0 * u * v + .5 * InnerProduct(D(Lu), D(Lv)) - p * Trace(Lv) - q * Trace(Lu)) - 1e-10 * p * q) * W
    A += (rho * rb * b0 * u * v + be * G * (InnerProduct(Grad(u), Grad(v)) + InnerProduct(Lu, Lv.trans)) - J * (pb * Trace(Lv) + qb * Trace(Lu)) - 1e-10 / G * pb * qb) * B
    ex = BilinearForm(V, symmetric=True); ue, ve = V.TnT(); xw = eval(os.environ.get('EXT', '(3, 2, 2, 4)')); eg = lambda q: .5 * (q + q.trans); Fo = I + Grad(d1); Fq = Inv(Fo); ex += specialcf.mesh_size**-xw[0] * (InnerProduct(Fq, Fq) / 3)**(xw[3] / 2) * (InnerProduct(Grad(ue), Grad(ve)) + xw[1] * InnerProduct(eg(Grad(ue)), eg(Grad(ve))) + xw[2] * div(ue) * div(ve)) * W; ex.Assemble(); body = V.GetDofs(m.Materials('body')); fr = V.FreeDofs() & ~body; ei = ex.mat.Inverse(fr, inverse='sparsecholesky'); bi = np.flatnonzero(np.array(list(body)))
    vec = lambda gf: gf.vec.FV().NumPy(); r1 = d.vec.CreateVector(); free = np.array(list(X.FreeDofs())); inv = None; nfac = 0
    pr = cases.probes(o); inside = (pr * (1 - 1e-7)) @ Q.T + c0; inside[:, 1] = np.minimum(inside[:, 1], 3 - 1e-9 if ev else 9); mp = [m(*q) for q in inside]; avg = lambda c: np.array(Integrate(c, m, definedon=m.Materials('body'), order=2 * k)).ravel(); rows = []; diss = work = 0.; Kold = 0; prev = np.zeros(2); n = int(round(T / dt)); info = dict(ne=m.ne, ndof=X.ndof); print(info, 'mesh', round(time.time() - t0, 1), flush=True)
    for i in range(1, n + 1):
        ts = time.time(); g_.Set(cases.g(o, i * dt)); vec(u2)[:] = vec(u1); vec(u1)[:] = vec(U); vec(d2)[:] = vec(d1); vec(d1)[:] = vec(d)
        if i > 1: s.vec.FV().NumPy()[:V.ndof] = 2 * vec(u1) - vec(u2)
        if i % max(1, int(round(.05 / dt))) == 0: del ei; ex.Assemble(); ei = ex.mat.Inverse(fr, inverse='sparsecholesky')      # the net grows stiffer where it is already squeezed
        its = 0; hist = []; fac = False; Xs, Cs = [], []; start = s.vec.FV().NumPy().copy()
        while True:
            dv = vec(d); dv[bi] = ((4 * vec(d1) - vec(d2)) / 3 + be * vec(U))[bi]; r1.data = ex.mat * (d.vec - d1.vec); d.vec.data -= ei * r1
            if inv is None: A.Assemble(); inv = A.mat.Inverse(X.FreeDofs(), inverse='sparsecholesky'); nfac += 1; fac = True
            R.Assemble(); c = s.vec.CreateVector(); c.data = inv * R.vec; its += 1; cm = np.abs(c.FV().NumPy()[:V.ndof]).max(); du = float(cm / max(1e-12, np.abs(vec(U)).max(), cm)); hist.append(du)
            if du < tol: s.vec.data += c; break
            if not np.isfinite(du) or len(hist) >= 15:       # back to the guess of this step, factor there once
                if fac or its > 60: raise SystemExit('no rest at step %d: %s' % (i, hist))
                inv = None; hist = []; Xs, Cs = [], []; s.vec.FV().NumPy()[:] = start; continue
            xk, ck = s.vec.FV().NumPy().copy(), c.FV().NumPy().copy(); Xs.append(xk); Cs.append(ck); Xs, Cs = Xs[-5:], Cs[-5:]; new = xk + ck       # joined steps: the mix of the last five that leaves least
            if len(Xs) > 1: DC = np.stack([Cs[j + 1] - Cs[j] for j in range(len(Cs) - 1)], 1); DX = np.stack([Xs[j + 1] - Xs[j] for j in range(len(Xs) - 1)], 1); n0 = V.ndof; y_ = np.linalg.lstsq(DC[:n0], ck[:n0], rcond=1e-10)[0]; new = new - (DX + DC) @ y_
            s.vec.FV().NumPy()[:] = new
        if its > 9: inv = None
        t = i * dt; K, Kb = float(Integrate(.5 * rho * J * U * U * W, m)) * two, float(Integrate(.5 * rho * rb * U * U * B, m)) * two; E = float(Integrate(.5 * G * (InnerProduct(F, F) - 3) * B, m)) * two; now = two * np.array([Integrate(.5 * J * InnerProduct(D(L), D(L)) * W, m), Integrate(f * U * B, m)]); diss += dt * (now[0] + prev[0]) / 2; work += dt * (now[1] + prev[1]) / 2; prev = now
        cm = avg(d) * two / Vb; vm = avg(U) * two / Vb; cm[1] *= not ev; vm[1] *= not ev; Fm = avg(F).reshape(3, 3) * two / Vb; Fm[[0, 1, 1, 2], [1, 0, 2, 1]] *= not ev; H = .5 * (F.trans * F - I); P = [[float(q) for q in d(a)] for a in mp]
        jm = float(sqrt(Integrate((J - 1)**2 * B, m) * two / Vb)); rows.append(dict(t=t, c=(c0 + cm).tolist(), v=vm.tolist(), F=Fm.ravel().tolist(), K_water=K, K_body=Kb, E=E, diss=diss, work=work, bal=work - diss - K - Kb - E, strain_rms=float(sqrt(Integrate(InnerProduct(H, H) * B, m) * two / Vb)), Jrms=jm, P=P, it=its, sec=round(time.time() - ts, 1), mem=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2), nfac=nfac))
        if i % 2 == 0 or i == 1: json.dump(dict(case=o, info=info, args=sys.argv[1:], rows=rows), open(out, 'w')); q = rows[-1]; print('t %.4f v %s E %.5g K %.5g %.5g work %.5g bal %.2e rms %.4f J %.1e it %d fac %d sec %.1f mem %.2f' % (t, np.round(vm, 6), E, K, Kb, work, q['bal'], q['strain_rms'], jm, its, nfac, q['sec'], q['mem']), flush=True)
if __name__ == '__main__':
    a = [v for v in sys.argv[1:] if '=' not in v]; kv = dict(v.split('=') for v in sys.argv[1:] if '=' in v); o = cases.get(a[0]); os.makedirs('out', exist_ok=True); march(o, int(a[1]), *map(float, a[2:6]), float(kv.get('T', o['T'])), 'out/%s.json' % kv.get('tag', 'truth_' + '_'.join(a)))
