"""Outside truth in the plane: public library ngsolve, triangles that ride with the soft bodies (method of R7ASM's 3-D truth, written again for the plane, told rigid bodies, welded heads, a law with a rest stretch).
Speed degree k, pressure k-1 (free to jump at every skin); the water's mesh follows by a stretched-sheet rule; all equations on the first mesh; second-order backward steps, all at the new time.
python truth2.py CASE OUT k=3 hout=.6 hface=.2 hedge=.04 dt=.0125"""
import sys, os, json, time, numpy as np, ngsolve as ng
from ngsolve import *
from netgen.occ import *
import soft_scenes as Sc
ng.SetNumThreads(int(os.environ.get('NT', '4')))
def run(case, out, k=3, hout=.6, hface=.2, hedge=.04, dt=.0125, tol=1e-6, headG=100., T=None, pts=None):
    k = int(k); t0 = time.time(); o = Sc.C[case]; B = o['bodies']; r = Rectangle(*Sc.ROOM).Face(); r.edges.name = 'wall'; w = r; F_ = []
    for i, b in enumerate(B):
        f = MoveTo(-b['h'][0], -b['h'][1]).Rectangle(2*b['h'][0], 2*b['h'][1]).Face().Rotate(Axis((0, 0, 0), Z_), float(np.degrees(b['th']))).Move(Vec(*b['c'], 0)); f.edges.name = 'skin%d' % i; f.faces.name = 'b%d' % i; f.edges.maxh = hface; f.faces.maxh = hface; f.vertices.maxh = hedge; w = w-f; F_.append(f)
    w.faces.name = 'water'; keep = [i for i, b in enumerate(B) if b['kind'] != 'told']; tl = [i for i in range(len(B)) if i not in keep]
    if len(keep) > 1: # welded: the shared side must be one
        q = Glue([w]+[F_[i] for i in keep])
    else: q = Glue([w]+[F_[i] for i in keep])
    m = Mesh(OCCGeometry(q, dim=2).GenerateMesh(maxh=hout, grading=.3)); m.Curve(1); rho = o['rho']; told_ = '|'.join('skin%d' % i for i in tl) or 'none'; mats = ['b%d' % i for i in keep]
    V = VectorH1(m, order=k, dirichlet='wall|'+told_); Ps = [Compress(H1(m, order=k-1, definedon=m.Materials(s))) for s in ['water']+mats]; X = V
    for P in Ps: X = X*P
    tr, te = X.TnT(); u, v = tr[0], te[0]; p, q = sum(tr[2:], tr[1]), sum(te[2:], te[1]); W, S = dx(definedon=m.Materials('water'), bonus_intorder=2), dx(definedon=m.Materials('|'.join(mats)), bonus_intorder=2)
    Gb = {i: B[i].get('G') or headG*B[B[i]['on']]['G'] for i in keep}; G = m.MaterialCF({'b%d' % i: Gb[i] for i in keep}, default=1.); rb = m.MaterialCF({'b%d' % i: B[i]['rb'] for i in keep}, default=1.)
    s = GridFunction(X); U = s.components[0]; Pr = sum(s.components[2:], s.components[1]); u1, u2, d, d1, d2 = [GridFunction(V) for _ in range(5)]; I = Id(2); F = I+Grad(d); J = Det(F); Fi = Inv(F); g_ = Parameter(0.); ac, as_ = Parameter(0.), Parameter(0.); Ci = I; push = CF((0., 0.)); x_ = CF((x, y))
    rotm = lambda t: np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    if 'push' in o: z = o['push']; b = B[z['b']]; Q = rotm(b['th']); AA = np.array(z['A'])@Q.T; y_ = x_-CF(tuple(map(float, b['c']))); push = m.MaterialCF({'b%d' % z['b']: 1.}, default=0.)*z['f0']*g_*CF((z['a'][0]+AA[0, 0]*y_[0]+AA[0, 1]*y_[1], z['a'][1]+AA[1, 0]*y_[0]+AA[1, 1]*y_[1]))
    if 'law' in o: l = o['law']; b = B[l['b']]; Q = rotm(b['th']); y_ = x_-CF(tuple(map(float, b['c']))); X1, X2 = Q[0, 0]*y_[0]+Q[1, 0]*y_[1], Q[0, 1]*y_[0]+Q[1, 1]*y_[1]; kw = 2*np.pi/l['lam']; a2 = 1-2*(ac*cos(kw*X1)+as_*sin(kw*X1))*X2; Qc = CF(tuple(map(float, Q.ravel())), dims=(2, 2)); on = m.MaterialCF({'b%d' % l['b']: 1.}, default=0.); Ci = on*(Qc*CF((1/a2, 0, 0, a2), dims=(2, 2))*Qc.trans)+(1-on)*I
    U0 = [b.get('U0') for b in B]; b0 = 1.5/dt; ut = (1.5*U-2*u1+.5*u2)/dt; w_ = (1.5*d-2*d1+.5*d2)/dt; D = lambda a: a+a.trans; be = 2*dt/3; L = Grad(U)*Fi; Lv = Grad(v)*Fi; Lu = Grad(u)*Fi
    R = LinearForm(X); R += (J*(-rho*(ut+L*(U-w_))*v-.5*InnerProduct(D(L), D(Lv))+Pr*Trace(Lv)+q*Trace(L)))*W
    R += (-rho*rb*ut*v+push*v-G*InnerProduct(F*Ci-Fi.trans, Grad(v))+J*(Pr*Trace(Lv)+q*Trace(L)))*S
    A = BilinearForm(X, symmetric=True); A += (J*(rho*b0*u*v+.5*InnerProduct(D(Lu), D(Lv))-p*Trace(Lv)-q*Trace(Lu))-1e-10*p*q)*W; A += (rho*rb*b0*u*v+be*G*(InnerProduct(Grad(u)*Ci, Grad(v))+InnerProduct(Lu, Lv.trans))-J*(p*Trace(Lv)+q*Trace(Lu))-1e-10/G*p*q)*S
    ex = BilinearForm(V, symmetric=True); ue, ve = V.TnT(); sy = lambda a: a+a.trans; ex += specialcf.mesh_size**-2*(InnerProduct(sy(Grad(ue)), sy(Grad(ve)))+.5*Trace(Grad(ue))*Trace(Grad(ve)))*W; ex.Assemble(); body = V.GetDofs(m.Materials('|'.join(mats))); ei = ex.mat.Inverse(V.FreeDofs() & ~body, inverse='sparsecholesky'); bi = np.flatnonzero(np.array(list(body)))
    vec = lambda gf: gf.vec.FV().NumPy(); r1 = d.vec.CreateVector(); inv = None; rows = []; free = np.array(list(X.FreeDofs())); area = {i: 4*B[i]['h'][0]*B[i]['h'][1] for i in keep}; av = lambda c, i: np.array([Integrate(c[a]*dx(definedon=m.Materials('b%d' % i)), m) for a in range(2)])/area[i]
    pr = {i: [m(*(rotm(B[i]['th'])@(z*(1-1e-6)*np.array(B[i]['h']))+B[i]['c'])) for z in Sc.PROBE] for i in keep}; phi = {}
    for i in tl:                                    # shapes that read the force and torque on a told body
        phi[i] = []
        for a in range(3):
            gf = GridFunction(V); gf.vec[:] = 0; phi[i].append(gf)
    def tell(gf, t, what):                          # speeds or ways of told skins
        for i in tl:
            b = B[i]; q0, qt, V_ = Sc.pose(b, 0), Sc.pose(b, t), Sc.rate(b, t); R_ = rotm(qt[2]-q0[2]); y_ = (x-float(q0[0]), y-float(q0[1])); Y = (R_[0, 0]*y_[0]+R_[0, 1]*y_[1], R_[1, 0]*y_[0]+R_[1, 1]*y_[1]); c = CF((V_[0]-V_[2]*Y[1], V_[1]+V_[2]*Y[0])) if what == 'u' else CF((float(qt[0])+Y[0]-x, float(qt[1])+Y[1]-y)); h = GridFunction(V); h.Set(c, definedon=m.Boundaries('skin%d' % i)); dofs = np.array(list(V.GetDofs(m.Boundaries('skin%d' % i)))); vec(gf)[dofs] = vec(h)[dofs]
            if what == 'u':
                for a, c in enumerate((CF((1., 0.)), CF((0., 1.)), CF((-Y[1], Y[0])))): phi[i][a].Set(c, definedon=m.Boundaries('skin%d' % i))
    if any(U0):                                     # a body set moving at once: start from the flow without rubbing's history (backward Euler start, first step small is left to the caller)
        for i, z in enumerate(U0):
            if z: h = GridFunction(V); h.Set(CF((z[0]-z[2]*(y-B[i]['c'][1]), z[1]+z[2]*(x-B[i]['c'][0]))), definedon=m.Materials('b%d' % i)); raise SystemExit('set moving at once: not in this truth')
    b = B[0]
    if b.get('F0') is not None:                     # let go from a strained state, at rest
        H0 = np.array(b['F0'])-np.eye(2); h = GridFunction(V); h.Set(CF((H0[0, 0]*(x-b['c'][0])+H0[0, 1]*(y-b['c'][1]), H0[1, 0]*(x-b['c'][0])+H0[1, 1]*(y-b['c'][1]))), definedon=m.Materials('b0')); vec(d)[bi] = vec(h)[bi]; r1.data = ex.mat*d.vec; d.vec.data -= ei*r1; vec(d1)[:] = vec(d); vec(d2)[:] = vec(d)
    Xp = np.load(pts) if pts else None; Fs = []; Qp = rotm(b['th']); pm = m(*(Xp@Qp.T*(1-1e-9)+np.array(b['c'])).T) if pts else None
    n = int(round((float(T) if T else o['T'])/dt)); E00 = None; info = dict(ne=m.ne, ndof=X.ndof, args=sys.argv[1:]); print(info, flush=True); main = [i for i in keep if B[i]['kind'] == 'soft']; E_ = lambda: m.MaterialCF({'b%d' % i: 1. for i in main}, default=0.)*.5*G*(InnerProduct(F*Ci, F)-2-2*log(J)); diss = work = 0.; prev = np.zeros(2)
    for i in range(1, n+1):
        t = i*dt; g_.Set(Sc.g(o, t) if 'push' in o else 0.); 
        if 'law' in o: _, c_, s_ = Sc.wave(o['law'], t); ac.Set(c_); as_.Set(s_)
        vec(u2)[:] = vec(u1); vec(u1)[:] = vec(U); vec(d2)[:] = vec(d1); vec(d1)[:] = vec(d)
        if i > 1: s.vec.FV().NumPy()[:V.ndof] = 2*vec(u1)-vec(u2)
        tell(U, t, 'u'); its = 0; hist = []; fac = False; Xs, Cs = [], []; start = s.vec.FV().NumPy().copy()
        while True:
            dv = vec(d); dv[bi] = ((4*vec(d1)-vec(d2))/3+be*vec(U))[bi]; tell(d, t, 'd'); r1.data = ex.mat*(d.vec-d1.vec); d.vec.data -= ei*r1
            if inv is None: A.Assemble(); inv = A.mat.Inverse(X.FreeDofs(), inverse='sparsecholesky'); fac = True
            R.Assemble(); c = s.vec.CreateVector(); c.data = inv*R.vec; its += 1; cm = np.abs(c.FV().NumPy()[:V.ndof]).max(); du = float(cm/max(1e-12, np.abs(vec(U)).max(), cm)); hist.append(du)
            if du < tol: s.vec.data += c; break
            if not np.isfinite(du) or len(hist) >= 20:
                if fac or its > 80: raise SystemExit('no rest at step %d: %s' % (i, hist))
                inv = None; hist = []; Xs, Cs = [], []; s.vec.FV().NumPy()[:] = start; continue
            xk, ck = s.vec.FV().NumPy().copy(), c.FV().NumPy().copy(); Xs.append(xk); Cs.append(ck); Xs, Cs = Xs[-5:], Cs[-5:]; new = xk+ck
            if len(Xs) > 1: DC = np.stack([Cs[j+1]-Cs[j] for j in range(len(Cs)-1)], 1); DX = np.stack([Xs[j+1]-Xs[j] for j in range(len(Xs)-1)], 1); n0 = V.ndof; yy = np.linalg.lstsq(DC[:n0], ck[:n0], rcond=1e-10)[0]; new = new-(DX+DC)@yy
            s.vec.FV().NumPy()[:] = new
        if its > 9: inv = None
        fo = {b: [float(InnerProduct(R.vec, _pad(X, f))) for f in phi[b]] for b in tl}; row = dict(t=t, it=its, F=fo, E=float(Integrate(E_()*S, m)), K=float(Integrate(.5*rho*J*U*U*W, m)), b={}); row['Kb'] = float(Integrate(.5*rho*rb*U*U*S, m))
        now = np.array([Integrate(.5*J*InnerProduct(D(L), D(L))*W, m), Integrate(push*U*S, m)]); diss += dt*(now[0]+prev[0])/2; work += dt*(now[1]+prev[1])/2; prev = now; row.update(diss=diss, work=work)
        for b in keep: row['b'][b] = dict(c=(av(d, b)+B[b]['c']).tolist(), v=av(U, b).tolist(), a=av(ut, b).tolist(), F=[float(Integrate(F[a, c]*dx(definedon=m.Materials('b%d' % b)), m))/area[b] for a in (0, 1) for c in (0, 1)], P=[[float(q) for q in d(z)] for z in pr[b]])
        rows.append(row); json.dump(dict(case=case, info=info, rows=rows), open(out, 'w'))
        if pts and abs(t/.025-round(t/.025)) < 1e-6: Fs.append(np.r_[[[t]*4], np.array(F(pm)).reshape(-1, 4)].astype('f4')); np.savez_compressed(out.replace('.json', '.npz'), F=np.array(Fs))
        if i % 8 == 0 or i == 1: q = row; print('t %.4f' % t, {b: np.round(np.r_[z['c'], z['v']], 5).tolist() for b, z in q['b'].items()}, 'F', {b: np.round(z, 3).tolist() for b, z in fo.items()}, 'E %.5g K %.5g Kb %.5g bal %.2e' % (q['E'], q['K'], q['Kb'], work-diss-q['E']-q['K']-q['Kb']), 'it', its, round(time.time()-t0), 's', flush=True)
def _pad(X, f): a = GridFunction(X); a.components[0].vec.data = f.vec; return a.vec
Z_ = Z
if __name__ == '__main__': kv = dict(v.split('=') for v in sys.argv[3:]); run(sys.argv[1], sys.argv[2], **{a: b if a == 'pts' else float(b) for a, b in kv.items()})
