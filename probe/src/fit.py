"""fit.py = round 8's truth3.py with the grading and a count-only switch (count=1), for runs at a chosen number of unknowns. Outside flow for the short marches: public library ngsolve, one told body with a sharp or round outline in a room, triangles that follow the body (truth2.py's method, water only). Writes the forces of every step and, at the times asked, the flow itself on four-times cut triangles (six points each).
python truth3.py SCENE RHO OUT at=.3 dt=.005 k=3 hout=.4 hface=.03 hedge=.004 T=.5"""
import sys, os, json, time, numpy as np, ngsolve as ng
from ngsolve import *
from netgen.occ import *
import scenes as Sc
INV = os.environ.get('INV', 'pardiso')
ng.SetNumThreads(int(os.environ.get('NT', '4')))
def run(name, rho, out, at=.3, dt=.005, k=3, hout=.4, hface=.03, hedge=.004, hwall=0., T=.5, tol=5e-6, grading=.25, count=0):
    k = int(k); t0 = time.time(); sc = Sc.scene(name, rho); b = sc['bodies'][0]; room = np.array(sc['room'], float).max(0); rot = lambda t: np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]); q0 = Sc.pose(b, 0.); P = np.array(b['shape'], float)@rot(q0[2]).T+q0[:2]
    r = Rectangle(*room).Face(); r.edges.name = 'wall'; w = WorkPlane().MoveTo(*P[0])
    for p in P[1:]: w = w.LineTo(*p)
    f = w.Close().Face(); f.edges.name = 'skin'; e = np.roll(P, -1, 0)-P; tn = np.arctan2(e[:, 1], e[:, 0]); bend = abs((tn-np.roll(tn, 1)+np.pi) % (2*np.pi)-np.pi); sharp = P[bend > .3]; w = r-f; w.edges.maxh = hout
    for g in w.edges:
        if g.name == 'skin': g.maxh = hface
        elif hwall: g.maxh = hwall
    for v in w.vertices:
        if len(sharp) and np.hypot(*(sharp-np.array([v.p.x, v.p.y])).T).min() < 1e-9: v.maxh = hedge
    m = Mesh(OCCGeometry(w, dim=2).GenerateMesh(maxh=hout, grading=grading)); V = VectorH1(m, order=k, dirichlet='wall|skin'); X = V*Compress(H1(m, order=k-1)); (u, p), (v, q) = X.TnT(); s = GridFunction(X); U, Pr = s.components; u1, u2, d, d1, d2 = [GridFunction(V) for _ in range(5)]; F = Id(2)+Grad(d); J = Det(F); Fi = Inv(F); W = dx(bonus_intorder=2); b0 = 1.5/dt; ut = (1.5*U-2*u1+.5*u2)/dt; w_ = (1.5*d-2*d1+.5*d2)/dt; D = lambda a: a+a.trans; L = Grad(U)*Fi; Lv = Grad(v)*Fi; Lu = Grad(u)*Fi
    R = LinearForm(X); R += (J*(-rho*(ut+L*(U-w_))*v-.5*InnerProduct(D(L), D(Lv))+Pr*Trace(Lv)+q*Trace(L)))*W; A = BilinearForm(X); A += (J*(rho*(b0*u+Lu*(U-w_)+L*u)*v+.5*InnerProduct(D(Lu), D(Lv))-p*Trace(Lv)-q*Trace(Lu))-1e-10*p*q)*W
    ue, ve = V.TnT(); ex = BilinearForm(V, symmetric=True); ex += specialcf.mesh_size**-2*(InnerProduct(D(Grad(ue)), D(Grad(ve)))+.5*Trace(Grad(ue))*Trace(Grad(ve)))*dx; ex.Assemble(); ei = ex.mat.Inverse(V.FreeDofs(), inverse='sparsecholesky'); vec = lambda g: g.vec.FV().NumPy(); dofs = np.array(list(V.GetDofs(m.Boundaries('skin')))); phi = [GridFunction(V) for _ in range(3)]; h = GridFunction(V); rr = d.vec.CreateVector()
    def tell(g, t, what):
        qt, z = Sc.pose(b, t), Sc.rate(b, t); R_ = rot(qt[2]-q0[2]); y_ = (x-float(q0[0]), y-float(q0[1])); Y = (R_[0, 0]*y_[0]+R_[0, 1]*y_[1], R_[1, 0]*y_[0]+R_[1, 1]*y_[1]); h.Set(CF((z[0]-z[2]*Y[1], z[1]+z[2]*Y[0])) if what == 'u' else CF((float(qt[0])+Y[0]-x, float(qt[1])+Y[1]-y)), definedon=m.Boundaries('skin')); vec(g)[dofs] = vec(h)[dofs]
        if what == 'u':
            for a, c in enumerate((CF((1., 0.)), CF((0., 1.)), CF((-Y[1], Y[0])))): phi[a].vec[:] = 0; h.Set(c, definedon=m.Boundaries('skin')); vec(phi[a])[dofs] = vec(h)[dofs]
    free = int(sum(X.FreeDofs())); print(dict(ne=m.ne, ndof=X.ndof, free=free, k=k, hout=hout, hface=hface, hedge=hedge, hwall=hwall, grading=grading), flush=True)
    if count: return
    inv = None; rows = []; n = int(round(T/dt))
    for i in range(1, n+1):
        t = i*dt; vec(u2)[:] = vec(u1); vec(u1)[:] = vec(U); vec(d2)[:] = vec(d1); vec(d1)[:] = vec(d); tell(d, t, 'd'); rr.data = ex.mat*(d.vec-d1.vec); d.vec.data -= ei*rr
        if i > 1: vec(U)[:] = 2*vec(u1)-vec(u2)
        tell(U, t, 'u'); hist = []; fresh = False; start = vec(s).copy()
        while True:
            if inv is None: A.Assemble(); inv = A.mat.Inverse(X.FreeDofs(), inverse=INV); fresh = True
            R.Assemble(); c = s.vec.CreateVector(); c.data = inv*R.vec; s.vec.data += c; du = float(np.abs(c.FV().NumPy()[:V.ndof]).max()/max(1e-12, np.abs(vec(U)).max())); hist.append(du)
            if du < tol : break
            if not np.isfinite(du) or len(hist) > 10:
                if fresh: raise SystemExit('no rest at step %d: %s' % (i, hist))
                inv = None; hist = []; vec(s)[:] = start
        if len(hist) > 5: inv = None
        R.Assemble(); G = GridFunction(X); F_ = []
        for a in range(3): G.vec[:] = 0; G.components[0].vec.data = phi[a].vec; F_.append(float(InnerProduct(R.vec, G.vec)))
        rows.append(dict(t=t, F=F_, it=len(hist))); json.dump(dict(scene=name, rho=rho, args=sys.argv[1:], ne=m.ne, free=free, rows=rows), open(out+'.json', 'w'))
        if i % 10 == 0 or i == 1: print('%.4f' % t, np.round(F_, 3).tolist(), len(hist), round(time.time()-t0), 's', flush=True)
        if abs(t-at) < dt/4:
            B = np.array([[(a_/4, b_/4) for a_ in range(5) for b_ in range(5-a_)]])[0]; ix = {tuple(np.round(z*4).astype(int)): j for j, z in enumerate(B)}; T6 = []
            for a_ in (0, 2):
                for b_ in (0, 2):
                    if a_+b_ < 4: T6.append([(a_, b_), (a_+2, b_), (a_, b_+2), (a_+1, b_), (a_+1, b_+1), (a_, b_+1)])
            T6.append([(2, 0), (2, 2), (0, 2), (2, 1), (1, 2), (1, 1)]); T6 = np.array([[ix[z] for z in q_] for q_ in T6]); V_ = np.array([v_.point for v_ in m.vertices]); E_ = np.array([[v_.nr for v_ in e_.vertices] for e_ in m.Elements(VOL)]); a0 = V_[E_[:, 0]]; pt = a0[:, None]+B[None, :, :1]*(V_[E_[:, 1]]-a0)[:, None]+B[None, :, 1:]*(V_[E_[:, 2]]-a0)[:, None]; cen = V_[E_].mean(1)[:, None]; pt = cen+(pt-cen)*(1-1e-9); mp = m(pt[:, :, 0].ravel(), pt[:, :, 1].ravel()); y6 = pt+np.array(d(mp)).reshape(pt.shape); u6 = np.array(U(mp)).reshape(pt.shape); N = len(E_); g_ = (np.arange(N)[:, None, None]*len(B)+T6[None]).reshape(-1, 6); np.savez_compressed(out+'.npz', V=y6.reshape(-1, 2), T=g_[:, :3], G=g_, u=u6.reshape(-1, 2), t=t, U=Sc.rate(b, t), q=Sc.pose(b, t)); print('flow kept at', t, len(g_), flush=True)
if __name__ == '__main__': kv = dict(z.split('=') for z in sys.argv[4:]); run(sys.argv[1], float(sys.argv[2]), sys.argv[3], **{a: float(v) for a, v in kv.items()})
