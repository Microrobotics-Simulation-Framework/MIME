"""reference on fitted meshes: value, and slope from the change of the energy when the mesh is carried along (no second solution). python rs.py out.jsonl k:h:n[:fd],.. ; h of the line, all its places at size .5, every fourth also at .4"""
import sys, json, time, traceback, numpy as np, ngsolve as ng, scn, iface, ref
from ngsolve import dx, InnerProduct, Grad, Sym, div, CF
from sl import value
def ends_(g):
    o = {}
    for i, s in enumerate(g.S): o.setdefault(s.side or ('w' if s.own < 0 else 'b%d' % s.own), []).append(s)
    return o
def carry(f, sc, sa, sb, d):
    """velocity of the outline as s grows, continued into the fluid like an elastic sheet that is stiff at corners, so that corners move nearly rigidly"""
    ga, gb = ref.IGeo(sa, np.zeros((1, 3))), ref.IGeo(sb, np.zeros((1, 3))); g = f.g; assert len(ga.S) == len(gb.S) == len(g.S)
    V = ng.VectorH1(f.m, order=f.p, dirichlet='.*'); w = ng.GridFunction(V); X = np.array([v.point for v in f.m.vertices])
    x, y = ng.x, ng.y
    # each boundary element's velocity by its nearest outline piece: set as an element-wise coefficient through a penalty-free L2 fit side by side
    disp = []
    for s, a, b in zip(g.S, ga.S, gb.S):
        if s.arc: vc = (b.c-a.c)/2/d; vr = (b.R-a.R)/2/d; q = CF((vc[0]+vr*(x-s.c[0])/s.R, vc[1]+vr*(y-s.c[1])/s.R))
        else: vp = (b.p-a.p)/2/d; vq = (b.q-a.q)/2/d; e = (s.q-s.p)/s.L**2; t = (x-s.p[0])*e[0]+(y-s.p[1])*e[1]; q = CF((vp[0]+t*(vq[0]-vp[0]), vp[1]+t*(vq[1]-vp[1])))
        disp.append(q)
    # which outline piece an element lies on, as a number per boundary element
    fs = ng.SurfaceL2(f.m, order=0); no = ng.GridFunction(fs); arr = no.vec.FV().NumPy()
    for e in f.m.Elements(ng.BND):
        m = X[[v.nr for v in e.vertices]].mean(0)[None]; D = [s.dist(m)[0]-0 for s in g.S]; arr[fs.GetDofNrs(e)[0]] = int(np.argmin(D))+1
    cf = CF((0., 0.))
    for i, q in enumerate(disp): cf = ng.IfPos((no-(i+.5))*((i+1.5)-no), q, cf)
    w.Set(cf, definedon=f.m.Boundaries('.*')); u, v = V.TnT(); a = ng.BilinearForm(V, symmetric=True); pc = {tuple(np.round(s.p, 9)) for s in g.S if not s.arc}; W = 1+sum((1/((x-c[0])**2+(y-c[1])**2+1e-7) for c in pc), CF(0.)); a += W*InnerProduct(Sym(Grad(u)), Sym(Grad(v)))*dx(bonus_intorder=4); a.Assemble(); r = w.vec.CreateVector(); r.data = -(a.mat*w.vec); w.vec.data += a.mat.Inverse(V.FreeDofs(), inverse='umfpack')*r
    chk = max(np.sqrt(ng.Integrate(InnerProduct(w-cf, w-cf), f.m, ng.BND, order=8)), 0); return w, chk
def many(sc, goal, h, moves, slope=True):
    """value and slopes for several ways (scene a little before, a little after, half their distance)"""
    k = ref.size(ref.REST, h, {}); p = k.pop('p'); f = ref.flow(sc, np.zeros((1, 3)), p, h=h, **k); G = f.units(); R = np.zeros((3, 3)); f.lifts()
    for j, q in enumerate(G): R[:, j] = -f.force(q)
    J, v, sg = value(.5*(R+R.T), goal); o = dict(J=J, n=f.n, g=[])
    if slope:
        z = ng.GridFunction(f.X); z.vec[:] = 0
        for c, q in zip(v, G): z.vec.data += float(c)*q.vec
        r = z.vec.CreateVector(); r.data = f.A.mat*z.vec; bod = f.m.Boundaries('b.*')
        for a, b, e in moves:
            w, o['chk'] = carry(f, sc, a, b, e); u, pr = z.components; A = Grad(u)*Grad(w); S = Sym(Grad(u)); g = float(ng.Integrate(2*InnerProduct(S, S)*div(w)-4*InnerProduct(S, A)+2*pr*(A[0, 0]+A[1, 1]-div(u)*div(w)), f.m, order=3*p+2))
            if abs(v[2]) > 0:                                    # a turning body: the wall's speed changes too where the outline moves against the body's centre
                c = (np.array(b['solids'][0]['ref'])-np.array(a['solids'][0]['ref']))/2/e; l = ng.GridFunction(f.X); l.vec[:] = 0; l.components[0].Set(CF((-v[2]*(w[1]-c[1]), v[2]*(w[0]-c[0]))), definedon=bod); g += 2*ng.InnerProduct(r, l.vec)
            o['g'].append(sg*g)
    return o
def one(d, s, h, slope=True):
    e = 1e-5; o = many(scn.at(d['k'], s, d), scn.goal(d), h, [(scn.at(d['k'], s-e, d), scn.at(d['k'], s+e, d), e)], slope); o['s'] = s; o['g'] = o['g'][0] if slope else None; return o
if __name__ == '__main__':
    fo = open(sys.argv[1], 'a')
    for job in sys.argv[2].split(','):
        q = job.split(':'); k, h, n = int(q[0]), float(q[1]), int(q[2]); d = scn.draw(k); S = scn.line(h) if h >= .5 else scn.line(h, 17); S = [h*(.41+.125*i/(n-1)) for i in range(n)] if q[-1] == 'zoom' else S if n >= len(S) else [S[len(S)//2]]; r = dict(form='R', k=k, h=h, rows=[], fine=[], fd=[]); t = time.time()
        for i, s in enumerate(S):
            try:
                r['rows'].append(one(d, s, .5))
                if i % 8 == 0: r['fine'].append(one(d, s, .4))
                if i % 8 == 4 and q[-1] == 'fd': e = min(.02, d['gap']/6); y = {m: one(d, s+m*e, .4, False)['J'] for m in (-2, -1, 1, 2)}; r['fd'].append(dict(s=s, g=(8*(y[1]-y[-1])-(y[2]-y[-2]))/12/e))
            except Exception: r['rows'].append(dict(s=s, bad=traceback.format_exc()[-400:]))
        r['sec'] = round(time.time()-t); fo.write(json.dumps(r)+'\n'); fo.flush(); print('R', k, h, r['sec'], r['rows'][:2], r['fine'][:1], r['fd'][:1], flush=True)
