"""soft3.py: references for single-step 3-D scenes with soft and EXACTLY rigid bodies, joined or apart (public library ngsolve, curved tetrahedra).
python soft3.py scenes3/NAME.json [...] ne=5000/9000/15000 | q=1.4/1   -> refs3/NAME_q*.npz, q = (1000 / number of cells)^(1/3) (work matrix P of the loads); python score3.py merge NAME joins them
al u - div(2 n D(u)) + grad p = f, div u = 0; speed degree 3, pressure degree 2, free to jump at a soft body's surface. Rigid bodies are holes: six unit motions each, then free.
Everything is read from the scene file. A scene with a mirror plane y = 3 is solved on half the room, each load split into its even and odd part. Options: film=3 (planted: films times 3, bodies moved), loose=.05 (planted: tail set off from the head)"""
import sys, os, json, time, resource, numpy as np, ngsolve as ng
from ngsolve import *
from netgen.occ import *
from scene3 import Scene3
HERE = os.path.dirname(os.path.abspath(__file__)); NT = int(os.environ.get('NT', '4')); ng.SetNumThreads(NT); EY = np.eye(3); EDGE = .1; WELD = float(os.environ.get('WELD', '.04'))
mirror = lambda S: all(abs(b.c[1]-S.room[1]/2) < 1e-9 and (b.shape != 'box' or abs(b.Q[1, 1])**2 > 1-1e-12) for b in S.bodies)
def cuts(S, i):                                    # planes, in the body's own coordinates, where loads start or stop
    b = S.bodies[i]; o = [{-h, h} for h in b.half]
    for l in S.loads:
        for p in l.get('parts', []):
            if p['on'] == b.name and p.get('box') and not b.rigid:
                for a in range(3): o[a] |= {float(np.clip(v[a], -b.half[a], b.half[a])) for v in p['box']}
    return [np.array(sorted({round(v, 10) for v in s})) for s in o]
def solid(b, lo, hi):
    if b.shape == 'ball': return Sphere(Pnt(*b.c), b.R)
    if b.shape == 'bent':
        R, c = b.Rad, b.c; P = lambda a, t: gp_Pnt(c[0]+(R-t)*np.sin(a/R), c[1]+lo[1], c[2]+R-(R-t)*np.cos(a/R)); m = (lo[0]+hi[0])/2; w = Wire([ArcOfCircle(P(lo[0], lo[2]), P(m, lo[2]), P(hi[0], lo[2])), Segment(P(hi[0], lo[2]), P(hi[0], hi[2])), ArcOfCircle(P(hi[0], hi[2]), P(m, hi[2]), P(lo[0], hi[2])), Segment(P(lo[0], hi[2]), P(lo[0], lo[2]))]); return Face(w).Extrude((hi[1]-lo[1])*gp_Vec(0, 1, 0))
    g = Box(tuple(b.c+lo), tuple(b.c+hi)); a = np.arccos(np.clip((np.trace(b.Q)-1)/2, -1, 1))
    if a > 1e-9: n = np.array([b.Q[2, 1]-b.Q[1, 2], b.Q[0, 2]-b.Q[2, 0], b.Q[1, 0]-b.Q[0, 1]]); g = g.Rotate(Axis(tuple(b.c), gp_Dir(*map(float, n))), np.degrees(a))
    return g
def mesh(S, q, half, k=3):
    room = S.room.copy(); mid = room[1]/2; tool = Box((-9, -9, -9), (99, mid, 99)); w = Box((0, 0, 0), tuple(room)); w.faces.name = 'wall'; w = w*tool if half else w; soft, pieces = [], []; hf, he = .28*q, EDGE*q
    rig = [(i, solid(b, -b.half, b.half)) for i, b in enumerate(S.bodies) if b.rigid]; near = lambda f, i: abs(abs(S.bodies[i].inv(np.array([f.center.x, f.center.y, f.center.z])))-S.bodies[i].half).min() < 1e-7 and (abs(S.bodies[i].inv(np.array([f.center.x, f.center.y, f.center.z]))) < S.bodies[i].half+1e-7).all()
    def size(g, b, inn):
        t = min(b.half)
        for f in g.faces: f.maxh = hf if min(b.half) > .2 else max(.2*q, min(hf, 3*t*q))
        for e in g.edges: m = np.array([(e.start.x+e.end.x)/2, (e.start.y+e.end.y)/2, (e.start.z+e.end.z)/2]) if b.shape != 'bent' else None; onmid = half and abs(e.start.y-mid)+abs(e.end.y-mid) < 1e-7; e.maxh = hf if onmid or (inn and m is not None and (abs(abs(b.inv(m))-b.half) < 1e-7).sum() < 2) else he
        for e in g.edges if inn else ():            # finer where a soft body is joined to a rigid one: it is clamped there
            m = np.array([(e.start.x+e.end.x)/2, (e.start.y+e.end.y)/2, (e.start.z+e.end.z)/2])
            for i, _ in rig:
                r = S.bodies[i]; d = abs(r.inv(m))-r.half
                if r.shape == 'box' and abs(d.max()) < 1e-7: e.maxh = min(e.maxh, WELD*q)
            u = np.random.default_rng(1).standard_normal((4000, 3)); u = m+1e-4*u/np.linalg.norm(u, axis=1)[:, None]      # an inner edge of several soft boxes: more than half the directions lead into the solid
            if .6 < np.any([(abs(c.inv(u)) < c.half+1e-9).all(1) for c in S.bodies], 0).mean() < .9: e.maxh = min(e.maxh, WELD*q)
    for i, g in rig:
        g.faces.name = 'rig%d' % i; size(g, S.bodies[i], False); w = w-g
    for i, b in enumerate(S.bodies):
        if b.rigid: continue
        c = cuts(S, i)
        for lo in np.ndindex(*[len(v)-1 for v in c]):
            a, z = np.array([c[j][lo[j]] for j in range(3)]), np.array([c[j][lo[j]+1] for j in range(3)]); g = solid(b, a, z)
            if half: g = g*tool
            if g.mass < 1e-12: continue
            n = 's%d_%s' % (i, '_'.join(map(str, lo))); g.mat(n); g.faces.name = 'skin'; size(g, b, True); pieces.append((n, i, a, z)); soft.append(g)
            for f in g.faces:
                for j, _ in rig:
                    if S.bodies[j].shape != 'ball' and near(f, j): f.name = 'rig%d' % j
    for g in soft: w = w-g
    w.mat('water')
    if half:
        for g in [w]+soft:
            for f in g.faces:
                if abs(f.center.y-mid) < 1e-7: f.name = 'mid'
    m = Mesh(OCCGeometry(Glue([w]+soft)).GenerateMesh(maxh=1.4*q, grading=.35)); m.Curve(k); return m, pieces
def job(S, q, k=3, half=None):
    t0 = time.time(); half = mirror(S) if half is None else half; m, pieces = mesh(S, q, half, k); tm = time.time()-t0; al = S.al; B = S.bodies; rig = [i for i, b in enumerate(B) if b.rigid]; soft = [i for i in range(len(B)) if i not in rig]; names = '|'.join('rig%d' % i for i in rig); N = len(S.loads); X3 = CF((x, y, z)); D = lambda g: .5*(g+g.trans); P = np.zeros((N, N)); fac = 2 if half else 1; info = {}
    regs = [('water', 1.)]+[('|'.join(p[0] for p in pieces if p[1] == i), B[i].ratio) for i in soft]; nu = m.MaterialCF({p: v for r, v in regs for p in r.split('|')}); mir = CF((1, -1, 1)); mc = np.array([1., -1, 1])
    vol = {i: fac*float(Integrate(CF(1)*dx(definedon=m.Materials(r[0])), m)) for i, r in zip(soft, regs[1:])}; info['volume_off'] = float('%.1g' % max([abs(v/(8*np.prod(B[i].half))-1) for i, v in vol.items()]+[0]))
    def force(j, sg):                              # load j on the soft bodies; sg: None whole, +1 even part, -1 odd part under the mirror y -> 6 - y
        F = {}
        for p in S.loads[j]['parts']:
            i = S.bounds[p['on']]
            if B[i].rigid: continue
            f0, A, c = np.array(p['f0'], float), np.array(p['A'], float), np.array(p['c'], float)
            for n, i2, lo, hi in pieces:
                if i2 != i: continue
                bx = np.array(p['box']) if p.get('box') else np.array([-B[i].half, B[i].half])
                def on(l, h): t = (l+h)/2; return ((t > bx[0]) & (t < bx[1])).all()
                g0, G = np.zeros(3), np.zeros((3, 3))
                if on(lo, hi): g0 += f0-A@c; G += A
                if sg:                             # value at the mirrored place, mirrored back
                    l2, h2 = lo.copy(), hi.copy(); s = np.sign(B[i].Q[1, 1]) if B[i].shape == 'box' else 1; l2[1], h2[1] = -hi[1], -lo[1]; e0, H = np.zeros(3), np.zeros((3, 3))
                    if on(l2, h2): e0 += mc*(f0-A@c+A@np.array([0, S.room[1], 0])); H += mc[:, None]*A*mc
                    g0, G = (g0+sg*e0)/2, (G+sg*H)/2
                o = F.setdefault(n, [np.zeros(3), np.zeros((3, 3))]); o[0] += g0; o[1] += G
        if not F: return None
        return CF(tuple(m.MaterialCF({n: float(g[a])+sum(float(G[a, b])*X3[b] for b in range(3)) for n, (g, G) in F.items()}, default=0) for a in range(3)))
    for sg in ((1, -1) if half else (None,)):
        t = time.time(); kw = {} if sg is None else dict(dirichlety='mid') if sg > 0 else dict(dirichletx='mid', dirichletz='mid'); V = VectorH1(m, order=k, dirichlet='wall'+('|'+names if names else ''), **kw); X = V
        for r, _ in regs: X = X*Compress(H1(m, order=k-1, definedon=m.Materials(r)))
        tr, te = X.TnT(); u, v = tr[0], te[0]; a = BilinearForm(X, symmetric=True); a += (2*nu*InnerProduct(D(Grad(u)), D(Grad(v)))+al*u*v)*dx(bonus_intorder=2)
        for i, (r, vis) in enumerate(regs): a += (-div(u)*te[1+i]-div(v)*tr[1+i]-1e-10/max(vis, al, 1)*tr[1+i]*te[1+i])*dx(definedon=m.Materials(r))
        a.Assemble(); inv = a.mat.Inverse(X.FreeDofs(), inverse=os.environ.get('INV', 'sparsecholesky')); free = Projector(X.FreeDofs(), True); res = []
        def finish(g, f):
            y_, r_, d_ = (g.vec.CreateVector() for _ in range(3)); y0 = None
            for _ in range(4):
                a.Apply(g.vec, y_); y_.data -= f; r_.data = free*y_; y0 = y0 or Norm(r_); d_.data = inv*r_; g.vec.data -= d_
            res.append(Norm(r_)/max(y0, 1e-300))
        zero = GridFunction(X).vec.CreateVector(); zero[:] = 0; phi, tag = [], []
        for i in rig:
            for d in range(6):
                if sg and (sg > 0) != (d in (0, 2, 4)): continue
                e = CF(tuple(EY[d % 3])); g = GridFunction(X); g.components[0].Set(e if d < 3 else Cross(e, X3-CF(tuple(B[i].c))), definedon=m.Boundaries('rig%d' % i)); finish(g, zero); phi.append(g); tag.append((i, d))
        en = lambda g, h: (lambda y_: (a.Apply(h.vec, y_), InnerProduct(g.vec, y_))[1])(g.vec.CreateVector())
        sol, rhs = [], []
        for j in range(N):
            c = force(j, sg)
            if c is None: sol.append(None); rhs.append(None); continue
            f = LinearForm(X); f += c*v*dx(bonus_intorder=1); f.Assemble(); g = GridFunction(X); finish(g, f.vec); sol.append(g); rhs.append(f)
        C = np.array([[fac*InnerProduct(rhs[i].vec, sol[j].vec) if rhs[i] is not None and sol[j] is not None else 0. for j in range(N)] for i in range(N)])
        if phi:
            R = fac*np.array([[en(g, h) for h in phi] for g in phi]); W = np.zeros((len(phi), N))
            for n, (i, d) in enumerate(tag):
                b = B[i]
                for n2, (i2, d2) in enumerate(tag):
                    if i2 == i: R[n, n2] += b.rho*((b.vol if d == d2 else 0) if d < 3 and d2 < 3 else b.J[d-3, d2-3] if d > 2 and d2 > 2 else 0)
                for j in range(N): W[n, j] = S.resultant(j, i)[d]+(fac*InnerProduct(rhs[j].vec, phi[n].vec) if rhs[j] is not None else 0)
            C += W.T@np.linalg.solve((R+R.T)/2, W)
        P += C; info.setdefault('n', []).append(X.ndof); info.setdefault('sec', []).append(round(time.time()-t)); info['left'] = float('%.1g' % max(res)); del inv, a, sol, rhs, phi
    info.update(elements=m.ne, half=half, mesh_s=round(tm), total_s=round(time.time()-t0), asym=float('%.1g' % (abs(P-P.T).max()/abs(P).max())), gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20, 1)); return P, info
def cells(S, q, half, wait=60):                    # number of cells of a mesh, made by a program of its own: stopped after a minute, should the mesher not end
    import subprocess
    try: r = subprocess.run([sys.executable, '-W', 'ignore', os.path.abspath(__file__), 'count', repr(q), str(int(half)), repr(EDGE)], input=json.dumps(S.d), capture_output=True, text=True, timeout=wait)
    except subprocess.TimeoutExpired: return 'no end in %d s' % wait
    t = [l for l in r.stdout.splitlines() if l.startswith('CELLS')]; return int(t[-1].split()[1]) if t else r.stderr[-80:]
def size_for(S, ne, half):                               # the size q whose mesh has about ne cells: bracket and halve (a mesh takes a second)
    lo, hi, best = .3, 6., (9, 1.5)
    for _ in range(14):
        q = float('%.4f' % np.sqrt(lo*hi)); n = cells(S, q, half)
        if isinstance(n, str): print('mesh left out at size', q, n, flush=True); hi *= .93; lo *= 1.02; continue
        best = min(best, (abs(np.log(n/ne))*(3 if n > ne else 1), q)); lo, hi = (lo, q) if n < ne else (q, hi)
        if best[0] < .06: break
    return best[1]
def plant(S, o):                                   # wrong scenes on purpose: what a form that misses a film or a joint would solve
    d = json.loads(json.dumps(S.d))
    if 'film' in o:
        f = float(o['film']); g = d['gap']*(f-1)
        if d['kind'] == 'press': d['bodies'][1]['c'][2] -= g; d['bodies'][2]['c'][2] += g; mv = {'low': -g, 'high': g}
        else: d['bodies'][0]['c'][2] += g; mv = {d['bodies'][0]['name']: g}
        for l in d['loads']:
            for p in l['parts']: p['c'][2] += mv.get(p['on'], 0)
    if 'loose' in o:
        s = float(o['loose'])*np.array(d['bodies'][1]['Q'])[:, 0]; d['bodies'][1]['c'] = (np.array(d['bodies'][1]['c'])+s).tolist()
        for l in d['loads']:
            for p in l['parts']:
                if p['on'] == 'tail': p['c'] = (np.array(p['c'])+s).tolist()
    if 'stiff' in o:
        for b in d['bodies']:
            if b['ratio'] != 'rigid': b['ratio'] *= float(o['stiff'])
    return Scene3(d)
if __name__ == '__main__' and sys.argv[1] == 'count': EDGE = float(sys.argv[4]); print('CELLS', mesh(Scene3(json.load(sys.stdin)), float(sys.argv[2]), sys.argv[3] == '1')[0].ne)
elif __name__ == '__main__':
    a = sys.argv[1:]; o = dict(v.split('=', 1) for v in a if '=' in v); os.makedirs(os.path.join(HERE, 'refs3'), exist_ok=True); bad = [k for k in ('film', 'loose', 'stiff') if k in o]; EDGE = float(o.get('edge', EDGE))
    for p in [v for v in a if v.endswith('.json')]:
        S = Scene3(p); S = plant(S, o) if bad else S; L = [float(v) for v in o['q'].split('/')] if 'q' in o else [('ne', int(v)) for v in o.get('ne', '5000/9000/14000' if mirror(S) else '4500/8000/12000').split('/')]
        half = {'0': False, '1': True}.get(o.get('half'), mirror(S)); L = [size_for(S, q[1], half) if isinstance(q, tuple) else q for q in L]
        for q in L:
            try:
                with TaskManager(): P, inf = job(S, q, int(o.get('k', 3)), half); t = S.name+''.join('_%s%s' % (k, o[k]) for k in bad+[k for k in ('k', 'half', 'edge') if k in o]); np.savez(os.path.join(HERE, 'refs3', '%s_q%.4f.npz' % (t, (1000/inf['elements'])**(1/3))), P=P, R=np.zeros(1), b=np.zeros(1), names=np.array(S.names)); rec = dict(scene=t, q=round((1000/inf['elements'])**(1/3), 4), size=q, **inf, diag=[float('%.6g' % v) for v in np.diag(P)])
            except Exception as ex: import traceback; traceback.print_exc(); rec = dict(scene=S.name, q=q, failed=repr(ex)[:300])
            print(json.dumps(rec), flush=True); open("soft3.jsonl", "a").write(json.dumps(rec)+'\n')
