"""brick.py: reference for ONE level, exactly rigid box in the middle of the room, one step from a GIVEN old flow. Each unit motion is even or odd in the three middle planes: an eighth of the room, brick cells graded to the box's faces and edges (public library ngsolve), speed order p, pressure p-1.
python brick.py scenes3/box3-1000.json p=3 first=.3 ratio=3 [pts=3] [far=.45] [lines=0: ignore the old flow's own lines] -> refs3/NAME_b*.npz (P, R, b as ref3.py writes them)
first: the thinnest cell in layer thicknesses (viscosity / density per step)^.5 (or, at rest, in units of .01); ratio: growth from cell to cell. python brick.py cube=ROOM al=0: a cube of side 2 in a cubic room of half size ROOM. tet=A,B,C[,D]: second judge on tetrahedra with skin prisms (thickness factor, edge cell, face cell, grading)."""
import sys, os, json, time, resource, numpy as np, netgen.meshing as nm, ngsolve as ng
from netgen.csg import Pnt
from ngsolve import dx, div, Grad, InnerProduct as IP, Sym
from scene3 import Scene3
HERE = os.path.dirname(os.path.abspath(__file__)); ng.SetNumThreads(int(os.environ.get('NT', '4')))
def line(h, L, d0, r, far, grow=.5):                        # 0 .. h .. L, graded to h on both sides
    o = [0., h, L]; d = d0
    while d < .55*h: o.append(h-d); d *= r
    d, x = d0, h
    while h+d < L-.35*min(d*(r-1)/r, far*4): o.append(h+d); d = min(d*r, d+max(far, grow*d))
    return np.array(sorted(o))
def bricks(H, L, d0, r, far, grow=.5):
    X = [line(H[a], L[a], d0, r, far, grow) for a in range(3)]; one = [int(np.argmin(abs(x-h))) for x, h in zip(X, H)]; m = nm.Mesh(3); P = {}
    for i, z in enumerate(('body', 'wall', 'sym0', 'sym1', 'sym2')): m.Add(nm.FaceDescriptor(surfnr=i+1, domin=1, bc=i+1)); m.SetBCName(i, z)
    m.SetMaterial(1, 'water')
    def pt(*k):
        if k not in P: P[k] = m.Add(nm.MeshPoint(Pnt(*[X[a][k[a]] for a in range(3)])))
        return P[k]
    solid = lambda w: all(w[a] < one[a] for a in range(3))
    for c in np.ndindex(*[len(x)-1 for x in X]):
        if solid(c): continue
        i, j, k = c; m.Add(nm.Element3D(1, [pt(i, j, k), pt(i+1, j, k), pt(i+1, j+1, k), pt(i, j+1, k), pt(i, j, k+1), pt(i+1, j, k+1), pt(i+1, j+1, k+1), pt(i, j+1, k+1)]))
        for a in range(3):
            for s in (0, 1):
                w = list(c); w[a] += 2*s-1; f = 3+a if w[a] < 0 else 2 if w[a] > len(X[a])-2 else 1 if solid(w) else 0
                if not f: continue
                v = []
                for u1, u2 in ((0, 0), (1, 0), (1, 1), (0, 1)): e = list(c); e[a] += s; e[(a+1) % 3] += u1; e[(a+2) % 3] += u2; v.append(pt(*e))
                m.Add(nm.Element2D(f, v if s else v[::-1]))
    return ng.Mesh(m), X
def tets(H, L, lay, he, hf, grade):                # second judge: tetrahedra and flat prisms along the body's faces (lay: their thicknesses), cells he along its edges
    from netgen.occ import Box, OCCGeometry
    from netgen.meshing import BoundaryLayerParameters
    w = Box((0, 0, 0), tuple(map(float, L))); w.faces.name = 'wall'; g = Box((-1, -1, -1), tuple(map(float, H))); g.faces.name = 'body'; w = w-g; on = lambda e: sum(abs(v-h) < 1e-9 for v, h in zip(((e.start.x+e.end.x)/2, (e.start.y+e.end.y)/2, (e.start.z+e.end.z)/2), H)) > 1
    for f in w.faces:
        c = (f.center.x, f.center.y, f.center.z)
        for a in range(3):
            if abs(c[a]) < 1e-9: f.name = 'sym%d' % a
        if f.name == 'body': f.maxh = hf
    for e in w.edges:
        if on(e) and max(e.start.x-H[0], e.start.y-H[1], e.start.z-H[2], e.end.x-H[0], e.end.y-H[1], e.end.z-H[2]) < 1e-9: e.maxh = he
    w.mat('water'); return ng.Mesh(OCCGeometry(w).GenerateMesh(maxh=.7, grading=grade, boundary_layers=[BoundaryLayerParameters(boundary='body', thickness=lay, domain='water', project_boundaries='sym0|sym1|sym2')])), [np.array([0., h, l]) for h, l in zip(H, L)]
KIND = ['oee', 'eoe', 'eeo', 'eoo', 'oeo', 'ooe']   # push x y z, turn x y z: like a push along (o) or across (e) each axis
def motion(M, i, al, p):
    fix = ['body|wall']*3
    for a in range(3):
        for k in range(3):
            if (KIND[i][a] == 'e') == (k == a): fix[k] += '|sym%d' % a
    V = ng.VectorH1(M, order=p, dirichletx=fix[0], dirichlety=fix[1], dirichletz=fix[2]); S = V*ng.H1(M, order=p-1); (u, r), (v, s) = S.TnT(); a = ng.BilinearForm(S, symmetric=True, condense=True); a += (2*IP(Sym(Grad(u)), Sym(Grad(v)))+al*u*v-r*div(v)-s*div(u)-1e-10/max(1, al)*r*s)*dx; a.Assemble()
    g = ng.GridFunction(S); e = ng.CF(tuple(np.eye(3)[i % 3])); g.components[0].Set(e if i < 3 else ng.Cross(e, ng.CF((ng.x, ng.y, ng.z))), definedon=M.Boundaries('body')); inv = a.mat.Inverse(S.FreeDofs(True), inverse=os.environ.get('INV', 'sparsecholesky')); r_, d = g.vec.CreateVector(), g.vec.CreateVector(); y = g.vec.CreateVector(); free = ng.Projector(S.FreeDofs(), True)
    for it in range(3): a.Apply(g.vec, y); r_.data = -1*y; r_.data = free*r_; left = ng.Norm(r_); r_.data += a.harmonic_extension_trans*r_; d.data = inv*r_; d.data += a.inner_solve*r_; d.data += a.harmonic_extension*d; g.vec.data += d
    w = g.components[0]; I = lambda f: 8*float(ng.Integrate(f, M, order=2*p+2)); D = Sym(Grad(w)); loss = I(2*IP(D, D)); R = loss+al*I(IP(w, w)); dv = (I(div(w)**2)/I(IP(D, D)))**.5; return w, R, loss, dv, S.ndof, sum(S.FreeDofs(True)), left
def old_work(S, M, X, W, pts, own):                 # al x integral over the water of old . (unit motion), all eight images
    c = S.bodies[0].c; t, w = np.polynomial.legendre.leggauss(pts); Q = []
    for a in range(3):
        l = set(np.round(X[a], 12))
        if own: l |= {round(abs(v-c[a]), 12) for v in S.old.g[a] if 1e-9 < abs(v-c[a]) < S.room[a]/2-1e-9}
        l = np.array(sorted(l)); l = l[np.r_[True, np.diff(l) > 1e-9]]; h = np.diff(l)/2; Q.append(((l[:-1]+h)[:, None]+h[:, None]*t, h[:, None]*w))
    xa, ya, za = (q[0].ravel() for q in Q); wa, wb, wc = (q[1].ravel() for q in Q); H = S.bodies[0].half; b = np.zeros(6); n = 0; vol = 0
    sg = np.array([[[1 if (KIND[i][a] == 'e') != (k == a) else -1 for k in range(3)] for a in range(3)] for i in range(6)])        # factor of component k under the mirror a
    Y, Z = np.meshgrid(ya, za, indexing='ij'); wyz = np.outer(wb, wc).ravel(); Y, Z = Y.ravel(), Z.ravel()
    for s0 in range(0, len(xa), 8):
        xs = xa[s0:s0+8]; P = np.stack([np.repeat(xs, len(Y)), np.tile(Y, len(xs)), np.tile(Z, len(xs))], 1); w8 = np.outer(wa[s0:s0+8], wyz).ravel(); k = (P > H).any(1); P, w8 = P[k], w8[k]; n += len(P); vol += 8*w8.sum(); G = np.zeros((6, len(P), 3))
        for m in np.ndindex(2, 2, 2):
            s = 1-2*np.array(m); u = S.old(c+s*P)
            for i in range(6): G[i] += u*np.prod([sg[i, a] if m[a] else np.ones(3) for a in range(3)], 0)
        mp = M(*P.T)
        for i in range(6): b[i] += np.einsum('p,pk,pk->', w8, G[i], np.asarray(W[i](mp)).reshape(-1, 3))
    return S.al*b, n, vol
def main(a):
    o = dict(v.split('=', 1) for v in a if '=' in v); p = int(o.get('p', 3)); f, r, far = float(o.get('first', .3)), float(o.get('ratio', 3)), float(o.get('far', .45)); G = lambda k, d: float(o.get(k, d)); t0 = time.time(); rec = dict(p=p, first=f, ratio=r, far=far)
    if 'cube' in o:
        L = [float(v) for v in o['cube'].split(',')]; L = L*3 if len(L) == 1 else L; al = G('al', 0); M, X = bricks([1.]*3, L, f*(al**-.5 if al > 1 else .01), r, far, G('grow', .5)); w, R, loss, dv, n, nc, left = motion(M, 0, al, p); print(json.dumps(dict(rec, cube=L, al=al, R=R, over=R/12/np.pi, loss=loss, div=dv, cells=M.ne, coupled=nc, left=left, sec=round(time.time()-t0), gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20, 1))), flush=True); return
    for path in [v for v in a if v.endswith('.json')]:
        t0 = time.time(); S = Scene3(path); b0 = S.bodies[0]; assert b0.shape == 'box' and np.allclose(b0.Q, np.eye(3)) and np.allclose(b0.c, S.room/2); al = G('al', S.al); d0 = al**-.5 if al > 1 else .01
        if 'tet' in o: t = [float(v) for v in o['tet'].split(',')]; M, X = tets(b0.half, S.room/2, [d0*v*t[0] for v in (.8, 1.4, 2.6)], t[1], t[2], t[3] if len(t) > 3 else .3)
        else: M, X = bricks(b0.half, S.room/2, f*d0, r, far, G('grow', .5))
        W, R, info = [], np.zeros((6, 6)), []
        for i in range(6): w, R[i, i], loss, dv, n, nc, left = motion(M, i, al, p); W.append(w); info.append([float('%.8g' % R[i, i]), float('%.6g' % loss), float('%.1g' % dv), float('%.1g' % left)])
        t1 = time.time(); L = [j for j, n_ in enumerate(S.names) if n_ != 'old']; A = np.stack([S.resultant(j, 0) for j in L], 1); P = np.full((len(S.names),)*2, np.nan); P[np.ix_(L, L)] = A.T@np.linalg.solve(R, A); b = np.zeros(6); hold = None; np_ = vol = 0
        if S.old and 'al' not in o: b, np_, vol = old_work(S, M, X, W, int(G('pts', 3)), G('lines', 1)); j = S.names.index('old'); P[L, j] = P[j, L] = A.T@np.linalg.solve(R, b); hold = [float('%.7g' % v) for v in R@np.array(S.hold['V'])-b]
        tag = 'p%d_f%g_r%g%s' % (p, f, r, ''.join('_%s%s' % (k, o[k]) for k in ('pts', 'lines', 'al', 'far', 'tet') if k in o)); os.makedirs(os.path.join(HERE, 'refs3'), exist_ok=True); np.savez(os.path.join(HERE, 'refs3', '%s_b%s.npz' % (S.name, tag)), P=P, R=R, b=b, names=np.array(S.names))
        rec2 = dict(scene=S.name, **rec, al=al, cells=M.ne, tet=o.get('tet'), lines=[len(x) for x in X], unknowns=n, coupled=nc, R_loss_div_left=info, hold=hold, points=np_, volume_off=float(vol-S.room.prod()+b0.vol) if vol else None, sec=[round(t1-t0), round(time.time()-t1)], gib=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/2**20, 1)); print(json.dumps(rec2), flush=True); open('brick.jsonl', 'a').write(json.dumps(rec2)+'\n')
if __name__ == '__main__':
    with ng.TaskManager(): main(sys.argv[1:])
