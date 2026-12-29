"""One implicit step of a two-stiffness slow flow in a closed room, on curved tetrahedra (public library ngsolve).
al u - div(2 n D(u)) + grad p = f, div u = 0. Two discretisations on the same kind of mesh:
 th  : continuous velocity degree k, pressure degree k-1 continuous inside each material and free to jump between them
 hdg : speed with continuous normal part, exactly volume keeping; tangential part joined by unknowns on faces
usage: solve.py SCENE METHOD ORDER HOUT HEDGE [HFACE]"""
import sys, json, time, resource, os
import numpy as np
import ngsolve as ng
from ngsolve import *
from netgen.occ import *
import shapes
RIGID = 1e6
ng.SetNumThreads(int(os.environ.get('NT', '4')))


def layers(half):
    """LAY='.008,.016,.03': flat prisms of these thicknesses in the water beside every body; LAYIN: the same inside the soft one"""
    t = os.environ.get('LAY')
    if not t: return {}
    from netgen.meshing import BoundaryLayerParameters
    P = lambda t, d: BoundaryLayerParameters(boundary='skin', thickness=[float(q) for q in t.split(',')], domain=d, project_boundaries='mid' if half else None, disable_curving=False)
    return dict(boundary_layers=[P(t, 'water')] + ([P(os.environ['LAYIN'], os.environ.get('INDOM', 'block.*|sheet.*'))] if os.environ.get('LAYIN') else []))


def mesh_of(B, half, hout, hedge, hface, order):
    room = Box((0, 0, 0), (8, 3 if half else 6, 6)); room.faces.name = 'wall'
    if half: room.faces.Max(Y).name = 'mid'
    parts = []; tool = Box((0, 0, 0), (8, 3, 6))
    for b in B:
        for n, g in b.solids():
            if half: g = g * tool
            g.faces.name = 'skin'
            if half: g.faces.Max(Y).name = 'mid'
            g.mat(n); g.maxh = hface
            for f in g.faces: f.maxh = float(os.environ['CUT']) if os.environ.get('CUT') and b.on_cut([f.center.x, f.center.y, f.center.z]) else hface
            for e in g.edges:
                y0, y1 = e.start.y, e.end.y
                e.maxh = hface if half and abs(y0 - 3) + abs(y1 - 3) < 1e-9 else hedge
            parts.append(g)
    w = room
    for g in parts: w = w - g
    w.mat('water')
    if half:
        for f in w.faces:
            if abs(f.center.y - 3) < 1e-9: f.name = 'mid'
    m = Mesh(OCCGeometry(Glue([w] + parts)).GenerateMesh(maxh=hout, **layers(half), grading=float(os.environ.get('GRADE', '.35')))); m.Curve(order); return m


def run(m, regions, loads, al, sides, method='th', k=3):
    """regions: [(material pattern, viscosity)], first = water; loads: {name: CF force}; sides: list of (names of loads, parity) -> C, K, D per region"""
    nu = m.MaterialCF({p: v for pat, v in regions for p in pat.split('|')}); D = lambda g: .5 * (g + g.trans); names = list(loads); N = len(names); C = np.zeros((N, N)); K = np.zeros((N, N)); Ds = np.zeros((len(regions), N, N)); info = {}
    for group, par in sides:
        if not group: continue
        t = time.time()
        if method == 'th':
            kw = {} if par is None else dict(dirichlety='mid') if par else dict(dirichletx='mid', dirichletz='mid'); V = VectorH1(m, order=k, dirichlet='wall', **kw); X = V
            Q = [Compress(H1(m, order=k - 1, definedon=m.Materials(pat))) for pat, _ in regions]
            for q in Q: X = X * q
            tr, te = X.TnT(); u, v = tr[0], te[0]; a = BilinearForm(X, symmetric=True, condense=k > 3)
            a += (2 * nu * InnerProduct(D(Grad(u)), D(Grad(v))) + al * u * v) * dx(bonus_intorder=2)
            for i, (pat, vis) in enumerate(regions): p, q = tr[1 + i], te[1 + i]; a += (-div(u) * q - div(v) * p - 1e-10 / max(vis, al, 1) * p * q) * dx(definedon=m.Materials(pat))
        else:
            n = specialcf.normal(3); h = specialcf.mesh_size
            tanp = 'mid' if par is False else ''; V = HDiv(m, order=k, dirichlet='wall|mid' if par in (True, None) else 'wall'); W = TangentialFacetFESpace(m, order=k, dirichlet='wall' + ('|mid' if par is False else '')); Q = L2(m, order=k - 1); X = V * W * Q
            (u, uh, p), (v, vh, q) = X.TnT(); tang = lambda w: w - (w * n) * n; a = BilinearForm(X, symmetric=True, condense=True); S = 8 * k * k
            du, dv = D(Grad(u)), D(Grad(v)); ju, jv = tang(u - uh), tang(v - vh)
            a += (2 * nu * InnerProduct(du, dv) + al * u * v - div(u) * q - div(v) * p - 1e-10 / nu * p * q) * dx(bonus_intorder=2)
            a += 2 * nu * (-InnerProduct(du * n, jv) - InnerProduct(dv * n, ju) + S / h * ju * jv) * dx(element_boundary=True)
        t1 = time.time(); a.Assemble(); inv = a.mat.Inverse(X.FreeDofs(a.condense), inverse=os.environ.get('INV', 'sparsecholesky')); t2 = time.time(); sol, rhs, res = [], [], []; free = Projector(X.FreeDofs(), True)
        for g in group:
            f = LinearForm(X); f += loads[g] * v * dx(bonus_intorder=1); f.Assemble(); x = GridFunction(X); r, d, y = f.vec.CreateVector(), f.vec.CreateVector(), f.vec.CreateVector(); r.data = f.vec; f0 = Norm(f.vec)
            for it in range(4):                                  # refinement: the residual is that of the whole form, element by element
                if a.condense:
                    r.data += a.harmonic_extension_trans * r; d.data = inv * r; d.data += a.inner_solve * r; d.data += a.harmonic_extension * d
                else: d.data = inv * r
                x.vec.data += d; a.Apply(x.vec, y); r.data = f.vec - y; r.data = free * r
                res.append(Norm(r) / f0)
            sol.append(x); rhs.append(f)
        fac = 1 if par is None else 2; ix = [names.index(g) for g in group]
        for i, gi in enumerate(ix):
            for j, gj in enumerate(ix):
                C[gi, gj] = fac * InnerProduct(rhs[i].vec, sol[j].vec)
                if j <= i:
                    ui, uj = sol[i].components[0], sol[j].components[0]; K[gi, gj] = K[gj, gi] = fac * .5 * Integrate(ui * uj * dx(bonus_intorder=2 * k), m)
                    for o, (pat, vis) in enumerate(regions): Ds[o, gi, gj] = Ds[o, gj, gi] = fac * 2 * vis * Integrate(InnerProduct(D(Grad(ui)), D(Grad(uj))) * dx(definedon=m.Materials(pat), bonus_intorder=2 * k), m)
        vol = max(float(sqrt(Integrate(div(x.components[0]) ** 2 * dx, m))) for x in sol)
        info[str(par)] = dict(ndof=X.ndof, coupling=int(sum(X.FreeDofs(a.condense))), res=res[-1], res1=res[0], build=round(t1 - t), factor=round(t2 - t1), solve=round(time.time() - t2), div=vol)
        del inv, a, sol, rhs
    info.update(ne=m.ne, gb=round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2 ** 20, 2), asym=float(np.abs(C - C.T).max() / np.abs(C).max()), balance=float(np.abs(np.diag(C - 2 * al * K - Ds.sum(0)) / np.diag(C)).max()))
    return C, K, Ds, info


def load_cf(m, parts):
    """force density from [(piece names, F, M, centre, volume)]; also net force and couple by quadrature"""
    X = CF((x, y, z)); comp = []
    for i in range(3): comp.append(sum(m.MaterialCF({p: (F[i] + sum(M[i, j] * (X[j] - c[j]) for j in range(3))) / vol for p in ps}, default=0) for ps, F, M, c, vol in parts))
    return CF(tuple(comp))


def fit(name, nmax, k=3, shape=(1.3, .05, .25)):
    """finest of the sizes q (1.3, .05, .25) with at most nmax tetrahedra"""
    B, L, al, half = shapes.scene(name); q = .9
    while True:
        s = [round(q * t, 4) for t in shape]
        try:
            if mesh_of(B, half, *s, k).ne <= nmax: return s
        except Exception as e: print('no mesh at', s, repr(e)[:80])
        if q > 6: raise ValueError('no mesh small enough')
        q *= 1.04


def job(name, method, k, hout, hedge, hface, extra=''):
    if os.environ.get('LAY'): extra = 'L' + os.environ['LAY'].replace(',', '+')
    if os.environ.get('LAYIN'): extra += 'I' + os.environ['LAYIN'].replace(',', '+')
    if os.environ.get('CUT'): extra += 'C' + os.environ['CUT']
    B, L, al, half = shapes.scene(name); t = time.time(); m = mesh_of(B, half, hout, hedge, hface, max(k, 2)); tm = time.time() - t
    loads = {g: load_cf(m, ps) for g, ps in L.items()}; pats = [('water', 1.)] + [('|'.join(p[0] for p in b.pieces), RIGID if b.ratio is None else b.ratio) for b in B]
    X = CF((x, y, z)) - CF(tuple(B[0].c)); fac = 2 if half else 1; chk = {g: [round(fac * float(Integrate(q * dx, m)), 6) for q in (loads[g][0], loads[g][1], loads[g][2], X[1] * loads[g][2] - X[2] * loads[g][1], X[2] * loads[g][0] - X[0] * loads[g][2], X[0] * loads[g][1] - X[1] * loads[g][0])] for g in loads}
    vols = {p: fac * float(Integrate(CF(1) * dx(definedon=m.Materials(p)), m)) for p, _ in pats}
    sides = [(list(L), None)] if not half else [([g for g in L if g in shapes.EVEN], True), ([g for g in L if g not in shapes.EVEN], False)]
    C, K, Ds, info = run(m, pats, loads, al, sides, method, k); info.update(mesh_s=round(tm), vol=vols, load=chk); tag = f'{name}_{method}{k}_{hout:g}_{hedge:g}_{hface:g}{extra}'; os.makedirs('out', exist_ok=True)
    np.savez(f'out/{tag}.npz', C=C, K=K, D_water=Ds[0], D_bodies=Ds[1:], names=list(L), info=json.dumps(info)); print(tag, json.dumps({k: v for k, v in info.items() if k != 'load'})); print('  ', ' '.join(f'{g}={C[i, i]:.6g}' for i, g in enumerate(L)), flush=True); return C, info


if __name__ == '__main__':
    a = sys.argv; job(a[1], a[2], int(a[3]), *(fit(a[1], int(a[4][5:]), shape=(3, .07, .14)) if a[4].startswith('skin=') else fit(a[1], int(a[4][4:])) if a[4].startswith('fit=') else map(float, a[4:7])))
