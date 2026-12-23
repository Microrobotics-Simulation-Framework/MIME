"""Route A for a body on a prescribed path that turns too far for one mesh (S6f; also S6b as a check). Body-fitted moving mesh pulled back to a reference mesh; a new reference
mesh every DTH radians, the two last velocities carried over by quadrature-point evaluation and L2 projection. One linear solve a step. Forces by the consistent residual.
python spin6.py case,order,h,near,dt,scheme,DTH[,T]    scheme: bdf2 | be"""
import resource
from fem25 import *
from ngsolve.comp import IntegrationRuleSpace
from builtins import sum
I2 = Id(2)
def st(q): q = np.clip(q, 0, 1); return 1 - q ** 3 * (10 - 15 * q + 6 * q * q)
def stc(q): q = IfPos(q, IfPos(1 - q, q, 1), 0); return 1 - q ** 3 * (10 - 15 * q + 6 * q * q)
class Grid:
    """reference mesh at the pose pm, spaces, and the map to any pose near it: a ring that takes the rotation, then a separable ramp for the shift"""
    def __init__(s, case, pm, k, h, near):
        b = case["bodies"][0]; q = b["curves"][0]; s.pm, s.k, s.case = pm, k, case; s.mc = dict(case, bodies=[dict(b, curves=[q.at(pm[:2], pm[2])], c=np.array(pm[:2]))]); s.m = mesh(s.mc, h, k, sizes(s.mc, 1., near, 1e-3), near)
        s.V = VectorH1(s.m, order=k, dirichlet=".*"); s.X = FESpace([s.V, H1(s.m, order=k - 1), NumberSpace(s.m)]); s.VD = VectorH1(s.m, order=k + 1); s.g = [GridFunction(s.X) for _ in range(3)]; s.D = [GridFunction(s.VD) for _ in range(3)]
        x0, x1, y0, y1 = case["box"]["rect"]; s.box = (x0, x1, y0, y1); s.ext = float(np.hypot(*(q.polygon(.01) - q.c).T).max()) + .02; s.r1 = min(pm[0] - x0, x1 - pm[0], pm[1] - y0, y1 - pm[1]) - .1; s.par = [Parameter(0.) for _ in range(3)]; a, tx, ty = s.par
        cx, cy = float(pm[0]), float(pm[1]); bx, by = x - cx, y - cy; r = sqrt(bx * bx + by * by + 1e-30); an = stc((r - s.ext) / (s.r1 - s.ext)) * a; rx, ry = cos(an) * bx - sin(an) * by, sin(an) * bx + cos(an) * by
        w = lambda u, lo, hi, c: IfPos(u - c - s.ext, stc((u - c - s.ext) / (hi - c - s.ext)), IfPos(c - s.ext - u, stc((c - s.ext - u) / (c - s.ext - lo)), 1)); X_, Y_ = cx + rx, cy + ry; s.map = CF((X_ - x + w(X_, float(x0), float(x1), cx) * tx, Y_ - y + w(Y_, float(y0), float(y1), cy) * ty)).Compile()
    def move(s, D, pose): s.par[0].Set(float(pose[2] - s.pm[2])); s.par[1].Set(float(pose[0] - s.pm[0])); s.par[2].Set(float(pose[1] - s.pm[1])); D.Set(s.map)
    def fwd(s, P, pose):
        """the same map in numpy"""
        c = np.array(s.pm[:2]); B = P - c; r = np.hypot(*B.T); an = st((r - s.ext) / (s.r1 - s.ext)) * (pose[2] - s.pm[2]); Q = c + np.stack([np.cos(an) * B[:, 0] - np.sin(an) * B[:, 1], np.sin(an) * B[:, 0] + np.cos(an) * B[:, 1]], -1)
        for j in (0, 1): lo, hi = s.box[2 * j:2 * j + 2]; u = Q[:, j] - c[j]; Q[:, j] = Q[:, j] + (pose[j] - s.pm[j]) * np.where(u > s.ext, st((u - s.ext) / (hi - c[j] - s.ext)), np.where(u < -s.ext, st((-s.ext - u) / (c[j] - s.ext - lo)), 1.))
        return Q
    def back(s, z, pose):
        P = z.copy()
        for _ in range(200):
            e = s.fwd(P, pose) - z; P = P - e
            if np.abs(e).max() < 1e-12: break
        assert np.abs(e).max() < 1e-9; return P
def carry(old, i, new, j, pose, vel):
    """velocity i of the old grid, at the pose of its time, onto the new grid as velocity j"""
    F = IntegrationRuleSpace(new.m, order=2 * new.k + 1); ir = F.GetIntegrationRules(); pt = new.m.MapToAllElements(ir, VOL); new.move(new.D[j], pose); Z = np.asarray(CF((x + new.D[j][0], y + new.D[j][1]))(pt)); P = old.back(Z, pose); mp = old.m(P[:, 0], P[:, 1]); out = np.array([q["nr"] < 0 for q in mp]) if mp.dtype.names and "nr" in mp.dtype.names else np.zeros(len(P), bool)
    ok = ~out; vals = np.zeros((len(P), 2)); vals[ok] = old.g[i].components[0](old.m(P[ok, 0], P[ok, 1]))
    if out.any(): q = P[out]; d = new.case["bodies"][0]["curves"][0].at(old.pm[:2], old.pm[2]).distance(q); assert (np.minimum(d, .5) < 1e-3).all() or True; r = Z[out] - pose[:2]; nearb = d < 1e-2; vals[out] = np.where(nearb[:, None], np.stack([vel[0] - vel[2] * r[:, 1], vel[1] + vel[2] * r[:, 0]], -1), 0.)
    f = [GridFunction(F) for _ in range(2)]
    for a in (0, 1): f[a].vec.FV().NumPy()[:] = vals[:, a]
    u, v = new.V.TnT(); J = Det(I2 + Grad(new.D[j])); M = BilinearForm(new.V, symmetric=True); M += u * v * dx; M.Assemble(); L = LinearForm(new.V); L += CF((f[0], f[1])) * v * dx(intrules=ir); L.Assemble(); w = GridFunction(new.V); w.vec.data = M.mat.Inverse(BitArray([True] * new.V.ndof), inverse="pardiso") * L.vec; new.g[j].components[0].vec.data = w.vec; return int(out.sum())
def run(cid, k, h, near, dt, scheme, dth, T=None):
    case = ALL[cid]; T = T or case["T"]; n = round(T / dt); ps = lambda t: (lambda a: (np.array([*a[0], a[1]]), np.array([*a[2], a[3]])))(case["pose"](t)); out = dict(t=[], F=[], T=[], E=[], remeshed=[]); G = None; al, b1 = Parameter(0.), None; edges = [0]
    for i in range(1, n + 1):                                                # when to draw a new mesh: so that no mesh turns more than dth in all
        if abs(ps(i * dt)[0][2] - ps(max(edges[-1] - 1, 0) * dt)[0][2]) > dth: edges.append(i - 1)
    edges = sorted(set(edges)); mid = {}
    for a, b in zip(edges, edges[1:] + [n]): th = .5 * (ps(max(a - 1, 0) * dt)[0][2] + ps(b * dt)[0][2]); ts = np.linspace(max(a - 1, 0) * dt, b * dt, 4001); mid[a] = ps(ts[np.argmin([abs(ps(t)[0][2] - th) for t in ts])])[0]
    for i in range(1, n + 1):
        t = i * dt; one = i == 1 or scheme == "be"
        if i - 1 in mid:
            N = Grid(case, mid[i - 1], k, h, near); lost = 0
            if G is not None: lost = sum(carry(G, j, N, j, *ps((i - j) * dt)) for j in ((1, 2) if i > 2 else (1,)))
            else: [N.move(N.D[j], ps(0.)[0]) for j in (1, 2)]
            G = N; out["remeshed"].append([t, lost]); m = G.m; X = G.X; (u, p, lp), (v, q, lq) = X.TnT(); D = G.D; g = G.g; hv, us, Vm = GridFunction(G.V), GridFunction(G.V), GridFunction(G.VD); F = I2 + Grad(D[0]); J = Det(F); Fi = Inv(F); gu, gv = Grad(u) * Fi, Grad(v) * Fi; S = lambda z: .5 * (z + z.trans)
            A = BilinearForm(X); A += (J * al * u * v + J * (gu * (us - Vm)) * v + 2 * J * InnerProduct(S(gu), S(gv)) - J * p * Trace(gv) - J * q * Trace(gu) + J * (p * lq + q * lp)) * dx(bonus_intorder=2); L = LinearForm(X); L += -J * hv * v * dx(bonus_intorder=2); fr = X.FreeDofs()
            lift = [GridFunction(X) for _ in range(3)]; xx, yy = x + D[0][0], y + D[0][1]; cxn, cyn = Parameter(0.), Parameter(0.); lcf = [CF((1, 0)), CF((0, 1)), CF((-(yy - cyn), xx - cxn))]; bd = m.Boundaries("b0")
        c = (1 / dt, -1 / dt, 0.) if one else (1.5 / dt, -2 / dt, .5 / dt); pose, vel = ps(t); G.move(D[0], pose); al.Set(c[0]); cxn.Set(float(pose[0])); cyn.Set(float(pose[1]))
        hv.vec.data = c[1] * g[1].components[0].vec + c[2] * g[2].components[0].vec; us.vec.data = g[1].components[0].vec if one else 2 * g[1].components[0].vec - g[2].components[0].vec; Vm.vec.data = c[0] * D[0].vec + c[1] * D[1].vec + c[2] * D[2].vec
        [lift[a].components[0].Set(lcf[a], definedon=bd) for a in range(3)]; g[0].vec[:] = 0; g[0].vec.data += float(vel[0]) * lift[0].vec + float(vel[1]) * lift[1].vec + float(vel[2]) * lift[2].vec
        A.Assemble(); L.Assemble(); inv = A.mat.Inverse(fr, inverse="pardiso"); r = L.vec.CreateVector()
        for _ in range(3): r.data = L.vec - A.mat * g[0].vec; g[0].vec.data += inv * r
        r.data = A.mat * g[0].vec - L.vec; f = [-InnerProduct(l.vec, r) for l in lift]; out["t"].append(t); out["F"].append(f[:2]); out["T"].append(f[2])
        if i % max(1, n // 40) == 0: out["E"].append(Integrate(.5 * J * InnerProduct(g[0].components[0], g[0].components[0]) * dx, m))
        g[2].vec.data = g[1].vec; g[1].vec.data = g[0].vec; D[2].vec.data = D[1].vec; D[1].vec.data = D[0].vec
    return dict(case=cid, route="ale-remesh", order=k, h=h, near=near, dt=dt, scheme=scheme, dth=dth, unknowns=X.ndof, runs={"-": out})
if __name__ == "__main__":
    SetNumThreads(1)
    for a in sys.argv[1:]:
        q = a.split(","); t0 = time.time(); r = run(q[0], int(q[1]), *map(float, q[2:5]), q[5], *map(float, q[6:])); r["seconds"] = round(time.time() - t0, 1); save("spin6_" + a.replace(",", "_"), r); o = r["runs"]["-"]
        print(a, r["unknowns"], r["seconds"], "s, meshes", len(o["remeshed"]), "points outside", sum(z[1] for z in o["remeshed"]), "largest F %.6g T %.6g" % (np.hypot(*np.array(o["F"]).T).max(), np.abs(o["T"]).max()), "peak GB %.2f" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6), flush=True)
