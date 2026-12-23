"""Route A for the statics: body-fitted, curved, high-order Taylor-Hood (ngsolve; an earlier code carried over to cases25's curves). Forces by the
consistent residual.   python fem25.py <case>,<order>,<level> ..."""
import sys, time
from common import *
from ngsolve import *
from netgen.occ import Segment, ArcOfCircle, Wire, Face, OCCGeometry, Pnt, WorkPlane, Glue, X as OX, Y as OY, Axes, Ellipse as OEllipse, Z as OZ, gp_Dir, Vec
from netgen.meshing import MeshingParameters
P3 = lambda p: Pnt(float(p[0]), float(p[1]), 0)
def face(q):
    if q.segs[0][0] == 'e': A, B = q.segs[0][2:4]; return WorkPlane().MoveTo(*map(float, q.c)).Rotate(float(np.degrees(q.th))).Ellipse(float(A), float(B)).Face()
    es = []
    for k, g in enumerate(q.segs): p = q.point(np.array([k, k + .5, (k + 1) % q.n])); es.append(Segment(P3(p[0]), P3(p[2])) if g[0] == 'l' else ArcOfCircle(P3(p[0]), P3(p[1]), P3(p[2])))
    return Face(Wire(es))
def sizes(case, c, near, tiny):
    """(x, y, size) along every curve: c times the gap or the local width, near corners a tenth of the distance, down to 'tiny'"""
    out = []
    for i, q in curves(case):
        sharp = i >= 0 and any(w > 0 for _, w in q.corners())
        for k in range(q.n):
            t = k + np.linspace(0, 1, 6001)[:-1]; x, d, w, e = features(case, q, t); n = q.normal(t)
            s = np.minimum(np.minimum(c * d, 1.2 * c * w if i >= 0 else 1e9), near if i >= 0 else 1e9); at = -1e9; a = np.r_[0, np.cumsum(np.hypot(*np.diff(x, axis=0).T))]; s = np.maximum(s, .7 * e) if len(q.corners()) and i >= 0 else s
            for j in range(len(x)):
                if s[j] < 1.5 and a[j] - at > .5 * s[j]: at = a[j]; out.append((*(x[j] + min(.5 * d[j], .5 * s[j]) * n[j]), s[j]))
        for k, w in q.corners():
            if i >= 0: p = q.point(np.array([k]))[0]; out.append((*p, tiny if w > 0 else .1 * near))
    x0, x1, y0, y1 = case["box"]["rect"]; o = case["box"]["sides"]; out += [(X, Y, .01) for X, v in ((x0, 'left'), (x1, 'right')) for Y in (y0, y1) if o[v] == 't'] + [(X, y1, .01) for X in (x0, x1) if o['top'] == 't']; return out
def mesh(case, h, order, pts, near, solid=False, grade=.3, curved=True):
    x0, x1, y0, y1 = map(float, case["box"]["rect"]); f = WorkPlane().MoveTo(x0, y0).Rectangle(x1 - x0, y1 - y0).Face(); f.edges.Min(OX).name = "left"; f.edges.Max(OX).name = "right"; f.edges.Min(OY).name = "bottom"; f.edges.Max(OY).name = "top"; f.faces.name = "fluid"; sol = []
    for i, p in enumerate(case["bodies"]):
        for q in p["curves"]:
            g = face(q); g.edges.name = f"b{i}"; g.edges.maxh = near; f = f - g
            if solid and p["kind"] == "soft": g.faces.name = f"s{i}"; sol.append(g)
    if sol: f = Glue([f] + sol)
    mp = MeshingParameters(maxh=h, grading=grade)
    for x_, y_, s in pts: mp.RestrictH(float(x_), float(y_), 0., float(s))
    m = Mesh(OCCGeometry(f, dim=2).GenerateMesh(mp))
    if curved: m.Curve(order + 1)
    return m
def rigid_cf(b, U, Om): return CF((float(U[0]) - Om * (y - float(b["c"][1])), float(U[1]) + Om * (x - float(b["c"][0]))))
_w = 1 - ((x + 10) ** 2 + (y - 2) ** 2) / 9; SRC = IfPos(_w, _w ** 4, 0)
def static(cid, k, lev, curved=True):
    h, near, c = LEV[lev]; case = ALL[cid]; t0 = time.time(); m = mesh(case, h, k, sizes(case, c, near, TINY[lev]), near, curved=curved); nb = len(case["bodies"]); sides = [n for n, v in case["box"]["sides"].items() if v == 'v']; closed = len(sides) == 4; dr = "|".join([f"b{i}" for i in range(nb)] + sides)
    V = VectorH1(m, order=k, dirichlet=dr); Q = H1(m, order=k - 1); X = FESpace([V, Q] + ([NumberSpace(m)] if closed else [])); tr, te = X.TnT(); u, p = tr[:2]; v, q = te[:2]; D = lambda w: Sym(Grad(w)); print(f"  {cid} order {k} level {lev}: {m.ne} elements, {X.ndof} unknowns", flush=True)
    a = BilinearForm(X); a += (2 * InnerProduct(D(u), D(v)) - p * div(v) - q * div(u)) * dx
    if closed: a += (p * te[2] + q * tr[2]) * dx
    a.Assemble(); inv = a.mat.Inverse(X.FreeDofs(), inverse="pardiso"); out = {}; n = specialcf.normal(2)
    for mo, mv in case["motions"].items():
        bc = {s: CF(case["box"]["velocity"]) for s in sides}; bc.update({f"b{i}": rigid_cf(case["bodies"][i], U, Om) for i, (U, Om) in mv.items()})
        g = GridFunction(X); g.components[0].Set(m.BoundaryCF(bc, default=CF((0, 0))), definedon=m.Boundaries(dr)); f = LinearForm(X); f += CF((0, 0)) * v * dx
        if case.get("source"): f += -SRC * q * dx(bonus_intorder=12)
        if case.get("P_left"): f += -case["P_left"] * v * n * ds("left")
        f.Assemble(); r = f.vec.CreateVector()
        for _ in range(6): r.data = f.vec - a.mat * g.vec; g.vec.data += inv * r
        r.data = a.mat * g.vec - f.vec; d = {}; uh = g.components[0]
        for i in range(nb):
            z = []
            for U, Om in (((1, 0), 0), ((0, 1), 0), ((0, 0), 1)): l = GridFunction(X); l.components[0].Set(rigid_cf(case["bodies"][i], U, Om), definedon=m.Boundaries(f"b{i}")); z.append(-InnerProduct(l.vec, r))
            d["F" + "1" * i] = z[:2]; d["T" + "1" * i] = z[2]
        for s in ("left", "right"):
            if s not in sides: d["Q_" + s] = Integrate(uh * n, m, BND, definedon=m.Boundaries(s))
        ev = lambda z: np.array([uh(m(*map(float, q))) for q in z])
        if "points" in case: d["ug"] = (ev(case["points"]) - C.body_velocity(case, mo, 0, case["points"])).tolist()
        if "slots" in case: d.update(C.slot_flux(case, ev, n=2, m=16))
        out[mo] = d
    return dict(case=cid, route="fem", order=k, level=lev, ndof=X.ndof, seconds=round(time.time() - t0, 1), runs=out)
LEV = {0: (3.0, 1.0, 1.0), 1: (2.0, .7, .7), 2: (1.4, .5, .5)}; TINY = {0: 1e-3, 1: 1e-4, 2: 1e-5}
if __name__ == "__main__":
    SetNumThreads(1)
    for a in sys.argv[1:]:
        cid, k, l = a.split(",")[:3]; st = a.endswith("straight"); r = static(cid, int(k), int(l), not st); save(f"fem_{cid}_{k}_{l}" + "_straight" * st, r); print(a, r["ndof"], r["seconds"], "s", flush=True); [print("   ", m, {k: np.round(v, 7).tolist() for k, v in q.items() if k != "ug"}) for m, q in r["runs"].items()]
