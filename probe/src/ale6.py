"""Route A for S6c, S6d, S6g, H6 (ngsolve, body-fitted, moving mesh pulled back to a fixed reference mesh): an earlier code carried over to cases25, with any body, density
and outside force, pushed ends, and a harmonic mesh motion for rigid bodies near a wall. Velocity, pressure and coupling in one Newton system.
python ale6.py case,order,h,near,dt,scheme[,T] ...    scheme: bdf2 | be"""
import sys, json, time, os, numpy as np
from fem25 import *
import resource
I2 = Id(2); par = Parameter
def smooth(q): q = IfPos(q, IfPos(1 - q, q, 1), 0); return 1 - q ** 3 * (10 - 15 * q + 6 * q * q)
def start_field(case, m, gf, xr):
    """nodal start velocity: L2 projection of cases.start_velocity as an exact NGSolve expression, by psi = S(d / 5) q with d the true distance"""
    b = case['bodies'][0]
    if 'V0' not in case: return CF((0., 0.))
    V, O, E = case['V0'], case['Om0'], case.get('E0', 0.); rx, ry = xr[0] - float(b['c'][0]), xr[1] - float(b['c'][1])
    if len(b['curves'][0].segs) == 4 and b['curves'][0].segs[0][0] == 'a': rr = sqrt(rx * rx + ry * ry + 1e-30); d = rr - b['curves'][0].segs[0][2]; nx, ny = rx / rr, ry / rr
    else: k, s = np.cos(b['curves'][0].th), np.sin(b['curves'][0].th); X, Y = k * rx + s * ry, -s * rx + k * ry; q = X - IfPos(X - 2, 2, IfPos(X + 2, X, -2)); rr = sqrt(q * q + Y * Y + 1e-30); d = rr - 4; nx, ny = (k * q - s * Y) / rr, (s * q + k * Y) / rr
    z = IfPos(d, IfPos(5 - d, d / 5, 1), 0); S = 1 - z ** 3 * (10 - 15 * z + 6 * z * z); dS = -30 * z * z * (1 - z) * (1 - z) / 5; psi = V[0] * ry - V[1] * rx - .5 * O * (rx * rx + ry * ry) + E * rx * ry
    return CF((dS * ny * psi + S * (V[0] - O * ry + E * rx), -(dS * nx * psi + S * (-V[1] - O * rx + E * ry)))).Compile()
def run(cid, k, h, near, dt, scheme, tol=1e-9, Tend=None):
    case = dict(ALL[cid]); b0 = case['bodies'][0]; q0 = b0['curves'][0]; soft, shp = b0['kind'] == 'soft', 'shape' in case; pre = 'pose' in case; rig = not (soft or shp or pre); c0 = b0['c']; T = Tend or case['T']; n = round(T / dt); x0, x1, y0, y1 = map(float, case['box']['rect']); harm = cid in HARM; opn = case['box']['sides']['left'] == 't'
    if pre: tm = .5 * T; a = case['pose'](tm); pm = np.array([*a[0], a[1]]); mc = dict(case, bodies=[dict(b0, curves=[q0.at(pm[:2], pm[2])], c=pm[:2])])
    elif rig: pe = np.array(PE.get(cid, [*c0, q0.th])); ps = np.array([*c0, q0.th]); pm = ps if harm else .5 * (pe + ps); bm = dict(b0, curves=[q0.at(pm[:2], pm[2])], c=pm[:2]); mc = dict(case, bodies=[bm])       # only the choice of mesh
    else: mc = case; pm = np.array([*c0, 0.])
    m = mesh(mc, h, k, sizes(mc, 1., near, 1e-3), near, solid=soft); cx, cy = float(pm[0]), float(pm[1]); fl = dx("fluid") if soft else dx; so = dx("s0"); walls = "bottom|top" if opn else "left|right|bottom|top"
    V = VectorH1(m, order=k, dirichlet=walls); Q = H1(m, order=k - 1, definedon="fluid"); sp = [V, Q]
    if soft: sp.append(H1(m, order=k - 1, definedon="s0"))
    else: sp.append(VectorH1(m, order=k, definedon=m.Boundaries("b0")))
    if rig: sp += [NumberSpace(m, definedon=m.Boundaries("b0"))] * 3
    X = FESpace(sp); tr, te = X.TnT(); u, p = tr[:2]; v, q = te[:2]; VD = VectorH1(m, order=k + (0 if soft else 1), dirichlet=".*"); g = [GridFunction(X) for _ in range(3)]; D = [GridFunction(VD) for _ in range(3)]; Dw = GridFunction(VD)      # D: mesh displacement; in the solid, the true one
    bx, by = x - cx, y - cy; r = sqrt(bx * bx + by * by + 1e-30); a_, tx, ty, kp = par(0), par(0), par(0), par(1)
    lin = lambda s, lo, hi, a, b: IfPos(s - b, smooth((s - b) / (hi - b)), IfPos(a - s, smooth((a - s) / (a - lo)), 1))                                          # 1 on [a, b], 0 at lo and hi
    ext = EXT = float(np.hypot(*(q0.polygon(.01) - c0).T).max()) + .02; wx, wy = lin(x, x0, x1, cx - ext, cx + ext), lin(y, y0, y1, cy - ext, cy + ext)
    # the ramp on a translation is separable in x and y, so it cannot fold before the body nears a wall; rotation shears rings
    w = smooth((r - EXT) / (min(cx - x0, x1 - cx, cy - y0, y1 - cy) - EXT - .08)); an = w * a_
    rot = CF((cos(an) * bx - sin(an) * by - bx, sin(an) * bx + cos(an) * by - by)); pos = CF((x, y)) + rot
    wxr, wyr = lin(pos[0], x0, x1, cx - ext, cx + ext), lin(pos[1], y0, y1, cy - ext, cy + ext); rigid_map = (rot + CF((wxr * tx, wyr * ty))).Compile(); ks = 1 + w * (kp - 1); shape_map = CF((bx * (ks - 1), by * (1 / ks - 1))).Compile()
    if soft or harm: sd = VD.GetDofs(m.Materials("s0")) if soft else VD.GetDofs(m.Boundaries("b0")); fr = VD.FreeDofs() & ~sd; uh, vh = VD.TnT(); md = np.fromiter((sd[i] for i in range(VD.ndof)), bool, VD.ndof); area = C._area(q0); boxarea = (x1 - x0) * (y1 - y0)
    def set_mesh(gf, pose=None, kv=None, ds=None):
        if rig and harm: ds = GridFunction(VD); al_ = float(pose[2] - pm[2]); ds.Set(CF((float(pose[0] - pm[0]) + (cos(al_) - 1) * bx - sin(al_) * by, float(pose[1] - pm[1]) + sin(al_) * bx + (cos(al_) - 1) * by)), definedon=m.Boundaries('b0'))
        elif rig or pre: a_.Set(float(pose[2] - pm[2])); tx.Set(float(pose[0] - pm[0])); ty.Set(float(pose[1] - pm[1])); gf.Set(rigid_map); return
        if shp: kp.Set(float(kv)); gf.Set(shape_map); return
        gv = gf.vec.FV().NumPy(); gv[:] = D[1].vec.FV().NumPy(); inc = Dw.vec.FV().NumPy(); inc[:] = 0; inc[md] = ds.vec.FV().NumPy()[md] - gv[md]; rr = gf.vec.CreateVector(); rr.data = Hm.H.mat * Dw.vec; Dw.vec.data -= Hm.inv * rr; gf.vec.data += Dw.vec
    class Hm: H = inv = None
    A0 = Integrate(CF(1) * dx('s0'), m) if soft else 0
    def new_extension():
        """the fluid mesh follows by increments, harmonic on the grid of the last step, stiffer where cells have shrunk"""
        Fm = I2 + Grad(D[1]); Jm = Det(Fm); Hm.H = BilinearForm(VD); Hm.H += Jm ** (-1.5) * InnerProduct(Grad(uh) * Inv(Fm), Grad(vh) * Inv(Fm)) * (dx("fluid") if soft else dx); Hm.H.Assemble(); Hm.inv = Hm.H.mat.Inverse(fr, inverse="pardiso")
    kk = lambda t: 1 + .15 * np.sin(np.pi * t); kd = lambda t: .15 * np.pi * np.cos(np.pi * t); po = [np.array([*c0, q0.th])] * 2; Ub = [np.array([*case.get('V0', (0., 0.)), case.get('Om0', 0.)], float)] * 2
    if soft or harm: D[1].vec[:] = 0
    else: set_mesh(D[1], po[0], 1.)
    D[2].vec.data = D[1].vec; u0 = start_field(case, m, None, (x + D[1][0], y + D[1][1])); ui = GridFunction(V); ui.Set(u0, dual=False) if not soft else ui.Set(u0); g[1].components[0].vec.data = ui.vec; g[2].components[0].vec.data = ui.vec
    al, b1, b2, e1, e2 = (par(0) for _ in range(5)); dn, d1, d2 = D[0], None, None; hv = GridFunction(V); us = GridFunction(V); Vm = GridFunction(VD); hd = GridFunction(VD); F = I2 + Grad(D[0]); J = Det(F); Fi = Inv(F); gu, gv_ = Grad(u) * Fi, Grad(v) * Fi; DD = lambda z: .5 * (z + z.trans)
    sig = par(0); p, q = al * p, al * q; tr = [*tr[:2], al * tr[2], *tr[3:]]; te = [*te[:2], al * te[2], *te[3:]]                       # pressures and tractions scaled by 1/dt: the matrix stays well scaled at tiny steps
    A = BilinearForm(X); io = 2 if k > 2 else 3
    A += (J * (al * u + hv) * v + J * (gu * (us - Vm)) * v + 2 * J * InnerProduct(DD(gu), DD(gv_)) - J * p * Trace(gv_) - J * q * (Trace(gu) - sig) - 1e-10 * p * q) * (dx("fluid", bonus_intorder=io) if soft else dx(bonus_intorder=io))
    PL = par(0)
    if opn: A += PL * v.Trace() * specialcf.normal(2) * ds('left')
    if soft:
        G_, lam = b0['G'], b0['lam']; Fs = I2 + Grad(hd) + (1 / al) * Grad(u); Js = Det(Fs); FT = Inv(Fs).trans; A += ((al * u + hv) * v + InnerProduct(G_ * (Fs - FT) - tr[2] * FT, Grad(v)) - te[2] * (log(Js) + tr[2] / lam)) * dx("s0", bonus_intorder=io)
    else:
        lm, mu_ = tr[2], te[2]; xx = CF((x, y)) + D[0]; cxn, cyn = par(0), par(0); rx, ry = xx[0] - cxn, xx[1] - cyn; dsb = ds("b0", bonus_intorder=io)
        if rig:
            M = np.array([b0['mass'], b0['mass'], b0['inertia']]); Fo = np.array([*b0['force'], 0.]); hU = [par(0) for _ in range(3)]; U, W = tr[3:], te[3:]; L = Integrate(CF(1) * ds("b0"), m)
            A += (lm * (v.Trace() - CF((W[0] - W[2] * ry, W[1] + W[2] * rx))) + mu_ * (u.Trace() - CF((U[0] - U[2] * ry, U[1] + U[2] * rx)))) * dsb; A += sum(float(M[i]) / L * (al * U[i] + hU[i] - float(Fo[i] / M[i])) * W[i] for i in range(3)) * dsb
        else: Ek, Eu, Ev, Eo = (par(0) for _ in range(4)); vs = CF((Ek * rx + Eu - Eo * ry, -Ek * ry + Ev + Eo * rx)); A += (lm * v.Trace() + mu_ * (u.Trace() - vs)) * dsb
    # closed box: the disc's area is exactly constant. div u = 0 on the grid of the step lets it drift by O(dt^2) a step, and lam = 5e4 turns that into pressure: sig, a uniform source, removes the drift
    out_ = dict(E=[])
    KE = lambda gf, dd: Integrate(.5 * Det(I2 + Grad(dd)) * InnerProduct(gf, gf) * dx("fluid" if soft else ".*", bonus_intorder=4), m)
    def energy(gf, dd, Uv):
        e = KE(gf.components[0], dd)
        if rig: e += .5 * float(M @ (Uv * Uv))
        if soft: Fq = I2 + Grad(dd); lj = log(Det(Fq)); e += Integrate((.5 * InnerProduct(gf.components[0], gf.components[0]) + .5 * G_ * (InnerProduct(Fq, Fq) - 2 - 2 * lj) + .5 / lam * (al.Get() * gf.components[2]) ** 2 * (1 if len(out_['E']) else 0)) * dx("s0", bonus_intorder=4), m)
        return e
    J_ = Det(I2 + Grad(D[1])); dissipation = lambda gf, dd: (lambda Fq: (lambda z: Integrate(2 * Det(Fq) * InnerProduct(z, z) * dx('fluid' if soft else '.*', bonus_intorder=4), m))(DD(Grad(gf.components[0]) * Inv(Fq))))(I2 + Grad(dd)); out = dict(D=[], minJ=[], t=[], E=[energy(g[1], D[1], Ub[0])], W=[], its=[], pose=[], F=[], T=[], U=[], x=[], dA=[]); res = g[0].vec.CreateVector(); dl = res.CreateVector()
    for i in range(0, n + 1):
        t = i * dt; PL.Set(float(case['P_left'](t)) if opn else 0.); one = i <= 1 or scheme == "be"; dt_ = dt if i else 1e-6; c = (1 / dt_, -1 / dt_, 0.) if one else (1.5 / dt, -2 / dt, .5 / dt); al.Set(c[0]); hv.vec.data = c[1] * g[1].components[0].vec + c[2] * g[2].components[0].vec; us.vec.data = g[1].components[0].vec if one else 2 * g[1].components[0].vec - g[2].components[0].vec
        hd.vec.data = (-c[1] / c[0]) * D[1].vec - (c[2] / c[0]) * D[2].vec; g[0].vec.data = g[1].vec
        if rig:
            Un = Ub[0] if one else 2 * Ub[0] - Ub[1]; hu = c[1] * Ub[0] + c[2] * Ub[1]
            for j in range(3): hU[j].Set(float(hu[j]))
        if soft or harm: new_extension()
        for it in range(20):
            if rig: pn = (Un - c[1] * po[0] - c[2] * po[1]) / c[0]; set_mesh(D[0], pn); cxn.Set(float(pn[0])); cyn.Set(float(pn[1]))
            elif pre: a = case['pose'](t); set_mesh(D[0], np.array([*a[0], a[1]])); cxn.Set(float(a[0][0])); cyn.Set(float(a[0][1])); Eu.Set(float(a[2][0])); Ev.Set(float(a[2][1])); Eo.Set(float(a[3]))
            elif shp: set_mesh(D[0], kv=kk(t)); cxn.Set(cx); cyn.Set(cy); Ek.Set(kd(t) / kk(t))
            else:
                uv = us if it == 0 else g[0].components[0]; tmp = GridFunction(VD); tmp.vec.data = hd.vec + (1 / c[0]) * uv.vec; set_mesh(D[0], ds=tmp); Ad = Integrate(Det(I2 + Grad(D[0])) * dx('s0', bonus_intorder=4), m)
                if opn: Ad = A0
                elif it: sig.Set(sig.Get() + c[0] * (Ad - A0) / (boxarea - area))
                elif i <= 1: sig.Set(0.)
            Vm.vec.data = c[0] * D[0].vec + c[1] * D[1].vec + c[2] * D[2].vec; A.Apply(g[0].vec, res)
            if it == 0 or it % 4 == 3: A.AssembleLinearization(g[0].vec); inv = A.mat.Inverse(X.FreeDofs(), inverse="pardiso")
            dl.data = inv * res; g[0].vec.data -= dl; cut = 1.
            if soft:                                                    # keep det F of the solid positive inside Newton: halve the step until it is
                Jt = Det(I2 + Grad(hd) + (1 / al) * Grad(g[0].components[0]))
                while cut > 1e-3 and Integrate(IfPos(Jt - .3, 0, 1) * dx('s0', bonus_intorder=6), m) > 0: cut /= 2; g[0].vec.data += cut * dl
            nv = V.ndof; ch = np.abs(dl.FV().NumPy()[:nv]).max()
            if rig: Un = np.array([g[0].components[3 + j].vec[0] for j in range(3)])
            if (ch < tol * 10 and cut == 1 and (not soft or abs(Ad - A0) < 1e-8)) or ((shp or pre) and it == 1): break
        if i == 0:                                                      # a step of 1e-6 makes the start velocity discretely divergence-free; positions stay
            g[1].vec[:] = 0; g[1].components[0].vec.data = g[0].components[0].vec; g[2].vec.data = g[1].vec
            if rig: Ub = [Un, Un]
            out['E_projected'] = energy(g[1], D[1], Ub[0]); out_['E'] = [1]; out['D'].append(dissipation(g[1], D[1])); continue
        out['its'].append((it + 1, float(ch), sig.Get()))
        if soft: tmp = GridFunction(VD); tmp.vec.data = hd.vec + (1 / c[0]) * g[0].components[0].vec; set_mesh(D[0], ds=tmp); out['pose'].append([Integrate(D[0][j] * dx("s0"), m) / area for j in (0, 1)]); out['dA'].append(Ad - A0)
        if soft and 'points' in case: out['x'].append([(np.array(p_) + np.array(D[0](m(*map(float, c0 + (p_ - c0) * (1 - 1e-9)))))).tolist() for p_ in case['points']])
        if rig: Ub = [Un, Ub[0]]; po = [pn, po[0]]; out['pose'].append(pn.tolist()); out['U'].append(Un.tolist())
        out['t'].append(t)
        if pre: out['F'].append([c[0] * Integrate(g[0].components[2][j] * dsb, m) for j in (0, 1)]); out['T'].append(c[0] * Integrate((rx * g[0].components[2][1] - ry * g[0].components[2][0]) * dsb, m))
        out['D'].append(dissipation(g[0], D[0])); out['E'].append(energy(g[0], D[0], Ub[0])); out['W'].append(-c[0] * Integrate(g[0].components[2] * vs * dsb, m) if (shp or pre) else (-dt * case['P_left'](t) * Integrate(g[0].components[0] * specialcf.normal(2), m, BND, definedon=m.Boundaries('left')) if opn else (dt * float(Fo @ Un) if rig else 0.)))
        out['minJ'].append(float(min(np.array(J_(m(*(z.ravel() for z in np.meshgrid(np.linspace(x0 + .1, x1 - .1, 60), np.linspace(y0 + .1, y1 - .1, 60)))))).ravel())) if soft else 1.); g[2].vec.data = g[1].vec; g[1].vec.data = g[0].vec; D[2].vec.data = D[1].vec; D[1].vec.data = D[0].vec
    return dict(route="ale-fem", case=cid, order=k, h=h, near=near, dt=dt, scheme=scheme, unknowns=X.ndof, runs={"-": out})
HARM = ("H6.settle",); PE = json.load(open(os.path.join(H, "ends.json"))) if os.path.exists(os.path.join(H, "ends.json")) else {}
if __name__ == "__main__":
    SetNumThreads(1)
    for a in sys.argv[1:]:
        q = a.split(","); t0 = time.time(); r = run(q[0], int(q[1]), *map(float, q[2:5]), q[5], Tend=float(q[6]) if len(q) > 6 else None); r["seconds"] = round(time.time() - t0, 1); save("ale6_" + a.replace(",", "_"), r); o = r["runs"]["-"]
        print(a, r["unknowns"], r["seconds"], "s E0 %.8g end %.8g" % (o["E"][0], o["E"][-1]), "iterations", max(z[0] for z in o["its"]), "%.0e" % max(abs(z[1]) for z in o["its"]), "end", np.round(o["pose"][-1], 5) if o["pose"] else "", np.round(o["U"][-1], 4) if o["U"] else "", "W", sum(o["W"]), "peak GB %.2f" % (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6), flush=True)
