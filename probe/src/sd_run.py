"""SOFT25: the frozen finite soft step (softmove.py at e945927) run with read-outs added; the arithmetic of the step is the frozen one, line for line.
python sd_run.py OUT.jsonl --case S6d.soft0.3 --pose 0 --dt .04 --steps 20 [--set name=v,..] [--budget S] [--dump 5]
One line a step: areas (markers, points), J by distance from the face, points a cell, the passes' line searches, energies."""
import argparse, json, time, gc, sys
import numpy as np, scipy.sparse as sp
import geo as G, space as Sp, model as M, motion as Mo, softmove as SM, soft as SO, cases25 as C
from solve import System
det, ti, Points = SM.det, SM.ti, SM.Points
def newton(A0, g0, q, F, lj, Gs, lam, dt, Bf, mf, fr, a00, opt):
    """softmove.newton with a history; nothing else changed"""
    I2 = np.eye(2); n = len(g0); w = q.w; FF = F @ F.transpose(0, 2, 1); Cs = q.o.rcomp(1 / (lam * dt)); nf = len(mf); nr = len(q.m) // 3; sc = np.where(q.m > 0, 1 / np.sqrt(np.where(q.m > 0, q.m, 1)), 0); T = np.zeros((nr, 3, 3)); c_ = Cs.tocoo(); T[c_.row // 3, c_.row % 3, c_.col % 3] += c_.data; T = T * sc.reshape(-1, 3)[:, :, None] * sc.reshape(-1, 3)[:, None]; ev, V = np.linalg.eigh(T); iv = np.where(ev > 1e-13 * ev.max(), 1 / np.sqrt(np.where(ev > 0, ev, 1)), 0)
    Ci = lambda z: iv * np.einsum('gji,gj->gi', V, (sc * z).reshape(-1, 3)); Cm = sp.block_diag([sp.csr_matrix((nf, nf)), Cs], format='csr')
    def parts(a, H):
        A = I2 + H; d = det(A)
        if not d.min() > 0: return np.inf, np.inf, np.inf
        c = Ci(q.P @ (lj + np.log(d))) / dt; return .5 * a @ (A0 @ a) - g0 @ a, (w * Gs / 2 * (((A @ F) ** 2).sum((1, 2)) - 2 * np.log(d))).sum() / dt, .5 * (c * c).sum()
    def en(a, H): return sum(parts(a, H))
    a = a00.copy(); H = dt * q.grad(a); e = en(a, H); h = dict(ts=[], es=[e], decs=[], dls=[], mA=[], dropped=int((iv == 0).sum()), rows=int(iv.size), vol_pre=float(.5 * (Ci(q.P @ lj) ** 2).sum() / dt))
    if not np.isfinite(e): raise FloatingPointError('start of the step')
    res = 0.
    for k in range(int(opt['nit'])):
        A = I2 + H; d = det(A); Fi = ti(A); Me = FF + Fi.transpose(0, 2, 1) @ Fi; L = np.linalg.cholesky(Me); K = sp.csr_matrix((n, n))
        for i in (0, 1):
            for z in (0, 1): Z = sp.diags(np.sqrt(w * Gs * dt) * L[:, 0, z]) @ q.G[i][0] + sp.diags(np.sqrt(w * Gs * dt) * L[:, 1, z]) @ q.G[i][1]; K = K + Z.T @ Z
        Bs = q.P @ sum(sp.diags(Fi[:, i, z]) @ q.G[i][z] for i in (0, 1) for z in (0, 1)); S = System(A0 + K, sp.vstack([Bf, Bs]).tocsr(), np.r_[mf, q.m], Cm, free=fr); gg = Gs[:, None, None]
        f = g0 - q.tgrad(gg * (A @ FF - Fi) - gg * (H @ Me)); b = np.r_[np.zeros(nf), -(q.P @ (lj + np.log(d) - (Fi * H).sum((1, 2)))) / dt]; a1, p = S.direct(f, b, a00); S.free(); res = max(res, S.res); da = a1 - a; dH = dt * q.grad(da); dl = np.abs(dH).max(); t = 1.; mA = float(da @ (A0 @ da)); dec = da @ ((A0 + K) @ da) + float((Ci(Bs @ da) ** 2).sum())
        while t > 1e-6:
            e1 = en(a + t * da, H + t * dH)
            if e1 <= e - 1e-4 * t * dec + 1e-10 * abs(e): break
            t /= 2
        a, H, e = a + t * da, H + t * dH, e1; h['ts'].append(int(round(-np.log2(t)))); h['es'].append(float(e)); h['decs'].append(float(dec)); h['dls'].append(float(dl)); h['mA'].append(mA)
        if t == 1 and (dec < 1e-8 * abs(e) or dl < opt['ntol'] * max(np.abs(H).max(), 1e-12)): break
    h['e_true'] = float(en(a, H)); h['parts'] = [float(z) for z in parts(a, H)]
    return a, H, dict(its=k + 1, step=t, dl=float(dl), dec=float(dec / max(abs(e), 1e-300)), res=float(res), n=len(S.i), Ci=Ci, h=h)
def false_force(on, q, wJ, sol):
    """sum_p w_p J_p d(phi_i)/dx_d (x_p) for the lattice functions phi_i whose support (by the lattice's own quadrature) is wholly solid: the integral of a gradient over its whole support, exactly 0.
    -> for d = x, y: max and rms over those functions of |sum| / sum of |terms| (0: the points integrate the function; 1: no cancellation at all), and the same by the lattice's own quadrature (a control: roundoff)"""
    Vo, Go = Mo.sparse(on); n = on.n; ins = np.asarray(abs(Vo[0][~sol]).sum(0)).ravel()[:n] == 0; has = np.asarray(abs(Vo[0][sol]).sum(0)).ravel()[:n] > 0; I = np.flatnonzero(ins & has); out = dict(n=int(len(I)))
    for d in (0, 1):
        g = q.G[0][d][:, :n].tocsc()[:, I]; s = np.asarray(g.T @ wJ).ravel(); a = np.asarray(abs(g).T @ wJ).ravel(); ok = a > 0; r = abs(s[ok]) / a[ok]; gl = Go[0][d][:, :n].tocsc()[:, I]; sl = np.asarray(gl.T @ on.W).ravel(); al = np.asarray(abs(gl).T @ on.W).ravel(); rl = abs(sl[al > 0]) / al[al > 0]
        out['xy'[d]] = dict(max=float(r.max()) if len(r) else 0., rms=float(np.sqrt((r ** 2).mean())) if len(r) else 0., lat_max=float(rl.max()) if len(rl) else 0., nopts=int((~ok).sum()))
    return out
def poly_area(x): return float(.5 * np.sum(x[:, 0] * np.roll(x[:, 1], -1) - x[:, 1] * np.roll(x[:, 0], -1)))
def run(case, pose, out, dump=0, refmap=0, **kw):
    opt = {**SM.OPT, **kw}; Mo.threads(int(opt['threads'])); t0 = time.time(); dt = float(opt['dt'] or case['dt']); steps = int(opt['steps'] or round(case['T'] / dt)); s = Mo.Moving(case, pose, opt); f = s.f; rho = float(case.get('rho', 1.)); mu = opt['mu']; nU = 3 * s.nr + 1; hh = opt['h']
    Vb = f.v(case.get('drift', (0., 0.))) if case.get('box_moves') else np.zeros(2); T = dt * steps; lo = np.minimum(s.lo, s.lo + Vb * T); hi = np.maximum(s.hi, s.hi + Vb * T); box0, open0 = s.box, s.open; laws = [SO.laws(case, B) for B in case['bodies']]
    g = s.geom(); C0 = s.cells(); t_ = Sp.Tree(C0[:1], opt['h']); Z = Sp.quadrature(t_, g, 1., int(opt['mp'])); m = Z[3] >= 0; xq, wr, bq = Z[0][m], Z[1][m], Z[3][m]; mk = []
    for b, B in enumerate(s.body):
        for q in B['curves']:
            x = []
            for p in q:
                L = np.hypot(p[4] - p[2], p[5] - p[3]) if p[0] == 0 else p[4] * abs(p[6] - p[5]); n = max(2, int(np.ceil(L / opt['ds']))); z = np.arange(n) / n
                if p[0] == 0: x.append(p[2:4] + z[:, None] * (p[4:6] - p[2:4]))
                else: th = p[5] + z * (p[6] - p[5]) if p[7] > 0 else p[6] + z * (p[5] - p[6]); x.append(p[2:4] + p[4] * np.stack([np.cos(th), np.sin(th)], 1))
            mk.append((b, np.concatenate(x)))
    Gs = np.array([l[1] for l in laws])[bq]; lam = np.array([l[2] for l in laws])[bq]; rs = np.array([l[0] for l in laws])[bq]; F = np.tile(np.eye(2), (len(xq), 1, 1)); X0 = xq.copy()
    curves = lambda mk: [np.asarray(G.from_points(x)) for _, x in mk]
    def space(cv, t, gold=None, told=None):
        d = Vb * t; s.box = [(np.concatenate([G.move(q[k:k + 1], np.zeros(2), d, 0.) for k in range(len(q))]), v) for q, v in box0]; s.body = [dict(B, curves=[c for (i, _), c in zip(mk, cv) if i == b]) for b, B in enumerate(s.body)]
        g = s.geom(); tr = Sp.Tree(s.cells(ext=(lo, hi)), opt['h'])
        if opt['ridge']: tr.add_ridge(SO.soft_sd(cv))
        both = tr if told is None else Sp.union(tr, told); K_ = tuple(SO.Kinks(z) for z in (tr, told) if z is not None and z.nr and opt['kinks']); Z = Sp.quadrature(both, g, opt['qtol'], int(opt['ng']), extra=(() if gold is None else (gold,)) + K_, inside=True); return g, tr, s.ops(tr, g, Z[0], Z[1], mat=Z[3], F=Z[4])
    def ends(tr, g):
        o_ = []
        for n, p, q in s.open:
            t, w = np.polynomial.legendre.leggauss(6); L = np.hypot(*(q - p)); z = np.linspace(0, 1, 8 * int(np.ceil(L)) + 1); y = (z[:-1, None] + np.diff(z)[:, None] * (t + 1) / 2).ravel(); u = (q - p) / L; e = s.ops(tr, g, p + y[:, None] * (q - p), (np.diff(z)[:, None] * w / 2).ravel() * L, mat=np.full(len(y), -1)); o_.append((e, np.array([-u[1], u[0]])))
        return o_
    def parts(o): fl = o.mat == -1; Bf, mf = o.rows(np.where(fl, 0, -1)); return fl, Bf, mf
    cv = [q for B in s.body for q in B['curves']]; g, tr, o = space(cv, 0.); qn = Points(s, tr, g, xq, wr, bq); n = 2 * tr.n + nU; a = np.zeros(n); a[-1] = 1.; fr = np.ones(n, bool); fr[-1] = False; J = det(F); uq = np.zeros_like(xq); ex = wr * (rs - rho * J)
    if 'V0' in case:
        fl, Bf, mf = parts(o); Bs, ms = o.rows(np.where(fl, -1, o.mat)); A = o.matrix(np.full(len(o.W), rho), np.zeros((len(o.W), 4, 4))); S = System(A, sp.vstack([Bf, Bs]).tocsr(), np.r_[mf, ms], None, free=fr); a, p = S.direct(o.tval(rho * f.v(C.start_velocity(case, f.x(o.X)))), np.zeros(len(mf) + len(ms)), a); S.free()
    uq = qn.back(qn.val(a)); info = {}; Mk = lambda o, a, ex, uq: float(rho / 2 * (o.W @ (o.val(a) ** 2).sum(1)) + .5 * (ex * (uq ** 2).sum(1)).sum()); E = [Mk(o, a, ex, uq)]; A00 = float(wr.sum()); vol_end = 0.; El_end = 0.
    ff0 = false_force(o, qn, wr[qn.od], o.mat >= 0)
    first = dict(k=-1, ff=ff0, A_ref=A00, A_poly=sum(poly_area(x) for _, x in mk), A_curve=float(sum(G.area_moments(c)[0] for c in cv)), A_quad=float(o.W[o.mat >= 0].sum()), E=E[0], npts=len(xq), nmk=int(sum(len(x) for _, x in mk)), n=int(n), h=hh, dt=dt, opt={k_: v for k_, v in opt.items() if isinstance(v, (int, float))})
    with open(out, 'a') as fo: fo.write(json.dumps(first) + '\n')
    print({k_: v for k_, v in first.items() if k_ != 'opt'}, flush=True); rm = None
    if refmap:
        import sd_kin as SK; SK.OFF = np.zeros(2); c0 = s.body[0]['c']; Rb = float(np.sqrt(first['A_curve'] / np.pi)); d_ = abs(f.v(np.array(case.get('V0', (0., 0.))))) * T + Rb + 3; rm = SK.RefMap(hh, lo=c0 - d_, hi=c0 + d_); SK.R = Rb; rm.xi = rm.xi - c0
    for k in range(steps):
        gc.collect(); t = (k + 1) * dt; ap = Mo.transport(s, tr, g, o, a, rho, dt, np.array([n - 1]), opt, info, ends(tr, g) if s.open else ()); xo, uo = xq, uq; xq = xq + dt * uq; mk = [(b, x + dt * s.at(tr, g, x, a)) for b, x in mk]
        go, tro = g, tr; cv = curves(mk); g, tr, on = space(cv, t, go, tro); mt = go.mat(on.X); mt[mt == -2] = -9; o_ = s.ops(tro, go, on.X, mat=mt); up = np.empty((len(on.X), 2)); up[o_.order] = o_.val(ap)
        n = 2 * tr.n + nU; q = Points(s, tr, g, xq, wr, bq); od = q.od; fr = np.ones(n, bool); fr[-1] = False; a0 = np.zeros(n); a0[-1] = 1.; fl, Bf, mf = parts(on); ex = wr * (rs - rho * J); A0 = on.matrix(np.full(len(on.W), rho / dt), M.dev(np.where(fl, mu, 0.))) + sum(v.T @ sp.diags(ex[od] / dt) @ v for v in q.V); g0 = on.tval(rho / dt * up) + sum(q.V[i].T @ (ex[od] / dt * uq[od, i]) for i in (0, 1)); el = s.endload(tr, g); P = {}
        for name, v in el.items(): pv = case.get('P_' + name, 0.); P[name] = pv(t) if callable(pv) else pv; g0 = g0 - P[name] * v
        Jo = J.copy(); pre = dict(Klat=float(rho / 2 * (on.W @ (up ** 2).sum(1))), Kex=float(.5 * (ex * (uq ** 2).sum(1)).sum()), El=El_end, vol_old_rows=vol_end); dA = A0.diagonal(); dA = dA[:-1][dA[:-1] != 0]
        a, H, z = newton(A0, g0, q, F[od], np.log(J)[od], Gs[od], lam[od], dt, Bf, mf, fr, a0, opt); F[od] = (np.eye(2) + H) @ F[od]; J = det(F); uq = q.back(q.val(a)); o = on
        cc = z['Ci'](q.P @ np.log(J)[od]); vol = .5 * float((cc ** 2).sum()) / dt; El = float((wr * Gs / 2 * ((F ** 2).sum((1, 2)) - 2 - 2 * np.log(J))).sum()); E.append(Mk(o, a, ex, uq) + El + vol); vol_end, El_end = vol, El; hN = z['h']; pre['vol_new_rows'] = hN.pop('vol_pre')
        # ---- read-outs (nothing below feeds the step)
        Hb = q.back(H); trH = Hb[:, 0, 0] + Hb[:, 1, 1]; d = SO.soft_sd(cv)(np.ascontiguousarray(xq)) / hh; leaf = tr.locate(xq); lost = int((leaf < 0).sum()); leaf = np.maximum(leaf, 0); cutc = (tr.ridge[leaf] >= 0).any(1); bands = {}
        for name, mm in (('out', d > 0), ('0-.25', (d <= 0) & (d > -.25)), ('.25-1', (d <= -.25) & (d > -1)), ('1-2', (d <= -1) & (d > -2)), ('in', d <= -2), ('cut', cutc), ('uncut', ~cutc)):
            bands[name] = dict(n=int(mm.sum()), A=float(wr[mm].sum()), AJ=float((wr * J)[mm].sum()), Jmin=float(J[mm].min()) if mm.any() else 1., Jmax=float(J[mm].max()) if mm.any() else 1., rate1=float((wr * Jo * trH)[mm].sum()), absdiv=float((wr * abs(trH))[mm].sum() / dt / max(wr[mm].sum(), 1e-300)), dAJ=float((wr * (J - Jo))[mm].sum()))
        blk = np.repeat(on.gl, np.diff(on.gp)); nl = len(tr.leaf); Aq = np.bincount(blk, on.W * (on.mat >= 0), nl); Ac = np.bincount(blk, on.W, nl); Ap = np.bincount(leaf, wr * J, nl); cnt = np.bincount(leaf, minlength=nl); full = (Aq > .999999 * Ac) & (Ac > 0); r_ = Ap[full] / Aq[full]
        cells = dict(full=int(full.sum()), ratio_min=float(r_.min()), ratio_max=float(r_.max()), ratio_std=float(r_.std()), cnt_min=int(cnt[full].min()), cnt_max=int(cnt[full].max()), holes_A=float(Aq[(cnt == 0)].sum()), holes_n=int(((cnt == 0) & (Aq > 0)).sum()), stray_AJ=float(Ap[Aq == 0].sum()), L1=float(np.abs(Ap - Aq).sum()), few=int(((cnt > 0) & (cnt < 3)).sum()))
        gd = on.grad(a); dv = gd[:, 0, 0] + gd[:, 1, 1]; sol = on.mat >= 0; lat = dict(div_solid=float((on.W * dv)[sol].sum()), div_fluid=float((on.W * dv)[fl].sum()), maxdiv_solid=float(abs(dv[sol]).max()), maxdiv_fluid=float(abs(dv[fl]).max()), absdiv_solid=float((on.W * abs(dv))[sol].sum() / on.W[sol].sum()))
        cq = cnt[blk]; lat['area_by'] = [float(on.W[sol & m_].sum()) for m_ in (cq == 0, (cq > 0) & (cq < 3), cq >= 3)]; lat['div_by'] = [float((on.W * dv)[sol & m_].sum()) for m_ in (cq == 0, (cq > 0) & (cq < 3), cq >= 3)]; lat['absdiv_by'] = [float((on.W * abs(dv))[sol & m_].sum()) for m_ in (cq == 0, (cq > 0) & (cq < 3), cq >= 3)]
        ff = false_force(on, q, wr[od] * J[od], sol)
        rad = np.concatenate([c[c[:, 0] == 1][:, 4] for c in cv]); ts = np.array(hN['ts']); mks = np.concatenate([np.hypot(*(x - np.roll(x, 1, 0)).T) for _, x in mk])
        rec = dict(k=k, t=t, its=z['its'], lev=int(tr.K), n=int(z['n']), res=z['res'], A_poly=sum(poly_area(x) for _, x in mk), A_curve=float(sum(G.area_moments(c)[0] for c in cv)), A_quad=float(on.W[sol].sum()), SJ=float((wr * J).sum()), mass=float(ex.sum() + rho * on.W[sol].sum()), Jmin=float(J.min()), Jmax=float(J.max()), Jq=[float(v) for v in np.quantile(J, [.001, .01, .5, .99, .999])],
                   d_Jmin=float(d[J.argmin()]), d_Jmax=float(d[J.argmax()]), bands=bands, cells=cells, lat=lat, E=E[-1], Klat=float(rho / 2 * (on.W @ (on.val(a) ** 2).sum(1))), Kex=float(.5 * (ex * (uq ** 2).sum(1)).sum()), Kex_newJ=float(.5 * (wr * (rs - rho * J) * (uq ** 2).sum(1)).sum()), El=El, vol=vol, pre=pre, visc=float(dt * (on.W[fl] * mu * (2 * gd[fl, 0, 0] ** 2 + 2 * gd[fl, 1, 1] ** 2 + (gd[fl, 0, 1] + gd[fl, 1, 0]) ** 2)).sum()),
                   ex_min=float(ex.min()), ex_neg=float(ex[ex < 0].sum()), A0diag_min=float(dA.min()), A0diag_neg=int((dA < 0).sum()), ff=ff, lost=lost, nfail=int((ts >= 20).sum()), nshort=int((ts > 0).sum()), newton=hN, rad_min=float(rad.min()) if len(rad) else 0., mk_min=float(mks.min()), mk_max=float(mks.max()), tres=info.get('tres', 0), sec=round(time.time() - t0))
        if rm is not None:
            class Fld:
                def u(self, P, t_):
                    r = np.zeros_like(P); m_ = g.mat(np.ascontiguousarray(P)) != -2; r[m_] = s.at(tr, g, np.ascontiguousarray(P[m_]), a); return r
            rm.step(Fld(), 0., dt); cn = np.concatenate([x for _, x in mk]).mean(0); A_, M_, dn, dx = rm.read(cn); rec['refmap'] = dict(area=A_, mass=M_, detmin=dn, detmax=dx)
        with open(out, 'a') as fo: fo.write(json.dumps(rec) + '\n')
        print(k, 'its', rec['its'], 'fail', rec['nfail'], 'lev', rec['lev'], 'A_poly %.4f SJ %.4f mass %.4f' % (rec['A_poly'], rec['SJ'], rec['mass']), 'J %.3f %.3f at d %.2f %.2f' % (rec['Jmin'], rec['Jmax'], rec['d_Jmin'], rec['d_Jmax']), 'E %.4f' % E[-1], 'A0neg', rec['A0diag_neg'], rec['sec'], flush=True)
        if dump and (k + 1) % dump == 0: np.savez_compressed(out.replace('.jsonl', '') + '_s%03d.npz' % (k + 1), xq=xq.astype(np.float32), X0=X0.astype(np.float32), J=J.astype(np.float32), d=d.astype(np.float32), trH=trH.astype(np.float32), mk=np.concatenate([x for _, x in mk]).astype(np.float32), wr=wr.astype(np.float32))
        if opt['budget'] and time.time() - t0 > opt['budget']: break
if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('out'); p.add_argument('--case', default='S6d.soft0.3'); p.add_argument('--pose', type=int, default=0); p.add_argument('--dt', type=float, default=.04); p.add_argument('--steps', type=int, default=20); p.add_argument('--set', default=''); p.add_argument('--budget', type=float, default=0.); p.add_argument('--dump', type=int, default=0); p.add_argument('--refmap', type=int, default=0); p.add_argument('--start', default='', help='V0x:V0y:Om0:E0 in place of the case own'); z = p.parse_args()
    kw = {x: float(y) for x, y in (v.split('=') for v in z.set.split(',') if v)}; case = dict(C.CASES[z.case])
    if z.start: v = [float(x) for x in z.start.split(':')]; case.update(V0=(v[0], v[1]), Om0=v[2], E0=v[3])
    run(case, C.poses(z.case)[z.pose], z.out, dump=z.dump, refmap=z.refmap, dt=z.dt, steps=z.steps, budget=z.budget, **kw)
