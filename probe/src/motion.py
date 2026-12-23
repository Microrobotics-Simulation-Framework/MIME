import json, sys, time
import numpy as np
from core import *
import cases as C

SIDES = ('left', 'right', 'bottom', 'top')
OPT = dict(nq=7, nc=10, ell=1.0, r=1e10, eps=1e-13, film=True, transport=True, h=1.0, nt=1, nb=1, np=1, adv=None, flux=True, rows="m", tol=1e-7)

ADV = []                                                                    # diagnosis: advecting velocity at mid-step, from a first pass


def bdy(b): return Seg(2, 4, b.c, b.th) if isinstance(b, C.Pieces) else Seg(0, b.r, b.c)


def transport(o, a, rho, dt, opt, u=None, curves=None):
    """(M + dt/2 N(u)) a+ = (M - dt/2 N(u)) a on the old space, all twists free; keeps a'Ma.  Wall values (moving box) go to the right-hand side."""
    if not opt['transport']: return a
    u = o.val(a) if u is None else u; ob = o; o = o.fluxform([b_.at(b_.c, b_.th) for b_ in o.S.bodies] + (curves or []), opt['nq']) if opt['flux'] else o; M, N = o.mass(rho), o.skew(rho, u); d = M.diagonal(); i = np.flatnonzero(d > 0); s = 1 / np.sqrt(d[i]); D = sp.diags(s)
    g = -dt * (N @ a)
    if o.S.Vw.any(): g -= dt * (o.tval(rho / 2 * np.einsum('qij,qj->qi', o.dwv, u)) - o.tgrad(rho / 2 * o.wv[:, :, None] * u[:, None, :]))
    Z = D @ (M + dt / 2 * N)[i][:, i] @ D + 1e-14 * sp.eye(len(i)); da = np.zeros(len(a)); da[i] = s * spl.splu(Z.tocsc(), permc_spec='MMD_AT_PLUS_A', diag_pivot_thresh=0.01, options=dict(SymmetricMode=True)).solve(s * g[i])
    return a + da


def start(S, L, box, body, case, rho, exM, opt):
    x, w = quad(L, box, [body], opt['nq'], opt['nc']); o = S.ops(x, w); M = o.mass(rho); M = M + sp.block_diag([sp.csr_matrix((S.n - 3, S.n - 3)), exM], format='csr'); B, m, b0 = o.rows(kind=opt['rows'])
    u0 = C.start_velocity(case, x); f = o.tval(rho * u0); U0 = np.array([*case['V0'], case['Om0']]); f[-3:] += exM @ U0; q = SPD(M, B, m, r=opt['r'], eps=opt['eps']); a = q.solve(f, -b0)
    return a, o, .5 * a @ M @ a, .5 * rho * (w[:, None] * u0 ** 2).sum() + .5 * U0 @ exM @ U0, q


def run(cid, off=0, dt=None, steps=None, log=False, **kw):
    opt = {**OPT, **kw}; adv = opt.pop('adv'); ADV.clear(); case = C.CASES[cid]; ox, oy = C.OFFSETS[off]; h = opt['h']; rho = case['rho']; free = case.get('free', False); dt = dt or case['dt']; drift = 'V' in case
    if drift: steps = case['steps']; Vw = np.array(case['V'])
    else: steps = steps or round((case['T'] if not free else 2.0) / dt); Vw = np.zeros(2)
    bx = np.array(case['box'].b, float); b0 = bdy(case['bodies'][0]); ext = bx.copy()
    if drift: ext[1] += Vw[0] * dt * steps; ext[3] += Vw[1] * dt * steps
    L = Lattice(*ext, h, ox, oy); box = tuple(bx); A_, I_ = b0.area(), b0.inertia(); rb = case.get('rho_b', rho) if (free or drift) else rho; exM = (rb - rho) * np.diag([A_, A_, I_])
    S = Space(L, box, SIDES, [b0], Vw, opt['ell'], opt['film']); rec = dict(case=cid, h=h, offset=off, dt=dt, opt={k: v for k, v in opt.items()}); t0 = time.time(); sweeps, piv, res = [], [], []
    if free: a, o, E, Eex, q = start(S, L, box, b0, case, rho, exM, opt); rec['E'] = [E]; rec['E0_exact'] = Eex; piv.append(q.minpiv); spd = q.spd
    else:
        x, w = quad(L, box, [b0], opt['nq'], opt['nc']); o = S.ops(x, w); a = np.zeros(S.n); spd = True
        if drift: a[-3:-1] = Vw
    F, Fr, T, Tr, ts = [], [], [], [], []; b = b0
    for n in range(steps):
        U = a[-3:].copy(); ap = a
        for _ in range(opt['nt'] if np.abs(a).max() > 0 else 0): ap = transport(o, ap, rho, dt / opt['nt'], opt, adv[n] if adv else None)
        t = (n + 1) * dt
        if free: bn = b.at(b.c + dt * U[:2], b.th + dt * U[2])
        elif drift: bn = b.at(b.c + dt * Vw, b.th); box = tuple(np.array(box) + dt * np.repeat(Vw, 2)); Un = np.array([*Vw, 0])
        else: c, th, V, Om = case['pose'](t); bn = b.at(c, th); Un = np.array([*V, Om])
        Sn = Space(L, box, SIDES, [bn], Vw, opt['ell'], opt['film']); x, w = quad(L, box, [b, bn], opt['nq'], opt['nc']); on = Sn.ops(x, w); up = S.ops(x).val(ap)
        A = on.mass(rho / dt) + on.visc(C.MU); f = on.tval(rho / dt * (up - on.wv)) - (on.tgrad(C.MU * (on.dwv + on.dwv.transpose(0, 2, 1))) if drift else 0); B, m, b00 = on.rows(kind=opt['rows']); fr = np.ones(S.n, bool); an = np.zeros(S.n)
        if free: A = A + sp.block_diag([sp.csr_matrix((S.n - 3, S.n - 3)), exM / dt], format='csr'); f[-3:] += exM @ U / dt
        else: fr[-3:] = False; an[-3:] = Un
        q = SPD(A, B, m, r=opt['r'], eps=opt['eps'], free=fr); an = q.solve(f, -b00, an, tol=opt["tol"]); sweeps.append(q.sweeps); piv.append(q.minpiv); res.append(q.res[0]); spd &= q.spd
        if free: rec['E'].append(.5 * an @ (on.mass(rho) @ an) + .5 * an[-3:] @ exM @ an[-3:])
        else:
            R = (A @ an + q.B.T @ q.p - f)[-3:]; mI = rho * np.array([A_, A_, I_]) * (an[-3:] - U) / dt; F.append((mI - R)[:2].tolist()); T.append(float((mI - R)[2])); ts.append(t)
            g = on.mat != 0; un = on.val(an)                                  # second read: the fluid part only (no use of the interior)
            sg = np.where(g[:, None, None], C.MU * (on.grad(an) + on.grad(an).transpose(0, 2, 1)), 0); Rf = (on.tval(np.where(g[:, None], rho / dt * (un - up), 0)) + on.tgrad(sg) + q.B.T @ q.p)[-3:]; Fr.append((-Rf).tolist())
        if not free and opt['nb'] * opt['np'] > 1:                              # diagnosis only: finer viscous step, or finer pose, alone
            Imp = np.zeros(3); Sp, cur, bp = S, ap, b
            for j in range(1, opt['np']):                                        # intermediate poses: kinetic projection with the volume rows, no viscosity
                c, th, _, _ = case['pose'](n * dt + j * dt / opt['np']); bj = b.at(c, th); Sj = Space(L, box, SIDES, [bj], Vw, opt['ell'], opt['film']); x, w = quad(L, box, [bp, bj], opt['nq'], opt['nc']); oj = Sj.ops(x, w); Mj = oj.mass(rho); fj = oj.tval(rho * Sp.ops(x).val(cur)); Bj, mj, bj0 = oj.rows(kind=opt['rows']); a0 = np.zeros(S.n); a0[-3:] = U + (Un - U) * j / opt['np']
                qj = SPD(Mj, Bj, mj, r=opt['r'], eps=opt['eps'], free=fr); cur = qj.solve(fj, -bj0, a0); Imp += (Mj @ cur + qj.B.T @ qj.p - fj)[-3:]; Sp, bp = Sj, bj
            x, w = quad(L, box, [bp, bn], opt['nq'], opt['nc']); on = Sn.ops(x, w); B, m, b00 = on.rows(kind=opt['rows']); up = Sp.ops(x).val(cur); d2 = dt / opt['nb']; A = on.mass(rho / d2) + on.visc(C.MU); U1 = U + (Un - U) * (opt['np'] - 1) / opt['np']; q = SPD(A, B, m, r=opt['r'], eps=opt['eps'], free=fr)
            for j in range(opt['nb']):
                a0 = np.zeros(S.n); a0[-3:] = U1 + (Un - U1) * (j + 1) / opt['nb']; f = on.tval(rho / d2 * up); an = q.solve(f, -b00, a0); Imp += d2 * (A @ an + q.B.T @ q.p - f)[-3:]; up = on.val(an)
            Q = mI - Imp / dt; F[-1], T[-1] = Q[:2].tolist(), float(Q[2])
        if log: print(n, round(t, 4), rec['E'][-1] if free else (F[-1], T[-1]), q.sweeps, f"{q.hist[-1]:.1e}", f"{q.minpiv:.1e}", flush=True)
        ADV.append((o.val(a) + Sn.ops(o.x).val(an)) / 2) if opt['nt'] * opt['nb'] * opt['np'] == 1 and steps < 30 else None
        S, a, b = Sn, an, bn; x, w = quad(L, box, [b], opt['nq'], opt['nc']); o = S.ops(x, w)
    rec.update(spd=bool(spd), iters=int(max(sweeps)), iters_mean=float(np.mean(sweeps)), res=float(max(res)), minpiv=float(min(piv)), unknowns=int(len(q.i)), wall=time.time() - t0, end=[*b.c.tolist(), b.th, *a[-3:].tolist()])
    if free: rec['W'] = [0.0] * steps
    elif drift: rec['F_steps'], rec['T_steps'] = F, T
    else: rec.update(t_end=ts, t=[z - dt / 2 for z in ts], F=F, T=T, F_end=F, T_end=T, Ffluid=Fr)
    return rec


if __name__ == "__main__":
    out, cid = sys.argv[1], sys.argv[2]; kw = json.loads(sys.argv[3]) if len(sys.argv) > 3 else {}
    r = run(cid, log=True, **kw); open(out, 'a').write(json.dumps(r) + "\n"); print({k: v for k, v in r.items() if k not in ('F', 'T', 'Ffluid', 't', 'E', 'W')})
