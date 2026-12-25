"""Runs of the free body. Modes: turn, conv, rod, soft, joint, grade, plate. One JSON line a case."""
import numpy as np, sys, json, time
from sa import *
MODE = sys.argv[1]; A = dict(a.split('=') for a in sys.argv[2:]); fl = lambda k, d: float(A.get(k, d))
def say(**k): print(json.dumps({q: (float('%.6g' % v) if isinstance(v, (float, np.floating)) else v) for q, v in k.items()}), flush=True)
def kick(m, amp, rod=False):
    X = m.X
    if rod: q = X[:, 0]; return amp * np.stack([0 * q, q**2, .5 * q**2], -1) * 4
    return amp * np.stack([X[:, 0] + .5 * X[:, 1]**2, -.6 * X[:, 1] + X[:, 0]**2, .5 * X[:, 2] + .4 * X[:, 0] * X[:, 1]], -1)
def run(m, s, K, form, dt, n, v, Om, fn=None, every=1, eig=0, midcof=False):
    if form[-1] == 'm': form = form[:-1]; midcof = True
    b = Body(m, s, K, form, dt, v=v, Om=Om, midcof=midcof, fixedpoint=bool(A.get('fp')), mixed=bool(A.get('mixed')), maxit=int(fl('maxit', 60))); E0 = Es = sum(b.energy()); L0 = b.Lspace(); up = -1.; nup = 0; its = []; rows = [fn(b.places())] if fn else []
    le = 9.; asym = 0; dmax = 0; dsum = 0; volr = 0; bad = 0; scale = max(abs(E0), 1e-30); posn = 0
    tr = [0, 0.]; axm = 0
    for k in range(1, n + 1):
        try: ok = b.step()
        except np.linalg.LinAlgError: ok = False; bad = 10**6
        if not np.isfinite(b.y).all() or np.abs(b.y * b.e).max() > 50: bad = 10**6
        if bad >= 10**6: break
        tr = [max(tr[0], b.turn[0]), max(tr[1], b.turn[1])]; axm = max(axm, b.axial); bad += not ok; E1 = sum(b.energy()); d = (E1 - E0) / scale; up = max(up, d); nup += d > 1e-10; posn += max(d, 0); E0 = E1; its.append(b.its)
        dmax = max(dmax, abs(b.defect) / scale); dsum += b.defect / scale; volr = max(volr, b.e * np.abs(b.vol(b.y)[5]).max() * m.h.prod()**-.5)
        if eig and k % eig == 0: l = b.mineig(); le = min(le, l[0] / l[1]); asym = max(asym, l[2])
        if fn and k % every == 0: rows.append(fn(b.places()))
    out = dict(form=form + ('m' if midcof else ''), s=float(s), K=float(K), dt=float(dt), n=n, done=k, bad=bad, rise=up, nup=nup, sumrise=posn, Eend=E0 / scale, Lerr=float(np.abs(b.Lspace() - L0).max() / np.abs(L0).max()),
               its=float(np.mean(its or [0])), itmax=int(max(its or [0])), eig=le, asym=asym, defmax=dmax, defsum=dsum, vol=volr, turnits=tr[0], turnres=tr[1], axial=axm)
    return b, out, rows
def refrun(m, s, K, v, Om, t, fn, nout, cfl):
    b = Body(m, s, K, 'C', .1, v=v, Om=Om); x0, v0 = b.places().astype(float), b.vel().astype(float)
    dt0 = cfl * float(m.h.min()) / 2 * np.sqrt(s) / np.sqrt(2 + K) / np.sqrt(m.mod.max()); per = int(np.ceil(t / nout / dt0)); r = []
    for q in (1, 2): r.append(ref(m, s, K, x0, v0, t / nout / per / q, nout * per * q, per * q, fn))
    return r
def nodeform(m, s, K, dt, n, v, Om):
    """control: node velocities in space, end-of-step rule, true energy"""
    b = Body(m, s, K, 'C', .1, v=v, Om=Om); x, u = b.places(), b.vel(); w = m.w * m.mod; dof = m.dof; nn = 3 * m.n; mm = np.repeat(m.m, 3); L0 = np.einsum('a,ai->i', m.m, np.cross(x, u))
    for k in range(n):
        xs = x + dt * u; x1 = xs.copy() if k == 0 else x + dt * u
        for it in range(40):
            G = np.einsum('cai,gaJ->cgiJ', (x1)[m.cells], m.dN); cf = cof(G); J = np.linalg.det(G); cv = cf.reshape(m.nc, 27, 9)
            th = np.einsum('g,gk,cg->ck', m.w, m.psi, J - 1); pp = K * np.einsum('gk,ck->cg', m.psi, th)
            P = (G - cf / J[..., None, None] + pp[..., None, None] * cf).reshape(m.nc, 27, 9) / s
            KK = (np.eye(9) + (pp - 1 / J)[..., None, None] * cross2(G) + (1 / J**2)[..., None, None] * cv[..., :, None] * cv[..., None, :]) / s
            Vr = np.einsum('g,gk,cgi,gia->cka', m.w, m.psi, cv, m.B9)
            F = np.zeros(nn); np.add.at(F, dof.ravel(), np.einsum('cg,cgi,gia->ca', w, P, m.B9).ravel())
            Ke = np.einsum('gia,cgij,gjb->cab', m.B9, w[..., None, None] * KK, m.B9, optimize=True) + K / s * np.einsum('cka,ckb->cab', Vr, Vr)
            H = np.zeros((nn, nn)); np.add.at(H, (np.repeat(dof, 81, 1).ravel(), np.tile(dof, (1, 81)).ravel()), Ke.ravel()); H[np.arange(nn), np.arange(nn)] += mm / dt**2
            st = np.linalg.solve(H, -(F + mm * (x1 - xs).ravel() / dt**2)); x1 = x1 + st.reshape(-1, 3)
            if np.abs(st).max() < 1e-12: break
        u = (x1 - x) / dt; x = x1
    return float(np.linalg.norm(np.einsum('a,ai->i', m.m, np.cross(x, u))) / np.linalg.norm(L0)), it
V = lambda k, d: [float(x) for x in A.get(k, d).split(',')]
FORMS = A.get('forms', 'H,F,T,C,C2').split(',')
if MODE == 'turn':
    for K in (0., 100.):
        for a in (.2, .1, .05, .025):
            R = cay(np.tan(a / 2) * np.array([1, 2, 2.]) / 3); D = R - np.eye(3); d = D.ravel(); I9 = np.eye(9); q2 = .5 * cross2(np.eye(3)); n3 = np.linalg.norm(d)**3 * C3
            def pos(M): l, U = np.linalg.eigh(M); return (U * np.maximum(l, 0)) @ U.T
            tr = np.trace(D); jl = tr - d @ pos(-q2) @ d - n3; ju = tr + d @ pos(q2) @ d + n3; h = lambda j: j - np.log1p(j)
            base = .5 * d @ d + tr; kk = .5 * K * tr**2  # |G|^2/2 - 3/2
            cH = base - np.log1p(jl) + kk; M1 = pos(.5 * I9 - q2); cF = d @ M1 @ d + n3 + h(min(jl, 0)) + h(max(ju, 0)) + kk; cT = d @ M1 @ d + n3 + h(tr) + kk
            say(K=K, a=a, H=cH / a**2, F=cF / a**3, T=cT / a**3, low=(1 + K) * a**4 / 16 / a**3, true=.5 * np.sum(R**2) - 1.5 - np.log(np.linalg.det(R)))
if MODE == 'conv':
    m = Mesh((2, 2, 2), (1, .8, .6)); s = fl('s', 1); K = fl('K', 1); t = fl('t', 4); v = kick(m, fl('amp', .3) / max(1, 1 / s**.5) * 1); Om = np.array([.3, .2, 1]) * fl('om', .5); fn = lambda x, v=None: x.copy()
    v = v * 1.
    xr = np.nan * m.X
    if fl('ref', 1): r1, r2 = refrun(m, s, K, v, Om, t, fn, 1, .1); xr = r2[0] + (r2[0] - r1[0]) / 3; say(case='ref', s=s, K=K, own=float(np.abs(r2[0] - r1[0]).max()))
    for f in FORMS:
        for n in V('n', '40,80,160,320'):
            b, o, _ = run(m, s, K, f.rstrip('m'), t / n, int(n), v, Om, eig=int(n) // 8, midcof=f[-1] == 'm'); o['err'] = float(np.abs(b.places() - xr).max()); say(case='conv', **o)
if MODE == 'rod':
    nx = int(fl('nx', 6)); asp = fl('asp', 20); s = fl('s', 1); K = fl('K', 1); m = Mesh((nx, 1, 1), (1, 1 / asp, 1 / asp)); EE = 3 - 1 / (1 + K) if not np.isinf(K) else 3.
    w1 = 22.3733 * np.sqrt(EE / s / 12) / asp; rat = fl('rat', 1.2); Om = np.array([0, 0, rat * w1]) + 1e-9; amp = fl('amp', .03); v = kick(m, amp * w1 / np.sqrt(s), True); turns = fl('turns', 5)
    Tt = 2 * np.pi / (max(rat, 1) * w1); q = m.X[:, 0]; ia, ib, ic = (np.flatnonzero(np.abs(q - z) < 1e-9) for z in (q.min(), q.max(), 0)); nout = 240
    fn = lambda x, v=None: .5 * (x[ia].mean(0) + x[ib].mean(0)) - x[ic].mean(0)
    def meas(rows, dtt):
        d = np.linalg.norm(rows, axis=1); per = nout; pk = [float(d[i * per:(i + 1) * per + 1].max()) for i in range(int(len(d) / per))]; o = dict(pk=[float('%.4g' % p) for p in pk])
        z = np.array(rows)[:, 2]; c = np.flatnonzero(z[:-1] * z[1:] < 0); 
        if len(c) > 2: tc = c + z[c] / (z[c] - z[c + 1]); o['fz'] = float((len(tc) - 1) / 2 / (tc[-1] - tc[0]) / dtt * 2 * np.pi / w1)
        return o
    N = int(nout * turns)
    if fl('ref', 1) and not np.isinf(K): r1, r2 = refrun(m, s, K, v, Om, Tt * turns, fn, N, .15); say(case='ref', rat=rat, K=K, own=float(np.abs(np.array(r1[2]) - r2[2]).max()), **meas(r2[2], Tt / nout))
    for f in FORMS:
        for nt in V('nt', '240,960'):
            ev = max(1, int(nt) // nout); b, o, rows = run(m, s, K, f, Tt / nt, int(nt * turns), v, Om, fn=fn, every=ev, eig=int(nt * turns) // 6)
            if int(nt) < nout: o.update(pkall=float(np.linalg.norm(rows, axis=1).max()))
            else: o.update(meas(rows, Tt / nout))
            say(case='rod', rat=rat, asp=asp, nt=nt, **o)
if MODE == 'soft':
    dtp = np.float32 if A.get('f32') else np.float64; size = (1, .8, .6) if not A.get('plate') else (1, .8, .05); nn = (2, 2, 2) if not A.get('plate') else (3, 3, 1); m = Mesh(nn, size, dt=dtp); Om = (.3, .2, 1); K = fl('K', 1); dt = fl('dt', .1); n = int(fl('n', 40))
    for f in FORMS:
        b0, o0, _ = run(m, 0., K, f, dt, n, None, Om); x0 = b0.places().astype(float); say(case='rigid', f32=bool(A.get('f32')), **o0)
        for s in V('ss', '1e-1,1e-2,1e-4,1e-6,1e-8,1e-10,1e-12'):
            b, o, _ = run(m, s, K, f, dt, n, None, Om, eig=n // 3); x = b.places().astype(float); o['off'] = float(np.abs(x - x0).max() / s); o['offabs'] = float(np.abs(x - x0).max())
            if A.get('f32'):
                m6 = Mesh(nn, size); b6, _, _ = run(m6, s, K, f, dt, n, None, Om); o['d64'] = float(np.abs(b6.places() - x).max()); o['strain64'] = float(np.abs(m.grad(b.y) - m6.grad(b6.y)).max() / np.abs(m6.grad(b6.y)).max())
            say(case='soft', f32=bool(A.get('f32')), plate=bool(A.get('plate')), **o)
        if not A.get('f32') and not np.isinf(K) and f == FORMS[0]:
            for s in (1e-2, 1e-4, 1e-6): z = nodeform(m, s, K, 2 * np.pi / 60 / np.linalg.norm(Om), 60, None, Om); say(case='node', s=s, Lkept=z[0], its=z[1])
if MODE in ('joint', 'grade'):
    K = fl('K', 1); t = fl('t', 3); size = (3, .6, .5); nx = 3 if MODE == 'joint' else int(fl('nx', 6)); con = fl('con', 0); Om = np.array([.1, .15, .5]) * fl('om', 1)
    if MODE == 'joint': mod = (lambda c: 1. if abs(c[0]) < .5 else (con or 1.)); 
    else: mod = lambda c: con**(np.sin(np.pi / 2 * min(1, abs(c[0]) / 1.25))**2)
    m0 = Mesh((nx, 1, 1), size, mod=mod); X = m0.X; parts = [np.flatnonzero(X[:, 0] < -.4999), np.flatnonzero(X[:, 0] > .4999)] if MODE == 'joint' and con == 0 else []
    m = Mesh((nx, 1, 1), size, mod=mod, parts=parts); amp = fl('amp', .5)
    # each half turns against the other about y and z; the mid cell bends
    lo = lambda c: np.cross(np.array([.2, .5, 1.]) * amp, X - np.array([c, 0, 0]))
    sm = np.clip(X[:, 0] / 1., -.5, .5)[:, None] * 2 if MODE == 'joint' else np.sin(np.pi / 2 * np.clip(X[:, 0] / 1.5, -1, 1))[:, None]
    v = np.cross(np.array([.2, .5, 1.]) * amp * sm, X); fn = lambda x, v=None: x.copy(); xr = None
    if con and fl('ref', 1): r1, r2 = refrun(m, 1., K, v, Om, t, fn, 1, fl('cfl', .15)); xr = r2[0] + (r2[0] - r1[0]) / 3; say(case='ref', con=con, own=float(np.abs(r2[0] - r1[0]).max()), x=[float('%.7f' % z) for z in xr[[0, -1]].ravel()])
    for f in FORMS:
        for n in V('n', '30,60,120,240,480'):
            b, o, _ = run(m, 1., K, f, t / n, int(n), v, Om, eig=int(n) // 5); x = b.places(); o.update(con=con, x=[float('%.7f' % z) for z in x[[0, -1]].ravel()])
            if xr is not None: o['err'] = float(np.abs(x - xr).max())
            if A.get('f32'):
                m3 = Mesh((nx, 1, 1), size, mod=mod, parts=parts, dt=np.float32); b3, o3, _ = run(m3, 1., K, f, t / n, int(n), v, Om)
                def gr(m_, b_): H = m_.grad(b_.y.astype(float) * 1); return np.abs(H + np.swapaxes(H, -1, -2) + np.einsum('...ki,...kj->...ij', H, H))
                H1 = b.M.grad(b.y); H3 = m.grad(b3.y.astype(float)); gs = lambda H: H + np.swapaxes(H, -1, -2) + np.einsum('...ki,...kj->...ij', H, H)
                A1, A3 = gs(H1), gs(H3); c = int(np.argmax(m.mod[:, 0] * m.act)); o.update(d64=float(np.abs(b3.places() - x).max()), strain64=float(np.abs(A3 - A1)[c].max() / np.abs(A1)[c].max()), rise32=o3['rise'], L32=o3['Lerr'], bad32=o3['bad'], its32=o3['its'])
            if parts: o['stiff'] = float(max(abs(np.linalg.norm(x[p[0]] - x[p[-1]]) - np.linalg.norm(X[p[0]] - X[p[-1]])) for p in parts))
            say(case=MODE, **o)

if MODE == 'fresh':
    lay = A['lay']; rng = np.random.default_rng(int(fl('seed', 7))); K = fl('K', 1); con = fl('con', 0); t = fl('t', 3); Om = rng.normal(size=3); Om *= fl('om', .6) / np.linalg.norm(Om)
    if lay == 'chain': n_, size = (5, 1, 1), (4.1, .7, .55); st = lambda i: i in (0, 2, 4)
    if lay == 'core': n_, size = (3, 3, 3), (1.3, 1.1, .9); st = lambda i: i == 13
    if lay == 'plate': n_, size = (4, 4, 1), (1.2, 1., .06); st = lambda i: False
    m0 = Mesh(n_, size); stiff = [i for i in range(m0.nc) if st(i)]; parts = [m0.cells[i] for i in stiff] if con == 0 else []; box = {tuple(np.round(m0.cen[i], 6)) for i in stiff}
    m = Mesh(n_, size, mod=lambda c: (con if con and tuple(np.round(c, 6)) in box else 1.), parts=parts); q = m.X / np.array(size); C = rng.normal(size=(3, 6)); quad = np.stack([q[:, 0]**2, q[:, 1]**2, q[:, 0] * q[:, 1], q[:, 0], q[:, 1], q[:, 2]], -1)
    if lay == 'plate': C[:2] *= .1; C *= .15
    v = fl('amp', .4) * quad @ C.T; fn = lambda x, v=None: x.copy(); xr = None
    if fl('ref', 0): r1, r2 = refrun(m, 1., K, v, Om, t, fn, 1, .15); xr = r2[0] + (r2[0] - r1[0]) / 3; say(case='ref', con=con, own=float(np.abs(r2[0] - r1[0]).max()))
    xs = {}
    for f in FORMS:
        for n in V('n', '15,30,60,120'):
            b, o, _ = run(m, 1., K, f, t / n, int(n), v, Om, eig=max(1, int(n) // 4)); x = b.places(); xs[f, int(n)] = x; o['con'] = con
            if xr is not None: o['err'] = float(np.abs(x - xr).max())
            elif (f, int(n) // 2) in xs: o['err'] = float(np.abs(x - xs[f, int(n) // 2]).max())
            if parts: o['stiff'] = float(max(abs(np.linalg.norm(x[p[0]] - x[p[-1]]) - np.linalg.norm(m.X[p[0]] - m.X[p[-1]])) for p in parts))
            say(case=lay, **o)
