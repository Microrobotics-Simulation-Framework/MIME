"""Plane reference: a soft body with its own momentum and stored stretch, moving in dense fluid in a closed room. Fitted moving bricks (speed degree 2, pressure free to jump between bricks); the solid's points move with it, the fluid's mesh follows the body's surface.
Fluid: rho (u_t + u.grad u) = div(2 mu D(u)) - grad p, div u = 0. Solid: rho x_tt = div(G F F^T) - grad p + f, div u = 0, F = dx/dX, free of stress at the start. All at rest at t = 0.
Second-order steps (bdf2) for the truth; first-order implicit steps (be) as a separate arm.
python move2.py OUT.npz CASE level dt [bdf2|be] [ale|lag]        lag: the fluid's mesh also moves with the fluid (no carrying term at all)
Copy of r7scl's (div u = 0 only in the fluid here). Solid: energy G/2 (|F|^2 - 2 det F) + K/2 (Jp - 1)^2, Jp = det F averaged by first-degree functions a brick (no locking), Newton steps; K may differ left and right of the middle.
Earlier additions: scenes of scn.py, another density in the body, a mesh twisted with a turning body, a plain step after each jump of the push."""
import sys, time, json, scn, numpy as np, scipy.sparse as sp, pypardiso
from softfe import lag, cells


DBG = 0


class Fold(Exception): pass


def case(n):
    """room, body (centre, half sizes), rho, mu, G, load f(X, t) per area on the solid's own points X (X relative to its centre at the start), end time"""
    return scn.get(n)
    P = lambda t, T: np.where((t > 0) & (t < T), np.sin(np.pi * t / T) ** 2, 0.)                        # smooth pulse
    if n.startswith('block'): return dict(room=(6., 4.), c=(2.6, 2.1), h=(.7, .45), rho=100., mu=1., G=dict(blocksoft=300., blockstiff=3000., blockforget=300.)[n], T=1.5, f=lambda X, t: P(t, .6) * np.stack([220 + 330 * X[:, 1], 40 + 60 * X[:, 0]], 1))
    if n.startswith('bar'): return dict(room=(6., 4.), c=(3.1, 1.9), h=(1.2, .15), rho=100., mu=1., G=dict(barsoft=3000., barstiff=30000.)[n], T=1.5, f=lambda X, t: P(t, .6) * np.stack([0 * X[:, 0], -600 * np.cos(np.pi * X[:, 0] / 1.2) + 30], 1))
    if n == 'layer': return dict(room=(1., 2.), layer=True, rho=100., mu=100., G=800., om=4., amp=1., T=1.5)
    raise SystemExit('no such case')


def layer(z, y, t, shift=0.):
    """closed answer: solid 0 < y < 1 held at y = 0, fluid 1 < y < 2 under a lid of speed amp cos(om t): speed and place along x (any size: plain shear)"""
    r, m, G, w = z['rho'], z['mu'], z['G'], z['om']; ks = np.sqrt(r * w * w / G + 0j); kf = np.sqrt(1j * w * r / m); A = np.array([[np.sin(ks), -np.cosh(0), 0], [G / (1j * w) * ks * np.cos(ks), 0, -m * kf], [0, np.cosh(kf), np.sinh(kf)]], complex); c = np.linalg.solve(A, np.array([0, 0, z['amp']], complex)); q = np.clip(y - 1, 0, None); v = np.where(y <= 1, c[0] * np.sin(ks * y), c[1] * np.cosh(kf * q) + c[2] * np.sinh(kf * q)) * np.exp(1j * w * t); return v.real, (v / (1j * w)).real


class Mesh2:
    def __init__(s, z, lev):
        H = dict(slope=.6 / lev, top=.4 / lev, min=2); p = 2
        if 'layer' in z: gx = np.linspace(0, 1, 3); gy = cells([(0., .3 / lev), (1., .1 / lev), (2., .1 / lev)], dict(H, slope=.5 / lev)); s.per = True; B = [(0, 1), (0, 1)]
        else: s.per = False; c, h, R = z['c'], (z['h'][::-1] if 'twist' in z else z['h']), z['room']; d, w = .05 / lev, .1 / lev; B = [(c[a] - h[a], c[a] + h[a]) for a in (0, 1)]; gx, gy = (cells([(0., w), (B[a][0], d)]+([(c[0], d)] if a == 0 else [])+[(B[a][1], d), (R[a], w)], H) for a in (0, 1))
        g = [gx, gy]; n = [len(q) - 1 for q in g]; gn = [np.sort(np.r_[q, (q[1:] + q[:-1]) / 2]) for q in g]; N = [len(q) for q in gn]; s.X = np.stack(np.meshgrid(*gn, indexing='ij'), -1).reshape(-1, 2); I, J = (q.ravel() for q in np.meshgrid(np.arange(n[0]), np.arange(n[1]), indexing='ij')); l = np.stack(np.meshgrid(range(3), range(3), indexing='ij'), -1).reshape(-1, 2); s.EN = (2 * I[:, None] + l[:, 0]) * N[1] + 2 * J[:, None] + l[:, 1]; m = np.stack([(gx[I] + gx[I + 1]) / 2, (gy[J] + gy[J + 1]) / 2], 1); s.sol = ((m[:, 0] > B[0][0]) & (m[:, 0] < B[0][1]) & (m[:, 1] > B[1][0]) & (m[:, 1] < B[1][1])); s.n = n; s.N = len(s.X)
        s.map = np.arange(s.N)
        if s.per: s.map[-N[1]:] = np.arange(N[1])
        x, w = np.polynomial.legendre.leggauss(4); x = (x + 1) / 2; w = w / 2; V, D = lag(2, x); q = np.stack(np.meshgrid(range(4), range(4), indexing='ij'), -1).reshape(-1, 2); s.w = w[q].prod(1); s.phi = V[q[:, 0]][:, l[:, 0]] * V[q[:, 1]][:, l[:, 1]]; s.dphi = np.stack([D[q[:, 0]][:, l[:, 0]] * V[q[:, 1]][:, l[:, 1]], V[q[:, 0]][:, l[:, 0]] * D[q[:, 1]][:, l[:, 1]]], -1)
        X = s.X; s.wall = (X[:, 1] == 0) | (X[:, 1] == gy[-1]); s.wall |= False if s.per else (X[:, 0] == 0) | (X[:, 0] == gx[-1]); s.lid = X[:, 1] == gy[-1]; s.bn = np.zeros(s.N, bool); s.bn[np.unique(s.EN[s.sol])] = True
    def geo(s, x):
        """bricks at places x (N, 2): points' weights, gradients (e, q, x, node)"""
        J = np.einsum('qan,eax->eqxn', s.dphi, x[s.EN]); det = J[..., 0, 0] * J[..., 1, 1] - J[..., 0, 1] * J[..., 1, 0]
        if not (det > 0).all(): e = np.nonzero((det <= 0).any(1))[0]; print('folded bricks', len(e), 'in the body', int(s.sol[e].sum()), 'start places', s.X[s.EN[e, 4]][:4].round(3).tolist(), flush=True); raise Fold()
        return det * s.w, np.einsum('eqnx,qan->eqxa', np.linalg.inv(J), s.dphi)


def march(name, lev, dt, rule='bdf2', fl='ale', out=None, every=.05):
    z = case(name); M = Mesh2(z, lev); rho, mu, G = z['rho'], z['mu'], z['G']; rs = z.get('rhos', rho); N = M.N; Tw = None; jumps = z.get('jumps', ()); E = M.map[M.EN]; so, fe = M.sol, ~M.sol; X = M.X; W0, g0 = M.geo(X); ne = len(E); lay = 'layer' in z
    dof = -np.ones((N, 2), int); free = ~M.wall & (M.map == np.arange(N)); dof[free] = np.arange(2 * free.sum()).reshape(-1, 2); n = 2 * free.sum(); De = np.concatenate([dof[E, 0], dof[E, 1]], 1); I = np.repeat(De, 18, 1).ravel(); Jc = np.tile(De, (1, 18)).ravel(); ok = (I >= 0) & (Jc >= 0); I, Jc = I[ok], Jc[ok]
    Kg = np.einsum('eqxa,eqxb,eq->eab', g0, g0, W0); Ms = np.einsum('qa,qb,eq->eab', M.phi, M.phi, W0); Xq = np.einsum('qa,eax->eqx', M.phi, X[M.EN])
    c0 = np.array(z.get('c', (0., 0.))); R0 = np.array([[0., -1.], [1., 0.]]) if Tw else np.eye(2)          # own point of the body = c0 + R0^T (mesh point - c0)
    if Tw: Xq = c0+(Xq-c0)@R0; rr = np.hypot(*(X-c0).T); tt = np.clip((rr-Tw[0])/(Tw[1]-Tw[0]), 0, 1); sw = 1-tt**3*(10-15*tt+6*tt*tt); rot = lambda q: c0+np.stack([np.cos(q*sw)*(X-c0)[:, 0]-np.sin(q*sw)*(X-c0)[:, 1], np.sin(q*sw)*(X-c0)[:, 0]+np.cos(q*sw)*(X-c0)[:, 1]], 1)
    Xm = c0+(X-c0)@R0 if Tw else X
    # the fluid's mesh: smoothest continuation (least bending) of the body's motion, slopes included
    A = sp.csr_matrix((Kg.ravel(), (np.repeat(M.EN, 9, 1).ravel(), np.tile(M.EN, (1, 9)).ravel())), shape=(N, N)); lm = np.bincount(M.EN.ravel(), Ms.sum(2).ravel(), N); A = (A @ sp.diags(1 / lm) @ A).tocsr(); fix = M.wall | M.bn; mf = np.nonzero(~fix)[0]; mb = np.nonzero(fix)[0]; ext = sp.linalg.splu(A[mf][:, mf].tocsc()) if len(mf) and not lay else None
    def spread(d):
        d = d.copy()
        if lay: d[M.lid] = 0; b = X[:, 1] > 1; top = np.array([d[np.nonzero((X[:, 1] == 1.) & (np.abs(X[:, 0] - a) < 1e-12))[0][0]] for a in np.unique(X[:, 0])]); k = np.searchsorted(np.unique(X[:, 0]), X[b, 0]); d[b] = top[k] * (2 - X[b, 1])[:, None]; return d
        d[M.wall] = 0; d[mf] = ext.solve(-(A[mf][:, mb] @ d[mb])); return d
    def place(xn):
        if Tw: bn = M.bn; a, b = xn[bn]-xn[bn].mean(0), X[bn]-X[bn].mean(0); q = np.arctan2((b[:, 0]*a[:, 1]-b[:, 1]*a[:, 0]).sum(), (a*b).sum()); Y = rot(q); d = np.zeros((N, 2)); d[bn] = (xn-Y)[bn]; Y = Y+spread(d); Y[bn] = xn[bn]; return Y
        d = spread(xn-X); d[M.bn] = (xn-X)[M.bn]; return X+d
    u = np.zeros((N, 2)); x = rot(-np.pi/2) if Tw else X.copy(); u1, x1 = u, x
    if lay:
        def ex(t): v, a = layer(z, X[:, 1], t); d = np.stack([a, 0 * a], 1); d[X[:, 1] > 1] = 0; k = spread(d); k[X[:, 1] <= 1] = d[X[:, 1] <= 1]; return np.stack([v, 0 * v], 1), X + k
        u, x = ex(0.); u1, x1 = ex(-dt)
    p = np.zeros((ne, 3)); gam = np.where(so, 0., 1e3 * mu + 100 * rho / dt); ws0, gs0 = W0[so], g0[so]; ys = Xq[so]-(ws0[..., None]*Xq[so]).sum(1, keepdims=True)/ws0.sum(1)[:, None, None]; psi0 = np.concatenate([np.ones(ys.shape[:2]+(1,)), ys/ys.std(1, keepdims=True)], 2); psi0 = np.einsum('emn,eqn->eqm', np.linalg.inv(np.linalg.cholesky(np.einsum('eqm,eqn,eq->emn', psi0, psi0, ws0))), psi0); Ke = np.where(Xq[so].mean(1)[:, 0] < z['c'][0], *z['K'])
    def solid(x):
        F = np.einsum('eqxa,eay->eqyx', gs0, x[M.EN[so]]); J = F[..., 0, 0]*F[..., 1, 1]-F[..., 0, 1]*F[..., 1, 0]; cof = np.stack([np.stack([F[..., 1, 1], -F[..., 1, 0]], -1), np.stack([-F[..., 0, 1], F[..., 0, 0]], -1)], -2); b = np.einsum('eqix,eqxa->eqia', cof, gs0).reshape(len(F), 16, 18); Bb = np.einsum('eqm,eq,eqi->emi', psi0, ws0, b); Jm = np.einsum('eqm,eq,eq->em', psi0, ws0, J-1); q = (Ke[:, None]*np.einsum('eqm,em->eq', psi0, Jm)-G)*ws0; H = np.einsum('eq,eqa,eqb->eab', q, gs0[:, :, 0], gs0[:, :, 1]); H = H-H.swapaxes(1, 2)
        f = np.einsum('eq,eqi->ei', q, b)+G*np.einsum('eab,ebx->exa', Kg[so], x[M.EN[so]]).reshape(-1, 18); t = Ke[:, None, None]*np.einsum('emi,emj->eij', Bb, Bb); t[:, :9, :9] += G*Kg[so]; t[:, 9:, 9:] += G*Kg[so]; t[:, :9, 9:] += H; t[:, 9:, :9] += H.swapaxes(1, 2); return f, t, F, J, float((Ke[:, None]*Jm**2).sum())/2
    fac = pypardiso.PyPardisoSolver(mtype=11); rows = []; steps = int(round(z['T'] / dt)); first = True; work = diss = 0.; pw = 0.; t0 = time.time(); its = 0; rec = max(1, int(round(every / dt))); dl = 0.
    k = 0
    def step():
        nonlocal u, x, u1, x1, p, first, work, diss, pw, dl, its
        t = k * dt; two = rule == 'bdf2' and (k > 1 or lay) and not any(abs((k-1)*dt-j) < 1e-9 for j in jumps); c = 1.5 if two else 1.; uh = (4 * u - u1) / 3 * 1.5 if two else u; xh = (4 * x - x1) / 3 if two else x; dtc = dt / c; un = 2 * u - u1 if k > 1 else u.copy(); fv = np.zeros((ne, 16, 2))
        if not lay: fv[so] = z['f'](Xq[so].reshape(-1, 2) - c0, t-1e-9).reshape(-1, 16, 2)
        if lay: un[M.lid] = layer(z, np.array([2.]), t)[0][0], 0
        for it in range(40):
            xn = xh + dtc * un
            if fl == 'ale': xn = place(xn)
            W, g = M.geo(xn); wm = (xn - xh) / dtc; Ue = un[M.EN]; ca = np.einsum('qa,eax->eqx', M.phi, Ue - wm[M.EN]); adv = np.einsum('eqx,eqxa->eqa', ca, g); R = np.zeros((ne, 2, 9)); L = np.zeros((ne, 2, 9, 2, 9))
            uhq = np.einsum('qa,eax->eqx', M.phi, uh[M.EN]) / dt; m = rs * np.where(so, 1, 0)[:, None, None] * Ms * c / dt; mfl = rho * np.einsum('qa,qb,eq->eab', M.phi, M.phi, W[fe]) * c / dt + rho * np.einsum('qa,eqb,eq->eab', M.phi, adv[fe], W[fe]); m[fe] = mfl; gg = np.einsum('eqxa,eqxb,eq->eab', g[fe], g[fe], W[fe]); m[fe] += mu * gg; fs, ts, *_ = solid(xn)
            for a in (0, 1): L[:, a, :, a] = m
            cross = mu * np.einsum('eqya,eqxb,eq->exayb', g[fe], g[fe], W[fe]); L[fe] += cross
            Wm = np.where(so[:, None], W0, W); R += np.einsum('qa,eqx,eq->exa', M.phi, np.where(so, rs, rho)[:, None, None] * uhq + fv, Wm); unl = un[M.EN[so]].swapaxes(1, 2).reshape(-1, 18); R[so] += (dtc*np.einsum('eij,ej->ei', ts, unl)-fs).reshape(-1, 2, 9)
            xq = np.einsum('qa,eax->eqx', M.phi, xn[M.EN]); xc = np.einsum('eq,eqx->ex', W, xq) / W.sum(1)[:, None]; sc = np.sqrt(np.einsum('eq,eqx->ex', W, (xq - xc[:, None]) ** 2) / W.sum(1)[:, None]); y = (xq - xc[:, None]) / sc[:, None]; psi = np.stack([np.ones(y.shape[:2]), y[..., 0], y[..., 1]], -1); C = np.linalg.cholesky(np.einsum('eqm,eqn,eq->emn', psi, psi, W)); B = np.linalg.solve(C, np.einsum('eqm,eqxa,eq->emxa', psi, g, W).reshape(ne, 3, 18)); L = L.reshape(ne, 18, 18); L[so] += dtc*ts; L = L + gam[:, None, None] * np.einsum('emi,emj->eij', B, B); R = R.reshape(ne, 18) + np.einsum('emi,em->ei', B, p)
            Uw = np.where(dof[M.map] >= 0, 0, un)[M.EN]; R -= np.einsum('eij,ej->ei', L, np.concatenate([Uw[..., 0], Uw[..., 1]], 1)); b = np.bincount(De[De >= 0], R[De >= 0], n); K = sp.csr_matrix((L.ravel()[ok], (I, Jc)), shape=(n, n)); K.sort_indices(); fac.set_phase(12 if first else 23)
            if first: fac._call_pardiso(K, b[:, None]); fac.set_phase(33); first = False
            v = np.asarray(fac._call_pardiso(K, b[:, None])).ravel(); new = un.copy(); new[free] = v.reshape(-1, 2); new = new[M.map]; ue = new[M.EN]; dv = np.einsum('emi,ei->em', B, np.concatenate([ue[..., 0], ue[..., 1]], 1)); p = p - gam[:, None] * dv; e = np.abs(new - un).max() / max(np.abs(new).max(), 1e-9); un = new; its += 1; print(k, it, e, np.abs(new).max(0)) if DBG else None
            if e < 1e-8: break
        xn = xh + dtc * un
        if fl == 'ale': xn = place(xn)
        u1, x1, u, x = u, x, un, xn; W, g = M.geo(x); uq = np.einsum('qa,eax->eqx', M.phi, u[M.EN]); gu = np.einsum('eqxa,eay->eqxy', g, u[M.EN]); dn = mu * np.einsum('eqxy,eqxy,eq->', gu[fe], (gu + gu.swapaxes(-1, -2))[fe], W[fe]); pn = np.einsum('eqx,eqx,eq->', fv, uq, W0); work += dt * (pw + pn) / 2; diss += dt * (dn + (dn if k == 1 else dl)) / 2 if k > 1 else dt * dn / 2; pw, dl = pn, dn
        if k % rec == 0 or k == steps:
            F = np.einsum('eqxa,eay->eqyx', g0[so], x[M.EN[so]]); ws = W0[so]; V0 = ws.sum(); av = lambda q: np.einsum('eq...,eq->...', q, ws) / V0; xs = np.einsum('qa,eax->eqx', M.phi, x[M.EN[so]]); Kf, Ks = rho / 2 * np.einsum('eqx,eqx,eq->', uq[fe], uq[fe], W[fe]), rs / 2 * np.einsum('eqx,eqx,eq->', uq[so], uq[so], ws); _, _, F, J, El = solid(x); El += G / 2 * np.einsum('eq,eq->', np.einsum('eqxy,eqxy->eq', F, F) - 2*J, ws); lf = Xq[so].mean(1)[:, 0] < z['c'][0]; vm = lambda k: (J*ws)[k].sum()/ws[k].sum(); i = lambda P: int(np.argmin(((Xm - np.array(P)) ** 2).sum(1)))
            if lay: v, a = layer(z, X[:, 1], t); q = X[:, 1] <= 1; rows.append([t, np.abs(u[:, 0] - v).max(), np.abs((x - X)[q, 0] - a[q]).max(), np.abs(u[:, 1]).max(), work, Kf, Ks, El, diss])
            else:
                cc, h = np.array(z['c']), np.array(z['h']); mk = np.concatenate([x[i(cc + h * s)] for s in ((-1, -1), (1, -1), (1, 1), (-1, 1), (0, -1), (0, 1))]); w = Kf + Ks + El + diss; rows.append([t, *av(xs), *av(uq[so]), *(av(F)@R0).ravel(), Kf, Ks, El, diss, work, *mk, vm(lf), vm(~lf), J.min(), J.max(), av(J) - 1, *[av((J - 1) * q) for q in scn.moments(Xq[so] - np.array(z['c']), z['h'])]])
    for k in range(1, steps + 1):
        try: step()
        except Fold: print('mesh folded at', k * dt, flush=True); break
    r = np.array(rows); keys = ['t', 'cx', 'cy', 'vx', 'vy', 'Fxx', 'Fxy', 'Fyx', 'Fyy', 'K_fluid', 'K_solid', 'E_stretch', 'lost', 'work'] + [f'{a}{b}' for a in ('p00', 'p10', 'p11', 'p01', 'bottom', 'top') for b in 'xy'] + ['JL', 'JR', 'Jmin', 'Jmax', 'vol', 'M1', 'M2', 'M3', 'M4'] if not lay else ['t', 'err_u', 'err_x', 'err_uy', 'work', 'Kf', 'Ks', 'E', 'diss']; print(name, M.n, 'unknowns', n, 'dt', dt, rule, fl, 'solves a step %.1f' % (its / steps), 'sec %.0f' % (time.time() - t0), flush=True)
    if out: np.savez(out, rows=r, keys=keys, cells=M.n, **({'nodes': X, 'last': x} if n < 60000 else {}))
    return keys, r


if __name__ == '__main__':
    a = sys.argv; k, r = march(a[2], float(a[3]), float(a[4]), *(a[5:7]), out=a[1]); np.set_printoptions(linewidth=200, precision=5, suppress=True); print(*k[:14]); print(r[::5, :14] if 'layer' not in a[2] else r[::6])
