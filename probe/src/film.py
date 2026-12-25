"""thin tilted films between two bodies of a rigid pair, along a lattice line.  args: seeds(a-b) out [forms]
For each form: least eigenvalue of the unit-diagonal energy matrix (whole; and from a root by QR on the unknowns that touch the film, good to 1e-30),
Cholesky, least distance of the face functions from the span of all others, drag of the pair, force for one body moved along or across the film."""
import sys, json, time, numpy as np
from bf import *

G = [0.5, 0.1, 1e-2, 1e-3, 1e-4]


def film(seed):
    """gap g (in the size of the leaves at the film), tilt, place of the lattice line, regions"""
    rg = np.random.default_rng(7000 + seed); g = G[seed % 5] * rg.uniform(0.7, 1.3); kind = (seed // 5) % 4
    regs = [(), ((5, 5, 8, 9),), ((5, 7, 9, 10),), ()][kind]
    h = 0.5 if kind == 1 else 1.0
    th = g * rg.uniform(0.1, 1.5) if (seed // 20) % 2 == 0 else np.radians(rg.uniform(0.3, 8.0))
    th *= rg.choice([-1, 1]); g = g * h
    c = np.array([rg.uniform(6.2, 7.8), 7.0 + rg.uniform(-0.45, 0.45) * g]); t, n = np.array([np.cos(th), np.sin(th)]), np.array([-np.sin(th), np.cos(th)])
    W = rg.uniform(1.6, 2.4); e = [rg.uniform(-0.1, 0.1) for _ in range(4)]
    def body(sg, e1, e2):
        N = np.array([-sg * n, sg * n, t + e1 * n, -t + e2 * n]); N = N / np.linalg.norm(N, axis=1)[:, None]
        return (np.array([N[0] @ (-(c + sg * n * g / 2)), N[1] @ (-(c + sg * n * 1.9)), N[2] @ (-(c + W * t)), N[3] @ (-(c - W * t))]), N)
    return dict(seed=seed, g=g, h=h, tilt=th, kind=kind, W=W, t=t, n=n), regs, [body(-1, e[0], e[1]), body(1, e[2], e[3])]


def froot(S, e):
    """upper factor of element e's energy in its global unknowns: (R, dofs), |R v|^2 = v'Kv"""
    p = S.p; M = S.M; h = M.hc[p.leaf[e]]
    Z = p.geo[e] if not p.far[e] else [(np.array([[0, 0], [h, 0], [h, h], [0, h]], float), [np.array([1.0, 0, 0])])]
    Z = split(Z, p.blines(e)); x, y, wq, ix = S.quad.pts(Z); w, wx, wy = weight(Z, ix, x, y); V, GX, GY = p.local(e, x, y)
    T, ids = p.gather(e); r = np.sqrt(wq)[:, None]
    X = ((V * wx[:, None] + GX * w[:, None]) * r) @ T; Y = ((V * wy[:, None] + GY * w[:, None]) * r) @ T; m, k = X.shape
    A = np.zeros((3 * m, 2 * k)); A[:m, 0::2] = np.sqrt(2) * X; A[m:2 * m, 1::2] = np.sqrt(2) * Y; A[2 * m:, 0::2] = Y; A[2 * m:, 1::2] = X
    s = np.linalg.norm(A, axis=0); s[s == 0] = 1
    return np.linalg.qr(A / s, mode='r') * s, (2 * ids[:, None] + np.arange(2)).ravel()


def localroot(S, seeds):
    """root matrix of all unknowns that touch the elements 'seeds', columns of unit length"""
    p = S.p; W = np.where(p.wet)[0]; dof = np.zeros(S.nd, bool)
    for e in seeds:
        dof[(2 * p.gather(e)[1][:, None] + np.arange(2)).ravel()] = True
    dof &= S.ok; idx = np.where(dof)[0]; pos = -np.ones(S.nd, int); pos[idx] = np.arange(len(idx)); B = []
    for e in W:
        d = (2 * p.gather(e)[1][:, None] + np.arange(2)).ravel()
        if dof[d].any():
            R, d = froot(S, e); A = np.zeros((len(R), len(idx))); k = pos[d] >= 0; A[:, pos[d[k]]] = R[:, k]; B.append(A)
    A = np.concatenate(B); nr = np.linalg.norm(A, axis=0); k = nr > 0
    return A[:, k] / nr[k], idx[k]


def spectral(S, seeds):
    p = S.p; A, idx = localroot(S, seeds); r = {}
    r['lmin'] = float(np.linalg.svd(A, compute_uv=False)[-1] ** 2)
    f = idx >= 2 * p.b0
    if f.any():
        U, s, _ = np.linalg.svd(A[:, ~f], full_matrices=False); U = U[:, s > 1e-14 * s[0]]
        F = A[:, f]; F = F - U @ (U.T @ F); F = F - U @ (U.T @ F)
        r['dist'] = float(np.linalg.norm(F, axis=0).min()); r['dist_all'] = float(np.linalg.svd(F, compute_uv=False)[-1])
    d = S.K.diagonal(); k = np.where((d > 0) & S.ok)[0]; sc = 1 / np.sqrt(d[k]); K = S.K[k][:, k].toarray() * sc[:, None] * sc[None]
    r['nk'] = len(k); r['leig'] = float(np.linalg.eigvalsh(K)[0])
    try:
        np.linalg.cholesky(K); r['chol'] = 1
    except np.linalg.LinAlgError:
        r['chol'] = 0
    return r


def liftops(S, lifts, mu=1.0):
    """general lifts: functions (zone forms at the points, x, y, element) -> psi, psi_x, psi_y.  Returns K-loads, row data, energies"""
    p = S.p; M = S.M; nl = len(lifts); kv = np.zeros((nl, 2, S.nd)); gv = np.zeros((nl, 2, 3 * S.ne)); kk = np.zeros((nl, 2, nl, 2))
    for e in np.where(p.wet)[0]:
        lf = p.leaf[e]; h = M.hc[lf]
        Z = p.geo[e] if not p.far[e] else [(np.array([[0, 0], [h, 0], [h, h], [0, h]], float), [np.array([1.0, 0, 0])])]
        Z = split(Z, p.blines(e)); x, y, wq, ix = S.quad.pts(Z); L = [f(S, e, Z, ix, x, y) for f in lifts]
        if all(np.abs(a[1]).max() + np.abs(a[2]).max() == 0 for a in L):
            continue
        w, wx, wy = weight(Z, ix, x, y); V, GX, GY = p.local(e, x, y); T, ids = p.gather(e)
        FX = (V * wx[:, None] + GX * w[:, None]) @ T; FY = (V * wy[:, None] + GY * w[:, None]) @ T
        a = wq.sum(); xm, ym = wq @ x / a, wq @ y / a; lx, ly = (h, h) if p.far[e] else p.own[e]['l']
        q = np.stack([np.ones_like(x), (x - xm) / lx, (y - ym) / ly]) * wq
        for i, (_, px, py) in enumerate(L):
            # u = psi e_c: c = 0: (px, 0; py), c = 1
            np.add.at(kv[i, 0], 2 * ids, (wq * (2 * px)) @ FX + (wq * py) @ FY); np.add.at(kv[i, 0], 2 * ids + 1, (wq * py) @ FX)
            np.add.at(kv[i, 1], 2 * ids + 1, (wq * (2 * py)) @ FY + (wq * px) @ FX); np.add.at(kv[i, 1], 2 * ids, (wq * px) @ FY)
            gv[i, 0, 3 * e:3 * e + 3] = q @ px; gv[i, 1, 3 * e:3 * e + 3] = q @ py
            for j, (_, rx, ry) in enumerate(L):
                kk[i, 0, j, 0] += wq @ (2 * px * rx + py * ry); kk[i, 1, j, 1] += wq @ (2 * py * ry + px * rx)
                kk[i, 0, j, 1] += wq @ (py * rx); kk[i, 1, j, 0] += wq @ (px * ry)
    return kv, gv, kk


def forces(S, ops, U):
    """U (nl, 2): velocities of the lifts; forces on each"""
    kv, gv, kk = ops; U = np.asarray(U, float)
    v, lam = S.solve(-np.einsum('ic,icd->d', U, kv), -np.einsum('ic,icd->d', U, gv), 0.0, 1.0)
    return -(np.einsum('icd,d->ic', kv, v) + np.einsum('icjd,jd->ic', kk, U) + np.einsum('icr,r->ic', gv, lam)), v, lam


def share(a):
    """1 on body a, 0 on the other: t_b / (t_a + t_b), times the box lift"""
    def f(S, e, Z, ix, x, y):
        M = S.M; n = S.p.leaf[e]; h = M.hc[n]; one = np.ones_like(x)
        if S.p.far[e]:
            r, rx, ry = 0.5 * one, 0 * x, 0 * x
        else:
            TF = np.array([z[1] for z in Z])[ix]; t = [TF[:, b, 0] + TF[:, b, 1] * x + TF[:, b, 2] * y for b in (a, 1 - a)]; s = t[0] + t[1]
            r = t[1] / s; rx, ry = ((TF[:, 1 - a, k] * t[0] - TF[:, a, k] * t[1]) / s ** 2 for k in (1, 2))
        if not M.psi1[n]:
            NX, DX = q2(x / h); NY, DY = q2(y / h); ps = M.psil[n].reshape(3, 3)
            b, bx, by = np.einsum('ij,jk,ik->i', NY, ps, NX), np.einsum('ij,jk,ik->i', NY, ps, DX) / h, np.einsum('ij,jk,ik->i', DY, ps, NX) / h
            r, rx, ry = r * b, rx * b + r * bx, ry * b + r * by
        return r, rx, ry
    return f


def refine(a, b, out, forms, Hs):
    """the same pair of bodies on finer lattices (no spectra)"""
    Q = Quad(8)
    with open(out, 'w') as fo:
        for seed in range(a, b):
            d, regs, B = film(seed); r = dict(seed=seed, g=d['g'], tilt=d['tilt'], kind=d['kind'], lub=[2 * d['W'] / d['g'], (2 * d['W']) ** 3 / d['g'] ** 3])
            for H in Hs:
                s = int(round(1 / H)); me = Mesh(14 * s, 14 * s, [tuple(v * s for v in q) for q in regs], H); X, Y = me.xy[:, 0] * me.q, me.xy[:, 1] * me.q; g = lambda v: np.minimum(np.minimum(v, 14 - v), 1.0)
                me.psi = g(X) * (2 - g(X)) * g(Y) * (2 - g(Y)); me.psil = np.stack([me.T[n] @ me.psi[me.Tid[n]] for n in range(me.nl)]); me.psi1 = (np.abs(me.psil - 1) < 1e-14).all(1); cache = {}
                for fm in forms:
                    S = Sys(Pose(me, B, 1.0, fm), Q, cache); q = r['%s_%g' % (fm, H)] = {}; q['drag'] = float(-S.drag((1.0, 0.0))[0][0]); q['nk'] = S.nk; ops = liftops(S, [share(0), share(1)])
                    for nm, U in (('slide', d['t']), ('squeeze', d['n'])):
                        q[nm] = float(-forces(S, ops, [0 * U, U])[0][1] @ U)
                    print(seed, 'g %.1e tilt %.1e' % (d['g'], d['tilt']), H, fm, q, r['lub'], flush=True)
            fo.write(json.dumps(r) + '\n'); fo.flush()


def main(argv):
    a, b = map(int, argv[0].split('-')); Hs = [float(v) for v in argv[3].split(',')] if len(argv) > 3 else None
    if Hs: return refine(a, b, argv[1], argv[2].split(','), Hs)
    forms = argv[2].split(',') if len(argv) > 2 else ['none', 'BW', 'bn']; Q = Quad(8); cache = {}
    with open(argv[1], 'w') as out:
        for seed in range(a, b):
            d, regs, B = film(seed); r = dict(seed=seed, g=d['g'], h=d['h'], tilt=d['tilt'], kind=d['kind']); t0 = time.time(); me = Mesh(14, 14, regs)
            for fm in forms:
                p = Pose(me, B, 1.0, fm.split('/')[0], split='/' in fm); S = Sys(p, Q, cache); q = r[fm] = {}
                fl = [e for e in p.geo if min(np.abs(((P @ d['n']) + 0).max() - (P @ d['n']).min()) for P, _ in p.geo[e]) < 1.01 * d['g'] + 1e-9]
                q.update(spectral(S, fl)); q['film'] = len(fl)
                F, v, _ = S.drag((1.0, 0.0)); q['drag'] = float(-F[0]); q['res'] = S.res; F, _, _ = S.drag((0.0, 1.0)); q['dragy'] = float(-F[1])
                try:
                    ops = liftops(S, [share(0), share(1)])
                    for nm, U in (('slide', d['t']), ('squeeze', d['n'])):
                        f = forces(S, ops, [0 * U, U])[0]; q[nm] = float(-f[1] @ U)
                except Exception as ex:
                    q['err'] = repr(ex)[:80]
            r['lub'] = [2 * d['W'] / d['g'], (2 * d['W']) ** 3 / d['g'] ** 3]; r['sec'] = time.time() - t0
            out.write(json.dumps(r) + '\n'); out.flush()
            print(seed, 'g %.1e tilt %.1e kind %d' % (d['g'], d['tilt'], d['kind']), ' | '.join('%s l %.1e L %.1e ch %d dist %.1e drag %.6f %.6f sl %.4g sq %.4g res %.0e' % (f, r[f]['lmin'], r[f]['leig'], r[f]['chol'], r[f].get('dist', 1), r[f]['drag'], r[f]['dragy'], r[f].get('slide', 0), r[f].get('squeeze', 0), r[f]['res']) for f in forms), 'lub %.3g %.3g' % tuple(r['lub']), '%.0f s' % r['sec'], flush=True)


if __name__ == '__main__':
    main(sys.argv[1:])
