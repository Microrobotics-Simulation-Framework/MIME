import numpy as np, scipy.sparse as sp, scipy.linalg as sla, scipy.sparse.linalg as spl, time, json, argparse, gc
import fd, lf, dev, poses, refs, met, bx
from solve import cg
from sp import minres_true, first
from rw import gmres, peak
fl = lambda v: [float(x) for x in np.ravel(v)]

def luaug(S, Lf, B, b2, kd):
    R = Lf.D[:Lf.nk].tocsr()
    R = R[np.diff(R.indptr) > 0]
    sc = 1 / np.sqrt(kd)
    Bs = B @ sp.diags(sc)
    nr = np.sqrt(np.asarray(Bs.multiply(Bs).sum(1)).ravel())
    li = nr > 0
    ri = np.where(li, 1 / np.where(li, nr, 1), 0)
    Bs = (sp.diags(ri) @ Bs).tocsr()
    o = ri * S.one
    o /= np.linalg.norm(o)
    O = sp.csr_matrix(o[None])
    A = sp.bmat([[-sp.identity(R.shape[0]), R @ sp.diags(sc), None, None], [(R @ sp.diags(sc)).T, None, Bs.T, None], [None, Bs, sp.diags((~li).astype(float)), O.T], [None, None, O, None]]).tocsc()
    k = R.shape[0]
    r = np.concatenate([np.zeros(k), sc * Lf.f, ri * b2, [0.0]])
    t = time.time()
    F = spl.splu(A, permc_spec='COLAMD', diag_pivot_thresh=1.0)
    y = F.solve(r)
    for _ in range(2):
        y += F.solve(r - A @ y)
    x = sc * y[k:k + Lf.n]
    return (x, dict(res=float(np.linalg.norm(r - A @ y) / np.linalg.norm(r)), nnz=int(F.L.nnz + F.U.nnz), t=time.time() - t))

def lu(S, Lf, B, b2, kd, solver='slu'):
    al = solver == 'par'
    K = (Lf.D if al else Lf.D[:Lf.nk]).tocsc()
    K = (K.T @ K).tocsc()
    sc = 1 / np.sqrt(kd)
    Bs = B @ sp.diags(sc)
    nr = np.sqrt(np.asarray(Bs.multiply(Bs).sum(1)).ravel())
    li = nr > 0
    ri = np.where(li, 1 / np.where(li, nr, 1), 0)
    Bs = (sp.diags(ri) @ Bs).tocsr()
    o = ri * S.one
    o /= np.linalg.norm(o)
    dead = sp.diags((~li).astype(float))
    O = sp.csr_matrix(o[None])
    n = Lf.n
    m = B.shape[0]
    A = sp.bmat([[sp.diags(sc) @ K @ sp.diags(sc), Bs.T, None], [Bs, dead, O.T], [None, O, None]]).tocsc()
    r = np.concatenate([sc * (Lf.f + (Lf.r * (B.T @ b2) if al else 0)), ri * b2, [0.0]])
    t = time.time()
    if solver == 'par':
        from pypardiso import PyPardisoSolver
        M = sp.bmat([[A[:n, :n], Bs.T], [Bs, dead - 1e-07 * sp.identity(m)]]).tocsr()
        M.sort_indices()
        ps = PyPardisoSolver(mtype=11)
        ps.factorize(M)
        npiv = int(ps.get_iparm(14))
        q = r[:n + m].copy()
        P = lambda v: v - o * (o @ v)
        q[n:] = P(q[n:])
        y = np.zeros(n + m)

        def res(y):
            p = P(y[n:])
            return np.concatenate([q[:n] - A[:n, :n] @ y[:n] - Bs.T @ p, q[n:] - P(Bs @ y[:n] + dead @ p)])
        h = []
        for _ in range(25):
            e = res(y)
            h.append(float(np.linalg.norm(e) / np.linalg.norm(q)))
            if h[-1] < 1e-14 or (len(h) > 6 and h[-1] > 0.5 * h[-4]):
                break
            y = y + ps.solve(M, e)
        nz = int(ps.get_iparm(18))
        ps.free_memory(everything=True)
        how = 'shifted'
        if h[-1] > 1e-10:
            z = y
            A = A.tocsr()
            A.sort_indices()
            ps = PyPardisoSolver(mtype=11)
            ps.factorize(A)
            y = ps.solve(A, r)
            g = [np.linalg.norm(r - A @ y) / np.linalg.norm(r)]
            for _ in range(4):
                y = y + ps.solve(A, r - A @ y)
                g.append(np.linalg.norm(r - A @ y) / np.linalg.norm(r))
            npiv = int(ps.get_iparm(14))
            ps.free_memory(everything=True)
            how = 'bordered'
            if g[-1] < h[-1]:
                h.append(float(g[-1]))
            else:
                y = z
                how = 'shifted'
        x = sc * y[:n]
        return (x, dict(res=h[-1], how=how, nnz=nz, perturbed=npiv, t=time.time() - t))
    F = spl.splu(A, permc_spec='COLAMD', diag_pivot_thresh=1.0)
    y = F.solve(r)
    for _ in range(2):
        y += F.solve(r - A @ y)
    d = np.abs(F.U.diagonal())
    x = sc * y[:n]
    return (x, dict(res=float(np.linalg.norm(r - A @ y) / np.linalg.norm(r)), nnz=int(F.L.nnz + F.U.nnz), upiv=float(d.min() / d.max()), border=float(y[-1]), t=time.time() - t))

def main():
    ap = argparse.ArgumentParser()
    A = ap.add_argument
    A('pose', type=int)
    A('lev', type=int)
    A('--h', type=float, default=2.0)
    A('--m', type=float, default=2.0)
    A('--ecc', type=float, default=3.9)
    A('--r', type=float, default=100.0)
    A('--phi', type=int, default=0)
    A('--w', default='plain,box:parts:block')
    A('--do', default='lu,shape,cond,setC,upA,upP')
    A('--loads', default='rig')
    A('--solver', default='slu')
    A('--off', default='')
    A('--maxit', type=int, default=200)
    A('--gmax', type=int, default=120)
    A('--budget', type=float, default=3300.0)
    A('--out', default='out/x.json')
    a = ap.parse_args()
    t0 = time.time()
    res = dict(vars(a))
    do = a.do.split(',')

    def save():
        res['wall'] = time.time() - t0
        res['peak_gib'] = peak()
        json.dump(res, open(a.out, 'w'), indent=0)
    df = (np.array([float(v) for v in a.off.split(',')]) - poses.poses()[0][a.pose]) / a.h if a.off else (0, 0, 0)
    S, _, d = lf.build(a.pose, a.lev, a.m, a.r, tuple(df), a.h, a.ecc, two=False)
    F0 = refs.drag(3, 7, a.ecc)
    L0 = lf.Leaf(S, d, phi=a.phi)
    lv = L0.lv
    rel = S.piv[:, 0] / (S.h0 / 2.0 ** lv) ** 3
    keepS = (S.ge, S.one, S.e0)
    inv = None
    if set(do) & {'cond', 'setC', 'upA', 'upP'}:
        G_, inv, _ = dev.build_G(S, 0, 0, closed=2)
        ng = G_.shape[1]
        Dz = (L0.D @ L0.T(inv, ng)).tocsc()
        Dz.eliminate_zeros()
        nz = np.diff(Dz.indptr) > 0
        del Dz, G_
        new = np.full(ng, -1, np.int64)
        new[nz] = np.arange(nz.sum())
        inv = np.where(inv >= 0, new[np.maximum(inv, 0)], -1)
        ng = int(nz.sum())
    res.update(n=L0.n, nrow=S.nrow, nleaf=S.nleaf, smallest=float(rel.min()), smallest5=fl(np.sort(rel)[:5]), gap=4 - a.ecc, Fex=F0)
    print({k: res[k] for k in ('n', 'nrow', 'nleaf', 'smallest5')}, '%.0f s' % (time.time() - t0), flush=True)
    base = L0
    ref = {}
    hc = bx.BLeaf(S, d, base, 'cell', 'vol', 'mass', phi=a.phi)
    ownu = hc.ownu
    U0 = hc.to_box()
    del hc
    S.ge, S.one, S.e0 = keepS
    rg = np.random.default_rng(1)
    xw = rg.standard_normal(L0.n)
    pw = rg.standard_normal(S.nrow)
    for w in a.w.split(','):
        q = res[w] = {}
        S.ge, S.one, S.e0 = keepS
        t = time.time()
        if w == 'plain':
            Lf = base
            raw = sp.diags(np.repeat(np.sqrt(S.piv[:, 0]), 4)) @ base.B
            rg0 = np.sqrt(S.piv[:, 0]) * keepS[0].reshape(-1, 4)[:, 0]
            TB = None
        else:
            b_, r_, s_, *g = w.split(':')
            Lf = bx.BLeaf(S, d, base, b_, r_, s_, phi=a.phi, ng=int(g[0]) if g else 4, nq=int(g[1]) if len(g) > 1 else 8)
            raw = Lf.Braw
            rg0 = Lf.rawg[:, 0]
            TB = Lf.to_box()
            q['info'] = Lf.info
        q['t_build'] = time.time() - t
        r1 = raw.tocsr()[::4]
        if w == 'plain':
            fs = None

        def vol(x):
            v = r1 @ x
            tot = float(v.sum() - rg0.sum())
            sc = float(abs(rg0).sum())
            return dict(total=tot / sc, piece_max=float(np.abs(v - rg0).max() / sc), rhs_total=float(rg0.sum() / sc))
        one = np.asarray(r1.sum(0)).ravel()
        q['rowsum_max'] = float(np.abs(one / np.sqrt(Lf.kdiag)).max() / np.abs(r1 @ sp.diags(1 / np.sqrt(Lf.kdiag))).max())

        def coef(x):
            Kr = Lf.D[:Lf.nk]
            g = Kr.tocsr()
            m = 0.0
            for i, u in enumerate(ownu):
                if len(u) == 0:
                    continue
                bl = g[81 * i:81 * i + 81][:, u]
                e = np.linalg.norm(bl @ x[u])
                c = np.abs(x[u] * np.sqrt(Lf.kdiag[u])).max()
                m = max(m, c / e if e > 0 else 0)
            return float(m)
        if 'shape' in do:
            g = Lf.D[:Lf.nk].tocsr()
            ev = np.full(len(ownu), np.nan)
            for i, u in enumerate(ownu):
                if len(u):
                    Z = g[81 * i:81 * i + 81][:, u].toarray()
                    ev[i] = np.linalg.svd(Z / np.linalg.norm(Z, axis=0), compute_uv=False)[-1] ** 2
            o = np.argsort(np.where(np.isnan(ev), 9, ev))[:4]
            j = np.argsort(rel)[:4]
            q['eig'] = dict(least=float(ev[o[0]]), at_piece=fl(rel[o]), values=fl(ev[o]), smallest_pieces=fl(rel[j]), their_eig=fl(ev[j]), their_nown=[len(ownu[i]) for i in j], at=None if w == 'plain' else [dict(eig=float(ev[i]), size=float(rel[i]), box=fl(Lf.cell[i].l / Lf.cell[i].h), faces=Lf.cell[i].e.tolist(), nf=Lf.cell[i].nf, level=int(lv[i]), surface=bool(lf.surf(S, lv[i], 2 * np.array(S.leaf[i][1]) + bx.O3).any())) for i in list(o[:2]) + list(j[:2])])
            print(w, 'eig', q['eig'], flush=True)
        b0 = Lf.rhs()
        x_ = None
        if 'lu' in do:
            try:
                x_, q['lu'] = lu(S, Lf, Lf.B, S.ge, Lf.kdiag, a.solver)
                q['lu'].update(F=Lf.drag(x_), err_pct=100 * (Lf.drag(x_) / F0 - 1), coef=coef(x_), vol=vol(x_))
                ref[w] = (x_, TB)
                if 'plain' in ref and w != 'plain':
                    xp = TB @ ref['plain'][0]
                    e = x_ - xp
                    q['lu']['energy_diff'] = float(np.linalg.norm(Lf.D[:Lf.nk] @ e) / np.linalg.norm(Lf.D[:Lf.nk] @ x_))
                    q['lu']['F_diff_pct'] = 100 * (q['lu']['F'] / res['plain']['lu']['F'] - 1)
            except Exception as e:
                q['lu'] = 'failed ' + type(e).__name__ + str(e)[:80]
            print(w, 'lu', q['lu'], flush=True)
            save()
        if 'aug' in do:
            try:
                x_, q['aug'] = luaug(S, Lf, Lf.B, S.ge, Lf.kdiag)
                q['aug'].update(F=Lf.drag(x_), err_pct=100 * (Lf.drag(x_) / F0 - 1), coef=coef(x_), vol=vol(x_))
            except Exception as e:
                q['aug'] = 'failed ' + type(e).__name__ + str(e)[:80]
            print(w, 'aug', q['aug'], flush=True)
            save()
        if inv is None:
            continue
        if w == 'plain':
            Dv = lf.Dev(S, Lf, inv, ng)
            pl = lf.node_patches(S, Lf)
        else:
            Dv = bx.BDev(S, Lf, inv, ng)
            pl = lf.node_patches(S, Lf)
            q.update(products=len(Lf.nprod), products_smallbox=float(min(Lf.nprod, default=1)), bad=Lf.nbad)
        cy = lf.Wrap(Lf, pl, Dv.cyc) if pl else Dv.cyc
        q.update(pmin=fl(Dv.pmin), pmin_node=cy.SL.pmin if pl else None, patch_max=max((s.nmax for s in Dv.SS)))
        xi = np.zeros(Lf.D.shape[0])
        xi[:Lf.nk] = poses.load_rng(a.pose).standard_normal(Lf.nk)
        neg = [0, 0]

        def cyc(b):
            y = cy(b)
            neg[0] += 1
            neg[1] += bool(b @ y <= 0)
            return y

        def g_(tag, f):
            try:
                q[tag] = f()
            except Exception as e:
                q[tag] = 'failed ' + type(e).__name__ + ' ' + str(e)[:80]
            print(w, tag, {k: v for k, v in q[tag].items() if k != 'true'} if isinstance(q[tag], dict) else q[tag], '%.0f s' % (time.time() - t0), flush=True)
            save()

        def cond():
            x, it, kap, h = cg(Lf.H, cyc, Lf.Dt @ xi, maxit=40)
            return dict(kappa=float(kap), it=it, last=float(h[-1]))

        def sym():
            g = np.random.default_rng(7)
            mn = 9.0
            asym = 0.0
            s_ = np.sqrt(Lf.diag)
            w3 = (np.ones(Lf.n), s_, 1 / s_)
            y = []
            for k in range(12):
                b = g.standard_normal(Lf.n) * w3[k % 3]
                z = cyc(b)
                mn = min(mn, float(b @ z / np.linalg.norm(b) / np.linalg.norm(z)))
                y.append((b, z))
            for i in range(0, 9):
                u, v = (y[i], y[i + 3])
                asym = max(asym, float(abs(u[0] @ v[1] - v[0] @ u[1]) / np.sqrt(abs(u[0] @ u[1] * (v[0] @ v[1])))))
            return dict(min_cos=mn, asym=asym)
        if 'cond' in do:
            g_('sym', sym)
            g_('cond', cond)
        mets = {}

        def mp(nm):
            if nm not in mets:
                mets[nm] = met.make(nm, S, Lf, a.r)[0]
            return mets[nm]
        for ld in a.loads.split(','):
            if ld == 'rig':
                b = b0
                xs = x_
            else:
                xs = xw if TB is None else TB @ xw
                p = pw
                if TB is not None:
                    Mt = S.Mp
                    p = np.einsum('cij,cj->ci', Mt, pw.reshape(-1, 4)).ravel()
                b = Lf.A([xs, S.proj(p)])
            en = lambda x: float(np.linalg.norm(Lf.D[:Lf.nk] @ (x - xs)) / np.linalg.norm(Lf.D[:Lf.nk] @ xs)) if xs is not None else None

            def rep(x, tr):
                return dict(steps=first(tr, 1e-08), run=len(tr), best=float(np.nanmin(tr)), last=float(tr[-1]), energy_err=en(x[0]), F_err_pct=100 * (Lf.drag(x[0]) / F0 - 1) if ld == 'rig' else None, vol=vol(x[0]) if ld == 'rig' else None, true=fl(tr))

            def setC():
                x, h, tr, _, dr = minres_true(Lf.A, lambda v: [cyc(v[0]), mp('alive')(v[1])], b, 1e-08, a.maxit)
                return rep(x, tr)

            def up(nm):
                x, own, tr, dr = gmres(Lf.A, met.tri('upper', Lf, S, cyc, mp(nm)), b, 1e-08, a.gmax)
                return rep(x, tr)
            for tag, f in (('setC', setC), ('upA', lambda: up('alive')), ('upP', lambda: up('bfp'))):
                if tag in do and time.time() - t0 < a.budget:
                    g_(tag + '_' + ld, f)
        q['cycle_calls'], q['cycle_negative'] = neg
        save()
        del Dv, cy, mets
        gc.collect()
    save()
    print('done %.0f s %.2f GiB' % (time.time() - t0, peak()))
if __name__ == '__main__':
    main()
