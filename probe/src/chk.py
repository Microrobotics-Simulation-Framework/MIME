"""chk.py CODE CASE OUT [h L]: the check read beside an unchanged loop, at every step, against a reference with double-double residuals; then planted errors, dropped leaves, a planted row defect,
and the loop with the finest level's visits left out. Numbers only. Three forms: 'as_written' (unit rows, 6 softest motions a leaf), 'energy' (the same, multiplier and lift with the unknowns scaled to unit energy), 'rows_too' ('energy', and the leaf's own rows join its forces)."""
import json, resource, sys, time
import numpy as np
import two, check, truth
from geom import Rig
nr = np.linalg.norm
TOL = 1e-8
FORMS = dict(as_written=dict(), energy=dict(metric='energy'), rows_too=dict(metric='energy', rows=True))


def loops_b(P):
    from levels import Solver
    from loop import Sys
    from mult import loop_all
    from steps import ops
    S = Sys(Solver(P.dc, lambda *a: None))

    def go(left_out=False):
        keep = S.sv.patch[0]
        if left_out:
            S.sv.patch[0] = []
        H, _ = loop_all(S, P.F, P.G)
        S.sv.patch[0] = keep
        return [(h['whole'], h['U']) for h in H]
    o = ops(S)
    n = np.random.default_rng(1).standard_normal((P.n, 1))
    a, b = S.K(n), P.D.T @ (P.D @ n)
    return go, dict(cycle=o['cycle_total'], step=o['step_one_column'], bytes_solver=S.sv.bytes()['total'], operator=float(nr(a - b) / nr(b)))


def loops_a(P, out):
    import runpy, mg, sysb, twist, mot, direct                       # what run3.py imports
    r = P.rig
    sys.argv = ['run3.py', '0', str(r.L), '--h', repr(r.h), '--m', repr(r.m), '--ecc', repr(r.ecc), '--ref', '1', '--do', 'none', '--out', out.replace('.json', '_first.json')]
    g = runpy.run_path('run3.py', run_name='__main__')
    F, G, M = g['F'], g['G'], g['M']
    same = [float(np.abs(F - P.F).max()), float(np.abs(G - P.G).max())]

    def go(left_out=False):
        H, end = [], [None]
        y = M.lev[0].pack[3]
        old = y.copy()
        if left_out:
            y[:] = 0.

        def cb(k, U, p):
            w = float(g['true'](U, p, F, G).max())
            H.append((w, U.copy()))
            if w < 1e-10 and end[0] is None:
                end[0] = k
            return end[0] is not None and k >= end[0] + 5
        try:
            g['bcg'](F, g['start'](G), 45, 0., True, cb)
        finally:
            y[:] = old
        return H
    n = np.random.default_rng(1).standard_normal((P.n, 1))
    a, b = g['K'](n), P.D.T @ (P.D @ n)
    return go, dict(loads_against_mine=same, operator=float(nr(a - b) / nr(b)))


def read(K, T, X, **kw):
    """X: iterates side by side -> records a block of six loads"""
    q = K(X, TOL, **kw)
    e = K.en(T.err(X))
    f = lambda v: np.asarray(v).reshape(-1, 6)
    out = []
    for i in range(X.shape[1] // 6):
        g = lambda v: f(v)[i]
        with np.errstate(all='ignore'):
            out.append(dict(rel=float((g(e) / g(q['xK'])).max()), E_least=float((g(q['E']) / g(e)).min()), E_most=float((g(q['E']) / g(e)).max()), none=float((g(q['none']) / g(e)).max()), rim=float((g(q['rim']) / g(e)).max()), rim_least=float((g(q['rim']) / g(e)).min()),
                            under=int((~(g(q['E']) >= g(e))).sum()), under_rim=int((~g(q['void_rim']) & (g(q['rim']) < g(e))).sum()), void=int(g(q['void']).sum()), void_rim=int(g(q['void_rim']).sum()), certified=int(g(q['certified']).sum()), truly=int((g(e) <= TOL * K.size).sum()),
                            E_rel=float((g(q['E']) / g(q['xK'])).max()), lift_share=float((g(q['lift']) / g(q['E'])).max()), lift_left=float(g(q['lift_left']).max()), dropped=float(g(q['dropped_over']).max()), sum=float(max(f(v)[i].max() for v in q['sum'])), sum_least=float(min(f(v)[i].min() for v in q['sum']))))
    return out


def batches(K, T, Us, m=6):
    out = []
    for i in range(0, len(Us), m):
        out += read(K, T, np.hstack(Us[i:i + m]))
    return out


def plants(P, T, e3):
    """seven errors on the reference, and the leaves whose load is dropped"""
    rng = np.random.default_rng(3107)
    lv = np.array([k for k, _ in P.leaf])
    ct, fin = np.zeros(P.n), np.zeros(P.n)
    cut, spike = np.zeros(P.n, bool), np.zeros(P.n, bool)
    for c, d in enumerate(P.cols):
        ct[d] += 1
        fin[d] += lv[c] == lv.max()
        if P.cut[c]:
            cut[d] = True
    fine = ct == fin
    small = np.argsort(P.share)[:4]
    spike[P.cols[small[0]]] = True
    soft = T.soft(rng.standard_normal((P.n, 6)))
    D = dict(early=e3, cut=e3 * cut[:, None], soft=soft, noise=rng.standard_normal((P.n, 6)), spike=rng.standard_normal((P.n, 6)) * spike[:, None], finest=e3 * fine[:, None], finest_soft=soft * fine[:, None])
    drop = list(rng.choice(P.N, 6, replace=False)) + list(small)
    return D, drop, rng


def main(code, name, out, h=None, L=None):
    t0 = time.time()
    if h:
        r0 = two.rig_of(name)
        two.rig_of = lambda c: Rig(r0.off, r0.d, r0.ecc, float(h), int(L), 3.0)
    P = getattr(two, 'code_' + code)(name)
    rec = dict(code=code, case=name, leaves=P.N, unknowns=P.n, least_share=float(P.share.min()), forms={})
    log = lambda *a: print('[%5.0f]' % (time.time() - t0), *a, flush=True)

    def save():
        rec['seconds'], rec['peak_gib'] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        json.dump(rec, open(out, 'w'), indent=0, default=lambda v: v.item())
    log(code, name, P.N, P.n)
    T = truth.Truth(P, 4 * int(np.argmax(np.abs(P.one[::4]))))
    rec['reference'] = T.info
    log('reference', T.info)
    go, rec['loop'] = loops_b(P) if code == 'b' else loops_a(P, out)
    H = go()
    X = go(True)
    w, wx = [a for a, _ in H], [a for a, _ in X]
    at = lambda w, t: next((i for i, v in enumerate(w) if v < t), None)
    rec.update(whole=w, at={k: at(w, t) for k, t in (('100', 100 * TOL), ('2', 2 * TOL), ('1', TOL))}, whole_left_out=wx, stop_left_out=at(wx, TOL))
    log('loop', rec['at'], 'left out', rec['stop_left_out'])
    # planted errors
    xs = T.U
    D, drop, rng = plants(P, T, np.asarray(T.err(H[3][1]), float))
    T.C.free()
    for nm, kw in FORMS.items():
        t1 = time.time()
        K = check.Check(P, **kw)
        K.size = K.en(xs)
        f = rec['forms'][nm] = dict(work=K.work, count=K.count(), build_seconds=time.time() - t1)
        log(nm, 'built', K.work)
        f['steps'] = batches(K, T, [u for _, u in H])
        k1 = rec['at']['1'] if rec['at']['1'] is not None else len(H) - 1
        log(nm, 'steps', [(i, '%.1e' % s['rel'], '%.3g' % s['E_least'], '%.3g' % s['E_most'], s['certified']) for i, s in enumerate(f['steps'])])
        save()
        # the leaf pass from the tables against long double throughout: the smallest pieces and some others
        K(H[k1][1], TOL)
        t = K.t
        c_ = list(np.argsort(P.share)[:60]) + list(rng.choice(P.N, 60, replace=False))
        a, b, tot = [], [], K.eta(t)
        for c in c_:
            i = slice(K.off[c], K.off[c + 1])
            y = K.leaf_ld(c, t[i])
            q = next(Q[list(g).index(c)] for g, l, Q in K.Q.g if c in g)
            z = np.sqrt(((q.astype(check.LD) @ t[i])**2).sum(0)).astype(float)
            a.append(float(np.abs(z / y - 1).max())), b.append(float((np.abs(z**2 - y**2) / tot.astype(float)**2).max()))
        f['leaf_pass'] = dict(leaves=len(c_), worst_of_leaf=max(a), worst_of_all=max(b))
        # planted errors at 2 and 100 times the tolerance
        f['planted'] = {}
        for p, d in D.items():
            en = K.en(d)
            if not (en > 0).all():
                f['planted'][p] = None
                continue
            q = read(K, T, np.hstack([xs + d * (z * TOL * K.size / en) for z in (2., 100.)]))
            f['planted'][p] = {'2': q[0], '100': q[1]}
        log(nm, 'planted', {p: [v[z]['certified'] for z in v] + ['%.3g %.3g' % (v['2']['E_least'], v['2']['E_most'])] for p, v in f['planted'].items() if v})
        save()
        q = [read(K, T, H[k1][1], drop_leaf=int(c))[0] for c in drop]
        f['dropped_leaf'] = [dict(share=float(P.share[c]), void=v['void'], void_rim=v['void_rim'], sum_least=v['sum_least'], certified=v['certified']) for c, v in zip(drop, q)]
        d = K.Sm[:, None] * (K.Bk.T @ K.G(rng.standard_normal((len(K.keep), 6))))
        u = H[k1][1]
        e = K.en(T.err(u))
        f['row_defect'] = {str(z): v for z, v in zip((1, 100), read(K, T, np.hstack([u + d * (z * e / K.en(d)) for z in (1., 100.)])))}
        k = sorted({3, len(X) - 1} | ({rec['stop_left_out']} if rec['stop_left_out'] is not None else set()) | set(range(6, len(X), 6)))
        f['left_out'] = dict(zip(map(str, k), batches(K, T, [X[i][1] for i in k])))
        if rec['stop_left_out'] is not None:                         # the finest leaves' error over their own energy, where the present stop passes
            m = np.repeat(lv, np.diff(P.at)) == lv.max()
            E = P.D @ np.asarray(T.err(X[rec['stop_left_out']][1]), float)
            rec['finest_error_over_own'] = float((nr(E[m], axis=0) / nr((P.D @ xs)[m], axis=0)).max())
        log(nm, 'dropped', [v['void'] for v in f['dropped_leaf']], 'defect', [(v['E_least'], v['rim_least']) for v in f['row_defect'].values()], 'left out', {i: ('%.1e' % v['rel'], '%.3g' % v['E_least'], v['certified']) for i, v in f['left_out'].items()})
        save()
        del K
    log('done', rec['peak_gib'])


if __name__ == '__main__':
    main(*sys.argv[1:])
