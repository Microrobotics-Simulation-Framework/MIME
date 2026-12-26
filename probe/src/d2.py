"""d2.py CASE OUT [--cut weak:N|strong:N|rank:A:N] [--kcut V --where patch|all] [--limit N] [--rig h L m] [--check]
Diagnostic arms on the second code (geom, disc, levels, loop unchanged). Nothing here is a change of the method.
--cut: in the N merges named the joins inside are ignored when the merge is made, so every mean row there is handed up; the graph itself, the patches
and the last level are untouched. weak: the N merges of the base build with a join inside and the least row value; strong: the N with the largest value on the
levels of the weakest N; rank:A:N: N merges from rank A on (1 = weakest). --kcut: the energy cut, in the patches only, in the merges only, or everywhere."""
import argparse, json, resource, time
import numpy as np
import levels
from geom import Rig
from disc import Disc
from levels import Solver, complement
from loop import Sys, block_cg, count, direct


def spectrum(l, C, cs, rows, Q):
    """row values of a local solve, all of them (the lines of Level.local), and the weakest row as a unit vector on the rows"""
    A, _ = l.root(C, cs)
    n = len(C)
    if len(A) < n:
        A = np.concatenate([A, np.zeros((n - len(A), n))])
    c = np.linalg.norm(A, axis=0)
    c = 1 / np.where(c > 0, c, 1)
    _, sa, Vt = np.linalg.svd(np.linalg.qr(A * c, mode='r'))
    keep = sa > levels.KCUT * sa[0]
    F = c[:, None] * (Vt[keep].T / sa[keep])
    if len(Q) == 0:                                               # a patch with no row to meet (only closing sums)
        return np.ones(1), np.zeros(len(rows)), sa, Vt, keep
    U, sv, _ = np.linalg.svd(Q @ (l.G[rows][:, C].toarray() @ F))
    return sv, Q.T @ U[:, -1], sa, Vt, keep


class Diag(Solver):
    def __init__(s, dc, cut=(), kcut=None, where='patch', merges_only=False):
        s.cutset, s.kcut, s.where, s.merges_only, s.M, s.PA = set(cut), kcut, where, merges_only, [], []
        old = levels.KCUT
        if kcut and where == 'all':
            levels.KCUT = kcut
        try:
            super().__init__(dc, lambda *a: None)
        finally:
            levels.KCUT = old

    def merge(s, fm, log):
        f = s.lv[-1]
        Kc = f.K - 1
        owner = {}
        for i, (k, I) in enumerate(f.cells):
            q = (k, I) if k <= Kc else (Kc, tuple(int(a) >> (k - Kc) for a in I))
            for r in f.crow[i]:
                owner[r] = q
        now = {}

        def closing(rows):
            q = owner[rows[0]]
            plain = levels.Level.closing(f, rows)
            if (Kc,) + tuple(q[1]) in s.cutset:
                adj, f.adj = f.adj, {}
                out = levels.Level.closing(f, rows)
                f.adj = adj
            else:
                out = plain
            mr = [r for r in rows if f.mean[r]]
            now.clear()
            now.update(key=[int(Kc)] + [int(a) for a in q[1]], rows=len(rows), means=len(mr), sets=len(plain[0]), handed=len(out[0]), cut=len(out[0]) != len(plain[0]))
            return out

        def local(C, cs, rows, Q, restore=False):
            out = levels.Level.local(f, C, cs, rows, Q, restore)
            sv, u, sa, _, _ = spectrum(f, C, cs, rows, Q)
            v = sv / sv[0] if len(sv) and sv[0] > 0 else np.zeros(1)
            v = np.concatenate([v, np.zeros(max(0, len(Q) - len(v)))])
            mean = f.mean[rows]
            top = np.argsort(-u**2)[:4]
            s.M.append(dict(now, children=len(cs), functions=len(C), need=len(Q), rank=out[3]['rk'], short=len(Q) - out[3]['rk'], least_kept=out[3].get('svmin', 0.0), least=float(v[len(Q) - 1]),
                            next_value=float(v[len(Q) - 2]) if len(Q) > 1 else 1.0, energy_least=out[3]['smin'], mean_share=float((u[mean]**2).sum()),
                            top=[dict(cell=[int(f.cells[c][0])] + [int(a) for a in f.cells[c][1]], mean=bool(f.mean[rows[t]]), share=float(u[t]**2)) for t in top
                                 for c in cs if rows[t] in f.crow[c]], ch=[int(c) for c in cs], lev=len(s.lv) - 1))
            return out
        f.closing, f.local = closing, local
        old = levels.KCUT
        if s.kcut and s.where == 'merge':
            levels.KCUT = s.kcut
        try:
            return super().merge(fm, log)
        finally:
            levels.KCUT = old
            del f.closing, f.local

    def patches(s, l, log):
        if s.merges_only:
            s.patch.append([])
            return
        old = levels.KCUT
        if s.kcut and s.where != 'merge':
            levels.KCUT = s.kcut
        W = []

        def local(C, q, rows, Q, restore=False):
            out = levels.Level.local(l, C, q, rows, Q, restore)
            W.append((out[3]['smin'], out[3]['cut'], out[3].get('sdrop', 0.0), out[3].get('svmin', 1.0), [int(c) for c in q], C, rows, Q))
            return out
        l.local = local
        try:
            super().patches(l, log)
            if not W: return
            W.sort(key=lambda w: w[0])
            sm, cut, _, _, q, C, rows, Q = W[0]
            _, _, sa, Vt, keep = spectrum(l, C, q, rows, Q)
            v = Vt[int(keep.sum()) - 1]**2
            t = np.argsort(-v)[:3]
            s.PA.append(dict(level=l.K, patches=len(W), least_kept=sm, under_1e8=sum(w[0] < 1e-8 for w in W), under_1e7=sum(w[0] < 1e-7 for w in W), left_out=sum(w[1] for w in W), largest_left_out=max(w[2] for w in W),
                             least_row=min(w[3] for w in W), weakest=dict(cells=[[int(l.cells[c][0])] + [int(a) for a in l.cells[c][1]] for c in q][:8], functions=len(C),
                             own_share=float(v[l.nsup[C] == 1].sum()), top_share=[float(x) for x in v[t]], top_support=[int(l.nsup[C[i]]) for i in t], next_values=[float(x) for x in (sa[keep] / sa[0])[-4:]])))
        finally:
            del l.local
            levels.KCUT = old


def picks(M, spec):
    J = sorted([m for m in M if m['sets'] < m['means']], key=lambda m: m['least'])
    kind, *a = spec.split(':')
    a = [int(x) for x in a]
    if kind == 'weak':
        J = J[:a[0]]
    elif kind == 'rank':
        J = J[a[0] - 1:a[0] - 1 + a[1]]
    else:
        lv = [m['key'][0] for m in J[:a[0]]]
        J = [m for k in sorted(set(lv)) for m in [m for m in J[::-1] if m['key'][0] == k][:lv.count(k)]]
    return J


def loop(S, F, G, limit, rule=False, stop=1e-10):
    """loop.block_cg, block form, line for line; rule: its ending by fallen energy; without it only the step it would act at is recorded"""
    sv = S.sv
    S.norms(F, G)
    U = sv.start(G)
    Q = DQ = None
    H, t0, at, note = [], None, None, None
    for k in range(limit + 1):
        DU = S.l.Dx(U)
        KU = S.l.Dty(DU)
        rr = F - KU
        p = S.pj(sv.treeT(rr))
        rr = rr - S.BT @ p
        w, sc, rows = S.resid(U, p, KU)
        if not np.isfinite(w):
            note = 'not finite at step %d' % k
            break
        H.append(dict(whole=w, scaled=sc, rows=rows))
        last = U
        if w < stop or k == limit:
            break
        Z = sv.cycle(rr)
        t = (rr * Z).sum(0)
        t0 = t if t0 is None else t0
        if (t < 1e-24 * t0).all():
            at = k if at is None else at
            if rule:
                break
        DZ = S.l.Dx(Z)
        if Q is not None:
            for _ in range(2):
                a = DQ.T @ DZ
                Z = Z - Q @ a
                DZ = DZ - DQ @ a
        s = np.linalg.norm(DZ, axis=0)
        try:
            q, r = np.linalg.qr(DZ / s)
            Q = np.linalg.solve(r.T, (Z / s).T).T
        except np.linalg.LinAlgError:
            note = 'triangular solve failed at step %d' % k
            break
        DQ = q
        U = U + Q @ (Q.T @ rr)
    return last, H, at, note


def cycle_seen(sv, b, seen, i=0):
    """Solver.cycle with the rows each part makes (norm on the level's own rows) recorded"""
    l = sv.lv[i]
    if i == len(sv.lv) - 1:
        C, Y, _ = sv.patch[i][0]
        x = Y @ (Y.T @ b)
        seen.append([l.K, float(np.linalg.norm(l.G @ x)), 0.0, 0.0])
        return x
    x = np.zeros_like(b)
    y = np.zeros((l.off[-1], b.shape[1]))
    sv.sweep(l, sv.patch[i], b, x, y)
    a0 = l.G @ x
    x += sv.P[i] @ cycle_seen(sv, sv.P[i].T @ (b - l.Dty(y)), seen, i + 1)
    a1 = l.G @ x
    y = l.Dx(x)
    sv.sweep(l, sv.patch[i][::-1], b, x, y)
    a2 = l.G @ x
    seen.append([l.K, float(np.linalg.norm(a0)), float(np.linalg.norm(a1 - a0)), float(np.linalg.norm(a2 - a1))])
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('case')
    ap.add_argument('out')
    ap.add_argument('--cut')
    ap.add_argument('--kcut', type=float)
    ap.add_argument('--where', default='patch')
    ap.add_argument('--limit', type=int, default=30)
    ap.add_argument('--rig', nargs=3, type=float, default=[1, 3, 3])
    ap.add_argument('--check', action='store_true')
    ap.add_argument('--seeds', type=int, default=0, help='repeat start, one cycle and loop with every column of the load times its own factor in [1, 2): the exact answer to every relative number is unchanged, the rounding is not')
    a = ap.parse_args()
    t0 = time.time()
    c = json.load(open('cases.json'))[a.case]
    dc = Disc(Rig(c['off'], c['d'], c['ecc'], a.rig[0], int(a.rig[1]), a.rig[2]))
    dc.assemble()
    lv = dc.leaves
    rec = dict(case=a.case, cut=a.cut, kcut=a.kcut, where=a.where, unknowns=dc.n, rows=4 * len(lv), joined_pairs=len(dc.edges))

    def write():
        json.dump(rec, open(a.out, 'w'), indent=0, default=lambda o: o.item())
    cut = []
    if a.cut:
        J = picks(Diag(dc, merges_only=True).M, a.cut)
        cut = [tuple(m['key']) for m in J]
        rec['cut_merges'] = [{k: m[k] for k in ('key', 'least', 'means', 'sets', 'children', 'mean_share')} for m in J]
        print('cut', [(m['key'], '%.1e' % m['least'], m['means'], m['sets']) for m in J], flush=True)
    sv = Diag(dc, cut, a.kcut, a.where)
    S = Sys(sv)
    M = sorted(sv.M, key=lambda m: m['least'])
    rec['done_cuts'] = sum(m['cut'] for m in sv.M)
    rec['merges'] = dict(number=len(M), with_join=sum(m['sets'] < m['means'] for m in M), two_sets=sum(m['sets'] > 1 for m in M), short=sum(m['short'] > 0 for m in M), under=[sum(m['least'] < 10.0**-e for m in M) for e in (2, 3, 4, 5, 6, 8)],
                         mean_share_under_1e2=[m['mean_share'] for m in M if m['least'] < 1e-2])
    rec['patches'], rec['last_level'] = sv.PA, sv.last

    def leaf_under(key):
        o = [i for i, l in enumerate(lv) if (l.k >= key[0] if key[0] >= 0 else True) and tuple(int(x) >> (l.k - key[0]) for x in l.I) == tuple(key[1:])]
        i = min(o, key=lambda i: lv[i].vol)
        return dict(number=len(o), least_volume=lv[i].vol / dc.rig.h**3, least_share=lv[i].vol / lv[i].h**3, least_level=lv[i].k)
    write()
    F, G = dc.F, dc.G
    gn = np.linalg.norm(G, axis=0)
    Ud, pd, info = direct(S, F, G, lambda *x: None)
    dn = np.linalg.norm(S.l.Dx(Ud), axis=0)
    dist = lambda U: float((np.linalg.norm(S.l.Dx(U - Ud), axis=0) / dn).max())
    rec['direct'] = info
    # the start, by merge and level (its first tree pass)
    U0 = sv.start(G)
    r, eng, lev = G, {}, {}
    for i, (l, T, R) in enumerate(zip(sv.lv, sv.Tt, sv.R)):
        x = T @ r
        y = (l.Dx(x)**2).sum(1)
        lev[int(l.K)] = float(y.sum())
        for m in sv.M:
            if m['lev'] == i:
                eng[id(m)] = float(sum(y[l.off[j]:l.off[j + 1]].sum() for j in m['ch']))
        r = R @ (r - l.G @ x)
    lev['last'] = float((sv.lv[-1].Dx(sv.T0 @ r)**2).sum())
    tot = float((S.l.Dx(U0)**2).sum())
    for m in M[:4]:
        m.update(energy_share=eng[id(m)] / tot, pieces=leaf_under(m['key']))
    big = max(sv.M, key=lambda m: eng[id(m)])
    rec['weakest'] = [{k: v for k, v in m.items() if k not in ('ch', 'lev')} for m in M[:4]]
    rec['largest_share'] = dict(key=big['key'], share=eng[id(big)] / tot, least=big['least'], rank=[id(m) for m in M].index(id(big)) + 1)
    rows = lambda U, g: float((np.linalg.norm(S.pj(S.B @ U) - g, axis=0) / gn).max())
    rec['start'] = dict(distance=dist(U0), rows=rows(U0, G), energy_by_level=lev, energy=tot)
    # one cycle on the start's residual
    rr = F - S.K(U0)
    rr = rr - S.BT @ S.pj(sv.treeT(rr))
    seen = []
    Z = cycle_seen(sv, rr, seen)
    g = S.pj(S.B @ Z)
    e = (g / gn)**2
    pl = e.reshape(len(lv), 4, -1).sum((1, 2))
    o = np.argsort(-pl)[:3]
    rec['one_cycle'] = dict(rows=rows(Z, 0 * G), same_as_cycle=float(abs(Z - sv.cycle(rr)).max()), made=[[k] + [x / float(gn.max()) for x in v] for k, *v in seen[::-1]], mean_share=float(e[::4].sum() / e.sum()),
                            leaves=[dict(cell=[lv[i].k] + [int(x) for x in lv[i].I], share=float(pl[i] / pl.sum()), volume=lv[i].vol / dc.rig.h**3) for i in o], energy=[float(x) for x in np.linalg.norm(S.l.Dx(Z), axis=0) / dn])
    lead = [2.2e-16 * rec['start']['distance'] / max(M[0]['least'], 1e-300)]
    rec['lead_number'] = lead[0]
    write()
    U, H, at, note = loop(S, F, G, a.limit)
    rec['loop'] = dict(history=H, steps_whole=count(H, 'whole'), steps_scaled=count(H, 'scaled'), rule_at=at, note=note, floor=min(h['whole'] for h in H), floor_step=int(np.argmin([h['whole'] for h in H])), rows_step1=H[1]['rows'],
                       rows_last=H[-1]['rows'], rows_worst=max(h['rows'] for h in H), run=len(H) - 1, end_distance=dist(U))
    rec['repeats'] = []
    for q in range(1, a.seeds + 1):
        f = np.random.default_rng(q).uniform(1, 2, 6)
        Fq, Gq = F * f, G * f
        Uq = sv.start(Gq)
        rq = Fq - S.K(Uq)
        rq = rq - S.BT @ S.pj(sv.treeT(rq))
        L0 = float((np.linalg.norm(S.pj(S.B @ sv.cycle(rq)), axis=0) / np.linalg.norm(Gq, axis=0)).max())
        _, Hq, aq, nq = loop(S, Fq, Gq, a.limit)
        rec['repeats'].append(dict(seed=q, one_cycle=L0, steps_whole=count(Hq, 'whole'), rule_at=aq, floor=min(h['whole'] for h in Hq), rows_step1=Hq[1]['rows'], rows_worst=max(h['rows'] for h in Hq), note=nq))
        write()
    print('repeats', [(x['steps_whole'], '%.1e' % x['one_cycle'], '%.1e' % x['floor']) for x in rec['repeats']], flush=True)
    if a.check:
        V, _, K = block_cg(S, F, G, limit=a.limit)
        X, _, _, _ = loop(S, F, G, a.limit, rule=True)
        rec['check'] = dict(steps=len(K) - 1, largest_difference=float(abs(V - X).max()), start=float(abs(K[0]['U'] - U0).max()))
    rec['seconds'], rec['peak_bytes'] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
    write()
    print(a.case, a.cut, a.kcut, 'least %.1e mean %.3f share %.2f' % (M[0]['least'], M[0]['mean_share'], M[0]['energy_share']), 'dist %.1e L0 %.1e' % (rec['start']['distance'], rec['one_cycle']['rows']),
          'steps', rec['loop']['steps_whole'], 'rule', at, 'floor %.1e at %d rows1 %.1e' % (rec['loop']['floor'], rec['loop']['floor_step'], H[1]['rows']), note, rec.get('check'), round(rec['seconds']), rec['peak_bytes'] / 2**30)


if __name__ == '__main__':
    main()
