"""free.py CASE OUT [h L]: a true bound that uses only what the solver of the second code already has (its multiplier, its tree, no factor), at every step of the unchanged loop;
and the bound of step k read from step k + m: |x_k - x_(k+m)| + bound of x_(k+m). Beside it: planted errors and the loop with the finest level left out. Numbers only."""
import json, resource, sys, time
import numpy as np
import two, check, truth
from geom import Rig
from chk import TOL, nr, plants
from levels import Solver
from loop import Sys
from mult import loop_all
from steps import ops


class Own:
    """in place of the reference where its factor does not fit: the loop's iterate of least residual (own error about 1e-13 of the answer)"""
    def __init__(s, H, P):
        s.U, s.info = min(H, key=lambda a: a['whole'])['U'], dict(own=min(a['whole'] for a in H))
        s.h, s.l, s.n = s.U.astype(check.LD), 0 * s.U.astype(check.LD), P.n
    err = truth.Truth.err


def main(name, out, h=None, L=None, ref='dd'):
    t0 = time.time()
    if h:
        r0 = two.rig_of(name)
        two.rig_of = lambda c: Rig(r0.off, r0.d, r0.ecc, float(h), int(L), 3.0)
    P = two.code_b(name)
    T = truth.Truth(P, 4 * int(np.argmax(np.abs(P.one[::4])))) if ref == 'dd' else None
    sv = Solver(P.dc, lambda *a: None)
    S = Sys(sv)
    H, _ = loop_all(S, P.F, P.G)
    keep, sv.patch[0] = sv.patch[0], []
    X, _ = loop_all(S, P.F, P.G)
    sv.patch[0] = keep
    T = T or Own(H, P)
    K = check.Check(P, metric='energy', small=False)
    xs = T.U
    size = K.en(xs)
    f = lambda v: np.asarray(v).reshape(-1, 6)
    w = [a['whole'] for a in H]
    rec = dict(case=name, leaves=P.N, unknowns=P.n, reference=T.info, whole=w, whole_left_out=[a['whole'] for a in X], work=dict(R=K.work['R'], Q=K.work['Q'], B=K.work['B'], cycle=ops(S)['cycle_total'], step=ops(S)['step_one_column'], tree=ops(S)['tree_transpose']))

    def read(Us, ps):
        q = {}
        for i in range(0, len(Us), 6):
            a = K.cheap(np.hstack(Us[i:i + 6]), np.hstack(ps[i:i + 6]), sv.tree)
            a['e'] = K.en(T.err(np.hstack(Us[i:i + 6])))
            for k, v in a.items():
                q.setdefault(k, []).append(f(v))
        return {k: np.concatenate(v) for k, v in q.items()}
    q = read([a['U'] for a in H], [a['p'] for a in H])
    E = np.sqrt(q['eta']**2 + q['lift']**2)
    st = []
    for k in range(len(H)):
        o = dict(rel=float((q['e'][k] / size).max()), least=float((E[k] / q['e'][k]).min()), most=float((E[k] / q['e'][k]).max()), left=float(q['left'][k].max()), left_size=float(q['left_size'][k].max()), sum=float(q['sum'][k].max()), lift_share=float((q['lift'][k] / E[k]).max()), certified=int((E[k] <= TOL * (q['xK'][k] - E[k])).sum()), truly=int((q['e'][k] <= TOL * size).sum()))
        for m in (1, 2, 3, 4):
            if k + m < len(H):
                b = K.en(np.asarray(H[k]['U'], check.LD) - H[k + m]['U']) + E[k + m]
                o['ahead%d' % m] = [float((b / q['e'][k]).min()), float((b / q['e'][k]).max()), int((b <= TOL * (q['xK'][k] - b)).sum())]
        st.append(o)
    rec['steps'] = st
    print(name, P.N, 'step rel least most left cert truly | ahead 1, 2, 3', round(time.time() - t0))
    for k, o in enumerate(st):
        print(k, '%.1e %.3g %.3g %.0e %d %d |' % (o['rel'], o['least'], o['most'], o['left'], o['certified'], o['truly']), *['%.3g/%d' % (o['ahead%d' % m][1], o['ahead%d' % m][2]) for m in (1, 2, 3) if 'ahead%d' % m in o], flush=True)
    # planted errors, multiplier as the loop reads it at the moved iterate
    D, drop, rng = plants(P, T, np.asarray(T.err(H[3]['U']), float)) if ref == 'dd' else ({}, [], None)
    D['scaled_noise'] = np.random.default_rng(5).standard_normal((P.n, 6)) / np.sqrt(K.dK)[:, None]
    pl = {}
    for nm, d in D.items():
        if not (K.en(d) > 0).all():
            continue
        Us = [xs + d * (z * TOL * size / K.en(d)) for z in (2., 100.)]
        a = read(Us, [S.pj(sv.treeT(P.F - S.K(u))) for u in Us])
        b = np.sqrt(a['eta']**2 + a['lift']**2)
        pl[nm] = dict(least=float((b / a['e']).min()), most=float((b / a['e']).max()), certified=int((b <= TOL * (a['xK'] - b)).sum()), left=float(a['left'].max()))
    rec['planted'] = pl
    k = next((i for i, v in enumerate(w) if v < TOL), len(H) - 1)
    rec['at_stop'] = k
    rec['dropped_leaf'] = [[float(P.share[c]), int((K.cheap(H[k]['U'], H[k]['p'], sv.tree, drop_leaf=int(c))['sum'] > 1e-12).sum())] for c in drop]
    print('dropped', rec['dropped_leaf'])
    print('planted', pl)
    k = [i for i in range(0, len(X), 5)] + [len(X) - 1]
    a = read([X[i]['U'] for i in k], [X[i]['p'] for i in k])
    b = np.sqrt(a['eta']**2 + a['lift']**2)
    rec['left_out'] = [dict(step=i, whole=X[i]['whole'], rel=float((a['e'][j] / size).max()), least=float((b[j] / a['e'][j]).min()), most=float((b[j] / a['e'][j]).max()), certified=int((b[j] <= TOL * (a['xK'][j] - b[j])).sum())) for j, i in enumerate(k)]
    print('left out', [(v['step'], '%.1e' % v['whole'], '%.1e' % v['rel'], '%.3g %.3g' % (v['least'], v['most']), v['certified']) for v in rec['left_out']])
    rec['seconds'], rec['peak_gib'] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    json.dump(rec, open(out, 'w'), indent=0, default=lambda v: v.item())
    print('done', rec['work'], rec['peak_gib'])


if __name__ == '__main__':
    main(*sys.argv[1:])
