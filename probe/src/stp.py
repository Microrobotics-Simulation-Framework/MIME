"""stp.py CASE OUT [h L]: at every step of the unchanged loop (second code), against a reference with double-double residuals: the true energy error, the loop's own stop number,
the K-norm of the step just taken, and the energy of the solver's own tree lift of the rows left. Numbers only."""
import json, sys, time
import numpy as np
import two, truth
from att import Mine, LD
from levels import Solver
from loop import Sys
from mult import loop_all
nr = np.linalg.norm


def main(name, out, h=None, L=None):
    t0 = time.time()
    if h:
        from geom import Rig
        r0 = two.rig_of(name)
        two.rig_of = lambda c: Rig(r0.off, r0.d, r0.ecc, float(h), int(L), 3.0)
    P = two.code_b(name)
    T = truth.Truth(P, 4 * int(np.argmax(np.abs(P.one[::4]))))
    M = Mine(P)
    sv = Solver(P.dc, lambda *a: None)
    S = Sys(sv)
    H, end = loop_all(S, P.F, P.G, limit=45, stop=1e-12, past=6)
    size = M.en(T.U)
    rec = dict(case=name, leaves=P.N, unknowns=P.n, reference=T.info, size=size.tolist(), steps=[])
    for k, a in enumerate(H):
        U = a['U']
        e = M.en(T.err(U))
        o = dict(whole=a['whole'], rows=a['rows'], scaled=a['scaled'], err=(e / size).tolist(), norm=M.en(U).tolist())
        if k + 1 < len(H):
            o['step'] = (M.en(np.asarray(H[k + 1]['U'], LD) - np.asarray(U, LD)) / size).tolist()
        m = S.pj(S.B @ U) - P.G
        x1 = sv.tree(m)
        m1 = m - S.pj(S.B @ x1)
        x2 = x1 + sv.tree(m1)
        m2 = m - S.pj(S.B @ x2)
        mn = np.maximum(nr(m, axis=0), 1e-300)
        o.update(lift1=(M.en(x1) / size).tolist(), lift2=(M.en(x2) / size).tolist(), left1=(nr(m1, axis=0) / mn).tolist(), left2=(nr(m2, axis=0) / mn).tolist(), rows_size=nr(m, axis=0).tolist())
        rec['steps'].append(o)
    rec['seconds'] = time.time() - t0
    json.dump(rec, open(out, 'w'), indent=0)
    for k, o in enumerate(rec['steps']):
        print(k, 'whole %.1e err %.1e step %.1e lift %.1e left %.0e' % (o['whole'], max(o['err']), max(o.get('step', [0])), max(o['lift2']), max(o['left2'])), flush=True)


if __name__ == '__main__':
    main(*sys.argv[1:])
