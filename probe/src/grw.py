"""grw.py CASE h L OUT [forms]: the cost of an error bound (check.Check, unchanged) against size and depth: numbers kept and operations to build, beside one cycle of the solver;
distinct leaf matrices; and E over the true error on 48 set errors (answer zero). Numbers only."""
import json, resource, sys, time
import numpy as np
import two, check
from att import Mine, FORMS
from geom import Rig
nr = np.linalg.norm


def main(name, h, L, out, forms='energy,rows_too'):
    t0 = time.time()
    r0 = two.rig_of(name)
    two.rig_of = lambda c: Rig(r0.off, r0.d, r0.ecc, float(h), int(L), 3.0)
    P = two.code_b(name)
    n, N = P.n, P.N
    lv = np.array([k for k, _ in P.leaf])
    fl = lambda R: float(R.shape[0] * R.shape[1] * (R.shape[1] - 4) + 12. * (R.shape[1] - 4)**3 + (R.shape[1] - 4)**2 * R.shape[1] + 9. * R.shape[1]**3)
    seen = {}
    for c, R in enumerate(P.R):
        seen.setdefault((R.shape, np.round(R / np.abs(R).max(), 8).tobytes(), tuple(np.round(np.sort(np.abs(P.B[4 * c:4 * c + 4].data)) / np.abs(P.B[4 * c:4 * c + 4].data).max(), 8))), []).append(c)
    rec = dict(case=name, h=float(h), L=int(L), leaves=N, unknowns=n, cut=int(P.cut.sum()), by_level=np.bincount(lv).tolist(), distinct_leaf_matrices=len(seen), table_flops_all=sum(fl(R) for R in P.R), table_flops_cut=sum(fl(R) for c, R in enumerate(P.R) if P.cut[c]),
               table_flops_distinct=sum(fl(P.R[v[0]]) for v in seen.values()), forms={})

    def save():
        rec['seconds'], rec['peak_gib'] = time.time() - t0, resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        json.dump(rec, open(out, 'w'), indent=0, default=lambda v: v.item() if hasattr(v, 'item') else str(v))
    try:
        from levels import Solver
        from loop import Sys
        from steps import ops
        o = ops(Sys(Solver(P.dc, lambda *a: None)))
        rec['cycle'], rec['step'] = o['cycle_total'], o['step_one_column']
    except Exception as e:
        rec['cycle_error'] = repr(e)
    save()
    print(rec, flush=True)
    M = Mine(P)
    rng = np.random.default_rng(5)
    D = P.D.tocsr()
    Kd = lambda X: D.T @ (D @ X)
    for nm in forms.split(','):
        t1 = time.time()
        K = check.Check(P, **FORMS[nm])
        f = rec['forms'][nm] = dict(work=K.work, count=K.count(), build_seconds=time.time() - t1)
        save()
        dK = K.dK
        v = rng.standard_normal((n, 1))
        for _ in range(20):
            v = Kd(v) / dK[:, None]
            lam = float(nr(v))
            v /= lam
        X = rng.standard_normal((n, 16))
        for _ in range(20):
            X = X - Kd(X) / dK[:, None] / lam
        Rr = Kd(rng.standard_normal((n, 16))) / dK[:, None]
        Lc = np.zeros((n, 16))
        cut = np.flatnonzero(P.cut)
        for j, c in enumerate(rng.choice(cut if len(cut) else np.arange(N), 16)):
            Lc[P.cols[c], j] = rng.standard_normal(len(P.cols[c])) / np.sqrt(dK[P.cols[c]])
        Fl = np.zeros((n, 16))
        fin = np.flatnonzero(lv == lv.max())
        for j in range(16):
            for c in rng.choice(fin, max(1, len(fin) // 4), replace=False):
                Fl[P.cols[c], j] = rng.standard_normal(len(P.cols[c])) / np.sqrt(dK[P.cols[c]])
        for kind, Y in (('smooth', X), ('rough', Rr), ('cut_leaf', Lc), ('finest', Fl)):
            q = K(Y, 1e-8, F=np.zeros((n, 1)), c=np.zeros((4 * N, 1)))
            tr = M.en(Y)
            with np.errstate(all='ignore'):
                f[kind] = dict(E=(q['E'] / tr).tolist(), none=(q['none'] / tr).tolist(), void=int(q['void'].sum()), left=float(q['lift_left'].max()))
        save()
        print(nm, f['work'], {k: (min(f[k]['E']), float(np.median(f[k]['E'])), max(f[k]['E'])) for k in ('smooth', 'rough', 'cut_leaf', 'finest')}, flush=True)
        del K


if __name__ == '__main__':
    main(*sys.argv[1:])
