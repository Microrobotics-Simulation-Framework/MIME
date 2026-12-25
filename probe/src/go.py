"""go.py OUT CASE [options of join.py]: join.py unchanged, more poses, and a second direct solve recorded beside its reference (its drag matrix and field compared)."""
import sys, time, runpy, numpy as np
import cases, own
def _needs(): import join, disc, levels, loop, slots, gmap, graph, corr, ref, dd, rigs, boxrig
r0, m0 = cases.radius, cases.make
cases.radius = lambda n: own.radius(n) if n[0] in 'yv' else r0(n)
cases.make = lambda n: own.rig(n) if n[0] in 'yv' else m0(n)
s = open('join.py').read(); a, b = '    Uref, info, Dref = reference(dc, P, sv.lv[0], dc.pj, dc.D0)\n', "\nif __name__ == '__main__':\n    main()\n"; assert s.count(a) == 1 and s.count(b) == 1
s = s.replace(a, a + '    second(P, sv.lv[0], dc, gs, Uref, info, Dref)\n')
def second(P, l, dc, gs, U, info, E):
    import scipy.sparse as sp
    t = time.time(); i = np.concatenate([np.repeat(np.arange(l.off[k], l.off[k + 1]), len(q)) for k, q in enumerate(l.cols)]); j = np.concatenate([np.tile(q, len(D)) for D, q in zip(l.D, l.cols)]); D = sp.csr_matrix((np.concatenate([D.ravel() for D in l.D]), (i, j)), (l.off[-1], l.n)); D.eliminate_zeros()
    try:
        drop = 4 * np.setdiff1d(np.arange(gs.nl), gs.keep); u, V, E2, o = own.solve(D, P.B, dc.F, dc.G, dc.D0, drop, np.repeat(np.arange(len(l.off) - 1), np.diff(l.off))); W = own.mul(D, U.astype(np.longdouble)); o.update(field=float((np.sqrt(((V - W)**2).sum(0)) / np.sqrt((V**2).sum(0))).max()), E=float(np.linalg.norm(E2 - E) / np.linalg.norm(E)))
    except Exception as e: o = dict(fail=str(e)[:200])
    o['t'] = time.time() - t; info['own'] = o; print('second solve', {k: v for k, v in o.items()}, flush=True)
import os; os.makedirs(sys.argv[1], exist_ok=True)
exec(compile(s, 'join.py', 'exec'), dict(__name__='__main__', second=second))
