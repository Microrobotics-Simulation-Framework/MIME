"""spec2.py OUT ARMS/CASE ...: dense spectrum of the cycle on the exact kernel of the rows, for the rooms of rooms.py.
Arms: plain; run (runs that stop at a change of level), runE (with the leaves at the runs' ends), strip, stripE."""
import sys, json, time, resource, numpy as np
import mg, rooms, runs
from spec import kernel
def build(S, Lf, arm):
    X, inf = runs.sets(S, arm); return mg.MG(S, Lf, null='drop', extra=X, chains='cut' if arm[:5] == 'chain' else None, home=mg.homes(S) if arm[-1] == 'B' else None), inf
def one(c, out):
    A, case = c.split('/'); t0 = time.time(); S = rooms.Room(**rooms.parse(case)); Lf = rooms.system(S); D = Lf.D.tocsr()[:Lf.nk].tocsc(); Z, rk, lo, hi = kernel(D, Lf.B); DZ = D @ Z; KZ = D.T @ DZ; h = S.h0 / 2.**np.array([k for k, _ in S.leaf]); rel = S.piv[:, 0] / h**3
    for arm in A.split(','):
        r = dict(case=case, arm=arm, unknowns=int(Lf.n), leaves=len(S.leaf), by=S.nleaf, ker=int(Z.shape[1]), rank=[rk, lo, hi], cut=int((rel < 1 - 1e-12).sum()), piece=float(rel.min()))
        try:
            M, inf = build(S, Lf, arm); X = mg.cyclec(M, KZ); G = KZ.T @ X; r['asym'] = float(abs(G - G.T).max()); w, V = np.linalg.eigh((G + G.T) / 2); v = DZ @ V[:, 0]; en = (v.reshape(-1, 81)**2).sum(1); i = np.argsort(-en)[:6]
            cnt = np.bincount(np.concatenate(M.lev[0].pl), minlength=M.lev[0].n)
            r.update(least=float(w[0]), low=[float(x) for x in w[:40]], n1=int((w < .1).sum()), n2=int((w < .01).sum()), top=float(w[-1]), rows=float(abs(Lf.B @ X).max()), where=[[int(S.leaf[j][0]), *map(int, S.leaf[j][1]), float(rel[j]), float(en[j] / en.sum())] for j in i], stored=M.stored(), leafpatch=int(M.lev[0].pack[3].size),
                patches=len(M.lev[0].pl), widest=max(len(p) for p in M.lev[0].pl), cover=[int(cnt.max()), float(cnt.mean())], runs=len(inf), longest=max([x[2] for x in inf], default=0), mostleaves=max([x[3] for x in inf], default=0), chain=getattr(M, 'chinfo', None))
        except Exception:
            import traceback; r['fail'] = traceback.format_exc()[-500:]
        r.update(sec=time.time() - t0, gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20); out.append(r)
        print('%-28s %-6s' % (case, arm), {k: (float('%.3g' % r[k]) if isinstance(r.get(k), float) else r.get(k)) for k in ('unknowns', 'cut', 'piece', 'least', 'n1', 'n2', 'top', 'asym', 'rows', 'leafpatch', 'patches', 'widest', 'cover', 'longest', 'mostleaves', 'chain', 'fail', 'sec')}, flush=True)
        if arm == 'plain' or r.get('least', 0) < .2: print('      low', ['%.1e' % x for x in r.get('low', [])[:12]], 'where', [[*q[:4], '%.0e' % q[4], '%.2f' % q[5]] for q in r.get('where', [])[:3]])
if __name__ == '__main__':
    out = []
    for c in sys.argv[2:]: one(c, out); json.dump(out, open(sys.argv[1], 'w'))
