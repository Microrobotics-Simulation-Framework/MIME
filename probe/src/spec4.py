"""spec4.py OUT ARM[,ARM...]/CASE ...: dense spectrum of the cycle on the exact kernel of the volume rows, for the rooms of rooms.py.
Arms (h in front: coarse functions made least-energy inside each merged cell): plain; t<number>: extra coarse functions over that number; c<number>: the ratio is the price of the rows inside the star; n after the letter: only normal values tested; w<number>: the same with a planted error of 10 % in the coarse part."""
import sys, json, time, resource, numpy as np
import mg, rooms
from spec import kernel
def build(S, Lf, arm, keep=False):
    h = arm[0] == 'h'; a = arm[1:] if h else arm
    if a in ('plain', ''): return mg.MG(S, Lf, null='drop', keepsel=keep, harm=h)
    n = 'n' in a; t = float(a.lstrip('twcn')); return mg.MG(S, Lf, null='drop', tau=t, wrong=.1 if a[0] == 'w' else 0., harm=h, mode='rows' if a[0] == 'c' else 'free', normal=n)
def selinfo(M):
    o = []
    for l, X in zip(M.lev, M.sels):
        I = [i for i in X.info if 'ratio' in i]; r = np.sort(np.concatenate([i['ratio'] for i in I]))[::-1] if I else np.zeros(0); o.append(dict(level=int(l.M.K), classes=len(I), sel=int(l.nsel), more=int(sum(i['more'] for i in I)), byn=[int(sum(i['sel'] for i in I if i['par'] == q)) for q in range(2, 9)],
            top=[float(x) for x in r[:12]], over=[int((r > t).sum()) for t in (1.3, 2, 4, 8, 16, 32, 64, 128, 1e3, 1e4)], left=max([i['left'] for i in I], default=0.), nost=sum(i['nost'] for i in I), grew=sum(i['grew'] > 0 for i in I), size=max([i['size'] for i in I], default=0), work=float(sum(i['size']**3 for i in I))))
    return o
def rest(M, Lf, Z):
    """each level: a random field in the rows, less what the classes rebuild: largest coefficient (energy-scaled) left between parents"""
    g = np.random.default_rng(3); v = (Z @ g.standard_normal((Z.shape[1], 3)))[M.perm]; o = []
    l, X = M.lev[0], M.sels[0]; d = v - X.rebuild(v); w = np.sqrt(np.asarray(l.D.multiply(l.D).sum(0)).ravel())[:, None]; o = [float(abs(d[X.proc] * w[X.proc]).max() / abs(v * w).max()), float(abs(l.G @ sum_T(X, v)).max())]; return o
def sum_T(X, v):
    x = np.zeros_like(v)
    for m in X.maps: np.add.at(x, m['F'], m['T'] @ (m['y'] @ v[m['V']]))
    return x
def one(c, out):
    A, case = c.split('/'); t0 = time.time(); S = rooms.Room(**rooms.parse(case)); Lf = rooms.system(S); D = Lf.D.tocsr()[:Lf.nk].tocsc(); Z, rk, lo, hi = kernel(D, Lf.B); DZ = D @ Z; KZ = D.T @ DZ; h = S.h0 / 2.**np.array([k for k, _ in S.leaf]); rel = S.piv[:, 0] / h**3
    for arm in A.split(','):
        r = dict(case=case, arm=arm, unknowns=int(Lf.n), leaves=len(S.leaf), by=S.nleaf, ker=int(Z.shape[1]), rank=[rk, lo, hi], cut=int((rel < 1 - 1e-12).sum()), piece=float(rel.min()))
        try:
            M = build(S, Lf, arm); X = mg.cyclec(M, KZ); G = KZ.T @ X; r['asym'] = float(abs(G - G.T).max()); w, V = np.linalg.eigh((G + G.T) / 2); v = DZ @ V[:, 0]; en = (v.reshape(-1, 81)**2).sum(1); i = np.argsort(-en)[:6]
            r.update(least=float(w[0]), low=[float(x) for x in w[:40]], n1=int((w < .1).sum()), n2=int((w < .01).sum()), top=float(w[-1]), rows=float(abs(Lf.B @ X).max()), where=[[int(S.leaf[j][0]), *map(int, S.leaf[j][1]), float(rel[j]), float(en[j] / en.sum())] for j in i], stored=M.stored(), size=[int(l.n) for l in M.lev], nsel=[int(l.nsel) for l in M.lev[:-1]], sel=selinfo(M), rest=rest(M, Lf, Z) if M.sels and M.sels[0].maps else None)
        except Exception:
            import traceback; r['fail'] = traceback.format_exc()[-700:]
        r.update(sec=time.time() - t0, gib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20); out.append(r)
        print('%-26s %-6s' % (case, arm), {k: (float('%.3g' % r[k]) if isinstance(r.get(k), float) else r.get(k)) for k in ('unknowns', 'least', 'n1', 'n2', 'top', 'asym', 'rows', 'size', 'nsel', 'rest', 'stored', 'fail', 'sec')}, flush=True)
        for q in r.get('sel') or []: print('    ', q['level'], 'classes', q['classes'], 'sel', q['sel'], 'flux', q['more'], 'by parents 2..8', q['byn'], 'over', q['over'], 'top', ['%.2g' % x for x in q['top'][:10]], 'left %.1e nost %d grew %d size %d' % (q['left'], q['nost'], q['grew'], q['size']))
if __name__ == '__main__':
    out = []
    for c in sys.argv[2:]: one(c, out); json.dump(out, open(sys.argv[1], 'w'))
