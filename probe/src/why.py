"""why.py out.jsonl [seed=] name..: is the form's space of functions the whole space of the rows? count: unknowns less three moments a cell against the functions the form keeps; and my direct solve held to the form's functions, against the form's answer
count:name.. : the count of groups of a cell's own functions only"""
import sys, json, collections, numpy as np
import cases, tc, truth, atk
from wdisc import WDisc
LD = np.longdouble
kw = dict(a.split('=') for a in sys.argv[2:] if '=' in a)
cases.SEED = int(kw.get('seed', cases.SEED))
for c in [a for a in sys.argv[2:] if '=' not in a]:
    if c.startswith('count:'):
        for f in c[6:].split(','):
            fam, n = f.split('*')
            for i in range(int(n)):
                rig, tp, w = cases.scene('%s:%d' % (fam, i))
                Y = WDisc(rig)
                S = Y.space(rig.L, [(l.k, l.I) for l in Y.leaves], np.arange(len(Y.leaves)))
                k = collections.Counter(next(iter(g.supp)) for g in S.g if len(g.supp) == 1)
                o = dict(case='%s:%d' % (fam, i), words=w, many=sum(v > 1 for v in k.values()), extra=sum(v - 1 for v in k.values()))
                print(json.dumps(o), flush=True)
                open(sys.argv[1], 'a').write(json.dumps(o) + '\n')
        continue
    rig, tp, w = cases.scene(c)
    s = tc.Tiles(rig, tp)
    Y, A = s.dc, s.dc.sparse_root()
    r = np.random.default_rng(5)
    f = A.T @ r.standard_normal((A.shape[0], 1))
    tr = truth.Truth(Y, A)
    x, h = tr.solve(f)
    en = lambda v: truth.nm(truth.mul(A, v.astype(LD)))
    e = en(x)
    y, b, _, why = s.solve(f / float(e[0]))
    one = collections.Counter(int(q[0]) for q in s.gs if len(q) == 1)
    # my solve again, in the form's own functions only: groups of them, each brought to unit energy as before
    import scipy.sparse as sp
    T = s.T0.tocsc()
    d = 1 / np.sqrt(np.asarray((A @ T).multiply(A @ T).sum(0)).ravel())
    tr.T = (T @ sp.diags(d)).tocsr()
    tr.Tt = tr.T.T.tocsr()
    z, g = tr.solve(f, moments=False)
    o = dict(case=c, words=w, cells=s.nl, unknowns=s.n, wanted=s.n - 3 * s.nl, kept=s.nz, cells_with_more_groups=sum(v > 1 for v in one.values()), extra_groups=sum(v - 1 for v in one.values()), form_off=(en(y - x / e) / 1).tolist(), bound=b.tolist(), refuse=why, form_against_truth_in_its_space=(en(y - z / e)).tolist(), truth_moves=(en(z - x) / e).tolist(), last=[h['last'], g['last']])
    print(json.dumps(o), flush=True)
    open(sys.argv[1], 'a').write(json.dumps(o) + '\n')
