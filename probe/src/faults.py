"""faults.py out.jsonl spec ...: planted faults and the bit check. (a) one leaf's load dropped (every k-th leaf): does the sum check void it? (b) a row defect of the error's size planted: E with and without the lift;
(c) iterates hashed with and without the bound; (d) leaf solves in single precision: a control for the long-double arm (it must move); (e) E x 0.97 over the span must fall under the truth"""
import sys, json, numpy as np, scipy.sparse as sp, cases, own
from bound import Bound
for a in sys.argv[2:]:
    k, kw = own.spec(a); C = cases.build(k, **kw); S = C.S; B = Bound(S); xs, _, _ = own.truth(S); X = []; o = dict(spec=a, loop=C.info['loop'], levels=C.info['levels'])
    cases.iterate(C, lambda j, x: (X.append(x.copy()), j >= 60)[1], 61, B); x = X[min(12, len(X) - 1)]; lv = np.linspace(0, S.N - 1, 60).astype(int); good = B(x); rr = [B(x, drop_leaf=int(c)) for c in lv]
    o['dropped_flagged'] = [int(sum(r['void'].all() for r in rr)), len(rr)]; o['dropped_sum_least'] = float(min(r['sum'].min() for r in rr)); o['sum_intact'] = float(good['sum'].max()); o['dropped_value_under'] = int(sum((r['E_raw'] < own.en(S, x - xs)).any() for r in rr))
    e = own.en(S, x - xs); T = 20
    for size in (1., 10.):
     u = w = 0; low = []; rng = np.random.default_rng(5)
     for _ in range(T):
         d = rng.standard_normal((len(S.keep), x.shape[1])); d = S.Bk.T @ B.G(d); y = x + d * np.asarray(size * e / own.en(S, d), float); r = B(y); q = own.en(S, y - xs); u += bool((r['E_raw'] < q).any()); w += int((r['eta'] < q).sum()); low.append(float((r['E_raw'] / q).min()))
     o.update({f'row_defect_{size:g}': dict(E_under=[u, T], eta_under_loads=[w, T * x.shape[1]], least=min(low))})
    K = 14; h0, h1 = cases.trace(C, K), cases.trace(C, K, B); o['bit_identical'] = [h0 == h1, len(h0)]; Q = B.Q; r = B.loads(B.residual(x)[1]); e0 = np.sqrt(B.eta2(r[1])); e1 = np.sqrt(B.eta2(r[1], 'ld')); B.Q = Q.astype(np.float32); e2 = np.sqrt(B.eta2(r[1].astype(np.float32)).astype(float)); B.Q = Q; o['leaf_ld_change'] = float(np.abs(e1 / e0 - 1).max()); o['leaf_single_change'] = float(np.abs(e2 / e1 - 1).max())
    lo, hi, m = own.pencil(S, B, [z - xs for z in X[:40]]); o.update(span=m, span_least=lo, caught_3pc=bool(.97 * lo < 1), caught_2_8pc=bool(lo * (1 - .028) < 1)); open(sys.argv[1], 'a').write(json.dumps(o, default=float) + '\n'); print(o, flush=True)
