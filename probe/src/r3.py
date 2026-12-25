"""r3.py out.jsonl form spec ...: one run with its stop (tolerance 1e-8, the bound at every step from the third, 15 steps past the stop), the least and largest E over truth across the span of all errors met, and the worst direction found over all errors.
form: b (bound.py as built), mN (bound3.py with N rim forces a leaf), rN (bound4.Bound4), hN (bound4.Bound3h). pose=sK is draw K of the seed 71233."""
import sys, time, numpy as np, score, bound3, bound4
from score import *
_r = np.random.default_rng(71233); score.POSES[:] = [(float(_r.random()), float(_r.random()), float(_r.random() * np.pi / 2)) for _ in range(24)]
form = sys.argv[2]; mk = Bound if form == 'b' else {'m': bound3.Bound3, 'r': bound4.Bound4, 'h': bound4.Bound3h}[form[0]].make(int(form[1:]))
for a in sys.argv[3:]:
    t0 = time.time(); o = dict(spec=a, form=form)
    try:
        k, kw, m = spec(a); C = cases.build(k, **kw); B = mk(C.S); T = Truth(C.S); errs = []; st, kp = go(C, B, T, 1e-8, m or (600 if C.solver is not None else 3500), 15, errs, None); q = np.array(st.pop('q')); aft = np.array(st.pop('aft')); st.pop('alt'); rel = st.pop('relx'); st.pop('k'); st.pop('rel'); st.pop('ql'); first = next((i for i, v in enumerate(rel) if v <= 1e-8), None)
        o.update(C.info, **st); o.update(median=float(np.median(q)), worst=float(q.max()), qmin=float(q.min()), true_step=first, late=None if st['stop'] is None else st['stop'] - max(first if first is not None else 10 ** 6, 3), after_least=float(aft.min()) if len(aft) else None, bytes=B.bytes()['over_K'], truth=[T.err, T.kept, T.drop])
        o['span'], z = span(T, B, errs, (1e-7,), 450); w = B.worst(seed=3); g = zero(B, np.hstack([w[1], B.least()])); e = T.en(np.hstack([w[1], B.least()])); o['all'] = [float(v) for v in g['E_raw'] / e]
    except Exception as e: o['error'] = repr(e)[:300]
    o['sec'] = round(time.time() - t0, 1); wr(sys.argv[1], o); print({i: v for i, v in o.items() if i in ('spec', 'form', 'levels', 'stop', 'cert', 'void', 'under', 'under_more', 'least', 'median', 'worst', 'at', 'late', 'span', 'all', 'bytes', 'error', 'sec', 'loop')}, flush=True)
