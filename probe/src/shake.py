"""shake.py STATE OUT: are the open books at a gap of 1e-6 rounding? From one kept state, two steps, again and again: unchanged twice, then the flow shaken by 1e-13 and 1e-11 of itself. Rounding: the open part changes by its own size, sign too; a fault of the sums: it stays."""
import sys, pickle, json, io, contextlib, numpy as np, run11
q0 = open(sys.argv[1], 'rb').read(); out = []
for k, e in enumerate((0, 0, 1e-13, -1e-13, 1e-13, -1e-13, 1e-11)):
    q = pickle.loads(q0); g = np.random.default_rng(k); S = q['m']['S']
    for z in ('x', 'y', 'a'): S[z] = S[z]*(1+e*g.standard_normal(len(S[z])))
    n = q['i']; pickle.dump(q, open('t.state', 'wb'))
    with contextlib.redirect_stdout(io.StringIO()): run11.main(['meet-off', 'HARD', '.025', 't.json', 'who=new', 'prog=new', 'soft=newsoft', 'resume=t.state', 'steps=%d' % (n+2)])
    R = json.load(open('t.json'))['rows'][n:]; r = dict(shake=e, open=[x['rise_w'] for x in R], book=[x['book'] for x in R], energy=[x['energy'] for x in R], loss=[x['loss'] for x in R], gap=[x['gap'] for x in R], speeds=R[-1]['speeds']); out.append(r); print(json.dumps(r), flush=True); json.dump(out, open(sys.argv[2], 'w'))
